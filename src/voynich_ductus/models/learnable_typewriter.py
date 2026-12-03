"""Piste 1: Differentiable Learnable Typewriter (PyTorch) for Unsupervised Alphabet Induction.

Inspired by *The Learnable Typewriter* (Siglidis et al., ICDAR Best Paper) and
*DTI-Sprites* (Monnier et al.), this module learns a compact bank of canonical
grayscale glyph sprites `S_1 .. S_K` directly from continuous word ink images
via gradient descent (`Adam`) — with ZERO binarization, ZERO skeletonization,
and ZERO human transcription (EVA) labels.

Architecture:
  1. Continuous grayscale ink word strip `I in [0, 1]^{1 x H_can x W}`.
  2. Lightweight 2D->1D convolutional encoder predicts slot-wise sprite logits
     `logits in R^{(K+1) x T}` (slot 0 = explicit blank/space) at stride `stride_x`.
  3. Straight-Through Gumbel-Softmax selects a discrete sprite per slot while
     propagating smooth gradients to both the encoder and sprite bank.
  4. Vectorized differentiable rendering via `F.conv_transpose2d` with physical
     Beer-Lambert ink opacity compositing `1 - exp(-sum)`.
  5. Self-supervised objective: grayscale L2 + L1 reconstruction + slot sparsity
     + sprite total variation + inter-sprite cosine diversity.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_word_ink_strip(
    crop_bgr: np.ndarray,
    target_h: int = 32,
    max_w: int = 240,
    px_per_mm: Optional[float] = None,
    target_ppm: float = 4.5,
) -> np.ndarray:
    """Converts a cleaned word BGR crop into a continuous normalized ink strip in [0, 1].

    When `px_per_mm` is provided, scales strictly to physical `target_ppm` (zero
    box-relative distortion between tall gallows words and short x-height words)
    and bottom-aligns into `target_h`.
    """
    if crop_bgr.ndim == 3:
        luma = 0.55 * crop_bgr[:, :, 0].astype(np.float32) + 0.45 * crop_bgr[:, :, 1].astype(np.float32)
    else:
        luma = crop_bgr.astype(np.float32)

    bg = float(np.percentile(luma, 85))
    ink = np.clip((bg - luma) / max(18.0, bg * 0.42), 0.0, 1.0)
    ink = np.clip((ink - 0.14) / 0.86, 0.0, 1.0)

    h0, w0 = ink.shape[:2]
    if h0 <= 1 or w0 <= 1:
        return np.zeros((target_h, target_h), dtype=np.float32)

    if px_per_mm is not None and px_per_mm > 1.0:
        scale = float(target_ppm) / float(px_per_mm)
        new_h = max(4, min(target_h, int(round(h0 * scale))))
        new_w = max(8, min(max_w, int(round(w0 * scale))))
        resized = cv2.resize(ink, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_h, new_w), dtype=np.float32)
        # Align baseline near bottom (2 px margin)
        y_off = max(0, target_h - new_h - 1)
        canvas[y_off : y_off + new_h, :] = resized
        return np.clip(canvas, 0.0, 1.0).astype(np.float32)

    scale = float(target_h) / float(h0)
    new_w = max(8, min(max_w, int(round(w0 * scale))))
    resized = cv2.resize(ink, (new_w, target_h), interpolation=cv2.INTER_AREA)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


class DifferentiableTypewriter(nn.Module):
    """End-to-end differentiable sprite dictionary + convolutional slot decoder."""

    def __init__(
        self,
        num_sprites: int = 32,
        sprite_h: int = 32,
        sprite_w: int = 16,
        stride_x: int = 4,
    ) -> None:
        super().__init__()
        self.num_sprites = int(num_sprites)
        self.sprite_h = int(sprite_h)
        self.sprite_w = int(sprite_w)
        self.stride_x = int(stride_x)

        # Learnable raw logits for K foreground sprites (sprite 0 is fixed blank)
        # Initialize with soft centered vertical/oval strokes + slight random symmetry breaking
        init_sprites = torch.full((self.num_sprites, 1, self.sprite_h, self.sprite_w), -2.2)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.sprite_h),
            torch.linspace(-1.0, 1.0, self.sprite_w),
            indexing="ij",
        )
        blob = torch.exp(-(yy ** 2 / 0.35 + xx ** 2 / 0.25))
        g = torch.Generator().manual_seed(42)
        noise = torch.randn((self.num_sprites, 1, self.sprite_h, self.sprite_w), generator=g) * 0.45
        init_sprites = init_sprites + 1.4 * blob.unsqueeze(0).unsqueeze(0) + noise
        self.raw_sprites = nn.Parameter(init_sprites)

        # Lightweight 2D -> 1D convolutional backbone (stride_x = 4)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=2, padding=2),       # H: 16, W: W/2
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),      # H: 8,  W: W/4
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),  # H: 4, W: W/4
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1)),  # H: 1, W: W/4
            nn.SiLU(),
        )
        self.head_sprite = nn.Conv2d(64, self.num_sprites + 1, kernel_size=1)
        # 5-way vertical STN shift head: dy in (-4, -2, 0, +2, +4) px
        self.dy_shifts: Tuple[int, ...] = (-4, -2, 0, 2, 4)
        self.head_dy = nn.Conv2d(64, len(self.dy_shifts), kernel_size=1)

    def init_sprites_from_strips(self, word_strips: List[np.ndarray], seed: int = 42) -> None:
        """Initializes sprite logits from K-Means centroids of real grayscale ink patches (prevents blank collapse)."""
        from sklearn.cluster import MiniBatchKMeans

        patches: List[np.ndarray] = []
        sw = self.sprite_w
        for s in word_strips:
            h, w = s.shape[:2]
            if w < sw:
                pad_s = np.pad(s, ((0, 0), (0, sw - w)))
                if float(pad_s.mean()) >= 0.05:
                    patches.append(pad_s.reshape(-1))
                continue
            for x0 in range(0, w - sw + 1, self.stride_x):
                p = s[:, x0 : x0 + sw]
                if float(p.mean()) >= 0.06:
                    patches.append(p.reshape(-1))

        if len(patches) < self.num_sprites:
            return
        X_p = np.vstack(patches).astype(np.float32)
        km = MiniBatchKMeans(n_clusters=self.num_sprites, random_state=seed, batch_size=256, n_init=3)
        km.fit(X_p)
        centers = np.clip(km.cluster_centers_.reshape(self.num_sprites, 1, self.sprite_h, self.sprite_w), 0.03, 0.97)
        logits_init = np.log(centers / (1.0 - centers))
        with torch.no_grad():
            self.raw_sprites.copy_(torch.from_numpy(logits_init).to(self.raw_sprites.device))

    def get_sprites(self) -> torch.Tensor:
        """Returns active foreground sprites in [0, 1] of shape (K, 1, H_s, W_s)."""
        return torch.sigmoid(self.raw_sprites)

    def _shifted_sprite_bank(self, sprites: torch.Tensor) -> torch.Tensor:
        """Builds vertically shifted sprite bank of shape (K * n_dy, 1, H_s, W_s) with zero-padding."""
        K, C, H, W = sprites.shape
        shifted_list = []
        for dy in self.dy_shifts:
            if dy == 0:
                shifted_list.append(sprites)
            elif dy > 0:
                pad = torch.zeros((K, C, dy, W), device=sprites.device, dtype=sprites.dtype)
                shifted_list.append(torch.cat([pad, sprites[:, :, : H - dy, :]], dim=2))
            else:
                ad = -dy
                pad = torch.zeros((K, C, ad, W), device=sprites.device, dtype=sprites.dtype)
                shifted_list.append(torch.cat([sprites[:, :, ad:, :], pad], dim=2))
        # Interleave so index k * n_dy + d corresponds to sprite k shifted by dy_shifts[d]
        stacked = torch.stack(shifted_list, dim=1)  # (K, n_dy, 1, H, W)
        return stacked.view(K * len(self.dy_shifts), 1, H, W)

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass: encodes word strip -> selects (sprite, dy) -> composites reconstruction."""
        B, _C, H, W = x.shape
        feat = self.backbone(x)                        # (B, 64, 1, T)
        logits = self.head_sprite(feat).squeeze(2)     # (B, K+1, T)
        dy_logits = self.head_dy(feat).squeeze(2)      # (B, n_dy, T)

        if self.training:
            if hard:
                weights = F.gumbel_softmax(logits, tau=tau, hard=True, dim=1)
                dy_w = F.gumbel_softmax(dy_logits, tau=tau, hard=True, dim=1)
            else:
                weights = F.softmax(logits / max(0.1, tau), dim=1)
                dy_w = F.softmax(dy_logits / max(0.1, tau), dim=1)
        else:
            idx = torch.argmax(logits, dim=1)
            weights = F.one_hot(idx, num_classes=self.num_sprites + 1).permute(0, 2, 1).float()
            dy_idx = torch.argmax(dy_logits, dim=1)
            dy_w = F.one_hot(dy_idx, num_classes=len(self.dy_shifts)).permute(0, 2, 1).float()

        # Joint (sprite, vertical-shift) weights: (B, K * n_dy, 1, T)
        fg_w = weights[:, 1:, :]  # (B, K, T)
        n_dy = len(self.dy_shifts)
        joint_w = (fg_w.unsqueeze(2) * dy_w.unsqueeze(1)).reshape(B, self.num_sprites * n_dy, 1, -1)

        sprites = self.get_sprites()  # (K, 1, H_s, W_s)
        bank = self._shifted_sprite_bank(sprites)

        pad_w = max(0, (self.sprite_w - self.stride_x) // 2)
        raw_canvas = F.conv_transpose2d(
            joint_w,
            bank,
            stride=(1, self.stride_x),
            padding=(0, pad_w),
        )  # (B, 1, H_s, W_out)

        W_out = raw_canvas.shape[-1]
        if W_out > W:
            raw_canvas = raw_canvas[:, :, :, :W]
        elif W_out < W:
            raw_canvas = F.pad(raw_canvas, (0, W - W_out))

        # Beer-Lambert physical ink opacity compositing (crisp ink saturation)
        recon = 1.0 - torch.exp(-2.6 * F.relu(raw_canvas))
        return recon, weights, logits

    def compute_loss(
        self,
        x: torch.Tensor,
        recon: torch.Tensor,
        weights: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        lambda_sparse: float = 0.002,
        lambda_tv: float = 0.002,
        lambda_div: float = 0.008,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes foreground-weighted grayscale reconstruction + sparsity + TV + diversity loss."""
        # Weight ink pixels (x > 0.15) by 3.5x so blank-slot collapse is mathematically penalized
        fg_w = 1.0 + 2.5 * (x > 0.15).float()
        if valid_mask is not None:
            w_tot = fg_w * valid_mask
            diff = recon - x
            denom = w_tot.sum().clamp(min=1.0)
            l2 = (w_tot * (diff ** 2)).sum() / denom
            l1 = (w_tot * diff.abs()).sum() / denom
        else:
            diff = recon - x
            denom = fg_w.sum().clamp(min=1.0)
            l2 = (fg_w * (diff ** 2)).sum() / denom
            l1 = (fg_w * diff.abs()).sum() / denom
        loss_rec = l2 + 0.30 * l1

        # Sparsity: encourage blank slot 0 when not needed to cover ink
        fg_activity = 1.0 - weights[:, 0, :]  # (B, T)
        loss_sparse = fg_activity.mean()

        # Total Variation on sprites for crisp calligraphic strokes
        sprites = self.get_sprites()
        tv_h = (sprites[:, :, 1:, :] - sprites[:, :, :-1, :]).abs().mean()
        tv_w = (sprites[:, :, :, 1:] - sprites[:, :, :, :-1]).abs().mean()
        loss_tv = tv_h + tv_w

        # Inter-sprite cosine diversity (prevent duplicate sprites)
        flat = sprites.view(self.num_sprites, -1)
        normed = F.normalize(flat, p=2, dim=1, eps=1e-6)
        sim = torch.mm(normed, normed.t())
        eye = torch.eye(self.num_sprites, device=sim.device)
        off_diag = F.relu(sim - eye - 0.55)
        loss_div = off_diag.mean()

        # Binary sharpness penalty: pushes sprite pixels away from washed-out 0.3-0.5 grey toward crisp 0 or 1
        loss_bin = (sprites * (1.0 - sprites)).mean()

        # Batch-level foreground usage entropy (prevents collapsing to < 10 sprites)
        fg_probs = weights[:, 1:, :].mean(dim=(0, 2))  # (K,)
        fg_dist = fg_probs / (fg_probs.sum().clamp(min=1e-6))
        usage_ent = -(fg_dist * torch.log(fg_dist.clamp(min=1e-6))).sum()
        max_ent = math.log(float(self.num_sprites))
        loss_balance = max(0.0, 1.0 - usage_ent / max(1e-6, max_ent))

        total = (
            loss_rec
            + lambda_sparse * loss_sparse
            + lambda_tv * loss_tv
            + lambda_div * loss_div
            + 0.025 * loss_bin
            + 0.018 * loss_balance
        )
        metrics = {
            "total": float(total.item()),
            "rec": float(loss_rec.item()),
            "sparse": float(loss_sparse.item()),
            "tv": float(loss_tv.item()),
            "div": float(loss_div.item()),
        }
        return total, metrics


def train_differentiable_typewriter(
    word_strips: List[np.ndarray],
    num_sprites: int = 36,
    sprite_h: int = 32,
    sprite_w: int = 24,
    stride_x: int = 8,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[DifferentiableTypewriter, List[Dict[str, float]]]:
    """Trains DifferentiableTypewriter on variable-width word ink strips (CPU or CUDA)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pad all word strips in dataset to max width (multiple of stride_x) for fast batched training
    max_w = max(int(s.shape[1]) for s in word_strips)
    max_w = int(math.ceil(max_w / float(stride_x)) * stride_x)
    N = len(word_strips)

    X_pad = np.zeros((N, 1, sprite_h, max_w), dtype=np.float32)
    M_pad = np.zeros((N, 1, sprite_h, max_w), dtype=np.float32)
    for i, s in enumerate(word_strips):
        w = s.shape[1]
        X_pad[i, 0, :, :w] = s
        M_pad[i, 0, :, :w] = 1.0

    X_t = torch.from_numpy(X_pad).to(device)
    M_t = torch.from_numpy(M_pad).to(device)

    model = DifferentiableTypewriter(
        num_sprites=num_sprites,
        sprite_h=sprite_h,
        sprite_w=sprite_w,
        stride_x=stride_x,
    ).to(device)
    model.init_sprites_from_strips(word_strips, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    warmup_epochs = max(4, epochs // 3)
    history: List[Dict[str, float]] = []
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        is_warmup = ep < warmup_epochs
        tau = max(0.50, 1.5 * (0.94 ** ep))
        lam_sp = 0.0 if is_warmup else 0.003
        ep_loss = 0.0
        ep_rec = 0.0
        n_b = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_t[idx]
            mb = M_t[idx]
            opt.zero_grad()
            recon, weights, _logits = model(xb, tau=tau, hard=(not is_warmup))
            loss, m = model.compute_loss(xb, recon, weights, valid_mask=mb, lambda_sparse=lam_sp)
            loss.backward()
            opt.step()
            ep_loss += m["total"]
            ep_rec += m["rec"]
            n_b += 1
        sched.step()
        row = {"epoch": ep + 1, "loss": round(ep_loss / max(1, n_b), 5), "rec": round(ep_rec / max(1, n_b), 5), "tau": round(tau, 3)}
        history.append(row)
        if verbose and ((ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1):
            print(f"  [LearnableTypewriter] Epoch {ep + 1:02d}/{epochs} | loss={row['loss']:.4f} | rec={row['rec']:.4f} | tau={row['tau']:.2f}")

    model.eval()
    return model, history


@torch.no_grad()
def decode_word_strips(
    model: DifferentiableTypewriter,
    word_strips: List[np.ndarray],
) -> List[Dict[str, Any]]:
    """Decodes each word strip into its emergent sprite token sequence and reconstruction."""
    model.eval()
    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    stride_x = model.stride_x
    for strip in word_strips:
        h, w = strip.shape[:2]
        w_pad = int(math.ceil(w / float(stride_x)) * stride_x)
        buf = np.zeros((1, 1, h, w_pad), dtype=np.float32)
        buf[0, 0, :, :w] = strip
        xt = torch.from_numpy(buf).to(device)
        recon, weights, _logits = model(xt, tau=0.5, hard=True)
        rec_np = recon[0, 0, :, :w].cpu().numpy()
        slot_ids = torch.argmax(weights[0], dim=0).cpu().numpy().tolist()

        # Non-blank sprite sequence
        tokens = [f"T{sid:02d}" for sid in slot_ids if sid > 0]

        # Compute binarized IoU, Recall, Precision at threshold 0.25
        m_gt = strip >= 0.25
        m_pr = rec_np >= 0.25
        inter = int(np.count_nonzero(m_gt & m_pr))
        union = int(np.count_nonzero(m_gt | m_pr))
        gt_a = int(np.count_nonzero(m_gt))
        pr_a = int(np.count_nonzero(m_pr))
        iou = float(inter) / float(max(1, union))
        recall = float(inter) / float(max(1, gt_a))
        prec = float(inter) / float(max(1, pr_a))
        mse = float(np.mean((rec_np - strip) ** 2))
        results.append(
            {
                "tokens": tokens,
                "slot_ids": slot_ids,
                "recon": rec_np,
                "iou": iou,
                "recall": recall,
                "precision": prec,
                "mse": mse,
            }
        )
    return results
