"""
Dataset Packaging and Release Preparation for VoynichDuctus.
Packages derived mathematical vector coordinates (JSONs) into partitioned zip archives (< 90 MB each),
strictly respecting GitHub's 100 MB per-file threshold, with complete separation between Voynich and Seraphinianus.
"""

import os
import zipfile
from pathlib import Path
from typing import List

MAX_ZIP_BYTES = 85 * 1024 * 1024  # 85 MB target threshold (well under GitHub 100 MB limit)


def package_subfolder(subfolder_name: str, src_dir: Path, output_dir: Path, prefix: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_z in output_dir.glob(f"{prefix}_part*.zip"):
        old_z.unlink()
    json_files = sorted(list((src_dir / subfolder_name / "pages").glob("*.json")))
    catalogue_files = sorted(list((src_dir / subfolder_name).glob("*catalogue*.json")))
    sprite_files = sorted(list((src_dir / subfolder_name).glob("*_lt_sprites.png")))
    all_files = catalogue_files + sprite_files + json_files

    print(f"\n[*] Packaging {subfolder_name.upper()} ({len(all_files)} JSON files)...")

    part_idx = 1
    current_zip_path = output_dir / f"{prefix}_part{part_idx:02d}.zip"
    zf = zipfile.ZipFile(current_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
    current_uncompressed_est = 0
    files_in_part = 0
    total_parts = []

    for f in all_files:
        arcname = f.relative_to(src_dir).as_posix()
        zf.write(f, arcname)
        files_in_part += 1
        
        # Check size of current zip on disk
        zf.close()
        current_size = current_zip_path.stat().st_size
        if current_size >= MAX_ZIP_BYTES:
            print(f"  [+] Closed Part {part_idx:02d}: {current_zip_path.name} ({current_size / (1024*1024):.2f} MB, {files_in_part} files)")
            total_parts.append(current_zip_path)
            part_idx += 1
            current_zip_path = output_dir / f"{prefix}_part{part_idx:02d}.zip"
            zf = zipfile.ZipFile(current_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
            files_in_part = 0
        else:
            # Reopen in append mode
            zf = zipfile.ZipFile(current_zip_path, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=9)

    zf.close()
    if files_in_part > 0 and current_zip_path.stat().st_size > 22:
        final_size = current_zip_path.stat().st_size
        print(f"  [+] Closed Part {part_idx:02d}: {current_zip_path.name} ({final_size / (1024*1024):.2f} MB, {files_in_part} files)")
        total_parts.append(current_zip_path)
    else:
        if current_zip_path.exists():
            current_zip_path.unlink()

    print(f"  [OK] {subfolder_name.upper()} successfully partitioned into {len(total_parts)} archives (< 90 MB each).")
    return total_parts


def package_file_list(files: List[Path], src_dir: Path, output_dir: Path, prefix: str, label: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale parts for this prefix before packaging
    for old_z in output_dir.glob(f"{prefix}_part*.zip"):
        old_z.unlink()

    print(f"\n[*] Packaging {label} ({len(files)} files)...")
    part_idx = 1
    current_zip_path = output_dir / f"{prefix}_part{part_idx:02d}.zip"
    zf = zipfile.ZipFile(current_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
    files_in_part = 0
    total_parts: List[Path] = []

    for f in files:
        if not f.exists():
            continue
        arcname = f.relative_to(src_dir).as_posix()
        zf.write(f, arcname)
        files_in_part += 1
        zf.close()
        current_size = current_zip_path.stat().st_size
        if current_size >= MAX_ZIP_BYTES:
            print(f"  [+] Closed Part {part_idx:02d}: {current_zip_path.name} ({current_size / (1024*1024):.2f} MB, {files_in_part} files)")
            total_parts.append(current_zip_path)
            part_idx += 1
            current_zip_path = output_dir / f"{prefix}_part{part_idx:02d}.zip"
            zf = zipfile.ZipFile(current_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
            files_in_part = 0
        else:
            zf = zipfile.ZipFile(current_zip_path, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=9)

    zf.close()
    if files_in_part > 0 and current_zip_path.stat().st_size > 22:
        final_size = current_zip_path.stat().st_size
        print(f"  [+] Closed Part {part_idx:02d}: {current_zip_path.name} ({final_size / (1024*1024):.2f} MB, {files_in_part} files)")
        total_parts.append(current_zip_path)
    elif current_zip_path.exists():
        current_zip_path.unlink()
    return total_parts


def main():
    atlas_dir = Path("data/processed/atlas_dataset")
    out_release = Path("releases/dataset_zips")

    print("=" * 80)
    print(" VOYNICHDUCTUS DATASET PACKAGER (GITHUB SAFE < 100MB)")
    print("=" * 80)

    # 1. Voynich Coordinates + Full-Codex Canonical Alphabet Catalogue
    v_parts = package_subfolder("voynich", atlas_dir, out_release, "voynich_coords")

    # 2. Voynich Public-Domain Folio Scans + Self-Supervised Neural Ink U-Net v4 Maps (Beinecke MS 408)
    v_jpgs = sorted((atlas_dir / "voynich" / "pages").glob("*.jpg"))
    v_nn = sorted((atlas_dir / "voynich" / "pages").glob("*_neural_ink.png"))
    v_scan_parts = package_file_list(v_jpgs + v_nn, atlas_dir, out_release, "voynich_scans", "VOYNICH PUBLIC-DOMAIN SCANS & NEURAL INK MAPS")

    # 3. Codex Seraphinianus Coordinates + Archetype Catalogue (Derived vectors ONLY, ZERO copyrighted .jpg scans)
    s_parts = package_subfolder("seraphinianus", atlas_dir, out_release, "seraphini_coords")

    # 4. Pre-Built Interactive Grand Glyph Explorer HTML + Local Server
    exp_files = [atlas_dir / "grand_glyph_explorer.html", atlas_dir / "serve_multithreaded.py"]
    exp_parts = package_file_list(exp_files, atlas_dir, out_release, "grand_glyph_explorer", "GRAND GLYPH EXPLORER")

    all_parts = v_parts + v_scan_parts + s_parts + exp_parts
    print("\n" + "=" * 80)
    print(f"[OK] Summary: {len(all_parts)} GitHub-safe archives (< 90 MB each) generated in {out_release}")
    for p in all_parts:
        print(f"    - {p.name:<35} ({p.stat().st_size / (1024*1024):.2f} MB)")
    print("=" * 80)


if __name__ == "__main__":
    main()
