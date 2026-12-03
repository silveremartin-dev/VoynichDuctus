Et si l'on étudiait le manuscrit de Voynich à partir de l'encre et du geste du scribe, et non de nos transcriptions humaines ?
Je publie une mise à jour majeure de **VoynichDuctus**, un laboratoire open source de paléographie numérique. 🖋️

Depuis les années 1990, la plupart des études computationnelles du manuscrit (Beinecke MS 408, daté 1404–1438) reposent sur l'alphabet EVA, une transcription ASCII humaine. Elles mesurent donc en partie nos propres choix de découpage (ligatures, allographes), et pas seulement le geste physique du scribe.

L'approche : repartir des scans haute résolution, soustraire la transparence du verso, reconstruire le ductus en millimètres réels (plume d'oie biseautée à 40° pour Voynich, ruban cursif continu pour le *Codex Seraphinianus*), puis laisser émerger un alphabet canonique (`G01..Gnn`) par clustering non supervisé + recalage en boucle fermée, 100 % aveugle à EVA.

Ce que contient le dépôt :
• **Soustraction recto/verso** 100 % agnostique aux folios (recalage affine ECC du verso inversé, `leaf_iou ≈ 0.99`) + filtrage *Black Top-Hat* anti-taches sur Voynich
• **Vectorisation duale en millimètres réels** : plume biseautée 40° / ruban cursif à traversée eulérienne tangente-continue + squelette topologique Euler-Bernoulli
• **Induction d'alphabet non supervisée + Boucle fermée (Niveau A + Niveau B Viterbi DP)** : DINOv2 (16-D PCA) + descripteurs cinématiques + médoïdes consensus `48×48`
• **Diagnostics comparatifs** ($H_1$, $H_2$, exposant de Hurst DFA, LZMA, Markov) face au *Codex Seraphinianus*, à un herbier latin du XVe s., et aux générateurs de Timm et de Rugg
• Un **explorateur HTML interactif 4 panneaux** (Scan | Ductus libre | Réécriture canonique `Gxx`) et **74 tests unitaires**

📊 Résultats & autocritique honnête :
• Sur le **Codex Seraphinianus**, l'étape 2 est devenue quasi fidèle à la main de Serafini et la boucle fermée fait bondir l'IoU mot complet de **29,4 % → 44,0 % (+50 % relatif)**.
• Sur le **Voynich**, malgré un gain de **+12,8 pts d'IoU (44,8 % → 57,6 %)**, l'étape 3 reste encore bruyante face à un œil humain à cause du parchemin dégradé et de la sur-segmentation. Aucune traduction ni « déchiffrement » n'est revendiqué.

Retours de paléographes, linguistes et chercheurs en vision par ordinateur bienvenus :
👉 https://github.com/silveremartin-dev/VoynichDuctus

#PaléographieNumérique #HumanitésNumériques #Voynich #CodexSeraphinianus #VisionParOrdinateur #OpenSource #MachineLearning
