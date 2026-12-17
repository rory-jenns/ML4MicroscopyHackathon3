# Plan: 2D segmentation of key features (centre slab) for CryoSXT ↔ CryoET registration

Direct intensity registration across modalities is unreliable here. The two methods have different contrast, a ~52× resolution gap, and the thinning step changed the sample. Instead, segment the **biological features that both modalities can see** in the **centre slab** of each reconstruction. Then register the *segmentations* (label maps, centroids, contours), not the raw intensities. This feeds Stages A–C of `RANSAC_PLAN.md`.

## 1. What is visible (centre slices inspected)

| | CryoSXT (40 nm px, 238 × 238, ~9.5 µm FOV) | CryoET (0.78 nm px, 1024², ~0.8 µm FOV) |
|---|---|---|
| **Nuclei** | Round/oval outlines, ~25–50 px across; very common | Nuclear envelope as long curved double membrane (016_2); usually only an **arc** fits in one tile |
| **Dense granules** (lipid droplets / yolk) | Dark puncta, ~3–10 px | Dark round bodies, ~100–500 nm (017_6, top of 016_5) |
| **Pharyngeal lumen** | Strong dark **tri-radiate "Y"** at the slab centre (slab10, slab11) | Possibly visible if a tile hits it; otherwise used only at overview level |
| **Cell boundaries / membranes** | Faint light/dark lines between cells; elongated radial cells around the lumen (slab11) | Sharp paired membranes (016_5) |
| **Mitochondria** | Barely resolvable, probably small grey blobs | Clear: round, ~500 nm, with cristae (016_5, left) |
| **Junk** | Edge/streak artefacts, out-of-sample regions | Ice contamination, missing-wedge streaks, featureless cytoplasm tiles (017_6 is mostly empty) |

**Implication:** within one ET tile (~20 × 20 SXT px), the features you can expect to match are **0–1 nuclear-envelope arcs, a few dense granules, and 1–2 membrane lines**. The segmentation must report **how much information** a tile has, because some tiles will not be registrable. That becomes part of the confidence score.

## 2. Defining the "centre slab"

- **SXT:** take the centre slice ± 2 (5 slices ≈ 200 nm) and average. Alternatively, match the lamella thickness (~330 nm ≈ 8 slices) once the z position is known. Slab11 has 125 slices, so check that the centre is actually inside the sample.
- **ET:** average the central ~20–30 slices (~15–25 nm) for denoising. Also make a full-thickness projection binned to 40 nm, which is what SXT "sees" across the lamella.
- **Check that the centre has content:** compute per-slice variance or a Laplacian-energy profile along z, and pick the peak rather than blindly taking `nz//2`. Missing wedge and FIB damage hit the top and bottom.
- Save each as a 2D float32 TIFF with pixel size in the metadata. Never load a full ET volume: use `mrcfile.mmap` and read only the needed slices (each volume is ~1.8 GB).

## 3. Preprocessing

- **SXT:** destreak (`/workspace/destreak`), CLAHE, mild Gaussian (σ ≈ 0.5–1 px).
- **ET:** denoise in this order of preference:
  1. Gaussian or bilateral filter (baseline).
  2. Non-local means.
  3. Pretrained Topaz-Denoise or cryoCARE, if time allows (big gain for membranes).
  
  Then make a **40 nm-binned version** for cross-modal comparison and keep a **~4–8 nm version** for segmentation.
- Normalize both to zero mean and unit variance, and fix polarity so that **dense = dark** in both.

## 4. Segmentation classes and methods

Start with classical baselines that run in minutes. Upgrade the classes that matter most to registration with ML.

| Class | Priority | SXT method | ET method |
|---|---|---|---|
| **Dense granules** → centroids + radii | ★★★ (best RANSAC points) | LoG / DoG blob detection on the inverted image, σ 1.5–5 px; threshold on contrast | LoG at σ ≈ 50–250 nm on the binned image; size filter |
| **Nuclei** → masks + fitted ellipses | ★★★ | Cellpose (`nuclei` / `cyto3`) or micro-SAM automatic mode; fallback: Hough circles + watershed | Membrane ridge segmentation (below), then **fit a circle/ellipse to long, low-curvature double-membrane arcs**. This predicts nucleus centre and radius even when only an arc is visible |
| **Membranes / cell boundaries** → skeletons | ★★ | Sato/Meijering ridge filter, threshold, skeletonize | **MemBrain-seg** (pretrained cryo-ET membrane U-Net; run on a sub-volume around the centre) or a Sato ridge filter on the 2D slab |
| **Pharyngeal lumen** → mask + skeleton (Y junction) | ★★ (overview / Stage A only) | Dark-threshold + largest elongated component, skeleton, find the 3-way junction | Not expected per tile; segment in the SearchMap instead |
| **Mitochondria** | ★ (ET-side validation) | Probably skip | micro-SAM prompts or ilastik |
| **Invalid / junk mask** | ★★★ | Out-of-sample, streaks | Ice, contamination, low-SNR areas; used to exclude regions from matching |

### ML path (if the baselines are not good enough)

1. **ilastik pixel classification** (random forest): scribble on 2–3 SXT slabs and 3–4 ET slabs per class. This is the quickest route to decent masks in both modalities.
2. **micro-SAM** in napari for fast correction of masks: instance nuclei and granules.
3. Use the corrected masks as training data for a **small 2D U-Net per modality** (e.g. `segmentation_models_pytorch`, ResNet18 encoder). Augment with rotations, flips, contrast and noise, and the ET missing-wedge-like streaks.
4. *(Stretch)* A **shared-label model**: train ET-binned-to-40-nm + SXT images on the same class set, so features appear the same way in both. This is the step that actually closes the modality gap.

**Annotation budget:** 3 SXT centre slabs (all of them) and ~5 of the 10 ET tiles. Keep 1 SXT and 2 ET held out for evaluation.

## 5. Outputs per image (registration-ready)

For every SXT slab and ET tile, write one `.npz` / `.json` containing:

- `labels`: integer label map at native resolution and at **40 nm** (the common grid).
- `granules`: list of (x, y, r) in nm.
- `nuclei`: SXT gives (cx, cy, a, b, θ) ellipses. ET gives **arc fits**: (cx, cy, r, arc extent, fit residual).
- `membranes`: skeleton polylines in nm.
- `lumen`: skeleton + Y-junction point (SXT / SearchMap).
- `valid_mask` and `info_score` = (#granules, arc length of membranes, nucleus arc present?). This drives "is this tile registrable?"

## 6. How the segmentations are used for registration

1. **Point RANSAC (granules):** 2D similarity, scale fixed by metadata (0.776 nm → 40 nm). Search rotation, translation, and mirror. The minimal sample is 2 granules, plus a radius-agreement check.
2. **Nucleus-arc constraint:** an ET arc's fitted circle must coincide with an SXT nucleus boundary. This narrows the search to a 1D band around each SXT nucleus edge, which is very powerful when combined with granules.
3. **Label-map scoring:** for each hypothesis, compute Dice / chamfer distance between the binned ET labels and SXT labels (membranes via distance transforms). Use this to rank hypotheses and as the final fit score.
4. **Overview level:** segment nuclei + lumen in the 2D SXT mosaic and the ET SearchMap. Match the nucleus constellation and the lumen Y junction to place all tiles (Stage A/B in `RANSAC_PLAN.md`).
5. **Confidence:** inlier count, residual (nm), Dice of the best hypothesis vs. the 2nd-best distinct one, and `info_score`. A tile like 017_6 (mostly empty cytoplasm) should come out **low confidence**, not wrongly placed.

## 7. Evaluation of the segmentation itself

- Granules: detection F1 with a 1-SXT-px (40 nm) tolerance against held-out manual points.
- Nuclei: instance IoU / Dice (SXT). Arc-fit centre error vs. manual (ET).
- Membranes: skeleton precision/recall within 2 px.
- **Downstream test:** on mock data (`example.ipynb` mock generator, plus synthetic blobs and circles), does registration on segmentations recover the known transform? Then check `check_correlations_3d` SSIM on real tiles, with and without the segmentation-based alignment.

## 8. Hackathon order of work

1. **Centre-slab extraction script** (mmap, z-content profile, save TIFFs + previews). *~1 h*
2. **Classical baselines:** LoG granules (both), Cellpose nuclei (SXT), ridge membranes (ET). Overlay PNGs for a quick look. *~2–3 h*
3. ET nucleus-arc fitting + `info_score`; rank the 10 Slab10 tiles by informativeness. *~1 h*
4. Granule RANSAC + Dice scoring on the most informative tiles. *(hands off to the RANSAC plan)*
5. If granules/membranes are poor: ilastik / micro-SAM labels → small U-Net. *(remaining time)*
6. Overview-level (mosaic / SearchMap) nucleus + lumen segmentation for global placement.

## 9. Risks / open questions

- **Are SXT dark puncta and ET dense bodies the same objects?** Lipid droplets and yolk should be dense in both, but confirm on a tile where the position is known by hand.
- **Thinning removed material:** the ET centre ≠ the SXT centre slice. The z-offset must still be searched (Stage C). Segment several SXT slices (a small z-stack of 2D segmentations) instead of just one.
- **The environment** in the repo `.venv` is macOS-built and won't run in this Linux container. Rebuild with `uv sync` on Linux (or run on the Mac host).
- **Tile informativeness varies a lot.** Expect some ET tiles to be unregistrable from their own content. They must rely on the constellation/SearchMap placement.
