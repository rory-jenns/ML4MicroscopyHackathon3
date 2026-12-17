# Plan: RANSAC-based CryoSXT ↔ CryoET registration

## 0. What the data tells us (measured from MRC headers)

| Data | Size (px) | Voxel | Physical extent |
|---|---|---|---|
| 3D cryoSXT (slab10/11/15) | 238 × 238 × 75 (slab11: ×125) | 40 nm | ~9.5 × 9.5 × 3.0 µm (slab11: 5 µm deep) |
| 3D cryoET (Slab10, 10 positions) | 1024 × 1024 × 412–450 | 0.776 nm | ~0.79 × 0.79 × 0.33 µm |
| 2D cryoSXT mosaic (per slab) | ~130 MB TIFF | TBD | whole slab overview |
| 2D cryoET SearchMap (per slab) | ~23 MB TIFF | TBD | low-mag EM overview of the lamella |

**Key consequence:** the scale ratio is about **52×**. One ET tomogram covers only about **20 × 20 × 8 SXT voxels**. 3D keypoint RANSAC directly between one ET volume and the SXT volume won't work: there are too few SXT voxels and too few landmarks inside one ET field of view. RANSAC has to run where there are enough correspondences:

1. **2D overview level:** SXT mosaic/projection ↔ ET SearchMap (many features, large overlap).
2. **Constellation level:** all 10 ET positions of a slab together, treated as rigid points in a common frame.
3. **Local 3D refinement:** per tomogram, intensity-based (not RANSAC), seeded by 1+2.

Thinning (FIB milling) removes material, so expect z-offset and z-cropping. Local deformation should be small, so the main model is **similarity** (rotation, uniform scale, translation). Affine is the fallback.

---

## 1. Preprocessing (common to all stages)

- Load MRC with `get_mrc_stack`. Read voxel size from the header. Read `.mdoc` stage coordinates if present. Get pixel sizes for the TIFFs from their tags or metadata. **Check this first.**
- Resample everything to physical units (nm). Work at a common pyramid of scales (e.g. 40 nm, 80 nm, 160 nm).
- SXT: no contrast inversion needed (absorption: dense = dark). ET: low-pass to about 40–80 nm, then decide polarity empirically (try both, keep the one with higher inlier count).
- Destripe/destreak where needed (reuse `/workspace/destreak`).
- CLAHE (`equalize_adapthist`) plus normalization, to match the scorer's preprocessing.
- Mask: vacuum/ice outside the worm, lamella edges, and the missing-wedge-heavy top/bottom slices of ET.

## 2. Stage A: 2D RANSAC, SXT ↔ ET SearchMap (coarse localization)

Goal: find where the lamella/SearchMap sits inside the SXT mosaic, as a 2D similarity transform `T_A`.

1. **SXT 2D target:** use the 2D SXT mosaic, or a min/mean-intensity projection of the 3D SXT volume over z.
2. **Bring both to the same pixel size** using metadata. If unknown, search over scale in RANSAC (similarity model).
3. **Correspondences:** use several detectors, because contrast differs between modalities:
   - Classical: SIFT/ORB on gradient-magnitude or phase-congruency images. These are fairly modality-robust.
   - Modality-independent descriptors: **MIND** or local self-similarity, matched by NN ratio test.
   - Learned matchers: LoFTR / XFeat / RoMa (kornia). They work surprisingly well cross-modal on outlines.
   - **Landmark-based:** segment high-contrast, modality-stable objects in both images: worm cuticle/outline, lipid droplets, gut lumen. Match centroids by local constellation descriptors (e.g. distances/angles to k nearest neighbours).
4. **RANSAC** (`skimage.measure.ransac` with `SimilarityTransform`, or `cv2.estimateAffinePartial2D(method=cv2.USAC_MAGSAC)`):
   - Minimal sample: 2 points (similarity), 3 (affine).
   - Inlier threshold: about 2–3 SXT pixels (80–120 nm).
   - Constrain scale to ±10% of the metadata ratio. Reject samples outside that early (big speed and robustness gain).
   - Allow rotation of 0–360° plus a mirror check (run once on the flipped image).
   - Iterations: adaptive (`stop_probability=0.999`). Typically 1–5k.
5. **Refine:** least squares on inliers, then optional intensity refinement (mutual information / NCC on gradients) starting from `T_A`.

Output: `T_A` (SearchMap → SXT-xy), inlier set, residuals.

## 3. Stage B: constellation RANSAC, place all ET positions

Each ET tomogram is a point (its centre) in SearchMap/stage coordinates.

1. Get each tomogram's xy in the SearchMap from mdoc stage positions or from a template match of the tomogram's projection into the SearchMap (NCC at matched pixel size).
2. Map the centres into SXT with `T_A`. Then refine jointly: for each tomogram, compute NCC/MI peaks of its downsampled projection against the SXT projection in a local window. Each peak is a candidate correspondence. Keep the top-k peaks per tomogram, so the true match is included even when it is not the global max.
3. **RANSAC over the constellation:** model = a single 2D (later 3D) similarity for the whole slab. Hypotheses come from pairs of candidate peaks from different tomograms. Inliers = tomograms whose candidate lies within tolerance. This throws out tomograms that matched a wrong-but-similar-looking spot. That is the key failure mode with 20×20-pixel footprints.
4. Output per tomogram: xy position + in-plane rotation in SXT, plus a **consistency flag** (inlier or outlier of the slab model).

## 4. Stage C: z placement and 3D refinement (per tomogram)

RANSAC is not the right tool here: there are too few points. Use RANSAC's output as a seed.

1. Downsample the ET volume to 40 nm (about 20 × 20 × 8 voxels) and to 20 nm (upsample SXT to match) for a finer variant.
2. **Exhaustive z search:** slide along z through the SXT column at the Stage B xy (75 or 125 slices). Also scan small tilt angles (±10° about x and y; lamella milling angle) and ±2 SXT px in xy. Score with NCC and with mutual information.
3. Optional local optimization (SimpleITK / `scipy.optimize` with MI metric) from the best grid point, restricted to similarity transforms.
4. **3D RANSAC (optional, where landmarks exist):** if a tomogram contains several organelles visible at SXT resolution (lipid droplets, mitochondria cross sections, yolk granules), segment them in both. Use 3D centroids, then RANSAC a 3D similarity (minimal sample = 3 points). Use this to verify z and tilt from step 2.
5. Compose the final 4×4 matrix in the convention `check_correlations_3d` expects: a **pull** matrix that maps high-mag voxel indices → low-mag voxel indices, i.e. `scale ≈ 0.776/400 ≈ 0.00194` in the diagonal (times rotation) and the offset in SXT voxels. **Sanity-check the convention on the mock data in `example.ipynb` first.**

## 5. Quality and confidence (required output)

- **Inlier ratio and count** from Stages A/B, and **RMS reprojection residual** in nm.
- **Bootstrapped transform uncertainty:** re-run the final least-squares fit on resampled inliers. Report std of translation (nm), rotation (°), scale.
- **Score peak sharpness** for Stage C: best score vs. second-best separated peak (peak-to-sidelobe ratio). Report the z-profile curve as evidence.
- **Constellation consistency:** is the tomogram an inlier of the slab-wide model?
- **Organizer metric:** `check_correlations_3d` SSIM/difference per tomogram and averaged. Also compare against a **null distribution** of SSIM at random offsets (z-score of the true placement). This makes the SSIM interpretable.
- Combine into a simple confidence: high / medium / low per tomogram.

## 6. Validation strategy

1. **Synthetic first:** use `create_mock_data` from `example.ipynb`. Add a known rotation, blur, contrast inversion and noise. Confirm the full pipeline recovers the matrix and that the confidence drops when it shouldn't succeed.
2. **Self-consistency:** SXT mosaic vs. SXT volume projection (same modality) should give the same `T_A` as the cross-modal path.
3. **Leave-one-out on the constellation:** drop one tomogram, predict its position from the others' model, and compare.
4. Visual overlays (checkerboard / blend) for every tomogram in the slide deck.

## 7. Implementation outline

```
src/hackathon_alignment/
  io.py          # MRC/TIFF/mdoc loading, physical resampling
  preprocess.py  # destreak, CLAHE, polarity, masks, pyramids
  features.py    # SIFT/ORB/MIND/LoFTR + landmark centroids
  ransac.py      # 2D/3D similarity RANSAC wrappers with scale priors
  place.py       # Stage B constellation RANSAC, Stage C z/tilt search
  confidence.py  # bootstraps, peak ratios, SSIM null distribution
  align.py       # fills the notebook's `align()` → 4x4 pull matrices
```

Dependencies: `scikit-image`, `opencv-python` (USAC_MAGSAC), `kornia` (LoFTR, optional), `SimpleITK` (MI refinement, optional), `mrcfile`, `tifffile`.

**Memory:** ET volumes are about 1.8 GB each (float32). Open with `mrcfile.mmap` and bin by 8–16 on load. Never hold all 10 at full resolution.

## 8. Suggested hackathon order

1. Metadata: pixel sizes of the 2D TIFFs, mdoc stage positions. *(≈1 h; decides how much Stage A has to search)*
2. Matrix-convention test on mock data. *(≈30 min)*
3. Stage A on Slab10 with SIFT + MAGSAC, then LoFTR if SIFT fails. *(main effort)*
4. Stage B for the 10 Slab10 tomograms.
5. Stage C z-search + confidence metrics.
6. Repeat on slab11/15 2D data (no ET volumes there yet, so do 2D-only registration).

## Risks

- **Too few cross-modal features** → fall back to landmark/segmentation-based correspondences or MI-based global search, and use RANSAC only for the constellation.
- **Unknown 2D pixel sizes** → widen the scale range in RANSAC (slower, more false positives).
- **Thinning deformation** (shrinkage, bending) → affine model in Stage A, and report residuals as a deformation estimate.
- **Mirroring/handedness** between modalities → always test the flipped hypothesis.
