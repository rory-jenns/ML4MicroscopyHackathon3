# Design: edge-based registration of ET centre slabs into the SearchMap

Notebook: `notebooks/4-ET-register.ipynb`. This implements Stage B of `RANSAC_PLAN.md`, the step that places each tomogram in the SearchMap, using edge maps instead of intensities.

**Status:** prototype. The code is complete, type-checked and passes a built-in self-test on synthetic data. The full search on the real data has **not been run yet**, so whether edges carry enough shared information between the two modalities is still open.

## 1. Problem

| | SearchMap (notebook 2) | ET centre slab (notebooks 1, 3) |
|---|---|---|
| What | 2D EM overview of the whole lamella | mean of 21 slices from the middle of a tomogram (~16 nm thick) |
| Size | 3946 × 2928 px | 1024 × 1024 px; 128 × 128 after binning in notebook 3 |
| Pixel size | **unknown**: no metadata. Estimated at 3–5 nm from feature sizes | 0.776 nm (6.2 nm binned) |
| Area | whole lamella, ~10 × 15 µm | ~0.8 × 0.8 µm |

Each slab is a small patch (~200 × 200 SearchMap px) at an unknown **position**, **scale**, **rotation** (the tilt axis is usually rotated into y during reconstruction) and possibly **mirrored** (the handedness can flip in reconstruction).

## 2. Pipeline

```
SearchMap edges (nb 2) ─┐
                        ├─> soft edge maps ─> Stage 1: pose search ─> Stage 2: shared pose ─> Stage 3: placement ─> Stage 4: verification ─> save
ET slab edges (nb 3) ───┘     (blur)          tile × scale ×          all tiles vote on        per-tile position     overlays + intensity       CSV + JSON
                                              rotation × flip, FFT     scale/rotation/flip      + confidence          NCC check                  (3×3 transforms)
```

1. **Soft edges.** Both binary edge maps are resampled to a common working grid (`WORK_NM` = 8 nm/px) and blurred (σ = 1.5 px).
2. **Stage 1: pose search.** For each slab × candidate SearchMap pixel size (3.0–5.5 nm in 8 % steps) × angle (10° steps over 360°) × flip, compute the normalised cross-correlation (NCC) over all positions with FFTs. Keep the 5 best positions.
3. **Stage 2: shared pose.** Each (pixel size, angle, flip) is scored by the mean prominence of all slabs' best matches there, and the highest wins. A heatmap shows how clear the winner is.
4. **Stage 3: placement.** At the shared pose, each slab's best position is its placement. A confidence label comes from prominence and peak ratio. Optional finer refinement (±5°, ±4 %).
5. **Stage 4: verification.** Slab outlines on the SearchMap. For each slab, the SearchMap is resampled into the slab frame and shown next to the slab, with an edge overlay. An intensity NCC gives an independent check.
6. **Save** `placements.csv` / `placements.json` with a 3 × 3 matrix per slab.

## 3. Design decisions

| # | Decision | Why |
|---|---|---|
| 1 | Match **edges**, not intensities | Contrast differs between overview and tomogram (dose, defocus, 16 nm slab vs ~300 nm projection). Edges mark where boundaries are, and they are polarity-free. |
| 2 | **Blur** the edges ("soft edges") | 1-px Canny lines from two images rarely coincide exactly, so raw overlap ≈ 0 even at the right pose. Blurring tolerates small offsets and makes the score smooth in pose, so a coarse grid doesn't miss the peak. |
| 3 | Rescale the **SearchMap** per candidate scale, keep the template size fixed | NCC from a smaller template is higher by chance (fewer pixels). The first prototype, which rescaled the template, picked the smallest scale every time. A fixed template size makes scores comparable across scales. |
| 4 | **Exhaustive grid + FFT NCC** | Few unknowns, so brute force finds the global best and is easy to reason about. FFT gives all positions at once. The SearchMap FFT and window statistics are precomputed once per scale (`Matcher`), so each template costs 1 FFT pair (~50 ms). |
| 5 | Crop rotated templates to the **inscribed square** | Rotated squares have empty corners that would bias NCC. Cost: ~half the slab area is unused. |
| 6 | Skip positions with < 95 % **lamella coverage** | Outside the lamella the SearchMap is flat, where NCC is undefined. The second prototype "found" NCC > 1 in an empty corner before this rule. |
| 7 | **One shared** scale / rotation / flip for all slabs | Same session and settings, so the same pixel size, rotation and handedness. One slab is too small to fix them; ten voting together are robust. Each slab then only needs a position. |
| 8 | **Prominence** and **peak ratio** as scores | Raw NCC depends on how much structure a slab has. Prominence = (peak − median) / robust σ of the NCC map. Peak ratio = best / second-best position (≈ 1 means ambiguous). |
| 9 | **Verify** with intensities | An independent check, using information the search did not use. |

## 4. Output convention

`A` (3 × 3) maps a full-resolution slab pixel `(x, y, 1)` (x = column, y = row, 1024 × 1024 grid) to a full-resolution SearchMap pixel:

`A = T(centre) · s · R(θ) · F · T(−511.5)`, where `F` mirrors x if flipped, `s` = 0.776 nm / SearchMap pixel size, and `R(θ)` rotates counter-clockwise as seen on screen (y down), as in `skimage.transform.rotate`.

## 5. Testing done

- **Type check:** mypy reports no issues.
- **Self-test** (notebook section 4, ~0.3 s): a fake slab is cut out of the SearchMap's own edges at a known pose (4.2 nm, 37°, mirrored), then searched for on a grid that does not contain the exact truth.
  - Result: 4.28 nm, 40° (nearest grid points), mirror correct, position error 1.5 SearchMap px (< 1 working pixel). **Passed.**
  - This checks the code and coordinate conventions end to end. It does *not* check whether cross-modal edge matching works, because the fake slab has exactly the SearchMap's edges.
  - A perfect match scores prominence ≈ 9.3: a reference point for the thresholds.
- **Smoke test:** every section runs end to end, including the cache and the saved files. This used 2 slabs and a 2-scale, 90°-step grid, with all output kept in a scratch folder. The placements it produced are meaningless (the grid is far too coarse).

## 6. Running it

1. Run notebook 3 with `SAVE = True`. Notebook 4 needs `outputs/Slab10/centre_slab_edges/`, which doesn't exist yet.
2. Optional quick first run: set `TILES = ["Position_016_5", "Position_017_5"]`, the slabs with the most structure.
3. Run all cells. Section 5 prints a runtime estimate before the search starts. The default grid is 10 slabs × 8 scales × 36 angles × 2 flips = 5,760 matches, **roughly 5–10 min** (measured ~54 ms per match at 4 nm). Results are cached in `outputs/Slab10/registration/search_cache.json`.
4. Judge the result by: the section 7 heatmap (one clear bright spot?), the "clearly different" runner-up gap, and the section 9 overlays.

## 7. Known issues and open questions

- **Confidence thresholds are uncalibrated.** In the smoke test, a clearly wrong placement got prominence 5.9 and was labelled "medium". `MEDIUM_PROMINENCE = 5` is too lenient. Consider about 7, with `HIGH_PROMINENCE` near the self-test's 9.3, once real results are in.
- **Modality gap:** a 16 nm slab vs a whole-thickness projection. Some structures appear in only one of them.
- Only the inscribed square of each slab is used.
- Accuracy is about 1 working pixel (8 nm ≈ 2 SearchMap px).
- No stage coordinates are used. `.mdoc` / navigator files would give approximate positions and the SearchMap pixel size directly. Worth asking the organisers for.

## 8. Alternative: SIFT + RANSAC (`notebooks/5-ET-register-SIFT.ipynb`)

The same goal and output format (the same `A` convention, so results can be compared directly). Instead of a grid search over edge correlations, it uses SIFT keypoints. SIFT descriptors are insensitive to scale and rotation, so these don't need to be searched.

**Pipeline:** SIFT on the enhanced SearchMap (in tiles, cached) and on each prepared slab (and its mirror image) → k-nearest-neighbour descriptor matches → **Stage 1** 1-point RANSAC per slab → **Stage 2** shared pose that most slabs agree on → **Stage 3** translation vote per slab at the shared pose, with a chance level → **Stage 4** verification, including a comparison with notebook 4 → save.

| # | Decision | Why |
|---|---|---|
| 1 | No search grid; try the **mirror** explicitly | SIFT handles scale and rotation itself, but its descriptors are not mirror-invariant. |
| 2 | **Intensity** images (notebook 1 slabs, notebook 2 SearchMap), not edge maps | Descriptors are built from gradients; a 1-px edge map has too little texture. The slab gets the same enhancement as the SearchMap (flatten, percentile scaling, CLAHE). |
| 3 | Resample the slab to the **guessed** SearchMap pixel size (4 nm, ~200 px) | SIFT works best when structures cover similar pixel counts. The real scale comes from the matches, so the guess can be rough. |
| 4 | SIFT on the SearchMap in **overlapping tiles** | scikit-image SIFT holds the multi-scale stack in float64. The whole SearchMap at once was killed for lack of memory in a 4 GB container. Each keypoint is kept from exactly one tile. |
| 5 | Every match also proposes **rotation + 180°** | Inverted contrast barely changes the descriptors but turns the implied rotation by 180°. |
| 6 | **k nearest neighbours** (k = 3), no ratio test | With ~44k SearchMap keypoints and two modalities, Lowe's ratio test discards most true matches. Geometry sorts them out instead. |
| 7 | **1-point RANSAC**, then iterative least-squares refit | A single match gives scale (size ratio), rotation (orientation difference) and translation. With a few % correct matches, 2-point samples would almost never be all-correct. |
| 8 | **Shared** scale / rotation / mirror, then translation-only per slab | Same reason as decision 7 in section 3. Translation-only needs one good match per slab. |
| 9 | **Chance level** from shuffled matches | Says how many inliers a meaningless placement gets, so inlier counts can be judged. |

**Testing done:**
- **Type check:** mypy reports no issues.
- **Self-test** (~3 s): a fake slab cut from the enhanced SearchMap (4.4 nm, 113°, mirrored) is recovered as 4.40 nm, 113.0°, mirrored, with a 0.3 px position error and 142 inliers (6 with the wrong mirror). **Passed.**
  - The first version of the refinement only accepted a refit that didn't lose inliers. That left a 2.7 % scale error. Fixed by always refitting and recounting.
- **Smoke test** on 2 real slabs (`Position_016_2`, `016_5`), with output kept in scratch: the whole notebook ran in 24 s (14 s of it SIFT on the SearchMap), at a peak of 1.4 GB memory.

**First indication on real data (2 slabs only):** **no real match.**
- Best poses had 2–5 inliers, against a chance level of 1.2–1.6.
- The two slabs did not agree on a pose. Both were labelled low confidence, and the notebook printed its "no consensus" warning.
- So with the default settings, SIFT keypoints in a 16 nm ET slab and the SearchMap are not repeatable enough. The remaining 8 slabs haven't been tried.
- Things to try (notebook section 11): blur both images more so only coarse structures make keypoints; other detectors (ORB / AKAZE); or use SIFT only to verify notebook 4's candidates in a small window.

## 9. If edges are not enough

In rough order of effort:
1. Same machinery on the **enhanced images** (try both polarities).
2. **Landmarks:** match dense-granule centroid constellations with RANSAC (`RANSAC_PLAN.md` Stage A).
3. **Learned matchers** (LoFTR / RoMa).
4. **Constellation RANSAC** over all 5 candidates per slab (`RANSAC_PLAN.md` Stage B) to fix individual misplacements.
