"""Bounded coarse-to-fine 2D similarity registration with masked NMI or NGF.

Coordinates are (x, y) = (column, row), with pixel centres at integer indices.
M1 maps original moving ET pixels to original fixed SXT pixels.
"""
from itertools import product

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, binary_erosion
from scipy.optimize import minimize
from scipy.signal import correlate


def similarity_matrix(scale, angle_deg, dx, dy, fixed_shape, moving_shape):
    """Forward ET -> SXT matrix; offsets are relative to image-centre alignment.

    Positive angles appear clockwise in the default imshow (y-down) view.
    dx, dy are measured in fixed-image pixels.
    """
    theta = np.deg2rad(angle_deg)
    a = scale * np.array([[np.cos(theta), -np.sin(theta)],
                          [np.sin(theta), np.cos(theta)]])
    cf = (np.asarray(fixed_shape[::-1], dtype=float) - 1) / 2
    cm = (np.asarray(moving_shape[::-1], dtype=float) - 1) / 2
    matrix = np.eye(3)
    matrix[:2, :2] = a
    matrix[:2, 2] = cf + [dx, dy] - a @ cm
    return matrix


def warp_to_fixed(moving, matrix, fixed_shape, order=1):
    """Resample moving image onto fixed grid; non-overlap is NaN."""
    inv = np.linalg.inv(matrix)
    return affine_transform(np.asarray(moving, dtype=np.float32),
                            inv[:2, :2][::-1, ::-1], inv[:2, 2][::-1],
                            output_shape=tuple(fixed_shape), order=order,
                            mode='constant', cval=np.nan, prefilter=order > 1)


def normalise(image, mask=None):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('Registration requires finite 2D grayscale images.')
    values = image if mask is None else image[mask]
    if not values.size:
        raise ValueError("No valid registration pixels.")
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        lo, hi = values.min(), values.max()
    if hi <= lo:
        raise ValueError('Cannot register a constant image.')
    return np.clip((image - lo) / (hi - lo), 0, 1)


def _pyramid(image, factor):
    if factor == 1:
        return image
    return gaussian_filter(image, sigma=factor / 2, mode='reflect')[::factor, ::factor]


def _entropy(p):
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def _nmi(f, m, bins=32):
    """Symmetric NMI = 2 MI / (Hf + Hm), with soft histogram bins."""
    f = np.clip(f, 0, 1) * (bins - 1)
    m = np.clip(m, 0, 1) * (bins - 1)
    fi, mi = f.astype(int), m.astype(int)
    fw, mw = f - fi, m - mi
    fj, mj = np.minimum(fi + 1, bins - 1), np.minimum(mi + 1, bins - 1)
    h = np.zeros(bins * bins)
    for a, b, w in ((fi, mi, (1-fw)*(1-mw)), (fi, mj, (1-fw)*mw),
                    (fj, mi, fw*(1-mw)), (fj, mj, fw*mw)):
        h += np.bincount(a*bins+b, weights=w, minlength=bins*bins)
    h = h.reshape(bins, bins) / len(f)
    hf, hm = _entropy(h.sum(axis=1)), _entropy(h.sum(axis=0))
    if min(hf, hm) < 1e-8:
        return 0.0
    return float(np.clip(2*(hf+hm-_entropy(h))/(hf+hm), 0, 1))


def _masked_pyramid(image, mask, factor):
    if factor == 1:
        return image, mask
    if mask.all():
        a = _pyramid(image, factor)
        return a, np.ones(a.shape, bool)
    weights = _pyramid(mask.astype(np.float32), factor)
    a = _pyramid(image * mask, factor) / np.maximum(weights, 1e-6)
    # Exclude centres in masked areas and coarse pixels with poor support.
    return a, (weights >= 0.75) & mask[::factor, ::factor]


def _gradient(image, mask):
    gy, gx = np.gradient(image)
    mag = np.hypot(gx, gy)
    # A derivative must not cross a masked pixel.
    valid = binary_erosion(mask, structure=np.array([[0,1,0],[1,1,1],[0,1,0]]), border_value=1)
    values = mag[valid]
    if not values.size:
        return gx*0, gy*0, valid, mag*0
    eps = max(float(np.percentile(values, 50))*0.5, float(values.max())*0.01, 1e-6)
    norm = np.sqrt(mag**2 + eps**2)
    return gx/norm, gy/norm, valid, mag


def _make_metric(fixed, moving, factor, min_overlap, sample_count, seed=42,
                 fixed_mask=None, moving_mask=None, metric_name='nmi'):
    if fixed_mask is None: fixed_mask = np.ones(fixed.shape, bool)
    if moving_mask is None: moving_mask = np.ones(moving.shape, bool)
    f, fm = _masked_pyramid(fixed, fixed_mask, factor)
    m, mm = _masked_pyramid(moving, moving_mask, factor)
    if metric_name == 'ngf':
        fgx, fgy, fm, _ = _gradient(f, fm)
        mgx, mgy, mm, _ = _gradient(m, mm)
    rng = np.random.default_rng(seed)
    ids = rng.choice(f.size, min(sample_count, f.size), replace=False)
    y, x = np.unravel_index(ids, f.shape)
    fv = f[y, x]
    eligible = fm[y, x]
    n_eligible = int(eligible.sum())
    coords = np.stack([x * factor, y * factor], axis=0)
    cf = (np.asarray(fixed.shape[::-1]) - 1) / 2
    cm = (np.asarray(moving.shape[::-1]) - 1) / 2
    coords = coords - cf[:, None]
    if metric_name == 'ngf':
        fx, fy = fgx[y,x], fgy[y,x]
        fw = fx**2 + fy**2
    mm = mm.astype(np.float32)

    def metric(p, details=False):
        scale, theta = np.exp(p[0]), np.deg2rad(p[1])
        c, s = np.cos(theta), np.sin(theta)
        a = np.array([[c, s], [-s, c]]) / scale
        xy = (a @ (coords - np.asarray(p[2:])[:, None]) + cm[:, None]) / factor
        geometric = ((xy[0] >= 0) & (xy[0] <= m.shape[1]-1) &
                     (xy[1] >= 0) & (xy[1] <= m.shape[0]-1))
        valid = geometric & eligible
        # Require all bilinear interpolation neighbours to be valid.
        valid[valid] = map_coordinates(mm, xy[::-1, valid], order=1, prefilter=False) >= 0.999
        overlap = float(geometric.mean())
        coverage = float(valid.sum()/max(n_eligible, 1))
        min_samples = min(128, max(8, len(fv)//8))
        if overlap < min_overlap or coverage < min_overlap or valid.sum() < min_samples:
            return (0.0, overlap, coverage) if details else 1 + max(0, min_overlap-overlap, min_overlap-coverage)
        if metric_name == 'ngf':
            mx = map_coordinates(mgx, xy[::-1, valid], order=1, prefilter=False)
            my = map_coordinates(mgy, xy[::-1, valid], order=1, prefilter=False)
            # Rotate moving gradient directions into fixed coordinates.
            dot = fx[valid]*(c*mx-s*my) + fy[valid]*(s*mx+c*my)
            score = float(np.sum(dot**2) / max(float(fw[valid].sum()), 1e-8))
        else:
            mv = map_coordinates(m, xy[::-1, valid], order=1, prefilter=False)
            score = _nmi(fv[valid], mv)
        return (score, overlap, coverage) if details else -score + 0.05*(1-coverage) + 0.025*(1-overlap)
    return metric


def _translation_seeds(fixed, moving, centre, half, min_overlap,
                       fixed_mask, moving_mask, metric_name, coarse_factor):
    """Masked absolute NCC proposals; final ranking uses the chosen metric."""
    factor = max(coarse_factor, int(np.ceil(max(fixed.shape)/220)),
                 int(np.ceil(max(moving.shape)/440)))
    f, fm = _masked_pyramid(fixed, fixed_mask, factor)
    m, mm = _masked_pyramid(moving, moving_mask, factor)
    if min(f.shape+m.shape) < 3:
        return []
    if metric_name == 'ngf':
        _, _, fm, f = _gradient(f, fm)
        _, _, mm, m = _gradient(m, mm)
    py, px = np.ceil(half[[3, 2]] / factor).astype(int)
    padded_shape = (f.shape[0]+2*py, f.shape[1]+2*px)
    fm = fm.astype(np.float32)
    mm = mm.astype(np.float32)
    if fm.sum() < 8 or mm.sum() < 8:
        return []
    def corr(a, b):
        return correlate(a, b, mode='valid', method='fft')
    proposals = []
    for log_s, angle in product(np.linspace(centre[0]-half[0], centre[0]+half[0], 9),
                                np.linspace(centre[1]-half[1], centre[1]+half[1], 13)):
        matrix = similarity_matrix(np.exp(log_s), angle, *centre[2:], fixed.shape, moving.shape)
        matrix[:2, 2] /= factor
        matrix[:2, 2] += [px, py]
        w = warp_to_fixed(m, matrix, padded_shape)
        mask = (np.isfinite(w) & (warp_to_fixed(mm, matrix, padded_shape) >= 0.999)).astype(np.float32)
        w = np.nan_to_num(w, nan=0) * mask
        n = np.maximum(corr(mask, fm), 1)
        sf, sm = corr(mask, f*fm), corr(w, fm)
        vf = np.maximum(corr(mask, f*f*fm)-sf*sf/n, 0)
        vm = np.maximum(corr(w*w, fm)-sm*sm/n, 0)
        cov = corr(w, f*fm)-sf*sm/n
        score = np.abs(cov) / np.sqrt(np.maximum(vf*vm, 1e-12))
        score = np.clip(score, 0, 1) - 0.05*(1-n/fm.sum())
        score[(n < max(min_overlap*fm.sum(), 8)) | (vf < 1e-8) | (vm < 1e-8)] = -np.inf
        for _ in range(2):
            iy, ix = np.unravel_index(np.argmax(score), score.shape)
            if not np.isfinite(score[iy, ix]):
                break
            dx, dy = (px-ix)*factor, (py-iy)*factor
            if abs(dx) <= half[2] and abs(dy) <= half[3]:
                proposals.append(np.array([log_s, angle, centre[2]+dx, centre[3]+dy]))
            score[max(0,iy-2):iy+3, max(0,ix-2):ix+3] = -np.inf
    return proposals


def register_similarity(fixed, moving, initial_scale=1.0, initial_angle=0.0,
                        initial_dx=0.0, initial_dy=0.0, scale_factor_range=2.0,
                        angle_range=45.0, shift_fraction=0.4, min_overlap=0.2,
                        progress=None, fixed_mask=None, moving_mask=None, metric_name="nmi"):
    """Coarse grid and correlation-based proposals, then Powell refinement at 4/2/1 levels.

    Search scale in [initial_scale / range, initial_scale * range]; angle
    in initial_angle +/- angle_range; offsets in initial offset +/-
    shift_fraction times fixed width/height. No reflection or shear.
    min_overlap applies to both geometric coverage and the fraction of
    eligible fixed samples with valid moving interpolation support.
    metric_name selects NMI or polarity-insensitive gradient alignment (NGF).
    Returns a forward matrix and diagnostics; does not modify either image.
    """
    fixed, moving = np.asarray(fixed), np.asarray(moving)
    if fixed.ndim != 2 or moving.ndim != 2:
        raise ValueError('Registration requires two 2D images.')
    fixed_mask = np.ones(fixed.shape, bool) if fixed_mask is None else np.asarray(fixed_mask, bool)
    moving_mask = np.ones(moving.shape, bool) if moving_mask is None else np.asarray(moving_mask, bool)
    if fixed_mask.shape != fixed.shape or moving_mask.shape != moving.shape:
        raise ValueError('Mask shape does not match its ROI.')
    if min(fixed_mask.sum(), moving_mask.sum()) < 32:
        raise ValueError('Too few valid ROI pixels. Relax the masks or enlarge the ROIs.')
    if metric_name not in ('nmi', 'ngf'):
        raise ValueError('Unknown metric.')
    fixed, moving = normalise(fixed, fixed_mask), normalise(moving, moving_mask)
    if min(fixed.shape + moving.shape) < 16:
        raise ValueError('Images must be at least 16 pixels along each axis.')
    if not (initial_scale > 0 and scale_factor_range > 1 and angle_range > 0
            and shift_fraction > 0 and 0 < min_overlap <= 1):
        raise ValueError('Invalid registration search settings.')
    centre = np.array([np.log(initial_scale), initial_angle, initial_dx, initial_dy])
    half = np.array([np.log(scale_factor_range), angle_range,
                     shift_fraction*fixed.shape[1], shift_fraction*fixed.shape[0]])
    bounds = list(zip(centre-half, centre+half))
    if progress:
        progress('Coarse search: scale, angle and translation proposals ...')
    factors = []
    for factor in (4, 2, 1):
        if min(fixed.shape+moving.shape) / factor < 8:
            continue
        if min(_masked_pyramid(fixed, fixed_mask, factor)[1].sum(),
               _masked_pyramid(moving, moving_mask, factor)[1].sum()) >= 32:
            factors.append(factor)
    if not factors:
        raise ValueError('Too few valid pixels for registration.')
    def make_metric(factor, count):
        return _make_metric(fixed, moving, factor, min_overlap, count,
                            fixed_mask=fixed_mask, moving_mask=moving_mask, metric_name=metric_name)
    axes = [np.linspace(lo, hi, n) for (lo, hi), n in zip(bounds, [5, 5, 3, 3])]
    for start_factor in factors:
        metric = make_metric(start_factor, 6000)
        candidates = [(metric(p), np.asarray(p)) for p in product(*axes)]
        candidates.extend((metric(p), p) for p in _translation_seeds(fixed, moving, centre, half, min_overlap, fixed_mask, moving_mask, metric_name, start_factor))
        candidates.sort(key=lambda pair: pair[0])
        if candidates[0][0] < 1:
            break
        if progress:
            progress(f'No valid coarse candidate at factor {start_factor}; trying finer sampling ...')
    else:
        raise ValueError('No coarse candidate meets minimum overlap. Relax masks or adjust initial alignment/search settings.')
    factors = [factor for factor in factors if factor <= start_factor]
    # Keep diverse grid candidates; refine only within the neighbourhood of
    # each at the first level to avoid jumping across unrelated local optima.
    seeds = [p for cost, p in candidates if cost < 1][:6]
    for factor, count, keep in [(4, 6000, 3), (2, 10000, 2), (1, 20000, 1)]:
        if factor not in factors:
            continue
        if progress:
            progress(f'Refining at pyramid factor {factor} ({len(seeds)} starts) ...')
        metric = make_metric(factor, count)
        results = []
        radius = half * ({4: 0.55, 2: 0.25, 1: 0.12}[factor])
        for p in seeds:
            local = [(max(lo, v-r), min(hi, v+r)) for v, r, (lo, hi) in zip(p, radius, bounds)]
            result = minimize(metric, p, method='Powell', bounds=local,
                              options={'maxiter': 30, 'maxfev': 450, 'xtol': 0.002, 'ftol': 1e-5})
            # Powell can occasionally return a worse point on a nonconvex objective.
            q = result.x if result.fun < metric(p) else p
            results.append((metric(q), q))
        results.sort(key=lambda pair: pair[0])
        seeds = [p for cost, p in results[:keep] if cost < 1]
        if not seeds:
            raise ValueError("No valid refinement candidate; relax masks or adjust the search settings.")
    p = seeds[0]
    if metric(p) >= 1:
        raise ValueError('Final registration does not meet the overlap requirement.')
    score, overlap, coverage = metric(p, details=True)
    scale = float(np.exp(p[0]))
    matrix = similarity_matrix(scale, *p[1:], fixed.shape, moving.shape)
    info = {'scale': scale, 'angle_deg': float(p[1]), 'dx': float(p[2]),
            'dy': float(p[3]), 'nmi': score if metric_name == 'nmi' else None, 'metric_name': metric_name,
            'metric_score': score, 'fixed_overlap': overlap, 'valid_overlap': coverage,
            'near_search_boundary': bool(np.any(np.abs(p-centre) >= 0.95*half))}
    return matrix, info
