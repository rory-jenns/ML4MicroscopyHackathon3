"""Mask-aware multiscale feature extraction and segmentation."""
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import frangi, sato, meijering


def segment_features(image, valid, p):
    image = np.asarray(image, float)
    valid = np.asarray(valid, bool) & np.isfinite(image)
    if not valid.any():
        raise ValueError('No valid pixels')
    method = p.get('method', 'intensity')
    lo, hi = p.get('sigma_min', 1.), p.get('sigma_max', 6.)
    sigma = p.get('sigma', 1.)
    if not 0 < lo <= hi or sigma < 0:
        raise ValueError('Require 0 < minimum scale <= maximum scale and smoothing >= 0')
    scales = np.linspace(lo, hi, p.get('num_scales', 6))
    # Nearest valid fill is temporary; exclude the filter support around holes.
    if valid.all():
        a = image.copy()
        safe = valid.copy()
    else:
        _, indices = ndi.distance_transform_edt(~valid, return_indices=True)
        distance = ndi.distance_transform_edt(valid)
        a = image[tuple(indices)]
        radius = int(np.ceil(4 * (sigma if method == 'intensity' else hi))) + p.get('mask_dilation', 2)
        safe = valid & (distance > radius)
    if not safe.any():
        raise ValueError('No valid feature neighbourhoods; reduce scales or mask dilation')
    low, high = np.percentile(a[valid], [1, 99])
    a = (a-low)/max(high-low, 1e-12)
    dark = p['polarity'] == 'dark'
    if method == 'intensity':
        response = ndi.gaussian_filter(a, sigma) if sigma else a
        q = np.percentile(response[safe], p['threshold'])
        b = safe & ((response <= q) if dark else (response >= q))
    else:
        if method == 'gradient':
            response = np.maximum.reduce([s*ndi.gaussian_gradient_magnitude(a, s) for s in scales])
        elif method in ('frangi','sato','meijering'):
            response = {'frangi':frangi,'sato':sato,'meijering':meijering}[method](a, sigmas=scales, black_ridges=dark, mode='reflect')
        else:
            raise ValueError('Unknown segmentation method')
        peak = np.percentile(response[safe], 99.5)
        response = np.clip(response / max(peak, 1e-12), 0, 1)
        b = safe & (response >= p.get('response_threshold', .25)) & (response > 0)
    for name, op in [('opening', ndi.binary_opening), ('closing', ndi.binary_closing)]:
        if p[name]: b = op(b, iterations=p[name]) & safe
    if p['fill']: b = ndi.binary_fill_holes(b) & safe
    labels, _ = ndi.label(b)
    keep = np.bincount(labels.ravel()) >= p['area']; keep[0] = False
    labels = ndi.label(keep[labels])[0]
    return np.where(safe, response, np.nan), labels, safe
