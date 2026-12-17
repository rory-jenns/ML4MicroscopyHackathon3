"""Preprocessing for SXT / ET large-FOV registration."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_PATH = Path('config/registration_defaults.json')
DEFAULT_CUTOFFS = {'SXT': 0.05, 'ET_LFOV': 0.05}


def central_slice(volume):
    """Return central XY slice, assuming array order (Z, Y, X)."""
    volume = np.asarray(volume)
    if volume.ndim != 3 or min(volume.shape) == 0:
        raise ValueError('SXT must be a non-empty 3D (Z, Y, X) array.')
    return volume[volume.shape[0] // 2].copy()


def low_pass_filter(image, cutoff):
    """Gaussian low-pass, cutoff in cycles/pixel at half amplitude.

    Reflective boundaries avoid periodic wrap-around. The discrete Gaussian
    approximates the specified Fourier response.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('Expected a finite 2D grayscale image.')
    cutoff = float(cutoff)
    if not 0.005 - 1e-12 <= cutoff <= 0.5 + 1e-12:
        raise ValueError('Cutoff must be between 0.005 and 0.5 cycles/pixel.')
    sigma = np.sqrt(np.log(2)) / (np.sqrt(2) * np.pi * cutoff)
    return gaussian_filter(image, sigma=sigma, mode='reflect')


def load_filter_defaults(path=DEFAULT_PATH):
    path = Path(path)
    if not path.exists():
        return DEFAULT_CUTOFFS.copy()
    with path.open() as f:
        values = json.load(f)
    result = {k: float(values[k]) for k in DEFAULT_CUTOFFS}
    if not all(0.005 - 1e-12 <= v <= 0.5 + 1e-12 for v in result.values()):
        raise ValueError('Saved filter cutoffs are outside the supported range.')
    return result


def save_filter_defaults(parameters, path=DEFAULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {k: float(parameters[k]) for k in DEFAULT_CUTOFFS}
    path.write_text(json.dumps(values, indent=2) + '\n')
    return path


# Additional preprocessing. The original low-pass API remains available.
from copy import deepcopy
from scipy.ndimage import distance_transform_edt
from scipy.fft import rfft2, irfft2, rfftfreq, fftfreq


def default_preprocessing():
    return {
        key: dict(low_pass=cutoff, high_pass_enabled=False, high_pass=0.005,
                  clip=[0.0, 100.0], mask_enabled=False, mask=[1.0, 99.0],
                  mask_dilation=2, notch_shape='line',
                  notch_x_enabled=False, notch_y_enabled=False,
                  notch_x_angle=0.0, notch_y_angle=90.0,
                  notch_x_width=0.005, notch_y_width=0.005,
                  notch_x_angular_width=3.0, notch_y_angular_width=3.0,
                  notch_x_strength=0.8, notch_y_strength=0.8,
                  direction_min_frequency=0.0, direction_max_frequency=0.71)
        for key, cutoff in DEFAULT_CUTOFFS.items()
    }


def migrate_direction_settings(saved):
    """Preserve the previous wedge settings when reading older JSON files."""
    saved = dict(saved)
    if 'notch_shape' not in saved and 'direction' in saved:
        mode = saved['direction']
        saved.update(notch_shape='wedge' if mode != 'none' else 'line',
                     notch_x_enabled=mode in ('vertical', 'both', 'custom'),
                     notch_y_enabled=mode in ('horizontal', 'both') or
                         (mode == 'custom' and saved.get('direction_second', False)),
                     notch_x_angle=saved.get('direction_angle', 0.) if mode == 'custom' else 0.,
                     notch_y_angle=saved.get('direction_angle2', 90.) if mode == 'custom' else 90.,
                     notch_x_angular_width=saved.get('direction_width', 5.),
                     notch_y_angular_width=saved.get('direction_width', 5.),
                     notch_x_strength=saved.get('direction_strength', .8),
                     notch_y_strength=saved.get('direction_strength', .8))
    # Remove obsolete fields; retain only recognised settings.
    return {k: v for k, v in saved.items() if k in default_preprocessing()['ET_LFOV']}


def validate_settings(p):
    for key in ('clip', 'mask'):
        lo, hi = p[key]
        if not 0 <= lo < hi <= 100:
            raise ValueError(f'{key}: lower percentile must be below upper percentile.')
    if not 0.005-1e-12 <= p['low_pass'] <= 0.5+1e-12 or not 0.001-1e-12 <= p['high_pass'] <= 0.5+1e-12:
        raise ValueError('Spatial frequency cutoff outside supported range.')
    if p['high_pass_enabled'] and p['high_pass'] >= p['low_pass']:
        raise ValueError('High-pass cutoff must be smaller than low-pass cutoff.')
    if p['notch_shape'] not in ('line', 'wedge'):
        raise ValueError('Unknown notch shape.')
    for axis in ('x', 'y'):
        prefix = f'notch_{axis}_'
        if not np.isfinite(p[prefix+'angle']):
            raise ValueError('Notch angle must be finite.')
        if not 0.0001 <= p[prefix+'width'] <= 0.1:
            raise ValueError('Line width must be 0.0001 to 0.1 cycles/pixel.')
        if not 0.5 <= p[prefix+'angular_width'] <= 45:
            raise ValueError('Angular width must be 0.5 to 45 degrees.')
        if not 0 <= p[prefix+'strength'] <= 1:
            raise ValueError('Notch strength must be between 0 and 1.')
    if not 0 <= p['direction_min_frequency'] < p['direction_max_frequency'] <= 0.71:
        raise ValueError('Directional frequency minimum must be below maximum.')
    if not 0 <= p['mask_dilation'] <= 30:
        raise ValueError('Invalid mask dilation.')


def load_preprocessing_defaults(path=DEFAULT_PATH):
    """Read new settings, or migrate the old two-cutoff JSON format."""
    result = default_preprocessing()
    path = Path(path)
    if path.exists():
        with path.open() as f:
            saved = json.load(f)
        for key in result:
            if key in saved:
                result[key]['low_pass'] = float(saved[key])
            result[key].update(migrate_direction_settings(saved.get('preprocessing', {}).get(key, {})))
            validate_settings(result[key])
    return result


def save_preprocessing_defaults(parameters, path=DEFAULT_PATH):
    path = Path(path)
    settings = deepcopy(parameters['preprocessing'])
    for p in settings.values():
        validate_settings(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the original top-level cutoff keys for older notebooks.
    values = {k: float(settings[k]['low_pass']) for k in DEFAULT_CUTOFFS}
    values['preprocessing'] = settings
    path.write_text(json.dumps(values, indent=2) + '\n')
    return path


def fourier_notch_mask(shape, settings, real_fft=False):
    """Amplitude transmission on the unshifted FFT grid, DC preserved.

    Angles are clockwise from +gx with gy positive down. Line widths are
    perpendicular half-widths at half suppression, in cycles/pixel.
    Overlapping notches combine by maximum attenuation, not multiplication.
    """
    p = settings
    fy = fftfreq(shape[0]).astype(np.float32)[:, None]
    fx = (rfftfreq if real_fft else fftfreq)(shape[1]).astype(np.float32)[None, :]
    def attenuation_at(fx, fy):
        radius = np.hypot(fx, fy)
        attenuation = np.zeros_like(radius)
        for axis in ('x', 'y'):
            prefix = f'notch_{axis}_'
            if not p[prefix+'enabled'] or not p[prefix+'strength']:
                continue
            theta = p[prefix+'angle'] % 180
            if p['notch_shape'] == 'line':
                t = np.deg2rad(theta)
                distance = -fx*np.sin(t) + fy*np.cos(t)
                width = p[prefix+'width']
            else:
                angle = np.degrees(np.arctan2(fy, fx)) % 180
                distance = (angle-theta+90)%180-90
                width = p[prefix+'angular_width']
            weight = p[prefix+'strength'] * np.exp(-np.log(2)*(distance/width)**2)
            np.maximum(attenuation, weight, out=attenuation)
        lo, hi = p['direction_min_frequency'], p['direction_max_frequency']
        if lo > 0:
            attenuation *= -np.expm1(-np.log(2)*(radius/lo)**2)
        if hi < 0.71:
            attenuation *= np.exp(-np.log(2)*(radius/hi)**2)
        return attenuation

    attenuation = attenuation_at(fx, fy)
    # Nyquist frequencies have ambiguous signs on even-sized grids.
    # Average the two sign conventions, including both at the corner.
    if shape[0] % 2 == 0:
        row = shape[0]//2
        attenuation[row,:] = (attenuation_at(fx, fy[row:row+1]) + attenuation_at(fx, -fy[row:row+1]))[0]/2
    if shape[1] % 2 == 0:
        col = shape[1]//2
        attenuation[:,col] = (attenuation_at(fx[:,col:col+1], fy) + attenuation_at(-fx[:,col:col+1], fy))[:,0]/2
        if shape[0] % 2 == 0:
            attenuation[row,col] = sum(float(attenuation_at(np.array([[sx*.5]],dtype=np.float32), np.array([[sy*.5]],dtype=np.float32))[0,0]) for sx in (-1,1) for sy in (-1,1))/4
    rows = (-np.arange(shape[0])) % shape[0]
    if real_fft:
        for col in ([0, -1] if shape[1]%2 == 0 else [0]):
            attenuation[:,col] = (attenuation[:,col]+attenuation[rows,col])/2
    else:
        cols = (-np.arange(shape[1])) % shape[1]
        attenuation = (attenuation + attenuation[np.ix_(rows, cols)])/2
    attenuation[0,0] = 0
    return 1-attenuation


def apply_fourier_notches(image, settings):
    """Apply independently adjustable soft Fourier notches with padding."""
    a = np.asarray(image, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all() or min(a.shape) < 2:
        raise ValueError('Expected a finite 2D image at least 2 pixels wide.')
    if not any(settings[f'notch_{axis}_enabled'] and settings[f'notch_{axis}_strength'] for axis in ('x','y')):
        return a.copy()
    # Taper the reflected extension to a common background at its edges.
    # Unlike simple reflection, this avoids strong mirror-direction peaks.
    pad = tuple(min(128, max(1, n//8), n-1) for n in a.shape)
    padded = np.pad(a, [(p,p) for p in pad], mode='reflect')
    baseline = float(np.mean(a))
    padded -= baseline
    for axis, n in enumerate(pad):
        if n:
            ramp = np.sin(np.linspace(0, np.pi/2, n+1))[:-1]**2
            shape = [1,1]; shape[axis] = n
            sl = [slice(None),slice(None)]; sl[axis] = slice(0,n)
            padded[tuple(sl)] *= ramp.reshape(shape)
            sl[axis] = slice(-n,None)
            padded[tuple(sl)] *= ramp[::-1].reshape(shape)
    spectrum = rfft2(padded)
    spectrum *= fourier_notch_mask(padded.shape, settings, real_fft=True)
    result = irfft2(spectrum, s=padded.shape)
    py, px = pad
    return (result[py:py+a.shape[0], px:px+a.shape[1]] + baseline).copy()


def directional_filter(image, direction='none', width_deg=5, strength=0.8,
                       min_frequency=0, max_frequency=0.71, angle_deg=0,
                       second=False, angle2_deg=90):
    """Compatibility wrapper for the previous angular-wedge API."""
    p = default_preprocessing()['ET_LFOV']
    p.update(migrate_direction_settings(dict(direction=direction,
             direction_width=width_deg, direction_strength=strength,
             direction_min_frequency=min_frequency, direction_max_frequency=max_frequency,
             direction_angle=angle_deg, direction_second=second, direction_angle2=angle2_deg)))
    validate_settings(p)
    return apply_fourier_notches(image, p)


def preprocess_image(image, settings, return_directional=False):
    """Return full preprocessed image and independent boolean registration mask.

    Mask thresholds are based on the ORIGINAL image, not display contrast.
    Clipping precedes Fourier and spatial filters; masking excludes pixels
    from registration rather than replacing them with artificial zeros.
    """
    p = settings
    validate_settings(p)
    a = np.asarray(image, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Expected a finite 2D grayscale image.')
    valid = np.ones(a.shape, dtype=bool)
    if p['mask_enabled']:
        lo, hi = np.percentile(a, p['mask'])
        valid = (a >= lo) & (a <= hi)
        if not valid.any():
            raise ValueError('Intensity mask excludes every pixel.')
        if p['mask_dilation'] and not valid.all():
            valid = distance_transform_edt(valid) > p['mask_dilation']
    lo, hi = np.percentile(a, p['clip'])
    if hi <= lo:
        raise ValueError('Clipping leaves no intensity variation.')
    out = np.clip(a, lo, hi)
    out = apply_fourier_notches(out, p)
    directional = out if return_directional else None
    if p['high_pass_enabled']:
        sigma = np.sqrt(np.log(2))/(np.sqrt(2)*np.pi*p['high_pass'])
        out = out - gaussian_filter(out, sigma=sigma, mode='reflect')
    out = low_pass_filter(out, p['low_pass'])
    if not valid.any():
        raise ValueError('Mask dilation excludes every pixel; reduce the radius.')
    return (out, valid, directional) if return_directional else (out, valid)


def fourier_power(image):
    """Windowed, mean-subtracted power and signed frequency axes (y down)."""
    from scipy.fft import fft2, fftshift
    a = np.asarray(image, dtype=np.float32)
    if a.ndim != 2 or min(a.shape) < 16 or not np.isfinite(a).all():
        raise ValueError('Use a finite 2D region at least 16 pixels wide.')
    window = np.hanning(a.shape[0])[:,None]*np.hanning(a.shape[1])[None,:]
    a = (a - np.sum(a*window)/window.sum())*window
    power = np.abs(fftshift(fft2(a)))**2 / np.sum(window**2)
    return power, fftshift(fftfreq(a.shape[1])), fftshift(fftfreq(a.shape[0]))


def estimate_fourier_angles(image, min_frequency=0, max_frequency=0.71):
    """Rank angular peaks in radially normalised power, not raw DC power."""
    from scipy.ndimage import gaussian_filter1d
    power, fx, fy = fourier_power(image)
    r = np.hypot(fx[None,:], fy[:,None])
    theta = np.degrees(np.arctan2(fy[:,None],fx[None,:])) % 180
    lower = max(min_frequency, 3/min(image.shape))
    upper = min(max_frequency, 0.5)  # complete angular coverage
    valid = (r >= lower) & (r <= upper)
    if valid.sum() < 100 or not np.any(power[valid] > 0):
        raise ValueError('Insufficient spectral information in detection band.')
    rings = np.minimum((r[valid]*min(image.shape)).astype(int), min(image.shape))
    values = power[valid]
    counts = np.bincount(rings)
    means = np.bincount(rings, weights=values)/np.maximum(counts,1)
    weights = values/np.maximum(means[rings], max(values.max()*1e-3, 1e-30))
    bins = np.floor(theta[valid]+0.5).astype(int)%180
    score = np.bincount(bins,weights=weights,minlength=180)/np.maximum(np.bincount(bins,minlength=180),1)
    score = gaussian_filter1d(score, 1.5, mode='wrap')
    first = int(np.argmax(score))
    allowed = np.abs((np.arange(180)-first+90)%180-90)>=15
    second = int(np.argmax(np.where(allowed,score,-np.inf)))
    return first, second, score
