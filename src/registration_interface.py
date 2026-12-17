"""Jupyter widgets for Section II. Uses the dictionaries from Section I."""
from pathlib import Path
import json
import os
import tempfile
from copy import deepcopy
from io import BytesIO

import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_erosion
import numpy as np
from IPython.display import display, clear_output, Image

from .preprocessing import (central_slice, preprocess_image, load_preprocessing_defaults,
                            save_preprocessing_defaults, default_preprocessing, DEFAULT_PATH,
                            fourier_power, estimate_fourier_angles, fourier_notch_mask)
from .registration_2d import (similarity_matrix, warp_to_fixed,
                              register_similarity, normalise)


def _image(ax, image, title):
    valid = np.isfinite(image)
    if valid.any():
        lo, hi = np.percentile(image[valid], [1, 99])
        ax.imshow(image, cmap=plt.get_cmap('gray').with_extremes(bad='0.25'), vmin=lo, vmax=hi, interpolation='nearest')
    else:
        ax.text(0.5, 0.5, 'No overlap', ha='center', va='center', transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')


def _check_data(data):
    if data.get('SXT') is None or data.get('ET_LFOV') is None:
        raise ValueError('Load SXT and ET_LFOV in Section I first.')
    fixed = central_slice(data['SXT'])
    moving = np.asarray(data['ET_LFOV'])
    if moving.ndim != 2:
        raise ValueError('ET_LFOV must be a 2D grayscale TIFF image.')
    return fixed, moving


def create_filter_interface(data, voxel_sizes=None, defaults_path=DEFAULT_PATH):
    """Display central SXT slice and live preprocessing / mask previews.

    Returns live dictionaries. Save defaults writes a JSON file to disk.
    Cutoffs are in cycles/pixel, not nm^-1.
    """
    fixed, moving = _check_data(data)
    defaults_path = Path(defaults_path)
    warning = ''
    try:
        defaults = load_preprocessing_defaults(defaults_path)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        defaults = default_preprocessing()
        warning = f'Could not read saved defaults: {exc}. Using starting values.'
    data_processed = {'SXT_central_slice': fixed,
                      'SXT_slice_index': data['SXT'].shape[0] // 2}
    filter_parameters = {}
    data_processed['registration_rois'] = {'SXT': None, 'ET_LFOV': None}
    controls = {}
    style = {'description_width': 'initial'}
    layout = widgets.Layout(width='98%')
    def frequency(label, value, minimum):
        return widgets.FloatLogSlider(value=value, base=10, min=np.log10(minimum),
                                      max=np.log10(0.5), step=0.025, description=label,
                                      readout_format='.4f', continuous_update=False,
                                      style=style, layout=layout)
    def percentile(label, value):
        return widgets.FloatRangeSlider(value=value, min=0, max=100, step=0.5,
                                        description=label, continuous_update=False,
                                        style=style, layout=layout)
    def slider(label, value, lo, hi, step):
        return widgets.FloatSlider(value=value, min=lo, max=hi, step=step,
                                   description=label, continuous_update=False,
                                   style=style, layout=layout)
    for k, d in defaults.items():
        controls[k] = {
            'low_pass': frequency('Low-pass cutoff', d['low_pass'], 0.005),
            'high_pass_enabled': widgets.Checkbox(description='Enable high-pass', value=d['high_pass_enabled'], indent=False),
            'high_pass': frequency('High-pass cutoff', d['high_pass'], 0.001),
            'clip': percentile('Clip percentiles', d['clip']),
            'mask_enabled': widgets.Checkbox(description='Exclude extreme intensities', value=d['mask_enabled'], indent=False),
            'mask': percentile('Valid percentiles', d['mask']),
            'mask_dilation': widgets.IntSlider(description='Mask dilation (px)', value=d['mask_dilation'], min=0, max=30,
                                               continuous_update=False, style=style, layout=layout),
        }
        if k == 'ET_LFOV':
            controls[k].update(
                notch_shape=widgets.Dropdown(description='Notch shape',
                    options=[('Gaussian line notch','line'),('Angular wedge','wedge')],
                    value=d['notch_shape'], style=style, layout=layout),
                direction_min_frequency=widgets.BoundedFloatText(description='Notch min frequency', value=d['direction_min_frequency'], min=0, max=0.70, step=0.005, style=style, layout=layout),
                direction_max_frequency=widgets.BoundedFloatText(description='Notch max frequency', value=d['direction_max_frequency'], min=0.001, max=0.71, step=0.005, style=style, layout=layout))
            for axis in ('x','y'):
                prefix = f'notch_{axis}_'
                angle = (d[prefix+'angle']+90)%180-90 if axis == 'x' else d[prefix+'angle']%180
                controls[k][prefix+'enabled'] = widgets.Checkbox(description=f'Enable {axis.upper()} notch', value=d[prefix+'enabled'], indent=False)
                controls[k][prefix+'angle'] = slider('Fourier angle (deg)', angle, -90 if axis=='x' else 0, 90 if axis=='x' else 180, 0.1)
                controls[k][prefix+'angle'].readout_format = '.1f'
                controls[k][prefix+'width'] = slider('Line half-width (cycles/px)', d[prefix+'width'], 0.0001, 0.1, 0.0001)
                controls[k][prefix+'width'].readout_format = '.4f'
                controls[k][prefix+'angular_width'] = slider('Angular half-width (deg)', d[prefix+'angular_width'], 0.5, 45, 0.1)
                controls[k][prefix+'angular_width'].readout_format = '.1f'
                controls[k][prefix+'strength'] = slider('Suppression strength', d[prefix+'strength'], 0, 1, 0.01)
                controls[k][prefix+'strength'].readout_format = '.2f'
    def settings():
        result = default_preprocessing()
        for k, group in controls.items():
            for name, widget in group.items():
                value = widget.value
                result[k][name] = list(value) if isinstance(value, tuple) else value
        return result
    def all_params():
        d = settings()
        return {**{k: v['low_pass'] for k, v in d.items()}, 'preprocessing': d}
    def paired(names):
        return widgets.HBox([widgets.VBox([widgets.HTML(f'<b>{label}</b>'),
                                  *[controls[key][n] for n in names]], layout=widgets.Layout(width='50%'))
                             for key, label in [('SXT','SXT'), ('ET_LFOV','ET large FOV')]])
    et_controls = controls['ET_LFOV']
    def notch_group(axis):
        return widgets.VBox([widgets.HTML(f'<b>{axis.upper()} notch</b>'),
                *[et_controls[f'notch_{axis}_{n}'] for n in ('enabled','angle','width','angular_width','strength')]],
                layout=widgets.Layout(width='50%', min_width='0'))
    def show_width_controls(*args):
        line = et_controls['notch_shape'].value == 'line'
        for axis in ('x','y'):
            et_controls[f'notch_{axis}_width'].layout.display = '' if line else 'none'
            et_controls[f'notch_{axis}_angular_width'].layout.display = 'none' if line else ''
    # Give each width control its own layout so hiding it does not hide other sliders.
    for axis in ('x','y'):
        for name in ('width','angular_width'):
            et_controls[f'notch_{axis}_{name}'].layout = widgets.Layout(width='98%')
    show_width_controls()
    et_controls['notch_shape'].observe(show_width_controls, names='value')
    accordion = widgets.Accordion(children=[
        paired(['clip']),
        paired(['mask_enabled','mask','mask_dilation']),
        widgets.VBox([widgets.HTML('Angles are Fourier-line directions, clockwise from +gx (gy down). X and Y are independent; real-space stripes are perpendicular. Enable either notch and rotate it to match the spectrum. Frequency limits are smooth radial tapers.'),
                      et_controls['notch_shape'],
                      widgets.HBox([notch_group('x'), notch_group('y')]),
                      et_controls['direction_min_frequency'], et_controls['direction_max_frequency']]),
        paired(['high_pass_enabled','high_pass'])])
    for i, title in enumerate(('Intensity clipping','Intensity masking','ET Fourier directional filtering','Optional high-pass filtering')):
        accordion.set_title(i, title)
    accordion.selected_index = None
    save = widgets.Button(description='Save filter defaults', button_style='success',
                          layout=widgets.Layout(width='210px'))
    out, status = widgets.Output(), widgets.Output()

    # Keep one interactive figure alive so filter updates preserve zoom.
    with plt.ioff():
        fig, ax = plt.subplots(2, 2, figsize=(12, 10),
                               sharex='col', sharey='col', constrained_layout=True)
    images = [fixed, moving, fixed, moving]
    titles = [f"SXT central XY slice (z={data_processed['SXT_slice_index']})",
              'ET large-FOV original', 'SXT preprocessed', 'ET preprocessed']
    artists = []
    contrast = []
    ranges = []
    for axis, image, title in zip(ax.flat, images, titles):
        artist = axis.imshow(image, cmap='gray', interpolation='nearest')
        axis.set_title(title)
        axis.set_xlabel('X (pixels)')
        axis.set_ylabel('Y (pixels)')
        artists.append(artist)
        slider = widgets.FloatRangeSlider(value=(1, 99), min=0, max=100,
                    step=0.5, description=title.split(' (')[0],
                    continuous_update=False, readout_format='.1f',
                    style={'description_width': 'initial'},
                    layout=widgets.Layout(width='98%'))
        contrast.append(slider)
        ranges.append(None)

    def refresh_range(i):
        values = np.asarray(images[i]).ravel()
        # Sample large arrays to keep contrast controls responsive.
        values = values[::max(1, values.size // 200000)]
        values = values[np.isfinite(values)]
        ranges[i] = values if values.size else np.array([0., 1.])

    def apply_contrast(i):
        lo, hi = np.percentile(ranges[i], contrast[i].value)
        if hi <= lo:
            hi = lo + max(abs(float(lo))*1e-6, 1e-6)
        artists[i].set_clim(lo, hi)

    def contrast_changed(i):
        apply_contrast(i)
        fig.canvas.draw_idle()

    for i, slider in enumerate(contrast):
        refresh_range(i)
        apply_contrast(i)
        slider.observe(lambda change, i=i: contrast_changed(i), names='value')

    mask_toggle = widgets.Checkbox(description='Show excluded pixels (red)', value=False, indent=False)
    mask_artists = []
    for col, image in enumerate((fixed, moving)):
        mask_artists.append(ax[1,col].imshow(np.zeros(image.shape, dtype=np.uint8),
                            cmap=ListedColormap([(0,0,0,0), (1,0,0,0.38)]), vmin=0, vmax=1,
                            interpolation='nearest', visible=False))
    def toggle_mask(*args):
        for artist in mask_artists:
            artist.set_visible(mask_toggle.value)
        fig.canvas.draw_idle()
    mask_toggle.observe(toggle_mask, names='value')
    cache = {}
    mask_status = widgets.Label()
    data_processed['preprocessing_valid'] = False
    updating_controls = False
    def update(*args):
        if updating_controls:
            return
        with out:
            clear_output(wait=True)
            data_processed['preprocessing_valid'] = False
            try:
                params = all_params()
                for key, image in [('SXT',fixed), ('ET_LFOV',moving)]:
                    p = params['preprocessing'][key]
                    if key not in cache or cache[key][0] != p:
                        if key == 'ET_LFOV':
                            a, valid, directional = preprocess_image(image, p, return_directional=True)
                        else:
                            a, valid = preprocess_image(image, p)
                            directional = None
                        cache[key] = (deepcopy(p), a, valid, directional)
                _, f, fm, _ = cache['SXT']
                _, m, mm, directional = cache['ET_LFOV']
                data_processed.update(SXT_central_slice_filtered=f, ET_LFOV_filtered=m,
                                      registration_masks={'SXT':fm, 'ET_LFOV':mm})
                filter_parameters.update(deepcopy(params))
                data_processed['filter_parameters'] = deepcopy(params)
                for i, image in ((2, f), (3, m)):
                    images[i] = image
                    artists[i].set_data(image)
                    refresh_range(i)
                    apply_contrast(i)
                for artist, mask in zip(mask_artists, (fm, mm)):
                    artist.set_data((~mask).astype(np.uint8))
                ax[1,0].set_title(f"SXT preprocessed | LP {params['SXT']:.4f} cycles/pixel")
                ax[1,1].set_title(f"ET preprocessed | LP {params['ET_LFOV']:.4f} cycles/pixel")
                data_processed['preprocessing_valid'] = True
                refresh_mask_status()
                fig.canvas.draw_idle()
                refresh_spectrum()
            except Exception as exc:
                print(f'Preprocessing failed: {exc}. Correct settings before registration; previous preview is retained.')

    def refresh_mask_status():
        masks = data_processed.get('registration_masks', {})
        if not masks:
            return
        parts = []
        for key, mask in masks.items():
            bounds = data_processed['registration_rois'][key]
            if bounds is not None:
                x0,y0,x1,y1 = bounds
                mask = mask[y0:y1,x0:x1]
            parts.append(f'{key}: {mask.mean():.1%} valid in selected region')
        mask_status.value = ' | '.join(parts)

    spectrum_button = widgets.Button(description='Show Fourier preview', layout=widgets.Layout(width='210px'))
    detect_button = widgets.Button(description='Estimate Fourier angles', layout=widgets.Layout(width='210px'))
    reset_angles = widgets.Button(description='Reset angles to X/Y', layout=widgets.Layout(width='180px'))
    detection_status = widgets.Label(value='Default Fourier directions: X = 0 deg, Y = 90 deg. Detection is optional; manual angles are retained.')
    spectrum_output = widgets.Output()
    spectrum_status = widgets.Label()
    spectrum_contrast = widgets.FloatRangeSlider(value=(5,99.8), min=0, max=100, step=0.1,
        description='Power display percentiles', continuous_update=False, readout_format='.1f',
        style=style, layout=widgets.Layout(width='98%', display='none'))
    spectrum_state = {'open':False, 'figure':None, 'roi':None, 'original':None, 'directional':None, 'artists':None}

    def spectrum_region(image):
        bounds = data_processed['registration_rois']['ET_LFOV']
        if bounds is None:
            return image
        x0,y0,x1,y1 = bounds
        return image[y0:y1,x0:x1]

    def spectrum_extent(fx, fy):
        dx,dy = fx[1]-fx[0],fy[1]-fy[0]
        return (fx[0]-dx/2,fx[-1]+dx/2,fy[-1]+dy/2,fy[0]-dy/2)

    def refresh_spectrum(*args):
        if not spectrum_state['open'] or not data_processed['preprocessing_valid']:
            return
        try:
            p = settings()['ET_LFOV']
            roi = data_processed['registration_rois']['ET_LFOV']
            changed_roi = spectrum_state['original'] is None or spectrum_state['roi'] != roi
            original = spectrum_region(moving)
            directional_full = cache['ET_LFOV'][3]
            directional = spectrum_region(directional_full)
            if changed_roi:
                power, fx, fy = fourier_power(original)
                spectrum_state.update(roi=roi, original=np.log1p(power), fx=fx, fy=fy)
            fx, fy = spectrum_state['fx'], spectrum_state['fy']
            if changed_roi or spectrum_state['directional'] is not directional_full:
                power2, _, _ = fourier_power(directional)
                spectrum_state.update(filtered_power=np.log1p(power2), directional=directional_full)
            a, b = spectrum_state['original'], spectrum_state['filtered_power']
            # Same analytic mask as the padded FFT filter, evaluated on the displayed ROI grid.
            mask = np.fft.fftshift(fourier_notch_mask(original.shape, p))
            extent = spectrum_extent(fx,fy)
            real_extent = (-.5, original.shape[1]-.5, original.shape[0]-.5, -.5)
            lo, hi = np.percentile(a, spectrum_contrast.value)
            hi = max(hi, lo+1e-6)
            rlo, rhi = np.percentile(directional, contrast[3].value)
            rhi = max(rhi, rlo+max(abs(float(rlo))*1e-6,1e-6))
            first = spectrum_state['figure'] is None
            if first:
                with plt.ioff():
                    sf, sa = plt.subplots(2,2,figsize=(11,9), constrained_layout=True)
                sa[0,1].sharex(sa[0,0]); sa[0,1].sharey(sa[0,0])
                sa[1,0].sharex(sa[0,0]); sa[1,0].sharey(sa[0,0])
                artists = [sa[0,0].imshow(a,cmap='gray',vmin=lo,vmax=hi,extent=extent),
                           sa[0,1].imshow(mask,cmap='gray',vmin=0,vmax=1,extent=extent),
                           sa[1,0].imshow(b,cmap='gray',vmin=lo,vmax=hi,extent=extent),
                           sa[1,1].imshow(directional,cmap='gray',vmin=rlo,vmax=rhi,extent=real_extent)]
                for axis,title in zip(sa.flat,('Original ET log power','Fourier amplitude transmission (black = removed)',
                    'ET log power after clipping + notches','ET after clipping + notches (before band-pass)')):
                    axis.set_title(title,fontsize=10)
                for axis in (sa[0,0],sa[0,1],sa[1,0]):
                    axis.set_xlabel('gx (cycles/pixel)'); axis.set_ylabel('gy (cycles/pixel, down positive)')
                sa[1,1].set_xlabel('ROI X (pixels)'); sa[1,1].set_ylabel('ROI Y (pixels)')
                sf.colorbar(artists[1],ax=sa[0,1],shrink=.7,label='Amplitude transmission')
                lines = []
                for axis in (sa[0,0],sa[0,1]):
                    lines.append([axis.plot([],[], '--', color=color, linewidth=1, label=label)[0]
                                  for color,label in (('cyan','X'),('orange','Y'))])
                spectrum_state.update(figure=sf, axes=sa, artists=artists, lines=lines)
            sf, sa, artists = spectrum_state['figure'], spectrum_state['axes'], spectrum_state['artists']
            for i, img in enumerate((a,mask,b,directional)):
                artists[i].set_data(img)
                if changed_roi or first:
                    artists[i].set_extent(extent if i<3 else real_extent)
            artists[0].set_clim(lo,hi); artists[2].set_clim(lo,hi); artists[3].set_clim(rlo,rhi)
            for axis, lines in zip((sa[0,0],sa[0,1]), spectrum_state['lines']):
                for key, line in zip(('x','y'),lines):
                    theta = p[f'notch_{key}_angle']; t = np.deg2rad(theta)
                    r = np.array([-.71,.71])
                    line.set_data(r*np.cos(t),r*np.sin(t))
                    enabled = p[f'notch_{key}_enabled']
                    line.set_alpha(.9 if enabled else .35)
                    line.set_label(f'{key.upper()} {theta:.1f} deg' + ('' if enabled else ' (off)'))
                axis.legend(loc='upper right',fontsize=8)
            if changed_roi or first:
                sa[0,0].set_xlim(extent[:2]); sa[0,0].set_ylim(extent[2:])
                sa[1,1].set_xlim(real_extent[:2]); sa[1,1].set_ylim(real_extent[2:])
            # Keep interactive figure alive; fall back to PNG on non-widget backends.
            if isinstance(sf.canvas, widgets.Widget):
                if first:
                    with spectrum_output:
                        clear_output(wait=True)
                        display(sf.canvas)
                sf.canvas.draw_idle()
            else:
                with spectrum_output:
                    clear_output(wait=True)
                    with BytesIO() as buffer:
                        sf.savefig(buffer,format='png',dpi=100)
                        display(Image(data=buffer.getvalue()))
            spectrum_status.value = 'Preview: selected ET ROI' if roi is not None else 'Preview: full ET image'
        except Exception as exc:
            spectrum_status.value = f'Fourier preview failed: {exc}'

    def show_spectrum(_=None):
        if spectrum_state['open']:
            spectrum_state['open'] = False
            if spectrum_state['figure'] is not None:
                plt.close(spectrum_state['figure'])
            spectrum_state.update(figure=None, original=None, directional=None)
            spectrum_output.clear_output()
            spectrum_contrast.layout.display = 'none'
            spectrum_status.value = ''
            spectrum_button.description = 'Show Fourier preview'
        else:
            spectrum_state['open'] = True
            spectrum_contrast.layout.display = ''
            spectrum_button.description = 'Hide Fourier preview'
            refresh_spectrum()

    def set_angles(x,y):
        nonlocal updating_controls
        updating_controls = True
        try:
            et_controls['notch_x_angle'].value = float((x+90)%180-90)
            et_controls['notch_y_angle'].value = float(y%180)
        finally:
            updating_controls = False
        update()

    def detect_angles(_):
        try:
            p = settings()['ET_LFOV']
            first, second, score = estimate_fourier_angles(spectrum_region(moving),p['direction_min_frequency'],p['direction_max_frequency'])
            # Assign the candidate closest to the X axis to X; neither is enabled automatically.
            x,y = sorted((first,second), key=lambda a: abs((a+90)%180-90))
            set_angles(x,y)
            detection_status.value = f'Estimated X={x} deg, Y={y} deg (mod 180). Verify both lines manually; enable only actual artefacts.'
            if not spectrum_state['open']:
                show_spectrum()
        except Exception as exc:
            detection_status.value = f'Detection failed: {exc}'

    def reset_notch_angles(_):
        set_angles(0,90)
        detection_status.value = 'Angles reset to 0 and 90 degrees; notch enable states unchanged.'
    spectrum_button.on_click(show_spectrum)
    detect_button.on_click(detect_angles)
    reset_angles.on_click(reset_notch_angles)
    spectrum_contrast.observe(refresh_spectrum,names='value')
    contrast[3].observe(refresh_spectrum,names='value')

    reset = widgets.Button(description='Reset zoom', layout=widgets.Layout(width='150px'))
    def reset_zoom(_):
        for col, image in enumerate((fixed, moving)):
            h, w = image.shape
            ax[0,col].set_xlim(-0.5, w-0.5)
            ax[0,col].set_ylim(h-0.5, -0.5)
        fig.canvas.draw_idle()
    reset.on_click(reset_zoom)
    reset_contrast = widgets.Button(description='Reset contrast', layout=widgets.Layout(width='150px'))
    def reset_levels(_):
        for slider in contrast:
            slider.value = (1, 99)
    reset_contrast.on_click(reset_levels)

    roi_status = widgets.Label(value='Registration: full images')
    roi_patches = [[], []]
    keys = ('SXT', 'ET_LFOV')

    def refresh_roi_status():
        roi_status.value = ' | '.join(
            f'{k}: {data_processed["registration_rois"][k] or "full image"}'
            for k in keys)

    def set_roi(col, clear=False):
        image = (fixed, moving)[col]
        h, w = image.shape
        if clear:
            bounds = None
        else:
            xl, xr = sorted(ax[1,col].get_xlim())
            yt, yb = sorted(ax[1,col].get_ylim())
            xl, xr = max(-0.5, xl), min(w-0.5, xr)
            yt, yb = max(-0.5, yt), min(h-0.5, yb)
            side = min(int(np.floor(xr-xl)), int(np.floor(yb-yt)), h, w)
            if side < 16:
                roi_status.value = 'Select a region at least 16 pixels wide and high.'
                return
            x0 = int(np.clip(round((xl+xr)/2-(side-1)/2), 0, w-side))
            y0 = int(np.clip(round((yt+yb)/2-(side-1)/2), 0, h-side))
            bounds = (x0, y0, x0+side, y0+side)
        data_processed['registration_rois'][keys[col]] = bounds
        for patch in roi_patches[col]:
            patch.remove()
        roi_patches[col].clear()
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            for axis in ax[:,col]:
                patch = Rectangle((x0-.5,y0-.5), x1-x0,y1-y0,
                                  fill=False, edgecolor='yellow', linewidth=1.5)
                axis.add_patch(patch)
                roi_patches[col].append(patch)
            ax[0,col].set_xlim(x0-.5,x1-.5)
            ax[0,col].set_ylim(y1-.5,y0-.5)
        refresh_roi_status()
        refresh_mask_status()
        fig.canvas.draw_idle()
        if col == 1:
            refresh_spectrum()

    roi_buttons = []
    for col, label in enumerate(('SXT', 'ET')):
        b = widgets.Button(description=f'Use {label} view as ROI', layout=widgets.Layout(width='210px'))
        b.on_click(lambda _, col=col: set_roi(col))
        c = widgets.Button(description=f'Clear {label} ROI', layout=widgets.Layout(width='150px'))
        c.on_click(lambda _, col=col: set_roi(col, clear=True))
        roi_buttons.append(widgets.HBox([b,c]))

    def save_clicked(_):
        with status:
            clear_output(wait=True)
            try:
                if not data_processed['preprocessing_valid'] or filter_parameters != all_params():
                    raise ValueError('Current filter preview did not complete successfully.')
                path = save_preprocessing_defaults(filter_parameters, defaults_path)
                print(f'Saved defaults to {path.resolve()}')
            except Exception as exc:
                print(f'Could not save defaults: {exc}')

    for group in controls.values():
        for w in group.values():
            w.observe(update, names='value')
    save.on_click(save_clicked)
    display(widgets.VBox([widgets.HTML('<h3>II.1 — Central slice, preprocessing and ROI selection</h3>'),
                          widgets.HTML('Independent spatial frequency cutoffs in cycles/pixel. Open optional preprocessing controls below. Masks exclude pixels from registration, not from the image arrays.'),
                          paired(['low_pass']), accordion, save, status, out, mask_toggle, mask_status, widgets.HBox([spectrum_button, detect_button, reset_angles]), detection_status, spectrum_contrast, spectrum_status, spectrum_output,
                          widgets.HTML('<b>Display contrast (intensity percentiles)</b>'),
                          widgets.HBox([widgets.VBox([contrast[0], contrast[2]], layout=widgets.Layout(width='50%')),
                                        widgets.VBox([contrast[1], contrast[3]], layout=widgets.Layout(width='50%'))]),
                          widgets.HBox([reset, reset_contrast]),
                          widgets.HTML('<b>Registration regions (square, in original pixels)</b>'),
                          *roi_buttons, roi_status]))
    if warning:
        with status:
            print(warning)
    update()
    display(fig.canvas)
    return data_processed, filter_parameters


def _overlay(fixed, warped, invert=False, alpha=0.5):
    finite = np.isfinite(fixed)
    f = np.zeros(fixed.shape, dtype=np.float32)
    if finite.any():
        lo, hi = np.percentile(fixed[finite], [1, 99])
        if hi > lo:
            f[finite] = np.clip((fixed[finite]-lo)/(hi-lo), 0, 1)
    valid = np.isfinite(warped) & finite
    rgb = np.repeat(f[..., None], 3, axis=-1)
    if not valid.any():
        return rgb, rgb.copy()
    values = warped[valid]
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        lo, hi = values.min(), values.max()
    m = np.zeros(f.shape, dtype=np.float32)
    if hi > lo:
        m[valid] = np.clip((values-lo)/(hi-lo), 0, 1)
    if invert:
        m[valid] = 1-m[valid]
    # Red = SXT, cyan = ET. Outside overlap retain neutral SXT grayscale.
    rgb[valid] = np.stack([f[valid], m[valid], m[valid]], axis=-1)
    blend = np.repeat(f[..., None], 3, axis=-1)
    blend[valid] = ((1-alpha)*f[valid]+alpha*m[valid])[:, None]
    return rgb, blend


def _metric_masks(masks, metric_name):
    fm, mm = (np.asarray(mask, dtype=bool) for mask in masks)
    if metric_name == 'ngf':
        cross = np.array([[0,1,0],[1,1,1],[0,1,0]])
        fm, mm = (binary_erosion(mask, structure=cross, border_value=1)
                  for mask in (fm, mm))
    return fm, mm


def _common_mask(masks, matrix, shape, metric_name):
    fm, mm = _metric_masks(masks, metric_name)
    return fm & (warp_to_fixed(mm.astype(np.float32), matrix, shape) >= 0.999)


def _show_alignment(fixed, moving, matrix, invert=False, alpha=0.5,
                    title='Alignment', masks=None, mode='valid', metric_name='nmi'):
    warped = warp_to_fixed(moving, matrix, fixed.shape)
    fm, mm = _metric_masks(masks, metric_name)
    valid = _common_mask(masks, matrix, fixed.shape, metric_name)
    valid &= np.isfinite(fixed) & np.isfinite(warped)
    rgb, blend = _overlay(fixed, warped, invert, alpha)
    fixed_before, moving_before = fixed, moving
    fixed_after, moving_after = fixed, warped
    if mode == 'valid':
        fixed_before = np.where(fm, fixed, np.nan)
        moving_before = np.where(mm, moving, np.nan)
        fixed_after = np.where(valid, fixed, np.nan)
        moving_after = np.where(valid, warped, np.nan)
        if valid.any():
            rgb, blend = _overlay(fixed_after, moving_after, invert, alpha)
        rgb[~valid] = 0.25
        blend[~valid] = 0.25
    with plt.ioff():
        fig, ax = plt.subplots(3, 2, figsize=(12, 15), constrained_layout=True)
    _image(ax[0,0], fixed_before, 'SXT ROI before alignment')
    _image(ax[0,1], moving_before, 'ET ROI before alignment')
    _image(ax[2,0], fixed_after, 'SXT reference ROI (fixed)')
    _image(ax[2,1], moving_after, 'Registered ET ROI' if title.startswith('Registered') else 'ET ROI: initial alignment')
    for a in ax[2]:
        a.set_xlim(-0.5, fixed.shape[1] - 0.5)
        a.set_ylim(fixed.shape[0] - 0.5, -0.5)
    ax[1,0].imshow(rgb, interpolation='nearest')
    ax[1,0].set_title('Red: SXT | Cyan: ET')
    ax[1,1].imshow(blend, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax[1,1].set_title(f'Grayscale blend | ET opacity {alpha:.2f}')
    for a in ax[1]:
        a.set_xlabel('X (pixels)')
        a.set_ylabel('Y (pixels)')
    if mode == 'highlight':
        cmap = ListedColormap([(0,0,0,0), (1,0,0,0.38)])
        for axis, mask in [(ax[0,0],fm),(ax[0,1],mm),(ax[2,0],valid),(ax[2,1],valid),(ax[1,0],valid),(ax[1,1],valid)]:
            axis.imshow((~mask).astype(np.uint8), cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    fig.suptitle(title + f"\nCommon eligible ROI: {valid.mean():.1%} | {metric_name.upper()} | {mode}")
    # Render a persistent image inside the widget output, independent of backend.
    try:
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=120)
            display(Image(data=buffer.getvalue()))
    finally:
        plt.close(fig)


def create_registration_interface(data, data_processed, voxel_sizes=None,
                                  defaults_path=Path("config/registration_M1_defaults.json")):
    """Preview initial alignment, estimate M1, and inspect original/filtered overlays.

    Returns live data_registered and transforms dictionaries. Results are updated
    on successful registration. Run again after changing the filter settings.
    """
    fixed, moving = _check_data(data)
    if 'SXT_central_slice_filtered' not in data_processed or 'ET_LFOV_filtered' not in data_processed:
        raise ValueError('Run the filter interface first.')
    if not data_processed.get('preprocessing_valid', True):
        raise ValueError('Correct preprocessing settings in Cell 2 first.')
    data_registered, transforms = {}, {}
    # Snapshot ROI selection when Cell 3 is launched.
    rois = dict(data_processed.get('registration_rois', {}))
    def crop(image, key):
        bounds = rois.get(key)
        if bounds is None:
            return image
        x0, y0, x1, y1 = bounds
        return image[y0:y1, x0:x1]
    def origin(key):
        t = np.eye(3)
        if rois.get(key) is not None:
            t[:2,2] = rois[key][:2]
        return t
    def full_matrix(matrix):
        return origin('SXT') @ matrix @ np.linalg.inv(origin('ET_LFOV'))
    fixed_roi, moving_roi = crop(fixed, 'SXT'), crop(moving, 'ET_LFOV')
    # Dimension ratio is a heuristic centre for the search, not a calibration.
    guess = float(np.sqrt(fixed_roi.size / moving_roi.size))
    style = {'description_width': 'initial'}
    layout = widgets.Layout(width='240px')
    def number(label, value):
        return widgets.FloatText(description=label, value=value, style=style, layout=layout)
    scale = number('Initial scale', guess)
    angle = number('Initial angle (deg)', 0)
    dx, dy = number('Initial dx (px)', 0), number('Initial dy (px)', 0)
    scale_range = number('Scale range factor', 3)
    angle_range = number('Angle range (+/- deg)', 90)
    shift = number('Shift range (FOV fraction)', 0.4)
    overlap = number('Min. SXT overlap', 0.2)
    preview = widgets.Button(description='Preview initial alignment', layout=widgets.Layout(width='220px'))
    run = widgets.Button(description='Run registration (M1)', button_style='primary', layout=widgets.Layout(width='220px'))
    invert = widgets.Checkbox(description='Invert ET in overlay only', value=False, indent=False)
    filtered = widgets.Checkbox(description='Show filtered images', value=True, indent=False)
    alpha = widgets.FloatSlider(description='ET opacity', value=0.5, min=0, max=1, step=0.05,
                                continuous_update=False)
    metric = widgets.Dropdown(description='Metric', options=[('Normalised mutual information (NMI)','nmi'), ('Normalised gradient fields (NGF)','ngf')], value='nmi', style=style, layout=widgets.Layout(width='400px'))
    show_masks = widgets.Dropdown(description='Display mask', options=[('Registration-valid regions only','valid'), ('Highlight excluded regions','highlight'), ('All image pixels','all')], value='valid', style=style, layout=widgets.Layout(width='390px'))
    log, out = widgets.Output(), widgets.Output()
    state = {'matrix': None, 'mode': 'initial', 'filter_snapshot': None, 'images': None, 'masks': None}

    settings = dict(initial_scale=scale, initial_angle=angle, initial_dx=dx,
                    initial_dy=dy, scale_range_factor=scale_range,
                    angle_range=angle_range, shift_fraction=shift,
                    min_overlap=overlap, metric=metric, display_mask=show_masks,
                    show_filtered=filtered, invert_et=invert, opacity=alpha)
    factory = {key: w.value for key, w in settings.items()}
    defaults_path = Path(defaults_path)
    defaults_status = widgets.Label()
    save_defaults = widgets.Button(description='Save registration defaults', layout=widgets.Layout(width='240px'))
    reset_defaults = widgets.Button(description='Reset registration defaults', layout=widgets.Layout(width='240px'))

    def validate_settings(values):
        if not isinstance(values, dict):
            raise ValueError('Expected a JSON object.')
        result = {**factory, **{k: v for k, v in values.items() if k in factory}}
        for k, v in factory.items():
            x = result[k]
            if isinstance(v, bool):
                if not isinstance(x, bool):
                    raise ValueError(f'{k} must be boolean.')
            elif isinstance(v, str):
                if x not in settings[k].options and x not in [o[1] for o in settings[k].options]:
                    raise ValueError(f'Invalid {k}.')
            elif isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x):
                raise ValueError(f'{k} must be a finite number.')
        if not (result['initial_scale'] > 0 and result['scale_range_factor'] > 1
                and result['angle_range'] > 0 and result['shift_fraction'] > 0
                and 0 < result['min_overlap'] <= 1 and 0 <= result['opacity'] <= 1):
            raise ValueError('Invalid scale, search range, overlap or opacity.')
        return result

    def apply_settings(values):
        for k, v in validate_settings(values).items():
            settings[k].value = v

    def save_clicked(_):
        tmp = None
        try:
            values = validate_settings({k: w.value for k, w in settings.items()})
            defaults_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', dir=defaults_path.parent,
                                             delete=False, encoding='utf-8') as f:
                tmp = f.name
                json.dump(values, f, indent=4, allow_nan=False)
            os.replace(tmp, defaults_path)
            defaults_status.value = f'Saved: {defaults_path}'
        except Exception as exc:
            defaults_status.value = f'Could not save defaults: {exc}'
        finally:
            if tmp is not None and os.path.exists(tmp):
                os.unlink(tmp)

    def reset_clicked(_):
        apply_settings(factory)
        defaults_status.value = 'Controls reset. Click Save to replace saved defaults.'
        preview_clicked(None)

    if defaults_path.exists():
        try:
            apply_settings(json.loads(defaults_path.read_text(encoding='utf-8')))
            defaults_status.value = f'Loaded: {defaults_path}'
        except Exception as exc:
            defaults_status.value = f'Could not load defaults; using original settings: {exc}'
    save_defaults.on_click(save_clicked)
    reset_defaults.on_click(reset_clicked)


    def current_filtered():
        return (crop(data_processed['SXT_central_slice_filtered'], 'SXT'),
                crop(data_processed['ET_LFOV_filtered'], 'ET_LFOV'))

    def current_masks():
        masks = data_processed.get('registration_masks', {})
        return (crop(masks['SXT'], 'SXT') if 'SXT' in masks else np.ones(fixed_roi.shape, bool),
                crop(masks['ET_LFOV'], 'ET_LFOV') if 'ET_LFOV' in masks else np.ones(moving_roi.shape, bool))

    def draw(*args):
        if state['matrix'] is None:
            return
        with out:
            clear_output(wait=True)
            try:
                if dict(data_processed.get('registration_rois', {})) != rois:
                    print('ROI selection changed. Rerun Cell 3 to use the new ROIs.')
                if not data_processed.get('preprocessing_valid', True):
                    print('Cell 2 has invalid preprocessing settings. Displaying last successful preview.')
                if state['mode'] == 'registered' and state['filter_snapshot'] != data_processed.get('filter_parameters'):
                    print('Filter settings changed after M1 was estimated. Run registration again to update M1.')
                f, m = (state['images'] if state['mode'] == 'registered' else current_filtered()) if filtered.value else (fixed_roi, moving_roi)
                masks = (state['masks'] if state['mode'] == 'registered' else current_masks())
                _show_alignment(f, m, state['matrix'], invert.value, alpha.value,
                                ('Registered alignment (M1)' if state['mode'] == 'registered' else 'Initial alignment preview')
                                + (' — preprocessed ROIs' if filtered.value else ' — original ROIs'), masks=masks, mode=show_masks.value, metric_name=(state['metric_name'] if state['mode'] == 'registered' else metric.value))
            except Exception as exc:
                print(f'Preview failed: {exc}')

    def preview_clicked(_):
        with log:
            clear_output(wait=True)
            if not np.isfinite([scale.value, angle.value, dx.value, dy.value]).all() or scale.value <= 0:
                print('Enter a positive scale and finite alignment parameters.')
                return
            state.update(matrix=similarity_matrix(scale.value, angle.value, dx.value, dy.value,
                                                  fixed_roi.shape, moving_roi.shape), mode='initial')
            print('Preview only: M1 has not been changed.')
        draw()

    def run_clicked(_):
        run.disabled = preview.disabled = True
        with log:
            clear_output(wait=True)
            try:
                values = [scale.value, angle.value, dx.value, dy.value, scale_range.value,
                          angle_range.value, shift.value, overlap.value]
                if not np.isfinite(values).all():
                    raise ValueError('All search parameters must be finite.')
                if dict(data_processed.get('registration_rois', {})) != rois:
                    raise ValueError('ROI changed; rerun Cell 3 to refresh the registration controls.')
                if not data_processed.get('preprocessing_valid', True):
                    raise ValueError('Correct preprocessing settings in Cell 2 first.')
                f, m = current_filtered()
                fm, mm = current_masks()
                snapshot = deepcopy(data_processed.get('filter_parameters', {}))
                registration_settings = validate_settings({k: w.value for k, w in settings.items()})
                print(f'Registration inputs: preprocessed SXT ROI {f.shape}, preprocessed ET ROI {m.shape}')
                print(f'Preprocessing settings: {snapshot}')
                print(f'Valid ROI pixels: SXT {fm.mean():.1%}, ET {mm.mean():.1%}')
                print(f'Metric: {metric.value.upper()}')
                matrix, info = register_similarity(f, m, *values, progress=print, fixed_mask=fm, moving_mask=mm, metric_name=metric.value)
                roi_matrix = matrix
                matrix = full_matrix(roi_matrix)
                original_warp = warp_to_fixed(moving, matrix, fixed.shape)
                filtered_warp = warp_to_fixed(data_processed['ET_LFOV_filtered'], matrix, fixed.shape)
                data_registered.update(ET_LFOV_M1=original_warp,
                                       ET_LFOV_filtered_M1=filtered_warp,
                                       ET_LFOV_M1_valid=np.isfinite(original_warp),
                                       ET_LFOV_ROI_M1=warp_to_fixed(moving_roi, roi_matrix, fixed_roi.shape),
                                       ET_LFOV_filtered_ROI_M1=warp_to_fixed(m, roi_matrix, f.shape),
                                       M1_ROI_valid_mask=_common_mask((fm, mm), roi_matrix, f.shape, metric.value) & np.isfinite(f) & np.isfinite(warp_to_fixed(m, roi_matrix, f.shape)),
                                       M1_info={**info, 'filter_parameters': snapshot,
                                                'registration_settings': registration_settings,
                                                'SXT_slice_index': data_processed['SXT_slice_index'],
                                                'registration_rois': rois.copy(), 'shift_reference': 'ROI centres'})
                transforms['M1'] = matrix
                transforms['M1_ROI'] = roi_matrix
                state.update(matrix=roi_matrix, mode='registered', filter_snapshot=snapshot, images=(f, m), masks=(fm, mm), metric_name=metric.value)
                print('\nM1 (ET pixel coordinates -> SXT pixel coordinates):')
                print(matrix)
                print(f"Scale: {info['scale']:.6g} | Angle: {info['angle_deg']:.3f} deg")
                print(f"ROI-centre-relative shift: ({info['dx']:.3f}, {info['dy']:.3f}) SXT pixels")
                print(f"{info['metric_name'].upper()}: {info['metric_score']:.4f} | Geometric SXT overlap: {info['fixed_overlap']:.1%} | Valid SXT coverage: {info['valid_overlap']:.1%}")
                vs = (voxel_sizes or {}).get('SXT')
                if vs is not None and len(vs) >= 2:
                    px, py = float(vs[0]), float(vs[1])
                    if np.isfinite([px, py]).all() and px > 0 and py > 0 and np.isclose(px, py, rtol=0.01):
                        p = info['scale'] * (px+py)/2 / 10
                        data_registered['M1_info']['estimated_ET_pixel_size_nm'] = p
                        print(f'Estimated ET pixel size: {p:.5g} nm (assuming calibrated isotropic SXT XY).')
                    else:
                        print('SXT XY voxel sizes are missing or anisotropic; no scalar ET pixel size reported.')
                if info['near_search_boundary']:
                    print('Warning: a fitted parameter is near a search bound. Consider expanding or recentering the search.')
                print('Inspect the overlays; a high metric alone does not validate the registration.')
            except Exception as exc:
                print(f'Registration failed: {exc}. Any previous successful M1 is unchanged.')
            finally:
                run.disabled = preview.disabled = False
        draw()

    preview.on_click(preview_clicked)
    run.on_click(run_clicked)
    for w in (invert, filtered, alpha, show_masks, metric):
        w.observe(draw, names='value')
    display(widgets.VBox([
        widgets.HTML('<h3>II.2 — Estimate M1: similarity registration</h3>'),
        widgets.HTML('Initial scale is a dimension-based guess only. Positive angles appear clockwise. '
                     'Shifts are relative to aligned ROI centres, in SXT pixels. '
                     'Registration always uses preprocessed ROIs and valid masks. Minimum overlap applies to geometric and valid coverage. The display checkboxes do not change the fit. '
                     'Overlays show selected ROIs; M1 and stored registered images use full coordinates.'),
        widgets.Label(value=f"Registration ROIs: {rois}"),
        widgets.HBox([scale, angle]), widgets.HBox([dx, dy]),
        widgets.HBox([scale_range, angle_range]), widgets.HBox([shift, overlap]),
        metric, widgets.HBox([save_defaults, reset_defaults]), defaults_status,
        widgets.HBox([preview, run]), log,
        widgets.HBox([filtered, invert, show_masks]), alpha, out
    ]))
    preview_clicked(None)
    return data_registered, transforms
