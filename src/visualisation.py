import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets

from IPython.display import display, clear_output


def plot_image(image, title, xlabel='X', ylabel='Y'):
    """Display a grayscale image."""

    fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.imshow(
        image,
        cmap='gray',
        vmin=np.nanpercentile(image, 1),
        vmax=np.nanpercentile(image, 99)
    )

    ax.set_title(title)
    ax.set_xlabel(f'{xlabel} (pixels)')
    ax.set_ylabel(f'{ylabel} (pixels)')

    fig.colorbar(im, ax=ax, shrink=0.7)

    plt.show()
    plt.close(fig)


def display_data(image, data_key):
    """Display a 2D image or interactively inspect a 3D volume."""

    if image is None:
        print(f'{data_key} has not been loaded.')
        return

    if image.ndim == 2:

        plot_image(image, data_key)

    elif image.ndim == 3:

        view = widgets.Dropdown(
            options=['XY', 'XZ', 'YZ'],
            value='XY',
            description='View:'
        )

        slice_slider = widgets.IntSlider(
            value=image.shape[0] // 2,
            min=0,
            max=image.shape[0] - 1,
            step=1,
            description='Slice:',
            continuous_update=False,
            layout=widgets.Layout(width='600px')
        )

        output = widgets.Output()

        def update_display(*args):

            with output:
                clear_output(wait=True)

                index = slice_slider.value

                if view.value == 'XY':
                    image_slice = image[index, :, :]
                    xlabel, ylabel = 'X', 'Y'

                elif view.value == 'XZ':
                    image_slice = image[:, index, :]
                    xlabel, ylabel = 'X', 'Z'

                else:
                    image_slice = image[:, :, index]
                    xlabel, ylabel = 'Y', 'Z'

                plot_image(
                    image_slice,
                    f'{data_key} | {view.value} | Slice {index}',
                    xlabel,
                    ylabel
                )

        def update_view(change):

            axis = {
                'XY': 0,
                'XZ': 1,
                'YZ': 2
            }[view.value]

            slice_slider.unobserve(
                update_display, names='value'
            )

            slice_slider.max = image.shape[axis] - 1
            slice_slider.value = image.shape[axis] // 2

            slice_slider.observe(
                update_display, names='value'
            )

            update_display()

        view.observe(update_view, names='value')
        slice_slider.observe(update_display, names='value')

        display(widgets.VBox([
            view,
            slice_slider,
            output
        ]))

        update_display()

    else:
        print(f'Unsupported data dimensions: {image.shape}')
