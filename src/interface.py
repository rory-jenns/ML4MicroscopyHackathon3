import ipywidgets as widgets

from IPython.display import display, clear_output

from .data_io import load_data, print_data_info
from .visualisation import display_data


def create_data_interface():
    """Create an interactive interface for loading and viewing data."""

    dataset_names = {
        'ET_LFOV': 'ET large FOV',
        'SXT': 'SXT volume',
        'ET': 'ET volume'
    }

    # Initialise dictionaries
    data = dict.fromkeys(dataset_names)
    file_paths = dict.fromkeys(dataset_names)
    voxel_sizes = dict.fromkeys(dataset_names)

    # Create output areas
    load_output = widgets.Output()
    display_output = widgets.Output()

    # Create loading buttons and file status labels
    load_buttons = {}
    file_status = {}

    for key, name in dataset_names.items():

        load_buttons[key] = widgets.Button(
            description=f'Load {name}',
            layout=widgets.Layout(width='200px')
        )

        file_status[key] = widgets.Label(
            value='Not loaded'
        )

    # Define loading callback
    def on_load_clicked(data_key):

        with load_output:
            clear_output(wait=True)

            try:

                image, path, voxel_size = load_data(data_key)

                if image is None:
                    print('No file selected.')
                    return

                data[data_key] = image
                file_paths[data_key] = path
                voxel_sizes[data_key] = voxel_size

                file_status[data_key].value = path

                print_data_info(
                    data_key,
                    image,
                    path,
                    voxel_size
                )

            except Exception as error:

                print(f'Error loading {data_key}: {error}')

    # Connect loading buttons
    for key, button in load_buttons.items():

        button.on_click(
            lambda button, key=key: on_load_clicked(key)
        )

    # Create dataset selection checkboxes
    checkboxes = {
        key: widgets.Checkbox(
            value=False,
            description=name,
            indent=False
        )
        for key, name in dataset_names.items()
    }

    # Create display button
    button_display = widgets.Button(
        description='Display selected data',
        button_style='primary',
        layout=widgets.Layout(width='200px')
    )

    # Define display callback
    def on_display_clicked(button):

        with display_output:
            clear_output(wait=True)

            selected = [
                key for key, checkbox in checkboxes.items()
                if checkbox.value
            ]

            if not selected:
                print('Please select a dataset to display.')
                return

            for key in selected:

                display_data(data[key], key)

    button_display.on_click(on_display_clicked)

    # Assemble loading interface
    loading_rows = [
        widgets.HBox([
            load_buttons[key],
            file_status[key]
        ])
        for key in dataset_names
    ]

    # Display the complete interface
    display(
        widgets.VBox([

            widgets.HTML('<h3>1. Select and load datasets</h3>'),

            *loading_rows,

            load_output,

            widgets.HTML('<h3>2. Select datasets to visualise</h3>'),

            widgets.HBox(list(checkboxes.values())),

            button_display,

            display_output
        ])
    )

    return data, file_paths, voxel_sizes
