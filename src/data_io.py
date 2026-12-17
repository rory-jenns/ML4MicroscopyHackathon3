import tifffile
import mrcfile

from pathlib import Path
from tkinter import Tk, filedialog


def select_file(filetypes):
    """Open a file browser and return the selected file path."""

    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    try:
        file_path = filedialog.askopenfilename(
            filetypes=filetypes
        )
    finally:
        root.destroy()

    return file_path


def load_data(data_key):
    """Select and load a TIFF or MRC dataset."""

    if data_key == 'ET_LFOV':
        filetypes = [
            ('TIFF files', '*.tif *.tiff'),
            ('All files', '*.*')
        ]
    else:
        filetypes = [
            ('MRC files', '*.mrc *.rec *.map'),
            ('All files', '*.*')
        ]

    file_path = select_file(filetypes)

    if not file_path:
        return None, None, None

    if data_key == 'ET_LFOV':

        image = tifffile.imread(file_path)
        voxel_size = None

    else:

        with mrcfile.open(file_path, permissive=True) as mrc:

            image = mrc.data.copy()

            voxel_size = (
                float(mrc.voxel_size.x),
                float(mrc.voxel_size.y),
                float(mrc.voxel_size.z)
            )

    return image, file_path, voxel_size


def print_data_info(data_key, image, file_path, voxel_size):
    """Display dataset information."""

    print(f'Dataset: {data_key}')
    print(f'File: {Path(file_path).name}')
    print(f'Path: {file_path}')
    print(f'Dimensions: {image.shape}')
    print(f'Data type: {image.dtype}')

    if voxel_size is not None:
        print(f'Voxel size (x, y, z): {voxel_size} Å')
