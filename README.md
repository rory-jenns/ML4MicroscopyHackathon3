# ML4MicroscopyHackathon3

Initial Code for the Alignment challenge of the Machine Learning for Microscopy Hackathon 3

## Setup

The datasets are large and may take a while to download, so we recommend downloading the data before beginning this setup.

If you are familiar with uv, a uv.lock file is also provided and can be used to simplify setup.

1. Create python environment:
   ```
   # Create using conda (miniforge recommended):
   conda create -p ./.venv python=3.14

   # Create using venv:
   python venv .venv
   ```
2. Install package:
   ```
   python -m pip install .
   ```
3. Check example.ipynb:
    - The 3D example shows how a 3D alignment would be checked, using generated noise as example data using `check_correlations_3d`.
    - The 2D example shows how a 2D alignment would be checked between 2D and 3D data using `check_correlations_2d`.
    - `create_mock_data` shows how an affine matrix is created to represent the alignment between volumes. An affine matrix is expected per higher magnification volume.
4. Check inspect src/hackathon_alignment/utils.py for useful functions.
