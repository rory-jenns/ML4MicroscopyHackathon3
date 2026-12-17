# Challenge
Cross-Modal Image Registration of CryoSXT and CryoET (Michele Darrow, Mark Basham, Angus Kirkland, Rosalind Franklin Institute)

Challenge: Develop an automated method to identify corresponding regions and align 3D datasets acquired using cryo soft X-ray tomography (cryoST) and cryo-electron tomography (cryoET). Account for differences in imaging contrast, spatial resolution, sample orientation, and physical changes introduced during intermediate sample preparation.

Input:
- CryoSXT and cryoET datasets of C. elegans. The collection includes 3 initial cryoST datasets and more than XX cryoET datasets of the same sample obtained after sample thinning.
Expected output:
- Identification of corresponding regions between imaging modalities.
- Automated co-registration of 3D volumes.
- Quantitative assessment of registration quality and confidence.

GitHub:
https://github.com/rosalindfranklininstitute/ML4MicroscopyHackat
hon3
- An initial Jupyter notebook has been developed. It has basic functions for inputting image stacks from MRC files, reading the voxel size, and MDOC metadata. The notebook contains a function called 'check_correlations_3d' for checking the correlation. It does this by taking the inverse of the transform provided and applying that to the lower magnification volume. It then sums the central 30 frames of the higher magnification volumes and the transformed lower magnification volume, creating three 2D images of 10 frames, which are then pairwise compared by taking the mean structural similarity. A structural similarity score is given per high magnification volume, as well as an overall average. The 'align' function provides the transforms for assessment and is incomplete.

Datasets
- Both 2D images and 3D volumes have been provided for the cryoSXT and cryoET data.
- Part 1 - https://zenodo.org/records/25072419
- Part 2 - https://zenodo.org/records/25104872
- Part 3 - https://zenodo.org/records/25104929