# Cross-Modal Image Search and Registration 

This project is submitted for the [ML4MicroscopyHackathon3](https://kaliningroup.github.io/mic_hackathon_3/), undertaken in person at the Rosalind Franklin Institute. The challenge chosen is given in full in [the challenge description file](challenge.md).

## Setup + Data

As some of the data is very large (>10GB), a smaller version is used for demonstration purposes in this repo (`./data/3D-cryo-ET-Data/Slab10-centre/`)

This project uses a `pyproject.toml` file for project set up and dependency management. A `uv.lock` file is provided. 

## Project Design

We approached the the project by splitting it up into two tasks.

We have a registration task and a search task.
First we register the 2D cryoET search map with the 3D cryoSXT volume
Second we search for the 3D cryoET data in the 2D cryoET search map

we attempted to do this by performing feature extration, in the first case with segmentation, and the second case with edge detection.

we were not successful in the time frame and we will explain the challenges alongside (but not in) the poster.