# Flood Inundation Downscaling

A fast, non-hydrodynamic algorithm that downscales coarse-resolution hydrological runoff into high-resolution (30 m) flood inundation depth maps.

## Overview

Large-scale distributed hydrological models typically output runoff or water-volume fields at hundreds of metres to ~1 km resolution, too coarse for local flood-risk assessment. Hydrodynamic models that solve the two-dimensional Saint-Venant equations are accurate but slow and memory-intensive over large domains. This repository offers a lightweight alternative: a water-balance-constrained downscaler that redistributes coarse water volume onto a high-resolution DEM, letting water converge into low-lying areas without solving the shallow-water equations.

## How it works

Each coarse-grid runoff value (mm) is converted to an initial water depth (m) over the fine cells it covers. Every fine cell then iteratively transfers water to its lowest neighbour, measured by absolute water level (elevation plus storage), until the basin-wide average water-surface gradient falls below a threshold. Local minima become depressions that accumulate water, yielding a DEM-consistent inundation pattern at a fraction of the cost of a hydrodynamic solver.

## Features

- Non-hydrodynamic: fast and low in memory and disk usage
- Water-balance-constrained iterative redistribution
- Flow toward the lowest neighbour within a 3×3 window
- OpenMP multi-threaded core loop
- Embedded Python (GDAL/NumPy) with zero-copy GeoTIFF I/O
- Daily-maximum inundation depth output

## Use cases

- Downscaling hydrological-model runoff forecasts for local inundation mapping
- Rapid flood-risk screening over large river basins
- Coupling coarse hydrologic outputs with high-resolution terrain data

## Inputs and outputs

Inputs: coarse routed-runoff files (`Routed_YYYYMMDDHH.bin`, unit mm), a high-resolution DEM (raw binary plus GeoTIFF), and an optional land-cover raster. Output: `Inundation_YYYYMMDD00.tif`, a float32 inundation-depth map in metres (NoData = -9999).

## Requirements

GCC with OpenMP, Python 3.x development headers, and GDAL plus NumPy for the embedded Python.

## Build

```bash
gcc -g3 downscaling_inundation.c -o Inundation.exe \
    -I$CONDA_PREFIX/include/python3.9 -lpython3.9 \
    -L$CONDA_PREFIX/lib -lm -fopenmp
```

Adjust the Python include and library paths to your environment.

## Usage

```bash
./Inundation.exe config_InunDownscale.txt
```

All settings — time range, grid geometry, thresholds and file paths — are set in `config_InunDownscale.txt`; edit the paths before running.

## Author

Chaoqun Li, Ph.D. (Sun Yat-sen University) — chaoqunli6@outlook.com

## License

Distributed under the MIT License.

## Version history

- 2022.08 v0.5 — Weitian Chen: algorithm prototype and concept design
- 2024.05 v1.0 — Chaoqun Li: offline packaging and control-file-driven execution
- 2024.10 v1.1 — Chaoqun Li: OpenMP parallelization
- 2025.02 v1.2 — Chaoqun Li: Python array sharing for direct GDAL output
