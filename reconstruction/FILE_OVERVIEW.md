# File Overview

This document briefly describes the files in the point-cloud reconstruction project.

## Source and build files

| File | What it does |
|---|---|
| `main.cpp` | Program entry point. Chooses the input PLY file, loads points and normals, estimates and orients normals when they are missing, selects Poisson reconstruction, and writes `out_poisson.ply`. |
| `reconstructor.h` | Contains the reconstruction logic and common geometry types. Its Poisson path measures point spacing, grid-simplifies the cloud, and calls CGAL's Poisson surface reconstruction. It also contains an optional polygonal reconstruction path based on plane detection and a MIP solver. |
| `CMakeLists.txt` | Defines the CMake project, requires C++17, locates CGAL and Eigen3, and builds the `recon` executable. GLPK is detected optionally for polygonal reconstruction support. |

## Input point clouds

| File | What it contains |
|---|---|
| `points.ply` | Binary little-endian PLY point cloud with 5,000,000 vertices. It stores XYZ coordinates and RGB values. It does not contain normal fields, so the current loader estimates normals for it. |
| `points2.ply` | Binary little-endian PLY point cloud with 357,003 vertices. It stores XYZ coordinates and RGB values. It also has no normal fields, so the current loader estimates normals for it. |

**Note:** Although both sample files include RGB data, the current source reads the point positions and normals only. Color is not used by the reconstruction algorithm.

## Generated files

| File or directory | What it is |
|---|---|
| `build/` | CMake-generated build directory. It may contain the executable, object files, CMake cache and build scripts, copied test data, and generated output. It is recreated by the build commands in `README.md` and is not required as source code. |
| `build/recon` or `build/Release/recon.exe` | Compiled program on Linux or Windows, respectively. The exact Windows path depends on the CMake generator. |
| `out_poisson.ply` | The reconstructed triangle mesh produced when the program runs. The current program writes this fixed filename in its working directory. |

## How the source files work together

1. `main.cpp` receives a PLY path (or defaults to `points.ply`).
2. Its `load_points()` function first tries to read point positions and normals. If normals are absent, it estimates them with PCA using 18 neighbours and orients them using an MST-based method.
3. `main.cpp` creates a `Reconstructor` configured with `Method::Poisson`.
4. `reconstructor.h` computes average point spacing, reduces redundant point density using grid simplification, and runs Poisson surface reconstruction.
5. `main.cpp` writes the resulting mesh as `out_poisson.ply`.

## Important implementation detail

`reconstructor.h` contains both Poisson and polygonal reconstruction implementations, but `main.cpp` currently hard-codes `Method::Poisson`. The polygonal path is therefore not selected by the current executable. GLPK is optional for that polygonal path and is not required to run the current Poisson workflow.
