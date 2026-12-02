# Point Cloud Surface Reconstruction

This C++17 project reconstructs a triangle surface mesh from a 3D point cloud using **CGAL Poisson Surface Reconstruction**.

## What the program does

1. Reads a point cloud from a PLY file.
2. Reads normals if the PLY file contains them. If normals are missing, estimates them using PCA with 18 neighbours and orients them using a minimum spanning tree (MST).
3. Computes the point spacing and reduces redundant point density with CGAL grid simplification.
4. Reconstructs a surface using CGAL's Poisson surface reconstruction.
5. Writes the resulting mesh to `out_poisson.ply` in the current working directory.

The current `main.cpp` always selects the **Poisson** method. A polygonal reconstruction implementation is present in `reconstructor.h`, but the current command-line program does not select it.

## Requirements

- CMake 3.15 or newer
- A C++17 compiler
- CGAL development files
- Eigen3 development files
- GLPK is optional. It is used only by the optional polygonal reconstruction code path; it is not required for the current Poisson run.

## 1. Install dependencies

### Fedora

```bash
sudo dnf install gcc-c++ cmake make CGAL-devel eigen3-devel
```

Optional GLPK support:

```bash
sudo dnf install glpk-devel
```

### Arch Linux

```bash
sudo pacman -Syu --needed base-devel cmake cgal eigen
```

Optional GLPK support:

```bash
sudo pacman -S --needed glpk
```

### Ubuntu

```bash
sudo apt update
sudo apt install build-essential cmake libcgal-dev libeigen3-dev
```

Optional GLPK support:

```bash
sudo apt install libglpk-dev
```

### Windows 10/11

Use **Visual Studio 2022** with the **Desktop development with C++** workload, CMake, Git, and the Windows SDK.

Install vcpkg and the required libraries. The following uses `C:\dev\vcpkg` as the example location; use your actual vcpkg path in the CMake command if it is different.

Open PowerShell:

```powershell
git clone https://github.com/microsoft/vcpkg C:\dev\vcpkg
cd C:\dev\vcpkg
.\bootstrap-vcpkg.bat
.\vcpkg.exe install cgal eigen3
```

Optional GLPK support:

```powershell
.\vcpkg.exe install glpk
```

## 2. Build the project

Run these commands from the directory containing `CMakeLists.txt` (the `recons` directory).

### Fedora, Arch Linux, and Ubuntu

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The executable will be created at `build/recon`.

### Windows (Visual Studio 2022)

Run from a Developer PowerShell or a terminal where Visual Studio C++ build tools are available:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=C:/dev/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release --parallel
```

The executable will normally be created at `build\Release\recon.exe`.

## 3. Run the program

Run the executable from the project directory so the relative input and output paths resolve as expected.

### Linux

Use the included default input (`points.ply`):

```bash
./build/recon
```

Choose a different PLY input:

```bash
./build/recon points2.ply
```

### Windows

Use the included default input (`points.ply`):

```powershell
.\build\Release\recon.exe
```

Choose a different PLY input:

```powershell
.\build\Release\recon.exe points2.ply
```

### Input and output behavior

- If no argument is supplied, the program reads `points.ply` from the current working directory.
- The first command-line argument is treated as the input PLY path. For example: `./build/recon path/to/cloud.ply`.
- The output filename is fixed in the current source: `out_poisson.ply`.
- The program does not currently accept an output filename or reconstruction settings from the command line. To change the Poisson settings, edit the `PoissonOptions` values in `reconstructor.h` and rebuild.
- The included `points.ply` contains 5,000,000 points; `points2.ply` contains 357,003 points. The larger cloud can require considerably more memory and processing time.
- The sample PLY files contain RGB fields, but the current code does not use the color values for reconstruction.

## 4. Poisson settings

`PoissonOptions` is defined in `reconstructor.h`. Its current defaults are:

| Setting | Default | Purpose |
|---|---:|---|
| `simplify_factor` | `2.0` | Controls grid simplification relative to the original average point spacing. A larger value generally keeps fewer points. |
| `spacing_factor` | `1.0` | Scales the simplified point spacing used as the reconstruction resolution. |
| `sm_angle` | `20.0` | Minimum facet angle parameter passed to the Poisson reconstruction routine. |
| `sm_radius` | `100.0` | Neighbourhood radius parameter passed to the reconstruction routine. |
| `sm_distance` | `0.25` | Approximation-distance parameter; larger values generally allow a coarser result. |

These values are passed directly to CGAL's Poisson reconstruction function. Their effect can depend on the scale and density of the input point cloud.

## 5. Troubleshooting

**CMake cannot find CGAL or Eigen3**

Check that the development packages are installed. On Windows, confirm that CMake is using the vcpkg toolchain file and the same vcpkg installation where `cgal` and `eigen3` were installed.

**The program says it cannot read the PLY file**

Run the program from the project directory, check the input path, and confirm that the file is a readable PLY point cloud.

**The program reports that Poisson reconstruction failed**

Check that the input contains enough valid points and that normals can be estimated and consistently oriented. Very sparse, noisy, incomplete, or badly scaled clouds may not reconstruct successfully.

**CMake warns that GLPK was not found**

That warning means the optional polygonal reconstruction path is disabled. The current `main.cpp` selects Poisson reconstruction, so GLPK is not needed for the normal program run.

## 6. Clean rebuild

To remove generated build files and configure again:

### Linux

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

### Windows PowerShell

```powershell
Remove-Item -Recurse -Force build
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=C:/dev/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release --parallel
```
