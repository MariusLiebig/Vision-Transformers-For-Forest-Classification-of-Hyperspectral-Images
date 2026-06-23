"""Spatially downsample a hyperspectral cube to simulate a lower-resolution camera.

Averaging factor x factor blocks of fine pixels into one coarse pixel mimics a
larger sensor footprint and reproduces linear spectral mixing of the materials
inside that footprint. Cubes use the (rows, samples, bands) convention.

Run on a .npy cube from the command line:

    python spatial_downsample.py cube.npy 4 -o cube_binned4.npy
"""
from pathlib import Path
import numpy as np


def block_mean_downsample(cube: np.ndarray, factor: int) -> np.ndarray:
    """Average each factor x factor spatial block into a single coarse pixel."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return cube.copy()

    rows, samples, bands = cube.shape
    r = (rows // factor) * factor
    s = (samples // factor) * factor
    # Crop trailing rows/samples so every coarse pixel covers a full block.
    if (r, s) != (rows, samples):
        print(f"  cropping {rows}x{samples} -> {r}x{s} to fit factor {factor}")
    cube = cube[:r, :s, :]

    binned = cube.reshape(r // factor, factor, s // factor, factor, bands)
    out = binned.mean(axis=(1, 3))
    return out.astype(cube.dtype, copy=False)


def downsample_file(in_path, out_path, factor: int) -> np.ndarray:
    """Load a .npy cube, downsample, save, and return the result."""
    cube = np.load(in_path)
    out = block_mean_downsample(cube, factor)
    np.save(out_path, out)
    print(f"  {Path(in_path).name} {cube.shape} -> {out.shape}  saved {out_path}")
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cube", help="input .npy cube (rows, samples, bands)")
    p.add_argument("factor", type=int, help="binning factor (e.g. 2, 4, 8)")
    p.add_argument("-o", "--out", help="output .npy path "
                   "(default: <cube>_binned<factor>.npy)")
    args = p.parse_args()

    out = args.out or str(Path(args.cube).with_suffix("")) + f"_binned{args.factor}.npy"
    downsample_file(args.cube, out, args.factor)
