
import argparse
import os
import time

import fiona
import numpy as np
import pyproj
import rasterio
from affine import Affine

from hypso import Hypso1
from hypso.classification import decode_jon_cnn_cloud_mask
from hypso.geometry_definition import generate_hypso_swath_def

from rasterio import features as rio_features
from rasterio.errors import WindowError
from rasterio.windows import Window, from_bounds
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree


'''
Generate a per-pixel soft-label tensor for a single HYPSO-1 scene by combining
NIBIO SR16 forest rasters, the AR50 land-cover layer and the HYPSO cloud mask.

Usage:
    python get_labels.py --scene_name <folder/scene_id> [--tree_supersample N] [--max_cells N]

Inputs are read from /home/mariulie/data/raw/<scene>, SR16/AR50 paths are set
below. Outputs (label tensor, cube, channel names, visualization) are written
under /home/mariulie/data_soft/.

Output is a soft-label tensor of shape (H, W, 11) with channels:
    0: spruce, 1: pine, 2: deciduous   (SR16 tree class weighted by crown coverage)
    3: water (AR50 81/82), 4: cloud (HYPSO CNN mask, overrides all),
    5: city, 6: agriculture, 7: other vegetation, 8: marsh, 9: glacier,
   10: unclassified  (remaining channels from AR50 artype)

Tree channels sit on top of AR50; the AR50 channels are renormalized per
non-cloud pixel so each label vector sums to 1. Tree channels are never rescaled.
'''

parser = argparse.ArgumentParser()
parser.add_argument("--scene_name", type=str, required=True)
parser.add_argument(
    "--tree_supersample",
    type=int,
    default=4,
    help="Supersample factor for tree overlap rasterization. Lower is faster, higher is more precise.",
)
parser.add_argument(
    "--max_cells",
    type=int,
    default=0,
    help="If > 0, process only first N valid cells (for quick benchmarking).",
)
args = parser.parse_args()
full_path = args.scene_name
scene_name = os.path.basename(full_path.rstrip('/'))
folder = full_path.split('/', 1)[0]


# 'class' = tree type labels, 'crown' = crown coverage percentage per pixel.
sr16_raster_pairs = [
    {
        'class': '/home/mariulie/SR16/norway/SRRTRESLAG.tif',
        'crown': '/home/mariulie/SR16/norway/SRRKRONEDEK.tif',
    },
    # '/home/mariulie/SR16/33_25833_SR16_RASTER/sr16_33_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/03_25833_SR16_RASTER/sr16_3_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/31_25833_SR16_RASTER/sr16_31_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/11_25833_SR16_RASTER/sr16_11_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/50_25833_SR16_RASTER/sr16_50_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/18_25833_SR16_RASTER/sr16_18_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/15_25833_SR16_RASTER/sr16_15_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/34_25833_SR16_RASTER/sr16_34_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/39_25833_SR16_RASTER/sr16_39_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/46_25833_SR16_RASTER/sr16_46_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/56_25833_SR16_RASTER/sr16_56_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/42_25833_SR16_RASTER/sr16_42_SRRTRESLAG.tif',
    # '/home/mariulie/SR16/40_25833_SR16_RASTER/sr16_40_SRRTRESLAG.tif',
]

print(f"Will sample from {len(sr16_raster_pairs)} SR16 raster file pair(s) (CRS read per-file)")

ar50_gdb_path = '/home/mariulie/SR16/norway/0000_25833_ar50_gdb/0000_25833_ar50_gdb.gdb'
ar50_layer = 'ar50'

TARGET_CHANNELS = [
    'spruce',
    'pine',
    'deciduous',
    'water',
    'cloud',
    'city',
    'agriculture',
    'other_vegetation',
    'marsh',
    'glacier',
    'unclassified',
]
CHANNEL_INDEX = {name: idx for idx, name in enumerate(TARGET_CHANNELS)}
TREE_CHANNELS = ('spruce', 'pine', 'deciduous')
TREE_CHANNEL_INDICES = np.array(
    [CHANNEL_INDEX[name] for name in TREE_CHANNELS], dtype=np.int64
)
AR50_CHANNELS = ('water', 'city', 'agriculture', 'other_vegetation', 'marsh',
                 'glacier', 'unclassified')
AR50_CHANNEL_INDICES = np.array(
    [CHANNEL_INDEX[name] for name in AR50_CHANNELS], dtype=np.int64
)

ARTYPE_TO_CHANNEL = {
    10: 'city',
    20: 'agriculture',
    50: 'other_vegetation',
    60: 'marsh',
    70: 'glacier',
    99: 'unclassified',
}
ARTYPE_WATER_CODES = {81, 82}
ARTYPE_IGNORE_CODES = {30}


dir_path = os.path.join('/home/mariulie/data/raw', scene_name)

# HYPSO-1 Capture
h1_l1a_nc_file = os.path.join(dir_path, f'{scene_name}-l1a.nc')
# h1_points_file = os.path.join(dir_path, 'sift-bin.points')
h1_points_file = os.path.join(dir_path, 'gcp.points')
h1_lats_file = os.path.join(dir_path, 'processing-temp/latitudes_indirectgeoref.dat')
h1_lons_file = os.path.join(dir_path, 'processing-temp/longitudes_indirectgeoref.dat')


jon_path = os.path.join(dir_path, 'processing-temp/jon-cnn.labels')
fallback_path = os.path.join(dir_path, 'processing-temp/sea-land-cloud.labels')

if os.path.exists(jon_path):
    labels_file = jon_path
else:
    labels_file = fallback_path

satobj_h1 = Hypso1(path=h1_l1a_nc_file, verbose=True)

satobj_h1.generate_l1b_cube() # TOA radiance
satobj_h1.generate_l1c_cube() # TOA radiance + direct georeferencing
satobj_h1.generate_l1d_cube() # TOA reflectance


try:

    with open(h1_lats_file, mode='rb') as file:
        file_content = file.read()
    lats = np.frombuffer(file_content, dtype=np.float32)
    lats = lats.reshape(satobj_h1.spatial_dimensions)

    with open(h1_lons_file, mode='rb') as file:
        file_content = file.read()
    lons = np.frombuffer(file_content, dtype=np.float32)
    lons = lons.reshape(satobj_h1.spatial_dimensions)

    satobj_h1.run_indirect_georeferencing(latitudes=lats, longitudes=lons)


except Exception as ex:
    print(ex)
    print('Indirect georeferencing has failed. Defaulting to indirect georeferencing using points file.')
    satobj_h1.run_indirect_georeferencing(points_file_path=h1_points_file, flip=False)


cloud_mask_cnn = decode_jon_cnn_cloud_mask(file_path=labels_file, spatial_dimensions=satobj_h1.spatial_dimensions)

# satobj_h1.land_mask = water_mask # using land_mask attribute as water_mask
# satobj_h1.cloud_mask = cloud_mask

l1d_cube = satobj_h1.l1d_cube

MASKS_HYPSO = {
    'wat_band1': 10,       # adjust as needed
    'wat_band2': 70,
    'wat_b1_max': 0.4,    # assuming normalized reflectance (0–1)
    'wat_rat_max': 0.4,
    'clsn_band': 90,
    'clsn_min': 0.14     # again assuming reflectance
}

cube_np = l1d_cube.values

band1 = cube_np[:, :, MASKS_HYPSO['wat_band1']]
band2 = cube_np[:, :, MASKS_HYPSO['wat_band2']]
cloud_band = cube_np[:, :, MASKS_HYPSO['clsn_band']]


cloud_mask_1 = (
    (cloud_band > MASKS_HYPSO['clsn_min']) &
    ~np.isnan(cloud_band)
)


cloud_mask = cloud_mask_cnn | cloud_mask_1

swath_def = generate_hypso_swath_def(satobj_h1, use_indirect_georef=True)
swath_lats = satobj_h1.latitudes_indirect
swath_lons = satobj_h1.longitudes_indirect


TREE_OVERLAP_SUPERSAMPLE = max(1, int(args.tree_supersample))


def _build_nodata_mask(data, nodata_value):
    if nodata_value is None:
        return np.zeros(data.shape, dtype=bool)
    try:
        if np.isnan(nodata_value):
            return np.isnan(data)
    except TypeError:
        pass
    return data == nodata_value


def tree_soft_labels_from_polygon(class_src, crown_src, poly_src_crs, nodata=None, crown_nodata=None):
    """Return the per-cell area fraction of spruce/pine/deciduous crown that a swath cell overlaps in the SR16 rasters."""
    counts = np.zeros(len(TARGET_CHANNELS), dtype=np.float32)

    full_cell_area = poly_src_crs.area
    if full_cell_area <= 0.0:
        return counts

    minx, miny, maxx, maxy = poly_src_crs.bounds

    try:
        window = from_bounds(minx, miny, maxx, maxy, class_src.transform)
    except Exception:
        return counts

    window = window.round_offsets().round_lengths()
    if window.width <= 0 or window.height <= 0:
        return counts

    # Clip to the raster so reads stay aligned with the rasterization transform.
    raster_window = Window(0, 0, class_src.width, class_src.height)
    try:
        window = window.intersection(raster_window)
    except WindowError:
        return counts
    if window.width <= 0 or window.height <= 0:
        return counts

    class_data = class_src.read(1, window=window)
    crown_data = crown_src.read(1, window=window)
    if class_data.size == 0:
        return counts

    window_transform = class_src.window_transform(window)

    raster_bounds_poly = box(*class_src.bounds)
    poly_clipped = poly_src_crs.intersection(raster_bounds_poly)
    if poly_clipped.is_empty:
        return counts

    rows, cols = class_data.shape

    supersample = TREE_OVERLAP_SUPERSAMPLE
    highres_transform = window_transform * Affine.scale(1.0 / supersample, 1.0 / supersample)

    coverage_hr = rio_features.rasterize(
        [(mapping(poly_clipped), 1)],
        out_shape=(rows * supersample, cols * supersample),
        transform=highres_transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    )

    if coverage_hr.size == 0 or not np.any(coverage_hr):
        return counts

    coverage = coverage_hr.reshape(rows, supersample, cols, supersample).mean(axis=(1, 3)).astype(np.float32)
    if not np.any(coverage):
        return counts

    pixel_area = abs(class_src.transform.a * class_src.transform.e)

    nodata_mask = _build_nodata_mask(class_data, nodata)
    valid_coverage = np.where(nodata_mask, 0.0, coverage)
    if not np.any(valid_coverage):
        return counts

    crown_frac = crown_data.astype(np.float32, copy=False)
    crown_frac = np.where(np.isnan(crown_frac), 0.0, crown_frac)
    crown_nodata_mask = _build_nodata_mask(crown_data, crown_nodata)
    crown_frac = np.where(crown_nodata_mask, 0.0, crown_frac)
    # SRRKRONEDEK is an integer percentage; guard against files already in [0, 1].
    crown_frac = np.where(crown_frac > 1.0, crown_frac / 100.0, crown_frac)
    crown_frac = np.clip(crown_frac, 0.0, 1.0)

    is_spruce = class_data == 1
    is_pine = class_data == 2
    is_deciduous = class_data == 3

    weighted = valid_coverage * crown_frac * (pixel_area / full_cell_area)

    if np.any(is_spruce):
        counts[CHANNEL_INDEX['spruce']] = float(weighted[is_spruce].sum())
    if np.any(is_pine):
        counts[CHANNEL_INDEX['pine']] = float(weighted[is_pine].sum())
    if np.any(is_deciduous):
        counts[CHANNEL_INDEX['deciduous']] = float(weighted[is_deciduous].sum())

    return counts


def ar50_soft_labels_from_polygon(
    ar50_features,
    poly_ar50_crs,
    ar50_spatial_index=None,
    ar50_geom_id_to_idx=None,
):
    """Return area-weighted fractions for the AR50 land-cover channels overlapping a swath cell (tree channels untouched)."""
    counts = np.zeros(len(TARGET_CHANNELS), dtype=np.float32)

    if poly_ar50_crs.is_empty:
        return counts

    poly_area = poly_ar50_crs.area
    if poly_area <= 0.0:
        return counts

    candidate_indices = range(len(ar50_features))
    if ar50_spatial_index is not None:
        raw_candidates = ar50_spatial_index.query(poly_ar50_crs)
        if len(raw_candidates) == 0:
            return counts

        first = raw_candidates[0]
        if isinstance(first, (int, np.integer)):
            candidate_indices = raw_candidates
        else:
            candidate_indices = []
            for geom in raw_candidates:
                idx = ar50_geom_id_to_idx.get(id(geom)) if ar50_geom_id_to_idx is not None else None
                if idx is not None:
                    candidate_indices.append(idx)
            if not candidate_indices:
                return counts

    for feat_idx in candidate_indices:
        feat_poly, artype_code = ar50_features[int(feat_idx)]
        if feat_poly.is_empty or not poly_ar50_crs.intersects(feat_poly):
            continue

        overlap_area = poly_ar50_crs.intersection(feat_poly).area
        if overlap_area <= 0.0:
            continue

        contrib = float(overlap_area / poly_area)

        if artype_code in ARTYPE_IGNORE_CODES:
            continue

        if artype_code in ARTYPE_WATER_CODES:
            counts[CHANNEL_INDEX['water']] += contrib
            continue

        channel_name = ARTYPE_TO_CHANNEL.get(artype_code)
        if channel_name is not None:
            counts[CHANNEL_INDEX[channel_name]] += contrib

    return counts


def compute_cell_corners(lat2d, lon2d):
    """Approximate each swath pixel's polygon corners from neighbouring center coordinates, returning shape (H, W, 4, 2) of (lon, lat)."""
    H, W = lat2d.shape

    lat_pad = np.pad(lat2d, ((1, 1), (1, 1)), mode='edge')
    lon_pad = np.pad(lon2d, ((1, 1), (1, 1)), mode='edge')

    corners = np.zeros((H, W, 4, 2), dtype=np.float64)

    for i in range(H):
        for j in range(W):
            ip, jp = i + 1, j + 1

            c00 = np.array([lon_pad[ip, jp],     lat_pad[ip, jp]])
            c_up = np.array([lon_pad[ip - 1, jp], lat_pad[ip - 1, jp]])
            c_dn = np.array([lon_pad[ip + 1, jp], lat_pad[ip + 1, jp]])
            c_lt = np.array([lon_pad[ip, jp - 1], lat_pad[ip, jp - 1]])
            c_rt = np.array([lon_pad[ip, jp + 1], lat_pad[ip, jp + 1]])

            c_ul = np.array([lon_pad[ip - 1, jp - 1], lat_pad[ip - 1, jp - 1]])
            c_ur = np.array([lon_pad[ip - 1, jp + 1], lat_pad[ip - 1, jp + 1]])
            c_dl = np.array([lon_pad[ip + 1, jp - 1], lat_pad[ip + 1, jp - 1]])
            c_dr = np.array([lon_pad[ip + 1, jp + 1], lat_pad[ip + 1, jp + 1]])

            top_left     = (c00 + c_up + c_lt + c_ul) / 4.0
            top_right    = (c00 + c_up + c_rt + c_ur) / 4.0
            bottom_right = (c00 + c_dn + c_rt + c_dr) / 4.0
            bottom_left  = (c00 + c_dn + c_lt + c_dl) / 4.0

            corners[i, j, 0] = top_left
            corners[i, j, 1] = top_right
            corners[i, j, 2] = bottom_right
            corners[i, j, 3] = bottom_left

    return corners


# Precompute coarse-pixel polygons in WGS84.
cell_corners = compute_cell_corners(swath_lats, swath_lons)

H, W = swath_lats.shape
cloud_pixels = cloud_mask
masked_pixels = cloud_pixels
valid_pixels = ~masked_pixels

fraction_targets = np.zeros((H, W, len(TARGET_CHANNELS)), dtype=np.float32)

# Cloud takes precedence over every other channel.
fraction_targets[cloud_pixels, CHANNEL_INDEX['cloud']] = 1.0

valid_rows, valid_cols = np.where(valid_pixels)
valid_cells_wgs84 = []
for r, c in zip(valid_rows.tolist(), valid_cols.tolist()):
    poly_wgs84 = Polygon(cell_corners[r, c])
    if not poly_wgs84.is_valid:
        poly_wgs84 = poly_wgs84.buffer(0)
    if poly_wgs84.is_empty:
        continue
    valid_cells_wgs84.append((r, c, poly_wgs84))

if args.max_cells > 0 and len(valid_cells_wgs84) > args.max_cells:
    valid_cells_wgs84 = valid_cells_wgs84[: args.max_cells]
    print(f"Benchmark mode enabled: processing first {len(valid_cells_wgs84)} valid cells.")

print(f"Prepared {len(valid_cells_wgs84)} valid non-cloud cells for label sampling.")

total_start = time.perf_counter()
sr16_time = 0.0
ar50_time = 0.0

for i, raster_pair in enumerate(sr16_raster_pairs):
    sr16_pair_start = time.perf_counter()
    class_tif_path = raster_pair['class']
    crown_tif_path = raster_pair['crown']

    print(f"Sampling class fractions from {class_tif_path} with crown coverage {crown_tif_path}...")

    with rasterio.open(class_tif_path) as class_src, rasterio.open(crown_tif_path) as crown_src:
        if class_src.crs != crown_src.crs:
            raise ValueError("SRRTRESLAG.tif and SRRKRONEDEK.tif must use the same CRS.")
        if class_src.transform != crown_src.transform:
            raise ValueError("SRRTRESLAG.tif and SRRKRONEDEK.tif must be grid-aligned (same transform).")
        if class_src.width != crown_src.width or class_src.height != crown_src.height:
            raise ValueError("SRRTRESLAG.tif and SRRKRONEDEK.tif must have the same dimensions.")

        file_crs = class_src.crs
        nodata = class_src.nodata
        crown_nodata = crown_src.nodata

        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", file_crs, always_xy=True
        )

        def project_xy(x, y, z=None):
            return transformer.transform(x, y)

        projected_cells = []
        for r, c, poly_wgs84 in valid_cells_wgs84:
            poly_src = shapely_transform(project_xy, poly_wgs84)
            if not poly_src.is_valid:
                poly_src = poly_src.buffer(0)
            if poly_src.is_empty:
                continue
            projected_cells.append((r, c, poly_src))

        total_cells = len(projected_cells)
        for idx, (r, c, poly_src) in enumerate(projected_cells, start=1):
            if idx % 500 == 0 or idx == total_cells:
                print(f"SR16 pair {i + 1}/{len(sr16_raster_pairs)}: {idx}/{total_cells} cells", end="\r")

            counts = tree_soft_labels_from_polygon(
                class_src,
                crown_src,
                poly_src,
                nodata=nodata,
                crown_nodata=crown_nodata,
            ).astype(np.float32)

            fraction_targets[r, c] += counts

        print()

    sr16_elapsed = time.perf_counter() - sr16_pair_start
    sr16_time += sr16_elapsed
    print(f"SR16 pair {i + 1} done in {sr16_elapsed:.2f}s")

print(f"Sampling AR50 artype fractions from {ar50_gdb_path} ({ar50_layer})...")

with fiona.open(ar50_gdb_path, layer=ar50_layer) as ar50_src:
    ar50_start = time.perf_counter()
    ar50_crs = ar50_src.crs_wkt if ar50_src.crs_wkt else ar50_src.crs

    transformer_ar50 = pyproj.Transformer.from_crs(
        "EPSG:4326", ar50_crs, always_xy=True
    )

    def project_xy_ar50(x, y, z=None):
        return transformer_ar50.transform(x, y)

    projected_cells_ar50 = []
    scene_minx = np.inf
    scene_miny = np.inf
    scene_maxx = -np.inf
    scene_maxy = -np.inf

    for r, c, poly_wgs84 in valid_cells_wgs84:
        poly_ar50 = shapely_transform(project_xy_ar50, poly_wgs84)
        if not poly_ar50.is_valid:
            poly_ar50 = poly_ar50.buffer(0)
        if poly_ar50.is_empty:
            continue

        projected_cells_ar50.append((r, c, poly_ar50))
        minx, miny, maxx, maxy = poly_ar50.bounds
        scene_minx = min(scene_minx, minx)
        scene_miny = min(scene_miny, miny)
        scene_maxx = max(scene_maxx, maxx)
        scene_maxy = max(scene_maxy, maxy)

    ar50_features = []
    if projected_cells_ar50:
        for feat in ar50_src.filter(bbox=(scene_minx, scene_miny, scene_maxx, scene_maxy)):
            geom = feat.get('geometry')
            if geom is None:
                continue

            feat_poly = shape(geom)
            if not feat_poly.is_valid:
                feat_poly = feat_poly.buffer(0)
            if feat_poly.is_empty:
                continue

            artype_val = feat.get('properties', {}).get('artype')
            try:
                artype_code = int(artype_val)
            except (TypeError, ValueError):
                continue

            ar50_features.append((feat_poly, artype_code))

    print(f"Loaded {len(ar50_features)} AR50 features from scene bbox.")

    ar50_spatial_index = None
    ar50_geom_id_to_idx = None
    if ar50_features:
        ar50_polys = [feat_poly for feat_poly, _ in ar50_features]
        ar50_spatial_index = STRtree(ar50_polys)
        ar50_geom_id_to_idx = {id(geom): idx for idx, geom in enumerate(ar50_polys)}

    total_ar50_cells = len(projected_cells_ar50)
    for idx, (r, c, poly_ar50) in enumerate(projected_cells_ar50, start=1):
        if idx % 500 == 0 or idx == total_ar50_cells:
            print(f"AR50: {idx}/{total_ar50_cells} cells", end="\r")

        ar50_counts = ar50_soft_labels_from_polygon(
            ar50_features,
            poly_ar50,
            ar50_spatial_index=ar50_spatial_index,
            ar50_geom_id_to_idx=ar50_geom_id_to_idx,
        ).astype(np.float32)
        fraction_targets[r, c] += ar50_counts

    print()
    ar50_time = time.perf_counter() - ar50_start

# Renormalize AR50 channels per non-cloud pixel to fill the (1 - tree_sum) mass
# so each label vector sums to 1; tree channels are never rescaled.
non_cloud_mask = ~cloud_pixels
if np.any(non_cloud_mask):
    np.clip(fraction_targets[..., :3], 0.0, 1.0, out=fraction_targets[..., :3])
    tree_sum = fraction_targets[..., :3].sum(axis=-1)
    tree_sum = np.clip(tree_sum, 0.0, 1.0)

    remaining = np.where(non_cloud_mask, 1.0 - tree_sum, 0.0).astype(np.float32)
    ar50_block = fraction_targets[..., AR50_CHANNEL_INDICES]
    ar50_sum = ar50_block.sum(axis=-1)

    has_ar50 = non_cloud_mask & (ar50_sum > 1e-12)
    if np.any(has_ar50):
        scale = np.zeros_like(ar50_sum)
        scale[has_ar50] = remaining[has_ar50] / ar50_sum[has_ar50]
        ar50_block *= scale[..., None]

    # Pixels with no AR50 coverage get their residual mass parked in 'unclassified'.
    no_ar50 = non_cloud_mask & ~has_ar50
    if np.any(no_ar50):
        ar50_block[no_ar50] = 0.0
        unclassified_local = AR50_CHANNELS.index('unclassified')
        ar50_block[no_ar50, unclassified_local] = remaining[no_ar50]

    fraction_targets[..., AR50_CHANNEL_INDICES] = ar50_block

total_elapsed = time.perf_counter() - total_start
print(
    f"Timing summary: total={total_elapsed:.2f}s, SR16={sr16_time:.2f}s, AR50={ar50_time:.2f}s, "
    f"supersample={TREE_OVERLAP_SUPERSAMPLE}, cells={len(valid_cells_wgs84)}"
)

print("Finished combining all SR16 maps!")

os.makedirs("/home/mariulie/data_soft/labels_fixed", exist_ok=True)

output_path = f"/home/mariulie/data_soft/labels_fixed/{scene_name}_labels.npy"
np.save(output_path, fraction_targets.astype(np.float32))
print(f"Saved label mask to: {output_path}")

np.save("/home/mariulie/data_soft/labels_fixed/channel_names.npy", np.array(TARGET_CHANNELS, dtype=object))
print("Saved channel names to: /home/mariulie/data_soft/labels_fixed/channel_names.npy")

cube = l1d_cube.values
os.makedirs("/home/mariulie/data_soft/cube_fixed", exist_ok=True)
np.save(f"/home/mariulie/data_soft/cube_fixed/{scene_name}_l1d_cube.npy", cube)


import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# Collapse soft labels to a single class per pixel for visualization.
display_labels = np.argmax(fraction_targets, axis=-1)

colors = [
    (0/255,   112/255, 192/255, 1.0),  # 0: spruce
    (255/255, 192/255, 0/255,   1.0),  # 1: pine
    (192/255, 0/255,   0/255,   1.0),  # 2: deciduous
    (30/255,  144/255, 255/255, 1.0),  # 3: water (AR50 81/82)
    (245/255, 245/255, 245/255, 1.0),  # 4: cloud
    (100/255, 100/255, 100/255, 1.0),  # 5: city
    (153/255, 102/255, 51/255,  1.0),  # 6: agriculture
    (34/255,  139/255, 34/255,  1.0),  # 7: other vegetation
    (107/255, 142/255, 35/255,  1.0),  # 8: marsh
    (176/255, 224/255, 230/255, 1.0),  # 9: glacier
    (0/255,   0/255,   0/255,   1.0),  # 10: unclassified
]

cmap = ListedColormap(colors)
norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, cmap.N)

plt.figure(figsize=(10, 8))
plt.imshow(display_labels[:, ::3], interpolation='nearest', cmap=cmap, norm=norm)
plt.title("Final Forest Labeling")
plt.axis("off")

os.makedirs("/home/mariulie/Vision-Transformers-for-classification-of-HSI/fraction_label_visualizations", exist_ok=True)
plot_path = f"/home/mariulie/Vision-Transformers-for-classification-of-HSI/fraction_label_visualizations/{scene_name}_visualization.png"
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Saved visualization to: {plot_path}")

plt.show()
plt.close()

os.makedirs("/home/mariulie/data_soft/display_labels", exist_ok=True)
np.save(f"/home/mariulie/data_soft/display_labels/{scene_name}_display_labels.npy", display_labels.astype(np.uint8))