"""Additive, adaptive densification of the LiDAR seed with RoMa v2 dense matching (Spirula `dense`).

Spirula's `dense` command matches the registered images of a COLMAP dataset with RoMa v2 at fixed poses
and writes dense/roma.ply. Run on the 3DGS export, whose poses are the metric SLAM + rig ones, its points
are already in the LiDAR frame. They never replace the LiDAR cloud (the fused cloud becomes the
dataset's seed, sparse/0/points3D.*; the LiDAR-only seed is kept beside it):

* additive: every LiDAR point is kept; RoMa points are only appended;
* adaptive: a RoMa point is added only where the LiDAR is locally sparser than it, i.e. its nearest LiDAR
  point is farther than `gap_factor` x the LiDAR's own spacing there (never less than `min_gap_m`), so
  scanned walls get nothing and gaps, thin parts and far surfaces get filled;
* bounded: nothing farther than `max_gap_m` from any LiDAR point (no floaters in empty space), and the
  additions are thinned to `voxel_m` so they do not outweigh the scan.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

_PLY_TYPES = {'char': 'i1', 'uchar': 'u1', 'int8': 'i1', 'uint8': 'u1', 'short': '<i2', 'ushort': '<u2',
              'int16': '<i2', 'uint16': '<u2', 'int': '<i4', 'uint': '<u4', 'int32': '<i4', 'uint32': '<u4',
              'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8'}


def read_ply(path):
    """(xyz float64 (N,3), rgb uint8 (N,3) or None) of a binary little-endian PLY vertex element."""
    data = Path(path).read_bytes()
    end = data.index(b'end_header') + len(b'end_header')
    end += 2 if data[end:end + 2] == b'\r\n' else 1
    header = data[:end].decode('ascii', 'replace').splitlines()
    if not any(line.startswith('format binary_little_endian') for line in header):
        raise ValueError(f'{path}: only binary little-endian PLY is supported')
    count, fields, in_vertex = 0, [], False
    for line in header:
        words = line.split()
        if words[:1] == ['element']:
            in_vertex = words[1] == 'vertex'
            if in_vertex:
                count = int(words[2])
        elif words[:1] == ['property'] and in_vertex:
            if words[1] == 'list':
                raise ValueError(f'{path}: list properties in the vertex element are not supported')
            fields.append((words[2], _PLY_TYPES[words[1]]))
    vertices = np.frombuffer(data, dtype=np.dtype(fields), count=count, offset=end)
    xyz = np.column_stack([vertices[a] for a in ('x', 'y', 'z')]).astype(np.float64)
    names = vertices.dtype.names
    channels = next((c for c in (('red', 'green', 'blue'), ('r', 'g', 'b')) if all(n in names for n in c)), None)
    rgb = np.column_stack([vertices[c] for c in channels]).astype(np.uint8) if channels else None
    return xyz, rgb


def write_ply(path, xyz, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    for i, a in enumerate('xyz'):
        arr[a] = xyz[:, i]
    for i, a in enumerate('rgb'):
        arr[a] = rgb[:, i]
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(xyz)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode('ascii')
    with open(path, 'wb') as handle:
        handle.write(header)
        handle.write(arr.tobytes())
    return path


def _voxel_thin(xyz, size):
    keys = np.floor(xyz / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def additive_fusion(lidar_xyz, dense_xyz, *, gap_factor=1.05, min_gap_m=0.012, max_gap_m=0.50,
                    voxel_m=0.01, spacing_k=4, query_voxel_m=0.01, plane_radius_m=0.45, plane_tol_m=0.025,
                    plane_min_points=16, planarity_ratio=0.08, non_planar_max_gap_m=0.15):
    """Indices of the dense points to append to the LiDAR cloud, and a report.

    A candidate must lie in a LiDAR gap AND stay geometrically anchored to the scan:
    - On planar LiDAR neighborhoods (walls, floors), within `plane_tol_m` of the local SVD plane
      (blocking loose floating shells in front of walls while filling real gaps up to `max_gap_m`).
    - On non-planar LiDAR neighborhoods (vehicles, trees, curbs), within `non_planar_max_gap_m` of
      the nearest LiDAR points (filling curved/3D gaps without admitting sky or distant floaters).
    """
    from scipy.spatial import cKDTree
    if len(lidar_xyz) == 0 or len(dense_xyz) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, {'dense_points': int(len(dense_xyz)), 'lidar_points': int(len(lidar_xyz)),
                       'lidar_query_points': 0, 'within_max_gap': 0, 'in_lidar_gaps': 0,
                       'with_local_plane': 0, 'on_lidar_surface': 0, 'planar_added': 0,
                       'non_planar_added': 0, 'added': 0, 'plane_distance_median_m': None,
                       'lidar_spacing_median_m': None}

    lidar = lidar_xyz[_voxel_thin(lidar_xyz, query_voxel_m)] if query_voxel_m else lidar_xyz
    tree = cKDTree(lidar)
    k_sp = min(spacing_k + 1, len(lidar))
    spacing = tree.query(lidar, k=k_sp, workers=-1)[0][:, -1] if k_sp >= 2 else np.full(len(lidar), min_gap_m)
    gap, nearest = tree.query(dense_xyz, k=1, distance_upper_bound=max_gap_m, workers=-1)
    near = np.isfinite(gap)
    threshold = np.full(len(dense_xyz), np.inf)
    threshold[near] = np.maximum(min_gap_m, gap_factor * spacing[nearest[near]])
    in_gap = np.flatnonzero(near & (gap > threshold))

    plane_distance = np.full(len(in_gap), np.inf, dtype=np.float64)
    is_flat = np.zeros(len(in_gap), dtype=bool)
    has_nb = np.zeros(len(in_gap), dtype=bool)
    k_plane = min(int(plane_min_points), len(lidar))
    if len(in_gap) and k_plane >= 3:
        cand_pts = dense_xyz[in_gap]
        d_k, idx_k = tree.query(cand_pts, k=k_plane, distance_upper_bound=plane_radius_m, workers=-1)
        has_nb = np.isfinite(d_k).all(axis=1)
        valid_idx = np.flatnonzero(has_nb)
        for start in range(0, len(valid_idx), 100_000):
            sl = valid_idx[start:start + 100_000]
            nb = lidar[idx_k[sl]]
            centre = nb.mean(axis=1)
            q = nb - centre[:, None]
            cov = np.einsum('nki,nkj->nij', q, q) / q.shape[1]
            evals, evecs = np.linalg.eigh(cov)
            is_flat[sl] = evals[:, 0] < planarity_ratio * np.maximum(evals[:, 1], 1e-12)
            plane_distance[sl] = np.abs(((cand_pts[sl] - centre) * evecs[:, :, 0]).sum(axis=1))

    ok_flat = is_flat & (plane_distance <= plane_tol_m)
    ok_nonflat = has_nb & (~is_flat) & (gap[in_gap] <= non_planar_max_gap_m)
    candidates = in_gap[ok_flat | ok_nonflat]
    if len(candidates):
        thin_idx = _voxel_thin(dense_xyz[candidates], voxel_m)
        keep = candidates[thin_idx]
        flat_kept = ok_flat[ok_flat | ok_nonflat][thin_idx]
        planar_added = int(flat_kept.sum())
        non_planar_added = int(len(keep) - planar_added)
    else:
        keep = candidates
        planar_added = 0
        non_planar_added = 0
    finite = np.isfinite(plane_distance)
    report = {'dense_points': int(len(dense_xyz)), 'lidar_points': int(len(lidar_xyz)),
              'lidar_query_points': int(len(lidar)), 'within_max_gap': int(near.sum()),
              'in_lidar_gaps': int(len(in_gap)), 'with_local_plane': int(finite.sum()),
              'on_lidar_surface': int(len(candidates)),
              'planar_added': planar_added, 'non_planar_added': non_planar_added,
              'added': int(len(keep)),
              'plane_distance_median_m': float(np.median(plane_distance[finite])) if finite.any() else None,
              'lidar_spacing_median_m': float(np.median(spacing)),
              'parameters': {'gap_factor': gap_factor, 'min_gap_m': min_gap_m, 'max_gap_m': max_gap_m,
                             'voxel_m': voxel_m, 'spacing_k': spacing_k, 'query_voxel_m': query_voxel_m,
                             'plane_radius_m': plane_radius_m, 'plane_tol_m': plane_tol_m,
                             'plane_min_points': plane_min_points, 'planarity_ratio': planarity_ratio,
                             'non_planar_max_gap_m': non_planar_max_gap_m}}
    return keep, report


def run_roma_dense(colmap_dir, spirula_bin, preset='balanced', log=print):
    """Run `spirula dense` on a COLMAP dataset (images/, masks/, sparse/0) and return dense/roma.ply."""
    from raven_app.subprocess_utils import run_hidden_stream
    colmap_dir = Path(colmap_dir)
    cmd = [str(spirula_bin), 'dense', str(colmap_dir), '--preset', preset]
    log(f"[*] RoMa v2 dense matching: {' '.join(cmd)}")
    t0 = time.time()
    code = run_hidden_stream(cmd)
    output = colmap_dir / 'dense' / 'roma.ply'
    if code != 0 or not output.is_file():
        raise RuntimeError(f'Spirula dense exited with code {code}' + ('' if output.is_file() else '; no dense/roma.ply'))
    log(f'[+] RoMa v2 dense cloud in {time.time() - t0:.0f} s: {output}')
    return output


LIDAR_ONLY = 'points3D_lidar_only'


def densify_colmap_export(colmap_dir, spirula_bin, preset='balanced', log=print, **fusion):
    """RoMa v2 on the 3DGS export, then additive fusion into the dataset's own seed.

    sparse/0/points3D.{ply,bin,txt} become LiDAR + RoMa additions, so any trainer that starts from the
    dataset's points gets the fused cloud. The LiDAR-only seed is kept as points3D_lidar_only.* and is
    the fusion source on a rerun. Spirula's run moves from dense/ to densify/roma_run/: Spirula would
    otherwise pick its dense/roma.ply (RoMa alone, 49 k points on CASA 374) over the 30 M point seed.
    densify/ also holds roma_additions.ply (only what was added) and additive_fusion.json.
    """
    from raven_app.workflow import write_colmap_points3d
    colmap_dir = Path(colmap_dir)
    sparse, out = colmap_dir / 'sparse' / '0', colmap_dir / 'densify'
    roma = next((p for p in (out / 'roma_run' / 'roma.ply', colmap_dir / 'dense' / 'roma.ply') if p.is_file()), None)
    if roma is None:
        roma = run_roma_dense(colmap_dir, spirula_bin, preset, log)
    if roma.parent == colmap_dir / 'dense':
        out.mkdir(parents=True, exist_ok=True)
        (colmap_dir / 'dense').rename(out / 'roma_run')
        roma = out / 'roma_run' / 'roma.ply'
    lidar_only = sparse / f'{LIDAR_ONLY}.ply'
    if not lidar_only.is_file():
        for suffix in ('.ply', '.bin', '.txt'):
            if (sparse / f'points3D{suffix}').is_file():
                (sparse / f'points3D{suffix}').rename(sparse / f'{LIDAR_ONLY}{suffix}')
    lidar_xyz, lidar_rgb = read_ply(lidar_only)
    dense_xyz, dense_rgb = read_ply(roma)
    if dense_rgb is None:
        raise ValueError(f'{roma} has no colours')
    t0 = time.time()
    keep, report = additive_fusion(lidar_xyz, dense_xyz, **fusion)
    write_ply(out / 'roma_additions.ply', dense_xyz[keep], dense_rgb[keep])
    write_colmap_points3d(sparse, np.vstack([lidar_xyz, dense_xyz[keep]]), np.vstack([lidar_rgb, dense_rgb[keep]]))
    for suffix in ('.ply', '.bin', '.txt'):
        src_p = sparse / f'points3D{suffix}'
        dst_p = colmap_dir / 'sparse' / f'points3D{suffix}'
        if src_p.is_file() and dst_p.exists():
            dst_p.unlink()
            try:
                os.link(src_p, dst_p)
            except OSError:
                pass
    root_ply = colmap_dir / 'points3D.ply'
    if (sparse / 'points3D.ply').is_file() and root_ply.exists():
        root_ply.unlink()
        try:
            os.link(sparse / 'points3D.ply', root_ply)
        except OSError:
            pass
    report.update(roma=str(roma), lidar_seed=str(lidar_only), fused_seed=str(sparse / 'points3D.ply'),
                  seconds=round(time.time() - t0, 1))
    (out / 'additive_fusion.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(f"[+] Additive densification: +{report['added']:,} RoMa points in LiDAR gaps "
        f"({report['dense_points']:,} dense, {report['within_max_gap']:,} near the scan); "
        f"seed is now {len(lidar_xyz) + report['added']:,} points in sparse/0")
    return report
