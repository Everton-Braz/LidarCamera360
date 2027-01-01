"""Export a LidarCamera360 COLMAP dataset tailored for LichtFeld Studio (--profile lidar).

LichtFeld Studio v0.5.5+ natively supports:
- ``THIN_PRISM_FISHEYE`` / ``OPENCV_FISHEYE`` / ``PINHOLE`` models with CUDA ``--undistort``
- Coupled dual-fisheye rig pose refinement when paired images end in ``_lens1`` / ``_lens2``
- GPU LiDAR surfel priors, flat normal-aligned surfel init (``--flat-init``), and
  LiDAR Solid Field / freespace carving when ``sparse/0/points3D.ply`` contains
  100% LiDAR-only points with camera-oriented surface normals (``nx, ny, nz``)
- Optional Zone-B far-field visual landmarks sidecar ``sparse/0/points3D_visual.ply``
  kept separate from the LiDAR buffers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import uuid

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from raven_app import openmvs_dense as od
from raven_app.cloud_io import load_cloud
from raven_app.project import _link_or_copy, _write_colmap_points3d_bin
from raven_app.workflow import _sync_colmap_text_binary


DEFAULT_MAX_LIDAR_POINTS = 2_000_000
DEFAULT_MAX_VISUAL_POINTS = 500_000
DEFAULT_KNN = 12
DEFAULT_VISUAL_EXCLUSION_VOXEL_M = 0.25

# Maps LiDAR +Z up / +Y forward world coordinates -> COLMAP -Y up (+Y down)
# so LichtFeld Studio opens scenes upright at its default X=180 visualizer transform.
R_Z_UP_TO_COLMAP_Y_DOWN = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)


def map_lichtfeld_image_name(
    orig_name: str,
    dual_cam_prefixes: tuple[str, str] = ('cam0', 'cam1'),
) -> tuple[str, bool]:
    """Map ``cam0/...`` -> ``..._lens1.<ext>`` and ``cam1/...`` -> ``..._lens2.<ext>``.

    Returns ``(mapped_relative_name, is_rig_lens)``.
    """
    norm = orig_name.replace('\\', '/').strip('/')
    posix = PurePosixPath(norm)
    parts = posix.parts
    if len(parts) >= 2:
        first_lower = parts[0].lower()
        rest = PurePosixPath(*parts[1:])
        if first_lower in (dual_cam_prefixes[0].lower(), 'front'):
            stem = rest.with_name(f'{rest.stem}_lens1{rest.suffix}')
            return stem.as_posix(), True
        if first_lower in (dual_cam_prefixes[1].lower(), 'back'):
            stem = rest.with_name(f'{rest.stem}_lens2{rest.suffix}')
            return stem.as_posix(), True
        return '_'.join(parts), False
    return posix.as_posix(), False


def _voxel_keys(ijk: np.ndarray) -> np.ndarray:
    """Return 1D hashable keys for integer 3D grid coordinates (N, 3)."""
    shifted = ijk - ijk.min(axis=0)
    max_coord = int(shifted.max()) if shifted.size else 0
    if max_coord < (1 << 20):
        return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
    return np.ascontiguousarray(shifted, dtype=np.int64).view(
        [('x', '<i8'), ('y', '<i8'), ('z', '<i8')]
    ).ravel()


def _downsample_at_voxel(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average points and colors inside each ``voxel_size`` meter cube."""
    pmin = points.min(axis=0)
    ijk = np.floor((points - pmin) / float(voxel_size)).astype(np.int64)
    keys = _voxel_keys(ijk)
    _, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    inv_counts = 1.0 / np.maximum(counts, 1.0)
    out_pts = np.column_stack([
        np.bincount(inverse, weights=points[:, axis]) * inv_counts for axis in range(3)
    ])
    out_cols = np.column_stack([
        np.bincount(inverse, weights=colors[:, axis]) * inv_counts for axis in range(3)
    ]).astype(np.float32)
    return np.ascontiguousarray(out_pts), np.ascontiguousarray(np.clip(out_cols, 0.0, 1.0))


def voxel_downsample_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    voxel_size: float | None = None,
    max_points: int = DEFAULT_MAX_LIDAR_POINTS,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Spatially downsample a point cloud to respect ``voxel_size`` and/or ``max_points``.

    Returns ``(points_f64, colors_f32, effective_voxel_size)``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError('points and colors length mismatch')
    if len(pts) == 0:
        return pts, cols, None

    if voxel_size is not None and voxel_size > 0:
        out_pts, out_cols = _downsample_at_voxel(pts, cols, float(voxel_size))
        eff_voxel = float(voxel_size)
        if max_points > 0 and len(out_pts) > max_points:
            out_pts, out_cols, eff_voxel = voxel_downsample_cloud(
                out_pts, out_cols, voxel_size=None, max_points=max_points
            )
            eff_voxel = max(float(voxel_size), eff_voxel or float(voxel_size))
        return out_pts, out_cols, eff_voxel

    if max_points <= 0 or len(pts) <= max_points:
        return np.ascontiguousarray(pts), np.ascontiguousarray(cols), None

    extent = np.maximum(np.ptp(pts, axis=0), 1e-3)
    area_proxy = float(np.sort(extent)[1] * np.sort(extent)[2])
    v_guess = max(0.005, float(np.sqrt(area_proxy / max_points) * 0.8))

    # Bracket [v_lo, v_hi] so voxel count lands cleanly <= max_points.
    cur_pts, cur_cols = _downsample_at_voxel(pts, cols, v_guess)
    v_lo, v_hi = 0.0, v_guess
    if len(cur_pts) > max_points:
        v_lo = v_guess
        for _ in range(8):
            v_hi *= 1.6
            cur_pts, cur_cols = _downsample_at_voxel(pts, cols, v_hi)
            if len(cur_pts) <= max_points:
                break
    else:
        v_hi = v_guess
        for _ in range(6):
            v_try = v_hi * 0.65
            t_pts, t_cols = _downsample_at_voxel(pts, cols, v_try)
            if len(t_pts) > max_points:
                v_lo = v_try
                break
            v_hi = v_try
            cur_pts, cur_cols = t_pts, t_cols

    best_pts, best_cols, best_v = cur_pts, cur_cols, v_hi
    if v_lo > 0.0 and len(best_pts) < int(0.82 * max_points):
        for _ in range(5):
            v_mid = 0.5 * (v_lo + v_hi)
            m_pts, m_cols = _downsample_at_voxel(pts, cols, v_mid)
            if len(m_pts) > max_points:
                v_lo = v_mid
            else:
                v_hi = v_mid
                best_pts, best_cols, best_v = m_pts, m_cols, v_mid
                if len(best_pts) >= int(0.88 * max_points):
                    break

    if len(best_pts) > max_points:
        keep = np.linspace(0, len(best_pts) - 1, max_points, dtype=np.int64)
        best_pts = np.ascontiguousarray(best_pts[keep])
        best_cols = np.ascontiguousarray(best_cols[keep])
    return best_pts, best_cols, float(best_v)


def estimate_oriented_normals(
    points: np.ndarray,
    camera_centers: np.ndarray,
    *,
    k: int = DEFAULT_KNN,
    chunk_size: int = 100_000,
) -> np.ndarray:
    """Estimate kNN PCA surface normals oriented toward the nearest camera center."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cams = np.asarray(camera_centers, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)

    has_cams = len(cams) > 0 and np.all(np.isfinite(cams))
    cam_tree = cKDTree(cams) if has_cams else None

    if n < 3 or k < 3:
        if has_cams:
            _, cam_idx = cam_tree.query(pts, workers=-1)
            to_cam = cams[cam_idx] - pts
        else:
            to_cam = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
        norms = np.linalg.norm(to_cam, axis=1, keepdims=True)
        out = np.where(norms > 1e-8, to_cam / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 1.0]))
        return np.ascontiguousarray(out, dtype=np.float32)

    k_eff = min(int(k), n)
    pt_tree = cKDTree(pts)
    normals = np.empty((n, 3), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        chunk = pts[start:end]
        _, nbr_idx = pt_tree.query(chunk, k=k_eff, workers=-1)
        nbrs = pts[nbr_idx]
        centered = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', centered, centered)
        _, eigvecs = np.linalg.eigh(cov)
        nrm = eigvecs[:, :, 0]

        if has_cams:
            _, cam_idx = cam_tree.query(chunk, workers=-1)
            to_cam = cams[cam_idx] - chunk
            dot = np.einsum('ni,ni->n', nrm, to_cam)
            flip = dot < 0.0
            if np.any(flip):
                nrm[flip] *= -1.0
        else:
            to_cam = np.broadcast_to(np.array([0.0, 0.0, 1.0]), nrm.shape)

        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        bad = (~np.isfinite(nrm_len[:, 0])) | (nrm_len[:, 0] < 1e-8)
        if np.any(bad):
            fallback = to_cam[bad]
            fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
            fallback = np.where(fb_len > 1e-8, fallback / np.maximum(fb_len, 1e-8), np.array([0.0, 0.0, 1.0]))
            nrm[bad] = fallback
            nrm_len[bad] = 1.0

        normals[start:end] = (nrm / np.maximum(nrm_len, 1e-8)).astype(np.float32)

    return np.ascontiguousarray(normals, dtype=np.float32)


def write_ply_with_normals(
    path: Path,
    points: np.ndarray,
    normals: np.ndarray,
    rgb_u8: np.ndarray,
) -> None:
    """Write a binary little-endian PLY with ``x,y,z,nx,ny,nz,red,green,blue``."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    nrms = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    n = len(pts)
    if len(nrms) != n or len(cols) != n:
        raise ValueError('points, normals, and rgb_u8 length mismatch')

    header = (
        'ply\n'
        'format binary_little_endian 1.0\n'
        f'element vertex {n}\n'
        'property float x\n'
        'property float y\n'
        'property float z\n'
        'property float nx\n'
        'property float ny\n'
        'property float nz\n'
        'property uchar red\n'
        'property uchar green\n'
        'property uchar blue\n'
        'end_header\n'
    ).encode('ascii')

    dt = np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ], align=False)
    arr = np.empty(n, dtype=dt)
    arr['x'], arr['y'], arr['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr['nx'], arr['ny'], arr['nz'] = nrms[:, 0], nrms[:, 1], nrms[:, 2]
    arr['red'], arr['green'], arr['blue'] = cols[:, 0], cols[:, 1], cols[:, 2]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        f.write(header)
        arr.tofile(f)


def write_ply_xyz_rgb(path: Path, points: np.ndarray, rgb_u8: np.ndarray) -> None:
    """Write a binary little-endian PLY with ``x,y,z,red,green,blue``."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    n = len(pts)
    if len(cols) != n:
        raise ValueError('points and rgb_u8 length mismatch')

    header = (
        'ply\n'
        'format binary_little_endian 1.0\n'
        f'element vertex {n}\n'
        'property float x\n'
        'property float y\n'
        'property float z\n'
        'property uchar red\n'
        'property uchar green\n'
        'property uchar blue\n'
        'end_header\n'
    ).encode('ascii')

    dt = np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ], align=False)
    arr = np.empty(n, dtype=dt)
    arr['x'], arr['y'], arr['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr['red'], arr['green'], arr['blue'] = cols[:, 0], cols[:, 1], cols[:, 2]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        f.write(header)
        arr.tofile(f)


def extract_visual_anchors(
    visual_points: np.ndarray,
    visual_rgb: np.ndarray,
    lidar_points: np.ndarray,
    *,
    voxel_size: float = DEFAULT_VISUAL_EXCLUSION_VOXEL_M,
    max_points: int = DEFAULT_MAX_VISUAL_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter visual landmarks outside ``voxel_size`` voxels occupied by LiDAR points."""
    vpts = np.asarray(visual_points, dtype=np.float64).reshape(-1, 3)
    vrgb = np.asarray(visual_rgb, dtype=np.uint8).reshape(-1, 3)
    lpts = np.asarray(lidar_points, dtype=np.float64).reshape(-1, 3)
    if len(vpts) == 0 or len(lpts) == 0:
        return vpts, vrgb

    origin = np.minimum(vpts.min(axis=0), lpts.min(axis=0))
    l_ijk = np.floor((lpts - origin) / float(voxel_size)).astype(np.int64)
    v_ijk = np.floor((vpts - origin) / float(voxel_size)).astype(np.int64)
    max_c = int(max(l_ijk.max(), v_ijk.max()))
    if max_c < (1 << 20):
        l_keys = np.unique((l_ijk[:, 0] << 42) | (l_ijk[:, 1] << 21) | l_ijk[:, 2])
        v_keys = (v_ijk[:, 0] << 42) | (v_ijk[:, 1] << 21) | v_ijk[:, 2]
        keep = ~np.isin(v_keys, l_keys)
    else:
        dt = [('x', '<i8'), ('y', '<i8'), ('z', '<i8')]
        l_keys = np.unique(np.ascontiguousarray(l_ijk).view(dt).ravel())
        v_keys = np.ascontiguousarray(v_ijk).view(dt).ravel()
        keep = ~np.isin(v_keys, l_keys)

    vpts = vpts[keep]
    vrgb = vrgb[keep]
    if max_points > 0 and len(vpts) > max_points:
        vpts, vcols_f32, _ = voxel_downsample_cloud(
            vpts, vrgb.astype(np.float32) / 255.0, max_points=max_points
        )
        vrgb = np.rint(np.clip(vcols_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(vpts), np.ascontiguousarray(vrgb)


def _find_mask_file(colmap_dir: Path, orig_name: str) -> Path | None:
    """Locate the per-image mask file in a LidarCamera360 COLMAP folder."""
    rel = Path(orig_name.replace('\\', '/'))
    stem_rel = rel.with_suffix('')
    candidates = []
    for folder in ('masks', 'mask'):
        base = colmap_dir / folder
        if not base.is_dir():
            continue
        candidates.extend([
            base / f'{rel.as_posix()}.png',
            base / f'{stem_rel.as_posix()}.png',
            base / f'{stem_rel.as_posix()}.mask.png',
            base / rel.as_posix(),
            base / f'{rel.name}.png',
            base / f'{rel.stem}.png',
            base / f'{rel.stem}.mask.png',
        ])
    return next((c for c in candidates if c.is_file()), None)


def _parse_images_txt_records(
    images_txt: Path,
    world_rot: np.ndarray | None = None,
) -> list[tuple[int, str, str, str, str, np.ndarray]]:
    """Read ``images.txt`` preserving exact pose tokens plus camera center.

    When ``world_rot`` (3x3 orthonormal world transform ``X' = world_rot @ X``)
    is supplied, rotates ``R_cw' = R_cw @ world_rot.T`` (keeping ``t_cw`` unchanged)
    so camera-space projection ``R_cw' @ X' + t_cw`` is invariant.

    Returns ``[(image_id, pose_tokens_str, camera_id_str, orig_name, points2d_line, cam_center)]``.
    """
    rows = [line.rstrip('\r\n') for line in images_txt.read_text(encoding='utf-8').splitlines()]
    records: list[tuple[int, str, str, str, str, np.ndarray]] = []
    i = 0
    while i < len(rows):
        row = rows[i].strip()
        if not row or row.startswith('#'):
            i += 1
            continue
        parts = row.split(maxsplit=9)
        if len(parts) < 10:
            raise ValueError(f'Invalid COLMAP image row in {images_txt}: {rows[i]}')
        pts2d_line = rows[i + 1] if (i + 1 < len(rows) and not rows[i + 1].lstrip().startswith('#')) else ''
        i += 2 if (i + 1 < len(rows) and not rows[i + 1].lstrip().startswith('#')) else 1

        image_id = int(parts[0])
        qw, qx, qy, qz = (float(v) for v in parts[1:5])
        tx, ty, tz = (float(v) for v in parts[5:8])
        cam_id_str = parts[8]
        orig_name = parts[9].strip()

        rot_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        if world_rot is not None:
            rot_cw = rot_cw @ world_rot.T
            qx2, qy2, qz2, qw2 = Rotation.from_matrix(rot_cw).as_quat()
            pose_tokens_str = ' '.join(
                format(v, '.17g') for v in (qw2, qx2, qy2, qz2, tx, ty, tz)
            )
        else:
            pose_tokens_str = ' '.join(parts[1:8])
        cam_center = -(rot_cw.T @ np.array([tx, ty, tz], dtype=np.float64))
        records.append((image_id, pose_tokens_str, cam_id_str, orig_name, pts2d_line, cam_center))
    return records


def _resolve_visual_source(colmap_dir: Path, lidar_seed: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    sparse = colmap_dir / 'sparse' / '0'
    candidates = [
        sparse / 'points3D_visual.ply',
        colmap_dir / 'dense_openmvs' / 'dense_photo.ply',
    ]
    if lidar_seed.name == 'points3D_lidar_only.ply' and (sparse / 'points3D.ply').is_file():
        candidates.insert(0, sparse / 'points3D.ply')
    return next((c for c in candidates if c.is_file()), None)


def export_lichtfeld(
    colmap_dir: Path | str,
    out_dir: Path | str | None = None,
    *,
    max_points: int = DEFAULT_MAX_LIDAR_POINTS,
    voxel_size: float | None = None,
    k_neighbors: int = DEFAULT_KNN,
    visual_cloud: Path | str | None = None,
    include_visual_anchors: bool = True,
    include_masks: bool = True,
    colmap_y_down: bool = True,
    log=print,
) -> Path:
    """Export a ``colmap_3dgs`` folder as a LichtFeld Studio LiDAR-ready dataset.

    Preserves native COLMAP camera intrinsics (including ``THIN_PRISM_FISHEYE``),
    maps dual-fisheye pairs to ``_lens1`` / ``_lens2`` for coupled rig pose
    refinement, computes camera-oriented kNN PCA surface normals on a 100%
    LiDAR-only ``sparse/0/points3D.ply``, and writes optional Zone-B far-field
    visual landmarks to ``sparse/0/points3D_visual.ply``.
    """
    src = Path(colmap_dir).resolve()
    if not (src / 'sparse' / '0' / 'cameras.txt').is_file() and (src / 'colmap_3dgs' / 'sparse' / '0' / 'cameras.txt').is_file():
        src = (src / 'colmap_3dgs').resolve()
    sparse_src = src / 'sparse' / '0'
    cameras_txt = sparse_src / 'cameras.txt'
    images_txt = sparse_src / 'images.txt'
    if not cameras_txt.is_file() or not images_txt.is_file():
        raise FileNotFoundError(f'{src} is missing sparse/0/cameras.txt or images.txt')

    lidar_seed = od.find_lidar_seed(src)
    if lidar_seed is None or not lidar_seed.is_file():
        raise FileNotFoundError(f'{src} has no LiDAR seed cloud (points3D_lidar_only.ply or points3D.ply)')

    target = Path(out_dir).resolve() if out_dir is not None else (src / 'lichtfeld')
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f'.{target.name}_stage_{uuid.uuid4().hex[:8]}'
    stage.mkdir(parents=True, exist_ok=True)

    try:
        stage_images = stage / 'images'
        stage_masks = stage / 'masks'
        stage_sparse = stage / 'sparse' / '0'
        stage_images.mkdir(parents=True, exist_ok=True)
        stage_sparse.mkdir(parents=True, exist_ok=True)

        # Copy cameras.txt verbatim (comments + exact intrinsics).
        cam_lines = [
            line for line in cameras_txt.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        (stage_sparse / 'cameras.txt').write_text('\n'.join(cam_lines) + '\n', encoding='utf-8')

        world_rot = R_Z_UP_TO_COLMAP_Y_DOWN if colmap_y_down else None
        raw_records = _parse_images_txt_records(images_txt, world_rot=world_rot)
        mapped_names: dict[str, str] = {}
        image_lines = [
            '# Image list with two lines of data per image:',
            '#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME',
            '#   POINTS2D[] as (X, Y, POINT3D_ID)',
        ]
        cam_centers: list[np.ndarray] = []
        rig_lens1_stems: set[str] = set()
        rig_lens2_stems: set[str] = set()
        exported_images = 0
        exported_masks = 0

        for image_id, pose_str, cam_id_str, orig_name, pts2d_line, cam_center in raw_records:
            src_img = src / 'images' / orig_name
            if not src_img.is_file():
                continue
            new_name, is_rig = map_lichtfeld_image_name(orig_name)
            if new_name in mapped_names and mapped_names[new_name] != orig_name:
                raise ValueError(
                    f'image name collision for {new_name!r}: {mapped_names[new_name]!r} vs {orig_name!r}'
                )
            mapped_names[new_name] = orig_name
            _link_or_copy(src_img, stage_images / new_name)
            exported_images += 1
            cam_centers.append(cam_center)

            if is_rig:
                stem = PurePosixPath(new_name).with_suffix('').as_posix()
                if stem.endswith('_lens1'):
                    rig_lens1_stems.add(stem[:-6])
                elif stem.endswith('_lens2'):
                    rig_lens2_stems.add(stem[:-6])

            if include_masks:
                mask_src = _find_mask_file(src, orig_name)
                if mask_src is not None:
                    mask_rel = Path(new_name).with_suffix('.png')
                    _link_or_copy(mask_src, stage_masks / mask_rel)
                    exported_masks += 1

            image_lines.append(f'{image_id} {pose_str} {cam_id_str} {new_name}')
            image_lines.append(pts2d_line)

        if exported_images == 0:
            raise ValueError(f'{src} has no registered image files under images/')

        (stage_sparse / 'images.txt').write_text('\n'.join(image_lines) + '\n', encoding='utf-8')
        (stage_sparse / 'points3D.txt').write_text(
            '# 3D point list with one line of data per point:\n'
            '#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n'
            '# Number of points: 0, mean track length: 0\n',
            encoding='utf-8',
        )

        # Load 100% LiDAR seed, optionally voxel-cap, and estimate camera-oriented normals.
        log(f'[*] Loading LiDAR seed: {lidar_seed}')
        lidar_cloud = load_cloud(lidar_seed)
        pts, cols, eff_voxel = voxel_downsample_cloud(
            lidar_cloud.points,
            lidar_cloud.colors,
            voxel_size=voxel_size,
            max_points=max_points,
        )
        if world_rot is not None:
            pts = np.ascontiguousarray(pts @ world_rot.T)
        rgb_u8 = np.rint(np.clip(cols, 0.0, 1.0) * 255.0).astype(np.uint8)
        cam_centers_arr = np.asarray(cam_centers, dtype=np.float64)
        log(f'[*] Estimating kNN={k_neighbors} camera-oriented normals for {len(pts):,} LiDAR points...')
        normals = estimate_oriented_normals(pts, cam_centers_arr, k=k_neighbors)

        write_ply_with_normals(stage_sparse / 'points3D.ply', pts, normals, rgb_u8)
        _write_colmap_points3d_bin(stage_sparse / 'points3D.bin', pts, rgb_u8)
        _sync_colmap_text_binary(stage_sparse)

        visual_count = 0
        visual_src = None
        if include_visual_anchors:
            explicit_vis = Path(visual_cloud).resolve() if visual_cloud is not None else None
            visual_src = _resolve_visual_source(src, lidar_seed, explicit_vis)
            if visual_src is not None:
                log(f'[*] Extracting Zone-B visual landmarks from {visual_src.name}...')
                vis_cloud = load_cloud(visual_src)
                vis_pts = vis_cloud.points
                if world_rot is not None:
                    vis_pts = np.ascontiguousarray(vis_pts @ world_rot.T)
                vis_rgb_all = np.rint(np.clip(vis_cloud.colors, 0.0, 1.0) * 255.0).astype(np.uint8)
                vpts, vrgb = extract_visual_anchors(vis_pts, vis_rgb_all, pts)
                visual_count = len(vpts)
                if visual_count > 0:
                    write_ply_xyz_rgb(stage_sparse / 'points3D_visual.ply', vpts, vrgb)
                    log(f'[+] Wrote {visual_count:,} visual landmarks to sparse/0/points3D_visual.ply')

        coupled_pairs = len(rig_lens1_stems & rig_lens2_stems)
        mask_flag = ' --mask-mode ignore' if exported_masks > 0 else ''
        cli_cmd = (
            f'LichtFeld-Studio.exe -d "{target}" -o "{target / "lfs_output"}" '
            f'--profile lidar{mask_flag} --pose-opt'
        )
        report = {
            'source_colmap': str(src),
            'lidar_seed': str(lidar_seed),
            'visual_source': str(visual_src) if visual_src is not None else None,
            'images': exported_images,
            'masks': exported_masks,
            'coupled_rig_pairs': coupled_pairs,
            'lidar_points_original': int(len(lidar_cloud.points)),
            'lidar_points_exported': int(len(pts)),
            'effective_voxel_size_m': eff_voxel,
            'oriented_normals': True,
            'world_frame': 'colmap_y_down' if colmap_y_down else 'lidar_z_up',
            'knn': int(k_neighbors),
            'visual_anchors': int(visual_count),
            'recommended_command': cli_cmd,
        }
        (stage / 'lichtfeld_export_report.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        (stage / 'README_LICHTFELD.txt').write_text(
            'LichtFeld Studio LiDAR-ready dataset exported by LidarCamera360\n'
            '============================================================\n\n'
            f'- Images: {exported_images} (coupled dual-lens rig pairs: {coupled_pairs})\n'
            f'- Masks: {exported_masks}\n'
            f'- LiDAR surfels (sparse/0/points3D.ply): {len(pts):,} with oriented normals\n'
            f'- Zone-B visual landmarks (sparse/0/points3D_visual.ply): {visual_count:,}\n\n'
            'Recommended launch command:\n'
            f'  {cli_cmd}\n',
            encoding='utf-8',
        )

        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    log(
        f'[+] LichtFeld Studio export ready in {target} '
        f'({exported_images} images, {coupled_pairs} rig pairs, '
        f'{len(pts):,} oriented LiDAR surfels, {visual_count:,} visual anchors)'
    )
    return target
