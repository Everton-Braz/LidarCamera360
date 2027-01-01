"""The LidarCamera360 project (`.lc360` v1.1): one per dataset, kept in the output folder, updated by every run.

A run produces *deliverables* (by default only the coloured PLY and, when enabled, the 3DGS/COLMAP dataset and
OpenMVS dense cloud/mesh). The project manifest (`project.json`, schema `lc360-project` 1.x, documented in
`spec/SPEC.md`) indexes those core assets and camera poses (supporting both fisheye and auxiliary pinhole/OPENCV
cameras). Every secondary format (PCD, LAZ/LAS, dense LAZ/LAS/PCD, COLMAP/3DGS, RealityScan, Metashape,
georeferenced clouds, GPS tracks, trajectories, or a clean portable `.lc360` package) can be exported on demand
afterwards with `export_from_project` / `package_lc360`, and intermediate processing caches can be audited or
pruned safely with `audit_workspace` / `cleanup_workspace`.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raven_app.project_validate import validate_project

SCHEMA = 'lc360-project'
VERSION = '1.1'
PROJECT_FILE = 'project.json'
WORKSPACE_FILE = 'workspace.json'
WORKSPACE_SCHEMA = 'lc360-workspace'
EXPORT_FORMATS = (
    'lc360',
    'lc360_archive',
    'ply', 'pcd', 'laz', 'las',
    'dense_ply', 'dense_laz', 'dense_las', 'dense_pcd',
    'textured_mesh',
    'colmap', 'lichtfeld', 'lichtfeld_mcap', 'realityscan', 'metashape',
    'georef', 'gps', 'trajectory',
)
EXPORT_LABELS = {
    'lc360': 'Portable project package (.lc360 folder, no caches)',
    'lc360_archive': 'Single-file project archive (.lc360)',
    'ply': 'Coloured cloud (.PLY)',
    'pcd': 'Coloured cloud (.PCD)',
    'laz': 'Coloured cloud (.LAZ)',
    'las': 'Coloured cloud (.LAS)',
    'dense_ply': 'Dense fused cloud (.PLY, needs OpenMVS)',
    'dense_laz': 'Dense fused cloud (.LAZ, needs OpenMVS)',
    'dense_las': 'Dense fused cloud (.LAS, needs OpenMVS)',
    'dense_pcd': 'Dense fused cloud (.PCD, needs OpenMVS)',
    'textured_mesh': 'Textured mesh (.GLB / .OBJ, needs OpenMVS)',
    'colmap': '3DGS / COLMAP dataset (colmap_3dgs)',
    'lichtfeld': 'LichtFeld Studio LiDAR dataset (COLMAP + oriented surfels + masks)',
    'lichtfeld_mcap': 'LichtFeld Studio LiDAR-SLAM package (.MCAP + calibration + masks)',
    'realityscan': 'RealityScan photogrammetry export',
    'metashape': 'Metashape photogrammetry export',
    'georef': 'Georeferenced cloud (LAZ + GeoJSON, needs INSV GPS)',
    'gps': 'GPS track (GeoJSON, GPX, CSV)',
    'trajectory': 'SLAM trajectory (TUM + CSV)',
}

_UUID4 = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')

# Intermediate cache files/folders that are safe to delete once a run is complete (recomputable on re-run)
_CACHE_DIR_NAMES = frozenset({
    '.resume', 'features', 'sparse', 'dynamic_filter', 'photometric', 'photo_alignment', 'calibration', 'sfm_masks',
})
_CACHE_FILE_NAMES = frozenset({
    'matches.bin', 'calibracao_rigida_auto.json', 'colmap_to_lidar_alignment.json',
    'workflow_config.json', 'mask_settings.json',
})


class ManifestError(ValueError):
    """The manifest would not pass the v1 validator; nothing was written. `.findings` lists the findings."""

    def __init__(self, findings):
        self.findings = list(findings)
        super().__init__('project.json not written: ' + '; '.join(f'{f.code} {f.path}' for f in self.findings))


def _rel(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _dir_stats(path: Path) -> tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    if not path.is_dir():
        return 0, 0
    count = total = 0
    for item in path.rglob('*'):
        if item.is_file():
            count += 1
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return count, total


def active_slam_dir(project_dir: Path) -> Path | None:
    project_dir = Path(project_dir)
    try:
        rel = json.loads((project_dir / 'active_slam.json').read_text(encoding='utf-8')).get('relative_directory')
        if rel and (project_dir / rel).is_dir():
            return project_dir / rel
    except (OSError, ValueError):
        pass
    found = sorted(project_dir.glob('slam_raw_*'), key=lambda p: p.stat().st_mtime, reverse=True)
    if found:
        return found[0]
    return project_dir / 'slam_out' if (project_dir / 'slam_out').is_dir() else None


def _manifest_asset(project_dir: Path, key: str) -> Path | None:
    """Resolve an existing file/dir named in `project.json` assets[key], or None."""
    from raven_app.project_validate import UnsafePath, safe_path
    root = Path(project_dir)
    manifest_path = root / PROJECT_FILE
    if not manifest_path.is_file():
        return None
    try:
        rel = (json.loads(manifest_path.read_text(encoding='utf-8')).get('assets') or {}).get(key)
        if not rel:
            return None
        target = safe_path(root, rel)
        return target if target.exists() else None
    except (OSError, ValueError, UnsafePath):
        return None


def find_trajectory(project_dir: Path) -> Path | None:
    root = Path(project_dir)
    from_manifest = _manifest_asset(root, 'trajectory')
    if from_manifest is not None and from_manifest.is_file():
        return from_manifest
    if (root / 'trajectory' / 'trajectory.txt').is_file():
        return root / 'trajectory' / 'trajectory.txt'
    slam = active_slam_dir(root)
    if slam is None:
        return None
    files = sorted((slam / 'result').glob('*.txt')) if (slam / 'result').is_dir() else []
    return files[0] if files else None


def find_colored_cloud(project_dir: Path) -> Path | None:
    """Newest coloured PLY among the deliverables (or the manifest's cloud asset in a packaged .lc360)."""
    root = Path(project_dir)
    for folder in (root / 'deliverables', root / 'cloud'):
        if folder.is_dir():
            plys = [p for p in folder.glob('*.ply') if p.is_file() and not p.name.startswith('dense_')]
            if plys:
                return max(plys, key=lambda p: p.stat().st_mtime)
    from_manifest = _manifest_asset(root, 'cloud')
    return from_manifest if (from_manifest is not None and from_manifest.is_file()) else None


def find_dense_cloud(project_dir: Path) -> Path | None:
    """Fused OpenMVS dense PLY when present (in colmap_3dgs/dense_openmvs or a packaged .lc360 cloud/ folder)."""
    root = Path(project_dir)
    from_manifest = _manifest_asset(root, 'dense_cloud')
    if from_manifest is not None and from_manifest.is_file():
        return from_manifest
    for candidate in (
        root / 'colmap_3dgs' / 'dense_openmvs' / 'dense_fused.ply',
        root / 'dense_openmvs' / 'dense_fused.ply',
        root / 'cloud' / 'dense_fused.ply',
    ):
        if candidate.is_file():
            return candidate
    return None


def _parse_colmap_camera(model: str, width: int, height: int, params: list[float]) -> dict:
    """Convert any supported COLMAP camera model line into an lc360 intrinsics dictionary."""
    model = str(model).upper()
    if model == 'THIN_PRISM_FISHEYE':
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1')
        data = dict(zip(keys, params))
    elif model == 'OPENCV_FISHEYE':
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4')
        data = dict(zip(keys, params))
    elif model == 'OPENCV':
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2')
        data = dict(zip(keys, params))
    elif model == 'FULL_OPENCV':
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')
        data = dict(zip(keys, params[:12]))
    elif model == 'PINHOLE':
        keys = ('fx', 'fy', 'cx', 'cy')
        data = dict(zip(keys, params))
    elif model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE'):
        data = {'fx': params[0], 'fy': params[0], 'cx': params[1], 'cy': params[2]}
        if len(params) >= 4:
            data['k1'] = params[3]
        if len(params) >= 5:
            data['k2'] = params[4]
    else:
        raise ValueError(f'camera model {model} is not supported by the project exporter')
    data.update(model=model, width=int(width), height=int(height))
    return data


_COLMAP_CAMERA_PARAM_KEYS: dict[str, tuple[str, ...]] = {
    'THIN_PRISM_FISHEYE': ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1'),
    'OPENCV_FISHEYE': ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4'),
    'OPENCV': ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2'),
    'FULL_OPENCV': ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6'),
    'PINHOLE': ('fx', 'fy', 'cx', 'cy'),
    'SIMPLE_PINHOLE': ('fx', 'cx', 'cy'),
    'SIMPLE_RADIAL': ('fx', 'cx', 'cy', 'k1'),
    'SIMPLE_RADIAL_FISHEYE': ('fx', 'cx', 'cy', 'k1'),
    'RADIAL': ('fx', 'cx', 'cy', 'k1', 'k2'),
    'RADIAL_FISHEYE': ('fx', 'cx', 'cy', 'k1', 'k2'),
}


def _format_colmap_camera(camera_id: int, spec: dict, default_model: str = 'THIN_PRISM_FISHEYE') -> str:
    """Serialize an lc360 intrinsics dict back into a COLMAP cameras.txt line."""
    model = str(spec.get('model') or default_model).upper()
    keys = _COLMAP_CAMERA_PARAM_KEYS.get(model)
    if keys is None:
        raise ValueError(f'camera model {model} is not supported by the COLMAP exporter')
    width = int(spec['width'])
    height = int(spec['height'])
    params = ' '.join(format(float(spec.get(k, 0.0)), '.17g') for k in keys)
    return f'{camera_id} {model} {width} {height} {params}'


def _write_colmap_points3d_bin(bin_path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write a COLMAP `points3D.bin` file from (N, 3) float xyz and (N, 3) uint8 rgb arrays."""
    n = len(xyz)
    if n == 0:
        bin_path.write_bytes(struct.pack('<Q', 0))
        return
    bin_dt = np.dtype([
        ('id', '<u8'),
        ('x', '<f8'), ('y', '<f8'), ('z', '<f8'),
        ('r', 'u1'), ('g', 'u1'), ('b', 'u1'),
        ('error', '<f8'),
        ('track_len', '<u8'),
    ], align=False)
    bin_arr = np.empty(n, dtype=bin_dt)
    bin_arr['id'] = np.arange(1, n + 1, dtype=np.uint64)
    bin_arr['x'] = xyz[:, 0]
    bin_arr['y'] = xyz[:, 1]
    bin_arr['z'] = xyz[:, 2]
    bin_arr['r'] = rgb[:, 0]
    bin_arr['g'] = rgb[:, 1]
    bin_arr['b'] = rgb[:, 2]
    bin_arr['error'] = 0.1
    bin_arr['track_len'] = 0
    with bin_path.open('wb') as f:
        f.write(struct.pack('<Q', n))
        f.write(bin_arr.tobytes())


def colmap_from_poses(project_dir, out_dir, *, poses_path: Path | None = None,
                      images_dir: Path | None = None, masks_dir: Path | None = None,
                      write_binary: bool = True, include_images=None, log=print) -> Path:
    """Reconstruct a complete COLMAP 3DGS dataset directly from a `.lc360` project's poses + assets.

    Writes `sparse/0/cameras.txt`, `sparse/0/images.txt`, `sparse/0/points3D.txt`, `sparse/0/points3D.ply`,
    `points3D.ply`, `images/`, optional `masks/`, and (when `write_binary=True`) `cameras.bin`, `images.bin`,
    `points3D.bin`, plus `sparse/` compatibility links using atomic staging so packaged `.lc360` folders
    (which have no `active_slam.json` or `images/frames.json`) can re-export COLMAP / RealityScan / Metashape
    completely self-contained without mutating the source package.
    """
    from scipy.spatial.transform import Rotation
    from raven_app.project_validate import UnsafePath, safe_path

    root = Path(project_dir).resolve()
    target = Path(out_dir).resolve()

    poses_file = Path(poses_path) if poses_path is not None else (
        _manifest_asset(root, 'camera_poses') or (root / 'cameras' / 'poses.json')
    )
    if not poses_file.is_file():
        raise FileNotFoundError(f'camera poses file not found: {poses_file}')
    images_src = Path(images_dir) if images_dir is not None else (
        _manifest_asset(root, 'images') or (root / 'images')
    )
    if not images_src.is_dir():
        raise FileNotFoundError(f'project images folder not found: {images_src}')
    if masks_dir is not None:
        masks_src: Path | None = Path(masks_dir) if Path(masks_dir).is_dir() else None
    else:
        masks_src = _manifest_asset(root, 'masks')
        if masks_src is None and (root / 'masks').is_dir():
            masks_src = root / 'masks'
    cloud_src = _manifest_asset(root, 'gaussian_seed') or find_colored_cloud(root)

    protected: list[Path] = [root, poses_file.resolve(), images_src.resolve()]
    if masks_src is not None:
        protected.append(masks_src.resolve())
    if cloud_src is not None:
        protected.append(cloud_src.resolve())
    manifest_path = root / PROJECT_FILE
    if manifest_path.is_file():
        try:
            for rel in (json.loads(manifest_path.read_text(encoding='utf-8')).get('assets') or {}).values():
                if isinstance(rel, str) and rel:
                    asset_path = safe_path(root, rel)
                    if asset_path.exists():
                        protected.append(asset_path.resolve())
        except (OSError, ValueError, UnsafePath):
            pass
    for src_path in protected:
        if src_path == target or src_path.is_relative_to(target):
            raise ValueError(
                f'COLMAP export destination ({target}) must not overwrite or contain project asset ({src_path})'
            )

    poses_doc = json.loads(poses_file.read_text(encoding='utf-8'))
    intrinsics = poses_doc.get('intrinsics') or {}
    if not intrinsics:
        raise ValueError(f'{poses_file} has no camera intrinsics')
    default_model = str(poses_doc.get('lens_model') or 'THIN_PRISM_FISHEYE')

    cam_ids = {cam_name: idx for idx, cam_name in enumerate(intrinsics.keys(), start=1)}
    camera_lines = [
        '# Camera list with one line of data per camera:',
        '#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]',
    ]
    for cam_name, cid in cam_ids.items():
        camera_lines.append(_format_colmap_camera(cid, intrinsics[cam_name], default_model))

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    try:
        sparse_out = stage / 'sparse' / '0'
        images_out = stage / 'images'
        sparse_out.mkdir(parents=True, exist_ok=True)
        images_out.mkdir(parents=True, exist_ok=True)

        image_lines = [
            '# Image list with two lines of data per image:',
            '#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME',
            '#   POINTS2D[] as (X, Y, POINT3D_ID)',
        ]
        allowed_set = (
            {str(n).replace('\\', '/').lstrip('./') for n in include_images}
            if include_images is not None else None
        )
        image_id = 1
        for entry in poses_doc.get('images', []):
            name = str(entry['image']).replace('\\', '/')
            if allowed_set is not None and name not in allowed_set:
                continue
            cam_name = str(entry['cam'])
            if cam_name not in cam_ids:
                raise ValueError(f'camera {cam_name!r} for image {name!r} is missing from intrinsics')
            src_img = safe_path(images_src, name)
            if not src_img.is_file():
                continue
            dst_img = safe_path(images_out, name)
            _link_or_copy(src_img, dst_img)
            if masks_src is not None:
                for cand_rel in (f'{name}.png', Path(name).with_suffix('.png').as_posix()):
                    src_mask = safe_path(masks_src, cand_rel)
                    if src_mask.is_file():
                        dst_mask = safe_path(stage / 'masks', cand_rel)
                        _link_or_copy(src_mask, dst_mask)
                        break
            rot_wc = Rotation.from_quat(np.asarray(entry['q_world_cam'], dtype=float))
            rot_cw = rot_wc.inv()
            q_xyzw = rot_cw.as_quat()
            t_cw = -rot_cw.apply(np.asarray(entry['position'], dtype=float))
            image_lines.append(
                f'{image_id} {q_xyzw[3]:.17g} {q_xyzw[0]:.17g} {q_xyzw[1]:.17g} {q_xyzw[2]:.17g} '
                f'{t_cw[0]:.17g} {t_cw[1]:.17g} {t_cw[2]:.17g} {cam_ids[cam_name]} {name}'
            )
            image_lines.append('')
            image_id += 1

        if image_id == 1:
            raise ValueError(f'none of the posed images in {poses_file} exist under {images_src}')

        (sparse_out / 'cameras.txt').write_text('\n'.join(camera_lines) + '\n', encoding='utf-8')
        (sparse_out / 'images.txt').write_text('\n'.join(image_lines) + '\n', encoding='utf-8')
        (sparse_out / 'points3D.txt').write_text(
            '# 3D point list with one line of data per point:\n'
            '#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n'
            '# Number of points: 0, mean track length: 0\n',
            encoding='utf-8',
        )
        if cloud_src is not None and cloud_src.is_file():
            is_ply = cloud_src.suffix.lower() == '.ply'
            if is_ply:
                _link_or_copy(cloud_src, sparse_out / 'points3D.ply')
                _link_or_copy(cloud_src, stage / 'points3D.ply')
            if write_binary or not is_ply:
                from raven_app.cloud_io import load_cloud
                cloud_data = load_cloud(cloud_src)
                rgb_u8 = np.rint(np.clip(cloud_data.colors, 0.0, 1.0) * 255.0).astype(np.uint8)
                if not is_ply:
                    from raven_app.dense_fusion import write_ply
                    write_ply(sparse_out / 'points3D.ply', cloud_data.points, rgb_u8)
                    _link_or_copy(sparse_out / 'points3D.ply', stage / 'points3D.ply')
                if write_binary:
                    _write_colmap_points3d_bin(sparse_out / 'points3D.bin', cloud_data.points, rgb_u8)
        elif write_binary:
            _write_colmap_points3d_bin(
                sparse_out / 'points3D.bin', np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8)
            )

        if write_binary:
            from raven_app.workflow import _sync_colmap_text_binary, setup_sparse_compatibility
            _sync_colmap_text_binary(sparse_out)
            setup_sparse_compatibility(stage)

        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    log(f'[+] Reconstructed COLMAP dataset ({image_id - 1} images, {len(cam_ids)} camera(s)) in {target}')
    return target


def poses_from_colmap(colmap_dir: Path, frames_json: Path | None = None, dt_sync: float = 0.0,
                      trajectory: Path | None = None) -> dict:
    """The `camera_poses` document from a COLMAP text model (cameras.txt + images.txt).

    Supports mixed multi-camera rigs (e.g. THIN_PRISM_FISHEYE primary lenses + OPENCV/PINHOLE auxiliary cameras):
    each camera entry in `intrinsics` carries its own `model` alongside its focal length, principal point and
    distortion parameters.
    """
    from scipy.spatial.transform import Rotation
    colmap_dir = Path(colmap_dir)
    cameras = {}
    for line in (colmap_dir / 'cameras.txt').read_text(encoding='utf-8').splitlines():
        w = line.split()
        if w and not line.startswith('#'):
            p = [float(v) for v in w[4:]]
            cameras[int(w[0])] = _parse_colmap_camera(w[1], int(w[2]), int(w[3]), p)
    times = {}
    if frames_json is not None and Path(frames_json).is_file():
        times = json.loads(Path(frames_json).read_text(encoding='utf-8')).get('timestamps', {})
    epoch0 = None
    if trajectory is not None and Path(trajectory).is_file():
        with open(trajectory, encoding='utf-8') as f:
            first = next((l for l in f if l.strip() and not l.startswith('#')), None)
        epoch0 = float(first.split()[0]) if first else None
    lens_of, images = {}, []
    # COLMAP images.txt has two lines per image; the second line (2D points) is often empty, so keep blank lines.
    rows = [l for l in (colmap_dir / 'images.txt').read_text(encoding='utf-8').splitlines()
            if not l.startswith('#')]
    for line in rows[::2]:
        w = line.split(maxsplit=9)
        if len(w) < 10:
            continue
        q = np.array(w[1:5], float)
        t = np.array(w[5:8], float)
        name = w[9].strip()
        cam = name.split('/')[0] if '/' in name else f'cam{int(w[8])}'
        base = Path(name).stem
        lens_of[cam] = cameras[int(w[8])]
        rot_cw = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        rot_wc = rot_cw.inv()
        position = -(rot_wc.apply(t))
        forward = rot_wc.apply([0, 0, 1])
        frame = int(''.join(c for c in base if c.isdigit()) or 0)
        seconds = times.get(name)
        stamp = (epoch0 + float(seconds) - dt_sync) if (seconds is not None and epoch0 is not None) else \
            float(seconds) if seconds is not None else float(frame)
        images.append(dict(image=name, cam=cam, frame=frame, t=stamp,
                           position=[round(float(v), 4) for v in position],
                           q_world_cam=[round(float(v), 6) for v in rot_wc.as_quat()],
                           forward=[round(float(v), 4) for v in forward],
                           yaw_deg=round(float(math.degrees(math.atan2(forward[0], forward[1])) % 360), 1),
                           pitch_deg=round(float(math.degrees(math.asin(max(-1, min(1, forward[2]))))), 2)))
    images.sort(key=lambda im: (im['frame'], im['cam']))
    return dict(frame='LiDAR SLAM world (m)', camera_axes='COLMAP: +Z forward, +X right, +Y down',
                lens_model='THIN_PRISM_FISHEYE', intrinsics=lens_of, chain='COLMAP export of the run',
                time='epoch seconds (LiDAR clock)' if epoch0 is not None else 'video seconds', images=images)


def _package_rig_profile(root: Path, rig_profile) -> str:
    """Return a package-relative path for the rig profile, copying an outside profile into the package.

    Callers pass whatever profile the run used, often an absolute path in the app's resources (a PyInstaller temp
    folder in the portable build). The manifest may only hold paths inside the package, so the file is copied to
    `rig_profile/<name>`. A profile that cannot be found is left out rather than failing the whole manifest.
    """
    if not rig_profile:
        return ''
    src = Path(rig_profile)
    if not src.is_absolute():
        src = root / src
    if not src.is_file():
        return ''
    try:
        return _rel(root, src)
    except ValueError:
        pass
    dest = root / 'rig_profile' / src.name
    dest.parent.mkdir(exist_ok=True)
    if not (dest.is_file() and dest.read_bytes() == src.read_bytes()):
        shutil.copyfile(src, dest)
    return _rel(root, dest)


def _trajectory_duration(trajectory: Path | None) -> float | None:
    if trajectory is None or not Path(trajectory).is_file():
        return None
    try:
        first = last = None
        with open(trajectory, encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith('#'):
                    val = float(s.split()[0])
                    if first is None:
                        first = val
                    last = val
        if first is not None and last is not None and last >= first:
            return round(float(last - first), 3)
    except (OSError, ValueError):
        pass
    return None


def write_project(project_dir, *, dt_sync: float = 0.0, scanner: str = '', rig_profile: str = '', insv: str = '',
                  run: dict | None = None, app_version: str = '') -> dict:
    """Create or refresh `project.json` in the output folder; returns the manifest."""
    root = Path(project_dir)
    manifest_path = root / PROJECT_FILE
    try:
        old = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    except (OSError, ValueError):
        old = {}
    cloud = find_colored_cloud(root)
    assets = {k: v for k, v in (old.get('assets') or {}).items()
              if isinstance(v, str) and v and (root / v).exists()}
    if cloud is not None:
        assets['cloud'] = _rel(root, cloud)
    elif 'cloud' not in assets:
        raise ValueError('no coloured cloud in deliverables/ to build the project from')
    trajectory = find_trajectory(root)
    if trajectory is not None:
        assets['trajectory'] = _rel(root, trajectory)
    colmap = root / 'colmap_3dgs'
    if (colmap / 'sparse' / '0' / 'images.txt').is_file():
        assets['colmap'] = _rel(root, colmap / 'sparse' / '0')
        if (colmap / 'images').is_dir():
            assets['images'] = _rel(root, colmap / 'images')
        if (colmap / 'masks').is_dir():
            assets['masks'] = _rel(root, colmap / 'masks')
        poses_doc = poses_from_colmap(
            colmap / 'sparse' / '0', root / 'images' / 'frames.json', dt_sync, trajectory
        )
        poses = root / 'cameras' / 'poses.json'
        poses.parent.mkdir(exist_ok=True)
        poses.write_text(json.dumps(poses_doc), encoding='utf-8')
        assets['camera_poses'] = _rel(root, poses)
    else:
        if (root / 'images').is_dir() and 'images' not in assets:
            assets['images'] = _rel(root, root / 'images')
        if (root / 'masks').is_dir() and 'masks' not in assets:
            assets['masks'] = _rel(root, root / 'masks')
    if (colmap / 'points3D.ply').is_file():
        assets['gaussian_seed'] = _rel(root, colmap / 'points3D.ply')
    dense_dir = colmap / 'dense_openmvs'
    if (dense_dir / 'dense_fused.ply').is_file():
        assets['dense_cloud'] = _rel(root, dense_dir / 'dense_fused.ply')
    if (dense_dir / 'dense_photo.ply').is_file():
        assets['dense_photo_cloud'] = _rel(root, dense_dir / 'dense_photo.ply')
    if (dense_dir / 'mesh.ply').is_file():
        assets['mesh'] = _rel(root, dense_dir / 'mesh.ply')
    for ext in ('glb', 'obj'):
        if (dense_dir / f'mesh_textured.{ext}').is_file():
            assets['textured_mesh'] = _rel(root, dense_dir / f'mesh_textured.{ext}')
            break
    if (dense_dir / 'sky_masks').is_dir() and any((dense_dir / 'sky_masks').rglob('*.png')):
        assets['sky_masks'] = _rel(root, dense_dir / 'sky_masks')
    if (root / 'rig_calibration.json').is_file():
        assets['calibration'] = _rel(root, root / 'rig_calibration.json')
    elif (root / 'rig_profile_adapted.json').is_file():
        assets['calibration'] = _rel(root, root / 'rig_profile_adapted.json')

    rig_profile = _package_rig_profile(root, rig_profile) or (old.get('capture') or {}).get('rig_profile', '')
    duration_s = _trajectory_duration(trajectory)
    runs = list(old.get('runs', []))
    if run:
        runs = [r for r in runs if r.get('run_id') != run.get('run_id')] + [run]
    old_id = old.get('id')
    capture = {
        k: v for k, v in {
            'scanner': scanner or (old.get('capture') or {}).get('scanner', ''),
            'rig_profile': rig_profile,
            'insv': str(insv) if insv else (old.get('capture') or {}).get('insv', ''),
            'duration_s': duration_s if duration_s is not None else (old.get('capture') or {}).get('duration_s'),
        }.items() if v not in ('', None)
    }
    manifest = {
        'schema': SCHEMA, 'version': VERSION,
        'id': old_id if isinstance(old_id, str) and _UUID4.match(old_id) else str(uuid.uuid4()),
        'created_by': {'app': 'LidarCamera360', 'version': app_version or 'dev'},
        'units': 'm', 'frame': old.get('frame') or {'name': 'lidar_slam_world', 'up': '+Z'},
        'capture': capture,
        'assets': assets, 'dt_sync_seconds': float(dt_sync),
        'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'runs': runs,
    }
    for key in ('crs', 'quality'):
        if key in old:
            manifest[key] = old[key]
    errors = validate_project(root, manifest).errors
    if errors:
        raise ManifestError(errors)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def package_lc360(project_dir, dest=None, *, include_images=True, include_masks=True,
                  include_dense=True, include_mesh=True, log=print) -> Path:
    """Create a clean, portable `.lc360` package folder containing only validated project assets (no caches).

    Uses NTFS/POSIX hardlinks on the same volume with transparent copy fallback so packaging is nearly instant
    and uses minimal extra disk space on the same drive, while staying 100% self-contained when copied elsewhere.
    """
    root = Path(project_dir).resolve()
    manifest_path = root / PROJECT_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{PROJECT_FILE} not found in {root}')
    src_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    src_assets = src_manifest.get('assets', {})

    pkg_name = root.name if root.suffix.lower() == '.lc360' else f'{root.name}.lc360'
    if dest is None:
        pkg = root / 'exports' / pkg_name
    else:
        pkg = Path(dest)
        if pkg.suffix.lower() != '.lc360':
            pkg = pkg / pkg_name
    pkg = pkg.resolve()
    if root == pkg or root.is_relative_to(pkg):
        raise ValueError('destination .lc360 package must not overwrite or contain the source workspace directory')
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)

    new_assets: dict[str, str] = {}

    def copy_file_asset(key: str, target_rel: str) -> None:
        rel = src_assets.get(key)
        if not rel:
            return
        src = root / rel
        if src.is_file():
            dst = pkg / target_rel
            _link_or_copy(src, dst)
            new_assets[key] = target_rel

    def copy_tree_asset(key: str, target_rel: str) -> None:
        rel = src_assets.get(key)
        if not rel:
            return
        src = root / rel
        if src.is_dir():
            for item in sorted(src.rglob('*')):
                if item.is_file():
                    _link_or_copy(item, pkg / target_rel / item.relative_to(src))
            new_assets[key] = target_rel

    cloud_rel = src_assets.get('cloud')
    if not cloud_rel or not (root / cloud_rel).is_file():
        raise ValueError('the project has no coloured cloud asset to package')
    cloud_src = root / cloud_rel
    copy_file_asset('cloud', f'cloud/{cloud_src.name}')
    copy_file_asset('trajectory', 'trajectory/trajectory.txt')
    copy_file_asset('camera_poses', 'cameras/poses.json')
    copy_file_asset('calibration', 'cameras/rig_calibration.json')
    if include_dense:
        copy_file_asset('dense_cloud', 'cloud/dense_fused.ply')
        copy_file_asset('dense_photo_cloud', 'cloud/dense_photo.ply')
    if include_mesh:
        copy_file_asset('mesh', 'mesh/mesh.ply')
        if src_assets.get('textured_mesh'):
            tm = root / src_assets['textured_mesh']
            if tm.is_file():
                copy_file_asset('textured_mesh', f'mesh/{tm.name}')
                if tm.suffix.lower() == '.obj':
                    for companion in sorted(tm.parent.iterdir()):
                        if (companion.is_file() and companion != tm
                                and companion.stem.startswith(tm.stem)
                                and companion.suffix.lower() in {'.mtl', '.png', '.jpg', '.jpeg'}):
                            _link_or_copy(companion, pkg / 'mesh' / companion.name)
    if include_images:
        copy_tree_asset('images', 'images')
    if include_masks:
        copy_tree_asset('masks', 'masks')
        copy_tree_asset('sky_masks', 'sky_masks')

    new_capture = dict(src_manifest.get('capture') or {})
    rig_rel = new_capture.get('rig_profile')
    if rig_rel and (root / rig_rel).is_file():
        rig_src = root / rig_rel
        _link_or_copy(rig_src, pkg / 'rig_profile' / rig_src.name)
        new_capture['rig_profile'] = f'rig_profile/{rig_src.name}'
    else:
        new_capture.pop('rig_profile', None)

    new_manifest = {
        'schema': SCHEMA,
        'version': VERSION,
        'id': src_manifest.get('id') if isinstance(src_manifest.get('id'), str) and _UUID4.match(src_manifest['id'])
              else str(uuid.uuid4()),
        'created_by': src_manifest.get('created_by') or {'app': 'LidarCamera360', 'version': 'dev'},
        'units': src_manifest.get('units', 'm'),
        'frame': src_manifest.get('frame') or {'name': 'lidar_slam_world', 'up': '+Z'},
        'capture': new_capture,
        'assets': new_assets,
        'dt_sync_seconds': float(src_manifest.get('dt_sync_seconds', 0.0)),
        'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'runs': list(src_manifest.get('runs', [])),
    }
    if 'crs' in src_manifest:
        crs = dict(src_manifest['crs'])
        tf_rel = crs.get('transform')
        if tf_rel and (root / tf_rel).is_file():
            tf_src = root / tf_rel
            _link_or_copy(tf_src, pkg / 'crs' / tf_src.name)
            crs['transform'] = f'crs/{tf_src.name}'
        new_manifest['crs'] = crs

    report = validate_project(pkg, new_manifest)
    if report.errors:
        shutil.rmtree(pkg, ignore_errors=True)
        raise ManifestError(report.errors)
    (pkg / PROJECT_FILE).write_text(json.dumps(new_manifest, indent=2), encoding='utf-8')
    log(f'[+] Portable .lc360 package ready: {pkg}')
    return pkg


def audit_workspace(project_dir) -> dict:
    """Classify every top-level file and folder in a run directory into core, reexportable, and cache tiers."""
    root = Path(project_dir).resolve()
    active_slam = active_slam_dir(root)
    active_slam_name = active_slam.name if active_slam is not None else None
    core, reexportable, caches = [], [], []
    for item in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        files, size = _dir_stats(item)
        entry = {'name': item.name, 'is_dir': item.is_dir(), 'files': files, 'bytes': size}
        name = item.name
        if item.is_dir() and name.startswith(('slam_raw_', 'slam_refined_')):
            if name == active_slam_name:
                core.append({**entry, 'role': 'active_slam'})
            else:
                caches.append({**entry, 'role': 'superseded_slam'})
        elif item.is_dir() and name == 'calibration' and (item / 'auxiliary_pose_support.json').is_file():
            core.append({**entry, 'role': 'calibration_support'})
        elif item.is_dir() and name in _CACHE_DIR_NAMES:
            caches.append({**entry, 'role': 'cache'})
        elif item.is_file() and name in _CACHE_FILE_NAMES:
            caches.append({**entry, 'role': 'cache'})
        elif item.is_dir() and name == 'cameras' and files == 0:
            caches.append({**entry, 'role': 'empty_dir'})
        elif item.is_dir() and name in ('colmap_3dgs', 'exports'):
            reexportable.append({**entry, 'role': 'export'})
        else:
            core.append({**entry, 'role': 'core'})
    return {
        'root': str(root),
        'core': core,
        'reexportable': reexportable,
        'caches': caches,
        'totals_bytes': {
            'core': sum(e['bytes'] for e in core),
            'reexportable': sum(e['bytes'] for e in reexportable),
            'caches': sum(e['bytes'] for e in caches),
        },
    }


def cleanup_workspace(project_dir, *, remove_caches=True, remove_superseded_slam=True,
                      dry_run=False, log=print) -> dict:
    """Remove intermediate processing caches from a run folder while keeping all core project assets intact."""
    root = Path(project_dir).resolve()
    audit = audit_workspace(root)
    removed, reclaimed = [], 0
    for entry in audit['caches']:
        role = entry['role']
        if role == 'superseded_slam' and not remove_superseded_slam:
            continue
        if role in ('cache', 'empty_dir') and not remove_caches:
            continue
        target = root / entry['name']
        if not dry_run:
            if target.is_dir():
                shutil.rmtree(target)
            elif target.is_file():
                target.unlink()
        removed.append(entry['name'])
        reclaimed += entry['bytes']
    action = 'Would remove' if dry_run else 'Removed'
    log(f'[*] {action} {len(removed)} cache item(s), freeing {reclaimed / 1e6:.1f} MB')
    return {
        'dry_run': bool(dry_run),
        'removed': removed,
        'reclaimed_bytes': int(reclaimed),
        'kept_core': [e['name'] for e in audit['core']],
    }


def find_textured_mesh(project_dir: Path) -> Path | None:
    """Textured mesh (.glb or .obj) when present in OpenMVS output or packaged .lc360 mesh/ folder."""
    root = Path(project_dir)
    from_manifest = _manifest_asset(root, 'textured_mesh')
    if from_manifest is not None and from_manifest.is_file():
        return from_manifest
    for ext in ('glb', 'obj'):
        for candidate in (
            root / 'colmap_3dgs' / 'dense_openmvs' / f'mesh_textured.{ext}',
            root / 'dense_openmvs' / f'mesh_textured.{ext}',
            root / 'mesh' / f'mesh_textured.{ext}',
        ):
            if candidate.is_file():
                return candidate
    return None


def export_from_project(
    project_dir,
    formats,
    dest=None,
    *,
    include_images=None,
    build_missing: bool = False,
    dense_quality: str = 'balanced',
    mesh_format: str = 'glb',
    optimize_glb: bool = True,
    keep_dense_work: bool = False,
    sync_archive: bool = True,
    lichtfeld_max_points: int = 2_000_000,
    mcap_bag: str | Path | None = None,
    mcap_fps: float | None = None,
    mcap_rotate_180: str = 'auto',
    log=print,
) -> dict:
    """Write extra formats from a `.lc360` project file or workspace folder into `dest`. Returns {format: [files]}."""
    src_path = Path(project_dir)
    ext_deliv_dir: Path | None = None
    if src_path.is_file():
        from raven_app.project_archive import is_lc360_archive, open_lc360_workspace, resolve_deliverables_dir
        if not is_lc360_archive(src_path):
            raise ValueError(f'not a valid .lc360 project file: {src_path}')
        root = open_lc360_workspace(src_path)
        ext_deliv_dir = resolve_deliverables_dir(src_path)
        dest = Path(dest) if dest else src_path.parent / f'{src_path.stem}_exports'
    else:
        root = src_path
        dest = Path(dest) if dest else root / 'exports'
    unknown = [f for f in formats if f not in EXPORT_FORMATS]
    if unknown:
        raise ValueError(f'unknown export formats {unknown}; choose from {EXPORT_FORMATS}')
    mesh_fmt = str(mesh_format or 'glb').lower()
    if mesh_fmt not in ('glb', 'obj'):
        raise ValueError(f'mesh_format must be glb or obj, got {mesh_format!r}')
    dest.mkdir(parents=True, exist_ok=True)
    try:
        manifest = json.loads((root / PROJECT_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        manifest = {}
    insv = manifest.get('capture', {}).get('insv') or ''

    did_on_demand_build = False
    if build_missing:
        need_dense = any(f in formats for f in ('dense_ply', 'dense_laz', 'dense_las', 'dense_pcd'))
        need_mesh = 'textured_mesh' in formats
        dense_dir = root / 'colmap_3dgs' / 'dense_openmvs'
        dense_cloud_existing = find_dense_cloud(root)
        if dense_cloud_existing is None and ext_deliv_dir is not None and (ext_deliv_dir / 'dense' / 'dense_fused.ply').is_file():
            dense_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ext_deliv_dir / 'dense' / 'dense_fused.ply', dense_dir / 'dense_fused.ply')
            if (ext_deliv_dir / 'dense' / 'report.json').is_file() and not (dense_dir / 'report.json').is_file():
                shutil.copy2(ext_deliv_dir / 'dense' / 'report.json', dense_dir / 'report.json')
            dense_cloud_existing = dense_dir / 'dense_fused.ply'
        missing_dense = dense_cloud_existing is None

        mesh_candidates = [
            dense_dir / f'mesh_textured.{mesh_fmt}',
            root / 'mesh' / f'mesh_textured.{mesh_fmt}',
        ]
        if ext_deliv_dir is not None:
            mesh_candidates.append(ext_deliv_dir / 'mesh' / f'mesh_textured.{mesh_fmt}')
        existing_mesh = next((c for c in mesh_candidates if c.is_file()), None)
        already_opt = False
        for rep_cand in (
            dense_dir / 'report.json',
            root / 'cloud' / 'dense_report.json',
            (ext_deliv_dir / 'dense' / 'report.json') if ext_deliv_dir is not None else None,
        ):
            if rep_cand is not None and rep_cand.is_file():
                try:
                    mrep = json.loads(rep_cand.read_text(encoding='utf-8')).get('mesh') or {}
                    already_opt = bool(mrep.get('optimized') or mrep.get('glb_optimized'))
                    if already_opt:
                        break
                except (OSError, ValueError):
                    pass
        missing_or_unopt_mesh = (existing_mesh is None) or (mesh_fmt == 'glb' and optimize_glb and not already_opt)

        if (need_dense and missing_dense) or (need_mesh and missing_or_unopt_mesh):
            from raven_app.workflow import _run_openmvs_deliverables
            from raven_app.workflow_progress import (
                emit_step_cached,
                emit_step_done,
                emit_step_start,
                emit_workflow_plan,
            )

            colmap_dir = root / 'colmap_3dgs'
            colmap_ready = (
                (colmap_dir / 'sparse' / '0' / 'images.txt').is_file()
                and (colmap_dir / 'points3D.ply').is_file()
            )
            plan = [
                {
                    'id': 'colmap_3dgs',
                    'label': '3DGS / COLMAP dataset',
                    'status': 'cached' if colmap_ready else 'pending',
                    'reason': 'Cached 3DGS dataset' if colmap_ready else '',
                    'estimated_seconds': 0.5 if colmap_ready else 8.0,
                },
                {
                    'id': 'dense_openmvs',
                    'label': f'Dense photogrammetry (OpenMVS · {dense_quality})',
                    'status': 'cached' if not missing_dense else 'pending',
                    'reason': f'Cached dense cloud ({dense_quality})' if not missing_dense else '',
                    'estimated_seconds': 0.5 if not missing_dense else 60.0,
                },
            ]
            if need_mesh:
                plan.append({
                    'id': 'mesh_openmvs',
                    'label': f'Textured mesh ({mesh_fmt.upper()})',
                    'status': 'cached' if existing_mesh is not None else 'pending',
                    'reason': 'Cached mesh' if existing_mesh is not None else '',
                    'estimated_seconds': 0.5 if existing_mesh is not None else 30.0,
                })
                if mesh_fmt == 'glb' and optimize_glb:
                    plan.append({
                        'id': 'optimize_glb',
                        'label': 'Optimize GLB (Web/Draco)',
                        'status': 'pending',
                        'estimated_seconds': 12.0,
                    })
            plan.append({
                'id': 'export_deliverables',
                'label': 'Export final deliverables',
                'status': 'pending',
                'estimated_seconds': 3.0,
            })
            if src_path.is_file() and sync_archive:
                plan.append({
                    'id': 'project_save',
                    'label': 'Save .lc360 project',
                    'status': 'pending',
                    'estimated_seconds': 5.0,
                })
            emit_workflow_plan(plan)

            if colmap_ready:
                emit_step_cached('colmap_3dgs', '3DGS / COLMAP dataset', 'Cached 3DGS dataset')
            else:
                emit_step_start('colmap_3dgs', '3DGS / COLMAP dataset')
                colmap_from_poses(root, colmap_dir, log=log)
                emit_step_done('colmap_3dgs', '3DGS dataset ready')

            res = _run_openmvs_deliverables(
                root,
                colmap_dir,
                dense_quality=str(dense_quality or 'balanced'),
                dense_mesh=mesh_fmt if need_mesh else None,
                optimize_glb=bool(optimize_glb and need_mesh and mesh_fmt == 'glb'),
                keep_dense_work=bool(keep_dense_work),
                rebuild=set(),
                run_record={'run_id': str(time.time_ns()), 'mode': 'on_demand_export'},
                deliverables_out_dir=ext_deliv_dir,
            )
            if isinstance(res, dict) and res.get('status') == 'failed':
                raise RuntimeError(str(res.get('reason') or 'OpenMVS build failed'))
            did_on_demand_build = True
            emit_step_start('export_deliverables', 'Export final deliverables')

    made: dict[str, list[str]] = {}
    cloud = find_colored_cloud(root)
    cloud_data = None
    if 'ply' in formats:
        if cloud is None:
            raise ValueError('the project has no coloured cloud to export')
        out = dest / f'{cloud.stem}.ply'
        if cloud.suffix.lower() == '.ply':
            shutil.copy2(cloud, out)
        else:
            from raven_app.cloud_export import save_cloud
            from raven_app.cloud_io import load_cloud
            cloud_data = cloud_data or load_cloud(cloud)
            save_cloud(cloud_data, out, formats='ply', overwrite=True)
        made['ply'] = [str(out)]
        log(f'[+] {out}')
    for fmt in (f for f in formats if f in ('pcd', 'laz', 'las')):
        if cloud is None:
            raise ValueError('the project has no coloured cloud to convert')
        from raven_app.cloud_export import save_cloud
        from raven_app.cloud_io import load_cloud
        cloud_data = cloud_data or load_cloud(cloud)
        out = dest / f'{cloud.stem}.{fmt}'
        save_cloud(cloud_data, out, formats=fmt, overwrite=True)
        made[fmt] = [str(out)]
        log(f'[+] {out}')
    if 'dense_ply' in formats:
        dense_cloud = find_dense_cloud(root)
        if dense_cloud is None and ext_deliv_dir is not None and (ext_deliv_dir / 'dense' / 'dense_fused.ply').is_file():
            dense_cloud = ext_deliv_dir / 'dense' / 'dense_fused.ply'
        if dense_cloud is None:
            raise ValueError('the project has no OpenMVS dense fused cloud to export')
        out = dest / f'{dense_cloud.stem}.ply'
        shutil.copy2(dense_cloud, out)
        made['dense_ply'] = [str(out)]
        log(f'[+] {out}')
    dense_fmts = [f for f in formats if f in ('dense_laz', 'dense_las', 'dense_pcd')]
    if dense_fmts:
        dense_cloud = find_dense_cloud(root)
        if dense_cloud is None and ext_deliv_dir is not None and (ext_deliv_dir / 'dense' / 'dense_fused.ply').is_file():
            dense_cloud = ext_deliv_dir / 'dense' / 'dense_fused.ply'
        if dense_cloud is None:
            raise ValueError('the project has no OpenMVS dense fused cloud to convert')
        from raven_app.cloud_export import save_cloud
        from raven_app.cloud_io import load_cloud
        dense_data = load_cloud(dense_cloud)
        for fmt in dense_fmts:
            ext = fmt.split('_', 1)[1]
            out = dest / f'{dense_cloud.stem}.{ext}'
            save_cloud(dense_data, out, formats=ext, overwrite=True)
            made[fmt] = [str(out)]
            log(f'[+] {out}')
    if 'textured_mesh' in formats:
        mesh_pref = [
            root / 'colmap_3dgs' / 'dense_openmvs' / f'mesh_textured.{mesh_fmt}',
            root / 'mesh' / f'mesh_textured.{mesh_fmt}',
        ]
        if ext_deliv_dir is not None:
            mesh_pref.append(ext_deliv_dir / 'mesh' / f'mesh_textured.{mesh_fmt}')
        tm = next((c for c in mesh_pref if c.is_file()), None)
        if tm is None:
            tm = find_textured_mesh(root)
        if tm is None and ext_deliv_dir is not None:
            for ext in ('glb', 'obj'):
                cand = ext_deliv_dir / 'mesh' / f'mesh_textured.{ext}'
                if cand.is_file():
                    tm = cand
                    break
        if tm is None:
            raise ValueError('the project has no OpenMVS textured mesh to export')
        written_mesh = []
        out_mesh = dest / tm.name
        shutil.copy2(tm, out_mesh)
        written_mesh.append(str(out_mesh))
        if tm.suffix.lower() == '.obj':
            for companion in sorted(tm.parent.iterdir()):
                if (companion.is_file() and companion != tm
                        and companion.stem.startswith(tm.stem)
                        and companion.suffix.lower() in {'.mtl', '.png', '.jpg', '.jpeg'}):
                    out_comp = dest / companion.name
                    shutil.copy2(companion, out_comp)
                    written_mesh.append(str(out_comp))
        made['textured_mesh'] = written_mesh
        log(f'[+] {out_mesh}')
    if 'lc360' in formats:
        pkg_name = root.name if root.suffix.lower() == '.lc360' else f'{root.name}.lc360'
        pkg = package_lc360(root, dest / pkg_name, log=log)
        made['lc360'] = [str(pkg)]
    if 'lc360_archive' in formats:
        from raven_app.project_archive import pack_lc360_archive
        arch_name = src_path.name if src_path.suffix.lower() == '.lc360' else f'{src_path.name}.lc360'
        arch = pack_lc360_archive(root, dest / arch_name, log=log)
        made['lc360_archive'] = [str(arch)]
    if 'colmap' in formats:
        out_colmap = dest / 'colmap_3dgs'
        poses_path = _manifest_asset(root, 'camera_poses')
        if poses_path is None and (root / 'cameras' / 'poses.json').is_file():
            poses_path = root / 'cameras' / 'poses.json'
        images_src = _manifest_asset(root, 'images')
        if images_src is None and (root / 'images').is_dir():
            images_src = root / 'images'
        if poses_path is not None and poses_path.is_file() and images_src is not None and images_src.is_dir():
            colmap_from_poses(root, out_colmap, poses_path=poses_path, images_dir=images_src,
                              include_images=include_images, log=log)
        else:
            calib = _manifest_asset(root, 'calibration')
            if calib is None or not calib.is_file():
                for cand_name in ('rig_calibration.json', 'rig_profile_adapted.json'):
                    if (root / cand_name).is_file():
                        calib = root / cand_name
                        break
            if calib is None or not calib.is_file():
                raise ValueError(
                    'COLMAP export requires cameras/poses.json (with images/) or rig_calibration.json in the project folder'
                )
            from raven_app.workflow import export_colmap_3dgs
            dt_sync = float(manifest.get('dt_sync_seconds', 0.0))
            masks_dir = _manifest_asset(root, 'masks')
            if masks_dir is None or not masks_dir.is_dir():
                masks_dir = root / 'masks' if (root / 'masks').is_dir() else None
            third_cfgs = None
            for aux_name in ('third_camera_calibrated.json', 'third_camera.json'):
                if (root / aux_name).is_file():
                    from raven_app.third_camera import load_third_camera_configs
                    third_cfgs = load_third_camera_configs(root / aux_name)
                    break
            export_colmap_3dgs(root, calib, dt_sync=dt_sync, masks_dir=masks_dir,
                               third_camera=third_cfgs, export_path=out_colmap,
                               include_images=include_images)
        made['colmap'] = [str(out_colmap)]
        log(f'[+] COLMAP 3DGS dataset exported to {out_colmap}')
    for prog in ('realityscan', 'metashape', 'lichtfeld'):
        if prog in formats:
            colmap_candidates = [root / 'colmap_3dgs', dest / 'colmap_3dgs']
            manifest_colmap = _manifest_asset(root, 'colmap')
            if manifest_colmap is not None and manifest_colmap.is_dir():
                colmap_candidates.insert(0, manifest_colmap.parent.parent)
            colmap_dir = next(
                (
                    c for c in colmap_candidates
                    if (c / 'sparse' / '0' / 'images.txt').is_file() or (c / 'sparse' / '0' / 'images.bin').is_file()
                ),
                None,
            )
            def _run_colmap_handoff(src_colmap: Path) -> Path:
                if prog == 'lichtfeld':
                    from raven_app.lichtfeld_export import export_lichtfeld
                    return export_lichtfeld(
                        src_colmap,
                        out_dir=dest / 'lichtfeld',
                        max_points=lichtfeld_max_points,
                        log=log,
                    )
                from raven_app.photogrammetry_export import export_for
                return export_for(prog, src_colmap, out_dir=dest / prog, log=log)

            if colmap_dir is not None:
                out_dir = _run_colmap_handoff(colmap_dir)
            else:
                poses_path = _manifest_asset(root, 'camera_poses')
                if poses_path is None and (root / 'cameras' / 'poses.json').is_file():
                    poses_path = root / 'cameras' / 'poses.json'
                images_src = _manifest_asset(root, 'images')
                if images_src is None and (root / 'images').is_dir():
                    images_src = root / 'images'
                if poses_path is None or not poses_path.is_file() or images_src is None or not images_src.is_dir():
                    raise ValueError(f'{prog} export requires a COLMAP dataset (export colmap first)')
                with tempfile.TemporaryDirectory(prefix=f'.{prog}_colmap_', dir=str(dest)) as tmp_stage:
                    staged_colmap = colmap_from_poses(
                        root, Path(tmp_stage) / 'colmap_3dgs',
                        poses_path=poses_path, images_dir=images_src,
                        write_binary=False, log=lambda *_: None,
                    )
                    out_dir = _run_colmap_handoff(staged_colmap)
            made[prog] = [str(out_dir)]
    if 'lichtfeld_mcap' in formats:
        from raven_app.lichtfeld_mcap_export import export_lichtfeld_mcap
        out_mcap = export_lichtfeld_mcap(
            root,
            bag_path=Path(mcap_bag) if mcap_bag else None,
            out_dir=dest / 'lichtfeld_mcap',
            fps=mcap_fps,
            rotate_180=mcap_rotate_180,
            log=log,
        )
        made['lichtfeld_mcap'] = [str(out_mcap)]
    if 'trajectory' in formats:
        traj = find_trajectory(root)
        if traj is None:
            raise ValueError('the project has no SLAM trajectory')
        out_tum = dest / 'trajectory_tum.txt'
        shutil.copyfile(traj, out_tum)
        out_csv = dest / 'trajectory.csv'
        np.savetxt(out_csv, np.loadtxt(traj, comments='#', ndmin=2), delimiter=',',
                   header='t,x,y,z,qx,qy,qz,qw', comments='', fmt='%.9f')
        made['trajectory'] = [str(out_tum), str(out_csv)]
        log(f'[+] {out_tum}')
    if 'gps' in formats or 'georef' in formats:
        if not insv or not Path(insv).is_file():
            raise ValueError('GPS and georeferencing need the original INSV video; it was not recorded in this '
                             'project or is no longer at its place')
    if 'gps' in formats:
        from raven_app.workflow import process_gps_metadata
        report = process_gps_metadata(insv, dest / 'gps', ('geojson', 'gpx', 'csv'))
        if report.get('status') != 'complete':
            raise ValueError('the INSV carries no valid GPS fixes')
        made['gps'] = [str(p) for p in (dest / 'gps').rglob('*') if p.is_file()]
        log(f"[+] GPS: {report.get('unique_fixes')} fixes in {dest / 'gps'}")
    if 'georef' in formats:
        if cloud is None:
            raise ValueError('the project has no coloured cloud to georeference')
        from raven_app.automatic_georeference import automatic_georeference
        from raven_app.georeference import calculate_insv_gps, recorded_dt_sync
        out = dest / 'georeferenced'
        automatic_georeference(insv, out, candidate_clouds=[cloud], formats=('laz', 'geojson'),
                               trajectory_path=find_trajectory(root), gps_info=calculate_insv_gps(insv),
                               dt_sync=recorded_dt_sync([root], insv))
        made['georef'] = [str(p) for p in out.rglob('*') if p.is_file()]
        log(f'[+] Georeferenced outputs in {out}')

    if did_on_demand_build:
        from raven_app.workflow_progress import emit_step_done, emit_step_start
        emit_step_done('export_deliverables', dest.name)
        if find_colored_cloud(root) is not None:
            try:
                cap = manifest.get('capture') or {}
                write_project(
                    root,
                    dt_sync=float(manifest.get('dt_sync_seconds', 0.0)),
                    scanner=str(cap.get('scanner') or ''),
                    rig_profile=str(cap.get('rig_profile') or ''),
                    insv=str(insv or ''),
                    app_version=str((manifest.get('created_by') or {}).get('version') or 'dev'),
                )
            except Exception:
                pass
        if src_path.is_file() and sync_archive:
            emit_step_start('project_save', 'Save .lc360 project')
            from raven_app.project_archive import sync_workspace_to_archive
            sync_workspace_to_archive(root, src_path, log=log)
            emit_step_done('project_save', src_path.name)
    return made


def is_project_dir(path: Path | str) -> bool:
    """True when `path` is a folder containing a LidarCamera360 manifest, workspace, or run log."""
    root = Path(path)
    if not root.is_dir():
        return False
    return any((root / name).is_file() for name in (PROJECT_FILE, WORKSPACE_FILE, 'workflow_config.json'))


def is_project_path(path: Path | str | None) -> bool:
    """True when `path` is either a single-file `.lc360` archive or a project/workspace folder."""
    if not path:
        return False
    p = Path(path)
    if p.is_file():
        from raven_app.project_archive import is_lc360_archive
        return is_lc360_archive(p)
    return is_project_dir(p)


def save_workspace_state(project_dir: Path | str, state: dict) -> Path:
    """Persist GUI workspace settings atomically in `project_dir / workspace.json`."""
    root = Path(project_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / WORKSPACE_FILE
    payload = {
        'schema': WORKSPACE_SCHEMA,
        'version': '1.0',
        'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'ui_state': dict(state),
    }
    tmp = target.with_name(f'.{target.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _pick_existing_path(*candidates: object) -> str:
    for item in candidates:
        if isinstance(item, dict):
            item = item.get('path')
        if item and isinstance(item, str) and Path(item).exists():
            return str(Path(item))
    return ''


def load_workspace_state(project_dir: Path | str) -> dict:
    """Load saved GUI workspace state from a `.lc360` archive file or project folder."""
    root = Path(project_dir).resolve()
    if root.is_file():
        from raven_app.project_archive import inspect_lc360_archive, is_lc360_archive
        if is_lc360_archive(root):
            info = inspect_lc360_archive(root)
            state = dict(info.get('workspace_state') or {})
            manifest = info.get('manifest') or {}
            capture_cfg = manifest.get('capture') or {}
            if not state.get('insv') and capture_cfg.get('insv') and Path(str(capture_cfg['insv'])).exists():
                state['insv'] = str(capture_cfg['insv'])
            if 'scanner_index' not in state:
                scanner = str(capture_cfg.get('scanner') or '').lower()
                if scanner == 'eagle':
                    state['scanner_index'] = 1
                elif scanner == 'raven':
                    state['scanner_index'] = 2
            state['project_file'] = str(root)
            return state
        return {}
    ws_path = root / WORKSPACE_FILE
    if ws_path.is_file():
        try:
            data = json.loads(ws_path.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('ui_state'), dict):
                state = dict(data['ui_state'])
                state.setdefault('output_dir', str(root))
                return state
        except (OSError, ValueError):
            pass

    state: dict = {'output_dir': str(root)}
    manifest: dict = {}
    if (root / PROJECT_FILE).is_file():
        try:
            manifest = json.loads((root / PROJECT_FILE).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest = {}

    runs_cfg: dict = {}
    wf_cfg_path = root / 'workflow_config.json'
    if wf_cfg_path.is_file():
        try:
            wf_data = json.loads(wf_cfg_path.read_text(encoding='utf-8'))
            runs = wf_data.get('runs') or []
            if runs and isinstance(runs[-1], dict):
                runs_cfg = runs[-1]
        except (OSError, ValueError):
            runs_cfg = {}

    paths_cfg = runs_cfg.get('paths') or {}
    settings_cfg = runs_cfg.get('settings') or {}
    capture_cfg = manifest.get('capture') or {}

    lidar_bag = _pick_existing_path(
        paths_cfg.get('bag'),
        *sorted(root.glob('LIDAR_*.bag')),
        *sorted(root.glob('PCL_*.bag')),
    )
    image_bag = _pick_existing_path(
        paths_cfg.get('image_bag'),
        *sorted(root.glob('IMAGE_*.bag')),
    )
    gps_file = _pick_existing_path(
        paths_cfg.get('gps_file'),
        *sorted(root.glob('GPS_*.bag')),
        *sorted(root.glob('RTK_*.bin')),
    )
    insv = _pick_existing_path(
        paths_cfg.get('insv'),
        capture_cfg.get('insv'),
        *sorted(root.glob('*.insv')),
        *sorted(root.glob('*.mp4')),
    )
    if lidar_bag:
        state['bag'] = lidar_bag
    if image_bag:
        state['image_bag'] = image_bag
    if gps_file:
        state['gps_file'] = gps_file
    if insv:
        state['insv'] = insv

    scanner = str(capture_cfg.get('scanner') or '').lower()
    if scanner in ('eagle',):
        state['scanner_index'] = 1
    elif scanner in ('raven',):
        state['scanner_index'] = 2

    if 'lio' in settings_cfg:
        state['lio'] = bool(settings_cfg['lio'])
    if settings_cfg.get('threads') is not None:
        state['threads'] = int(settings_cfg['threads'])
    if settings_cfg.get('lidar_topic'):
        state['lidar_topic'] = str(settings_cfg['lidar_topic'])
    if settings_cfg.get('imu_topic'):
        state['imu_topic'] = str(settings_cfg['imu_topic'])
    if settings_cfg.get('dt_override_seconds') is not None:
        state['auto_sync'] = False
        state['dt'] = str(settings_cfg['dt_override_seconds'])

    fps_map = settings_cfg.get('fps_by_camera') or {}
    if isinstance(fps_map, dict) and fps_map.get('cam0') is not None:
        state['fps'] = float(fps_map['cam0'])

    method = str(settings_cfg.get('method') or '').lower()
    if method in ('sfm', 'direct', 'all'):
        state['method_index'] = {'sfm': 0, 'direct': 1, 'all': 2}[method]

    photo = settings_cfg.get('photometric') or {}
    if isinstance(photo, dict) and photo.get('mode') in ('off', 'loglinear', 'ppisp-bilateral'):
        state['photometric'] = photo['mode']
        if photo.get('parameters'):
            state['photometric_params'] = str(photo['parameters'])

    if 'recalibrate' in settings_cfg:
        state['recalibrate'] = bool(settings_cfg['recalibrate'])
    rig_rel = capture_cfg.get('rig_profile') or runs_cfg.get('rig_profile')
    if rig_rel:
        rig_candidate = (root / rig_rel) if not Path(str(rig_rel)).is_absolute() else Path(str(rig_rel))
        state['rig_profile'] = str(rig_candidate if rig_candidate.exists() else Path(str(rig_rel)).name)

    masks_cfg = settings_cfg.get('masks') or {}
    if 'generate_person_masks' in masks_cfg:
        state['mask_persons'] = bool(masks_cfg['generate_person_masks'])
    if masks_cfg.get('backend') in ('vulkan', 'tensorrt'):
        state['mask_backend'] = masks_cfg['backend']
    if settings_cfg.get('operator_radius_m') is not None:
        state['operator_radius'] = float(settings_cfg['operator_radius_m'])
    if 'use_vulkan' in settings_cfg:
        state['vulkan'] = bool(settings_cfg['use_vulkan'])

    deliv = settings_cfg.get('deliverables') or {}
    if 'ply' in deliv:
        state['export_ply'] = bool(deliv['ply'])
    if 'pcd' in deliv:
        state['export_pcd'] = bool(deliv['pcd'])
    if 'colmap_3dgs' in deliv:
        state['export_colmap'] = bool(deliv['colmap_3dgs'])
    if settings_cfg.get('seed_percent') is not None:
        state['seed_percent'] = int(round(float(settings_cfg['seed_percent'])))

    return state
