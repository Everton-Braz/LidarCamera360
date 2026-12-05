"""Fast LiDAR-guided sky masking for pre-SfM feature exclusion."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Optional

import numpy as np

from raven_app import openmvs_dense as od
from raven_app.photo_alignment import rig_poses

MANIFEST_VERSION = 1


def _path_stat_sig(path: Path) -> list:
    stat = path.stat()
    return [str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)]


def _base_masks_signature(base_masks_dir: Optional[Path]) -> Optional[dict]:
    if base_masks_dir is None or not Path(base_masks_dir).is_dir():
        return None
    root = Path(base_masks_dir)
    manifest = root / 'manifest.json'
    if manifest.is_file():
        return {
            'dir': str(root.resolve()),
            'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
    entries = sorted(
        (p.relative_to(root).as_posix(), int(p.stat().st_size), int(p.stat().st_mtime_ns))
        for p in root.rglob('*.png') if p.is_file()
    )
    digest = hashlib.sha256(json.dumps(entries).encode('utf-8')).hexdigest()
    return {'dir': str(root.resolve()), 'tree_sha256': digest}


def _resolve_base_mask(base_masks_dir: Optional[Path], image_rel_name: str) -> Optional[Path]:
    if base_masks_dir is None:
        return None
    root = Path(base_masks_dir)
    for candidate in (root / f'{image_rel_name}.png', root / Path(image_rel_name).with_suffix('.png')):
        if candidate.is_file():
            return candidate
    return None


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _decode_flag_for_size(width: int, height: int) -> int:
    import cv2
    side = min(int(width), int(height))
    if side >= 1600:
        return cv2.IMREAD_REDUCED_COLOR_4
    if side >= 900:
        return cv2.IMREAD_REDUCED_COLOR_2
    return cv2.IMREAD_COLOR


def prepare_sfm_sky_masks(
    dataset_dir: Path,
    calib_path: Optional[Path],
    fps: float,
    dt_sync: float,
    *,
    base_masks_dir: Optional[Path] = None,
    threads: int = 8,
    log=print,
) -> Optional[Path]:
    """Create combined person+sky masks under ``dataset_dir/sfm_masks`` when open sky is present.

    Reuses the LiDAR sky geometry detector and equirect/fisheye remapping from
    :mod:`raven_app.openmvs_dense` and rigid camera poses from :func:`raven_app.photo_alignment.rig_poses`.
    Indoor scenes exit cleanly in ~1 s without decoding JPEGs or writing ``sfm_masks/``;
    ``base_masks_dir`` is never mutated.
    """
    import cv2
    from scipy.ndimage import binary_fill_holes
    from scripts.pipeline_auto_calibrator_and_colorizer import (
        active_slam_dir,
        get_slam_trajectory_path,
        load_pcd,
    )

    t0 = time.perf_counter()
    dataset_dir = Path(dataset_dir)
    base_masks = Path(base_masks_dir).resolve() if base_masks_dir is not None else None
    if calib_path is None or not Path(calib_path).is_file():
        return base_masks

    pcd_path = active_slam_dir(dataset_dir) / 'pcd' / 'all_raw_points.pcd'
    trj_path = get_slam_trajectory_path(dataset_dir)
    if not pcd_path.is_file() or not trj_path.is_file():
        return base_masks

    try:
        calib_dict = json.loads(Path(calib_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return base_masks

    cameras, images, _ = rig_poses(dataset_dir, calib_dict, fps, dt_sync)
    if not cameras or not images:
        return base_masks

    image_paths = {name: dataset_dir / 'images' / Path(name) for name, _, _, _ in images}
    if not all(path.is_file() for path in image_paths.values()):
        return base_masks

    sfm_masks_dir = dataset_dir / 'sfm_masks'
    manifest_path = sfm_masks_dir / 'manifest.json'
    signature = {
        'schema': MANIFEST_VERSION,
        'pcd': _path_stat_sig(pcd_path),
        'trajectory': _path_stat_sig(trj_path),
        'calib': _path_stat_sig(Path(calib_path)),
        'fps': round(float(fps), 4),
        'dt_sync': round(float(dt_sync), 4),
        'base_masks': _base_masks_signature(base_masks),
        'images': [[name, int(path.stat().st_size), int(path.stat().st_mtime_ns)]
                   for name, path in image_paths.items()],
    }
    if manifest_path.is_file():
        try:
            saved = json.loads(manifest_path.read_text(encoding='utf-8'))
            if saved.get('signature') == signature:
                sky_frames = int(saved.get('sky_frames', 0))
                if sky_frames == 0:
                    return base_masks
                expected = saved.get('files', ())
                if expected and all((sfm_masks_dir / rel).is_file() for rel in expected):
                    log(f"[*] Reusing {sky_frames} pre-SfM sky mask(s) from {sfm_masks_dir}")
                    return sfm_masks_dir
        except (OSError, ValueError):
            pass

    pts = load_pcd(pcd_path)
    if pts is None or not len(pts):
        return base_masks
    step = max(1, len(pts) // 1_200_000)
    pts_sub = pts[::step]
    surface = pts_sub[od._voxel_thin(pts_sub, 0.12)]
    if not len(surface):
        return base_masks

    sky_rays = od.equidistant_rays(od.SKY_SIZE)
    sky_theta = sky_rays[1]
    spec = {'kind': 'fisheye', 'width': od.SKY_SIZE, 'height': od.SKY_SIZE}
    half_fov = od.FISHEYE_FOV / 2.0
    cam_cache = {}
    for cid, (model, w, h, params) in cameras.items():
        mx, my, _ = od.build_remap(model, w, h, params, od.SKY_SIZE, od.equidistant_rays)
        sky_valid = (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1) & (sky_theta <= half_fov)
        cam_cache[cid] = {
            'model': model,
            'w': int(w),
            'h': int(h),
            'params': params,
            'mx': mx,
            'my': my,
            'sky_valid': sky_valid,
            'flag': _decode_flag_for_size(w, h),
        }

    dilate_kernel = np.ones((5, 5), np.uint8)
    max_workers = min(max(1, int(threads)), max(1, os.cpu_count() or 4))

    def detect_one(item):
        name, cid, R_cw, C_w = item
        info = cam_cache[cid]
        sky_valid = info['sky_valid']
        support = od.sky_lidar_support(R_cw, C_w, surface, *sky_rays, valid_mask=sky_valid)
        if support is None:
            return None
        photo = od._read_image(image_paths[name], info['flag'])
        sx = photo.shape[1] / float(info['w'])
        sy = photo.shape[0] / float(info['h'])
        small_eq = cv2.remap(
            photo,
            (info['mx'] + 0.5) * sx - 0.5,
            (info['my'] + 0.5) * sy - 0.5,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        sky = od.sky_mask(
            small_eq, R_cw, C_w, surface, *sky_rays,
            valid_mask=sky_valid, lidar_support=support,
        ) & sky_valid
        if not sky.any():
            return None
        no_lidar = support[0] == 0
        sky = binary_fill_holes(sky) & sky_valid & no_lidar
        sky = (cv2.dilate(sky.astype(np.uint8), dilate_kernel) > 0) & sky_valid & no_lidar
        if not sky.any():
            return None
        pct = float(sky.sum() / max(1, sky_valid.sum()))
        return name, cid, sky, pct

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        detections = [res for res in pool.map(detect_one, images) if res is not None]

    if not detections:
        log(f"[*] Pre-SfM sky check: no open sky detected ({time.perf_counter() - t0:.1f}s); keeping existing masks.")
        return base_masks

    if sfm_masks_dir.exists():
        shutil.rmtree(sfm_masks_dir, ignore_errors=True)
    sfm_masks_dir.mkdir(parents=True, exist_ok=True)

    sky_cids = {cid for _, cid, _, _ in detections}
    inv_remaps = {
        cid: od.build_inverse_sky_remap(
            cam_cache[cid]['model'],
            cam_cache[cid]['w'],
            cam_cache[cid]['h'],
            cam_cache[cid]['params'],
            spec,
        )
        for cid in sky_cids
    }

    written_rel = set()

    def write_one(det):
        name, cid, sky, _pct = det
        info = cam_cache[cid]
        w, h = info['w'], info['h']
        orig_sky = od._sky_mask_original_coords(
            sky, info['model'], w, h, info['params'], spec, inv_remap=inv_remaps[cid],
        )
        base_mask_file = _resolve_base_mask(base_masks, name)
        if base_mask_file is not None:
            orig_mask = od._read_image(base_mask_file, cv2.IMREAD_GRAYSCALE)
            if orig_mask.shape != (h, w):
                orig_mask = cv2.resize(orig_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            combined = np.where(orig_mask > 127, np.uint8(255), np.uint8(0))
            combined[orig_sky] = 0
        else:
            combined = np.where(orig_sky, np.uint8(0), np.uint8(255))
        rel = f'{name}.png'
        dst = sfm_masks_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        od._write_image(dst, combined, cv2.IMWRITE_PNG_COMPRESSION, 1)
        return rel

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for rel in pool.map(write_one, detections):
            written_rel.add(rel)

    if base_masks is not None and base_masks.is_dir():
        for src in base_masks.rglob('*.png'):
            if not src.is_file():
                continue
            rel = src.relative_to(base_masks).as_posix()
            if rel in written_rel:
                continue
            _link_or_copy(src, sfm_masks_dir / rel)
            written_rel.add(rel)

    manifest = {
        'version': MANIFEST_VERSION,
        'signature': signature,
        'sky_frames': len(detections),
        'total_frames': len(images),
        'mean_sky_pct': round(100.0 * float(np.mean([d[3] for d in detections])), 2),
        'files': sorted(written_rel),
    }
    _atomic_write_json(manifest_path, manifest)
    log(
        f"[+] Pre-SfM sky masks: masked sky in {len(detections)}/{len(images)} frames "
        f"(mean {manifest['mean_sky_pct']:.1f}% sky) in {time.perf_counter() - t0:.1f}s -> {sfm_masks_dir}"
    )
    return sfm_masks_dir
