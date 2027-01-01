"""Per-stage caching, fingerprinting, and deliverable readiness inspection for LidarCamera360.

Tracks deterministic input signatures for every pipeline stage in ``stage_cache.json`` so
subsequent runs (including runs opened from a compacted ``.lc360`` project archive on another day)
reuse every already-completed stage instead of recomputing it.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STAGE_CACHE_FILE = "stage_cache.json"
STAGE_CACHE_VERSION = 1


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_fingerprint(
    path: Path | str | None,
    *,
    hash_small_bytes: int = 2_000_000,
    include_name: bool = True,
) -> dict | None:
    """Fast, content-based fingerprint immune to mtime changes across archive pack/unpack.

    Small files (<= 2 MB) are hashed completely with SHA-256; large files hash their size plus
    the first and last 64 KiB (< 0.5 ms even on multi-GB bags/clouds).
    """
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    size = int(st.st_size)
    info: dict[str, Any] = {
        "size": size,
    }
    if include_name:
        info["name"] = p.name
    try:
        if size <= hash_small_bytes:
            info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            chunk = 65536
            h = hashlib.sha256()
            h.update(str(size).encode("ascii"))
            with p.open("rb") as f:
                h.update(f.read(chunk))
                if size > chunk:
                    f.seek(max(0, size - chunk))
                    h.update(f.read(chunk))
            info["sample_sha256"] = h.hexdigest()
    except OSError:
        info["mtime_ns"] = int(st.st_mtime_ns)
    return info


def dir_image_count(directory: Path | str | None, exts: tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> int:
    if not directory:
        return 0
    root = Path(directory)
    if not root.is_dir():
        return 0
    ext_set = {e.lower() for e in exts}
    count = 0
    try:
        for item in root.rglob("*"):
            if item.is_file() and item.suffix.lower() in ext_set:
                count += 1
    except OSError:
        pass
    return count


def load_stage_cache(root: Path | str) -> dict:
    """Load ``stage_cache.json`` from ``root`` (or return an empty structure)."""
    path = Path(root) / STAGE_CACHE_FILE
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("stages"), dict):
                return data
        except (OSError, ValueError):
            pass
    return {"version": STAGE_CACHE_VERSION, "stages": {}}


def save_stage_cache(root: Path | str, cache: dict) -> Path:
    """Atomically write ``stage_cache.json`` into ``root``."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    target = root_path / STAGE_CACHE_FILE
    payload: dict[str, Any] = {
        "version": STAGE_CACHE_VERSION,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stages": dict(cache.get("stages") or {}),
    }
    if isinstance(cache.get("meta"), dict) and cache["meta"]:
        payload["meta"] = dict(cache["meta"])
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def record_stage(
    root: Path | str,
    stage_id: str,
    signature: str,
    *,
    status: str = "completed",
    meta: dict | None = None,
) -> dict:
    """Update and persist a single stage entry in ``stage_cache.json``."""
    cache = load_stage_cache(root)
    stages = cache.setdefault("stages", {})
    stages[stage_id] = {
        "signature": str(signature),
        "status": str(status),
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": dict(meta or {}),
    }
    save_stage_cache(root, cache)
    return cache


def get_stage_entry(root: Path | str, stage_id: str) -> dict | None:
    cache = load_stage_cache(root)
    entry = (cache.get("stages") or {}).get(stage_id)
    return entry if isinstance(entry, dict) else None


def is_stage_cached(
    root: Path | str,
    stage_id: str,
    signature: str,
    required_paths: list[Path | str] | tuple[Path | str, ...] = (),
) -> bool:
    """True when ``stage_id`` matches ``signature`` and all required output files exist."""
    entry = get_stage_entry(root, stage_id)
    if not entry or entry.get("status") != "completed" or entry.get("signature") != signature:
        return False
    for item in required_paths:
        p = Path(item)
        if not p.exists():
            return False
        if p.is_file():
            try:
                if p.stat().st_size <= 0:
                    return False
            except OSError:
                return False
    return True


def _active_slam_fingerprint(root: Path) -> dict | None:
    from raven_app.project import active_slam_dir, find_trajectory

    slam = active_slam_dir(root)
    if slam is not None:
        pcd = slam / "pcd" / "all_raw_points.pcd"
        traj = find_trajectory(root)
        # Omit directory name (e.g. slam_raw_* vs slam_cached after .lc360 unpack) so signatures stay stable.
        return {
            "pcd": file_fingerprint(pcd, hash_small_bytes=0, include_name=False),
            "trajectory": file_fingerprint(traj, hash_small_bytes=0, include_name=False),
        }
    traj = find_trajectory(root)
    if traj is not None:
        return {"pcd": None, "trajectory": file_fingerprint(traj, hash_small_bytes=0, include_name=False)}
    return None


def compute_slam_signature(
    bag_path: Path | str | None,
    *,
    lio: bool,
    lidar_topic: str,
    imu_topic: str,
    timelapse_profile: Any,
    revisit_refinement: bool,
    coarse_map_voxel_m: float | None = None,
) -> str:
    return _sha256_json({
        "bag": file_fingerprint(bag_path, hash_small_bytes=0, include_name=False),
        "lio": bool(lio),
        "lidar_topic": str(lidar_topic or ""),
        "imu_topic": str(imu_topic or ""),
        "timelapse_profile": timelapse_profile,
        "revisit_refinement": bool(revisit_refinement),
        "coarse_map_voxel_m": None if coarse_map_voxel_m is None else round(float(coarse_map_voxel_m), 4),
    })


def compute_masks_signature(
    output_dir: Path | str,
    *,
    backend: str,
    threshold: float,
    margin: float,
    mask_config: Any = None,
) -> str:
    root = Path(output_dir)
    return _sha256_json({
        "frames": file_fingerprint(root / "images" / "frames.json"),
        "image_count": dir_image_count(root / "images"),
        "backend": str(backend or "vulkan"),
        "threshold": round(float(threshold), 4),
        "margin": round(float(margin), 4),
        "mask_config": mask_config if isinstance(mask_config, dict) else file_fingerprint(mask_config, include_name=False),
    })


def compute_sync_signature(
    bag_path: Path | str | None,
    insv_path: Path | str | None,
    *,
    imu_topic: str,
    dt_override: float | None,
) -> str:
    return _sha256_json({
        "bag": file_fingerprint(bag_path, hash_small_bytes=0),
        "insv": file_fingerprint(insv_path, hash_small_bytes=0),
        "imu_topic": str(imu_topic or ""),
        "dt_override": None if dt_override is None else round(float(dt_override), 6),
    })


def compute_sfm_alignment_signature(
    output_dir: Path | str,
    *,
    fps: float,
    dt_sync: float,
    dt_locked: bool,
    recalibrate: bool,
    method: str,
    profile: str | None = None,
    calib_json: Path | str | None = None,
    third_cfgs: list | tuple = (),
) -> str:
    root = Path(output_dir)
    sparse_dir = root / "sparse" / "0"
    return _sha256_json({
        "slam": _active_slam_fingerprint(root),
        "frames": file_fingerprint(root / "images" / "frames.json"),
        "sparse_points": file_fingerprint(sparse_dir / "points3D.bin", hash_small_bytes=0),
        "sparse_images": file_fingerprint(sparse_dir / "images.bin", hash_small_bytes=0),
        "sparse_cameras": file_fingerprint(sparse_dir / "cameras.bin", hash_small_bytes=0),
        "fps": round(float(fps), 4),
        "dt_sync": round(float(dt_sync), 6),
        "dt_locked": bool(dt_locked),
        "recalibrate": bool(recalibrate),
        "method": str(method),
        "profile": str(profile or ""),
        "calib_json": file_fingerprint(calib_json, include_name=False),
        "third_cameras": [
            getattr(c, "camera_name", str(c)) for c in (third_cfgs or ())
        ],
    })


def compute_dynamic_filter_signature(output_dir: Path | str) -> str:
    root = Path(output_dir)
    return _sha256_json({
        "slam": _active_slam_fingerprint(root),
    })


def compute_colorize_signature(
    output_dir: Path | str,
    *,
    method: str,
    fps: float,
    dt_sync: float,
    calib_path: Path | str | None,
    use_vulkan: bool,
    masks_dir: Path | str | None,
    operator_radius: float,
    photometric: str,
    photometric_params: Path | str | None,
    time_window: float,
    remove_dynamic: bool,
    rig_refine: str,
    photo_alignment: bool,
    coverage_mode: str,
    coverage_scope: str,
    selected_images: set[str] | list[str] | None,
    third_cfgs: list | tuple = (),
) -> str:
    root = Path(output_dir)
    masks_fp = None
    if masks_dir is not None and Path(masks_dir).is_dir():
        masks_p = Path(masks_dir)
        masks_fp = {
            "manifest": file_fingerprint(masks_p / "manifest.json"),
            "count": dir_image_count(masks_p, (".png",)),
        }
    return _sha256_json({
        "slam": _active_slam_fingerprint(root),
        "frames": file_fingerprint(root / "images" / "frames.json"),
        "alignment": file_fingerprint(root / "colmap_to_lidar_alignment.json"),
        "calib": file_fingerprint(calib_path, include_name=False),
        "method": str(method),
        "fps": round(float(fps), 4),
        "dt_sync": round(float(dt_sync), 6),
        "use_vulkan": bool(use_vulkan),
        "masks": masks_fp,
        "operator_radius": round(float(operator_radius), 4),
        "photometric": str(photometric or "off"),
        "photometric_params": file_fingerprint(photometric_params),
        "time_window": round(float(time_window), 4),
        "remove_dynamic": bool(remove_dynamic),
        "rig_refine": str(rig_refine or "none"),
        "photo_alignment": bool(photo_alignment),
        "photo_alignment_report": file_fingerprint(root / "photo_alignment" / "alignment.json"),
        "coverage_mode": str(coverage_mode or "off"),
        "coverage_scope": str(coverage_scope or "all"),
        "selected_images": sorted(selected_images) if selected_images is not None else None,
        "third_cameras": [
            c.to_dict() if hasattr(c, "to_dict") else str(c) for c in (third_cfgs or ())
        ],
    })


def compute_colmap_signature(
    output_dir: Path | str,
    *,
    calib_path: Path | str | None,
    fps: float,
    dt_sync: float,
    masks_dir: Path | str | None,
    third_cfgs: list | tuple = (),
    seed_percent: float,
    pose_source: str,
    selected_images: set[str] | list[str] | None,
    cloud_path: Path | str | None,
) -> str:
    root = Path(output_dir)
    masks_fp = None
    if masks_dir is not None and Path(masks_dir).is_dir():
        masks_p = Path(masks_dir)
        masks_fp = {
            "manifest": file_fingerprint(masks_p / "manifest.json"),
            "count": dir_image_count(masks_p, (".png",)),
        }
    return _sha256_json({
        "slam": _active_slam_fingerprint(root),
        "frames": file_fingerprint(root / "images" / "frames.json"),
        "alignment": file_fingerprint(root / "colmap_to_lidar_alignment.json"),
        "photo_alignment": file_fingerprint(root / "photo_alignment" / "alignment.json"),
        "calib": file_fingerprint(calib_path, include_name=False),
        "fps": round(float(fps), 4),
        "dt_sync": round(float(dt_sync), 6),
        "masks": masks_fp,
        "seed_percent": round(float(seed_percent), 3),
        "pose_source": str(pose_source),
        "selected_images": sorted(selected_images) if selected_images is not None else None,
        "cloud": file_fingerprint(cloud_path, hash_small_bytes=0, include_name=False),
        "third_cameras": [
            c.to_dict() if hasattr(c, "to_dict") else str(c) for c in (third_cfgs or ())
        ],
    })


def compute_dense_signature(
    colmap_dir: Path | str,
    *,
    quality: str,
    mode: str = "fused",
) -> str:
    cdir = Path(colmap_dir)
    return _sha256_json({
        "cameras_txt": file_fingerprint(cdir / "sparse" / "0" / "cameras.txt"),
        "images_txt": file_fingerprint(cdir / "sparse" / "0" / "images.txt"),
        "seed_ply": file_fingerprint(cdir / "points3D.ply", hash_small_bytes=0),
        "quality": str(quality or "balanced").lower(),
        "mode": str(mode or "fused").lower(),
    })


def compute_mesh_signature(
    dense_dir: Path | str,
    *,
    quality: str,
    mesh_fmt: str | None,
    optimize_glb: bool,
) -> str:
    ddir = Path(dense_dir)
    return _sha256_json({
        "dense_fused": file_fingerprint(ddir / "dense_fused.ply", hash_small_bytes=0),
        "quality": str(quality or "balanced").lower(),
        "mesh_fmt": str(mesh_fmt or "").lower(),
        "optimize_glb": bool(optimize_glb),
    })


def inspect_project_artifacts(path: Path | str | None) -> dict:
    """Inspect a workspace directory or ``.lc360`` archive file and report what is already built."""
    empty = {
        "exists": False,
        "is_archive": False,
        "has_frames": False,
        "image_count": 0,
        "has_sync": False,
        "has_slam": False,
        "has_sfm": False,
        "has_masks": False,
        "mask_count": 0,
        "has_colored_ply": False,
        "has_colored_pcd": False,
        "has_colored_cloud": False,
        "has_poses": False,
        "has_colmap": False,
        "has_dense_cloud": False,
        "dense_quality": None,
        "has_mesh": False,
        "has_textured_mesh": False,
        "textured_mesh_ext": None,
        "has_optimized_glb": False,
        "has_trajectory": False,
        "has_gps": False,
        "can_run_incremental_deliverables": False,
    }
    if not path:
        return empty
    p = Path(path)
    if not p.exists():
        return empty

    if p.is_file():
        from raven_app.project_archive import inspect_lc360_archive, is_lc360_archive
        if is_lc360_archive(p):
            return inspect_lc360_archive(p)["artifacts"]
        return empty

    from raven_app.project import active_slam_dir, find_colored_cloud, find_dense_cloud, find_trajectory

    root = p
    cache = load_stage_cache(root)
    stages = cache.get("stages") or {}

    images_dir = root / "images"
    img_count = dir_image_count(images_dir)
    if img_count == 0 and (root / "colmap_3dgs" / "images").is_dir():
        img_count = dir_image_count(root / "colmap_3dgs" / "images")

    masks_dir = root / "masks"
    mask_count = dir_image_count(masks_dir, (".png",))
    if mask_count == 0 and (root / "colmap_3dgs" / "masks").is_dir():
        mask_count = dir_image_count(root / "colmap_3dgs" / "masks", (".png",))

    slam_dir = active_slam_dir(root)
    traj = find_trajectory(root)
    has_raw_slam = (
        slam_dir is not None
        and (slam_dir / "pcd" / "all_raw_points.pcd").is_file()
        and traj is not None
    )

    colored_cloud = find_colored_cloud(root)
    deliv_dir = root / "deliverables"
    has_ply = bool(
        (colored_cloud is not None and colored_cloud.suffix.lower() == ".ply")
        or (deliv_dir.is_dir() and any(
            f.is_file() and f.suffix.lower() == ".ply" and not f.name.startswith("dense_")
            for f in deliv_dir.iterdir()
        ))
    )
    has_pcd = bool(
        deliv_dir.is_dir() and any(
            f.is_file() and f.suffix.lower() == ".pcd" for f in deliv_dir.iterdir()
        )
    )

    poses_file = root / "cameras" / "poses.json"
    has_poses = poses_file.is_file()
    has_sfm = (
        (root / "sparse" / "0" / "points3D.bin").is_file()
        or (root / "colmap_to_lidar_alignment.json").is_file()
        or has_poses
    )

    colmap_dir = root / "colmap_3dgs"
    has_colmap = (
        (colmap_dir / "sparse" / "0" / "images.txt").is_file()
        and (
            (colmap_dir / "points3D.ply").is_file()
            or (colmap_dir / "sparse" / "0" / "points3D.ply").is_file()
            or colored_cloud is not None
        )
    )

    dense_cloud = find_dense_cloud(root)
    dense_dir = colmap_dir / "dense_openmvs"
    dense_quality = None
    has_optimized_glb = False
    for report_cand in (dense_dir / "report.json", root / "cloud" / "dense_report.json"):
        if report_cand.is_file():
            try:
                rep = json.loads(report_cand.read_text(encoding="utf-8"))
                dense_quality = rep.get("quality") or dense_quality
                mesh_rep = rep.get("mesh") or {}
                if isinstance(mesh_rep, dict) and (
                    mesh_rep.get("optimized") or mesh_rep.get("glb_optimized")
                ):
                    has_optimized_glb = True
            except (OSError, ValueError):
                pass
            break
    if not has_optimized_glb:
        mesh_stage = stages.get("mesh_openmvs") or {}
        if isinstance(mesh_stage, dict) and (mesh_stage.get("meta") or {}).get("optimized"):
            has_optimized_glb = True

    has_mesh = any(
        cand.is_file()
        for cand in (dense_dir / "mesh.ply", root / "mesh" / "mesh.ply")
    )
    textured_ext = None
    for ext in ("glb", "obj"):
        if any(
            cand.is_file()
            for cand in (dense_dir / f"mesh_textured.{ext}", root / "mesh" / f"mesh_textured.{ext}")
        ):
            textured_ext = ext
            break

    has_sync = bool(
        (stages.get("sync") or {}).get("status") == "completed"
        or (root / "project.json").is_file()
        or (root / "colmap_to_lidar_alignment.json").is_file()
        or (root / "rig_calibration.json").is_file()
    )
    has_gps = (deliv_dir / "gps").is_dir() and any((deliv_dir / "gps").iterdir())
    gps_source_signature = None
    if has_gps and (deliv_dir / "gps" / "gps_report.json").is_file():
        try:
            gps_source_signature = (json.loads((deliv_dir / "gps" / "gps_report.json").read_text(encoding="utf-8"))
                                    .get("gps_source") or {}).get("signature")
        except (OSError, ValueError, AttributeError):
            gps_source_signature = None
    has_colored_cloud = colored_cloud is not None or has_ply or has_pcd
    can_incremental = bool(
        has_colored_cloud and (has_colmap or (has_poses and img_count >= 2))
    )

    return {
        "exists": True,
        "is_archive": False,
        "has_frames": img_count >= 2,
        "image_count": img_count,
        "has_sync": has_sync,
        "has_slam": has_raw_slam or (traj is not None and has_colored_cloud),
        "has_sfm": has_sfm,
        "has_masks": mask_count >= 2 and (
            (masks_dir / "manifest.json").is_file() or (root / "colmap_3dgs" / "masks").is_dir() or has_poses
        ),
        "mask_count": mask_count,
        "has_colored_ply": has_ply,
        "has_colored_pcd": has_pcd,
        "has_colored_cloud": has_colored_cloud,
        "has_poses": has_poses,
        "has_colmap": has_colmap,
        "has_dense_cloud": dense_cloud is not None,
        "dense_quality": dense_quality,
        "has_mesh": has_mesh,
        "has_textured_mesh": textured_ext is not None,
        "textured_mesh_ext": textured_ext,
        "has_optimized_glb": has_optimized_glb,
        "has_trajectory": traj is not None,
        "has_gps": has_gps,
        "gps_source_signature": gps_source_signature,
        "can_run_incremental_deliverables": can_incremental,
    }
