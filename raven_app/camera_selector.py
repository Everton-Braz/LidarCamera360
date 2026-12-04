"""Smart post-SfM image coverage selection (automatic & manual) for colorization, 3DGS, and OpenMVS.

SfM reconstruction needs maximum frame overlap, whereas point-cloud colorization, 3DGS training,
and OpenMVS dense photogrammetry/meshing slow down and degrade when fed redundant stationary or
near-duplicate frames. This module selects an optimal subset of posed images using:
- ``auto``: LiDAR-guided greedy submodular 3D surface coverage with coarse Z-buffer occlusion,
  multi-view target redundancy, overlap suppression, and sharpness preference.
- ``distinct``: Pose-only overlap suppression (angular FOV + distance spacing, dual-lens safe).
- ``every_n``: Deterministic stride sampling per camera stream.
- ``random``: Reproducible random percentage sampling (optionally stratified per camera).
- ``cropbox``: 3D axis-aligned ROI visibility filtering (fisheye, pinhole, and equirectangular).
- ``manual``: Persisted JSON selection (`camera_selection.json`), edited interactively or via CLI.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot, Slerp

SELECTION_SCHEMA = "lc360-camera-selection"
SELECTION_VERSION = "1.0"
SELECTION_FILE = "camera_selection.json"
COVERAGE_MODES = ("off", "auto", "distinct", "every_n", "random", "cropbox", "manual")
COVERAGE_SCOPES = ("all", "export_only")

_FRAME_NUM_RE = re.compile(r"(\d+)")


@dataclass
class CameraView:
    """Single posed camera frame eligible for coverage selection."""

    name: str
    cam: str
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]
    R_cw: np.ndarray
    C: np.ndarray
    forward: np.ndarray
    half_fov_rad: float
    timestamp: float | None = None
    frame_index: int = 0
    sharpness: float | None = None
    image_path: Path | None = None


@dataclass
class SelectionResult:
    """Result returned by coverage selection algorithms."""

    selected_names: list[str]
    total_count: int
    selected_count: int
    mode: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    per_view_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SELECTION_SCHEMA,
            "version": SELECTION_VERSION,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": self.mode,
            "total_count": int(self.total_count),
            "selected_count": int(self.selected_count),
            "params": dict(self.params),
            "metrics": dict(self.metrics),
            "selected_images": list(self.selected_names),
        }


def normalize_image_name(name: str) -> str:
    """Normalize relative image name to forward-slash form without leading './'."""
    text = str(name or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _extract_frame_index(name: str) -> int:
    stem = Path(normalize_image_name(name)).stem
    matches = _FRAME_NUM_RE.findall(stem)
    return int(matches[-1]) if matches else 0


def _normalize_unit(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def effective_half_fov(model: str, width: int, height: int, params: Sequence[float]) -> float:
    """Return effective half field-of-view in radians for fisheye, pinhole, or equirectangular models."""
    upper = str(model or "").upper()
    if upper == "EQUIRECTANGULAR":
        return math.pi

    w = max(float(width or 0), 0.0)
    h = max(float(height or 0), 0.0)
    p = [float(v) for v in (params or ())]
    is_fisheye = upper.endswith("FISHEYE") or upper == "FOV"

    if upper in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = p[0] if len(p) >= 1 else 0.0
    else:
        fx = p[0] if len(p) >= 1 else 0.0
        fy = p[1] if len(p) >= 2 else fx

    if fx <= 1e-6 or fy <= 1e-6 or w <= 0.0 or h <= 0.0:
        return math.radians(85.0 if is_fisheye else 35.0)

    if is_fisheye:
        half = min(max(w / (2.0 * fx), h / (2.0 * fy)), 1.55)
        return float(max(math.radians(30.0), min(math.radians(100.0), half)))

    half = max(math.atan(w / (2.0 * fx)), math.atan(h / (2.0 * fy)))
    return float(max(math.radians(5.0), min(math.radians(85.0), half)))


def make_camera_view(
    *,
    name: str,
    camera_id: int,
    model: str,
    width: int,
    height: int,
    params: Sequence[float],
    R_cw: np.ndarray,
    C: np.ndarray,
    cam: str | None = None,
    timestamp: float | None = None,
    frame_index: int | None = None,
    sharpness: float | None = None,
    image_path: Path | None = None,
) -> CameraView:
    """Construct a CameraView with validated rotation, centre, forward axis, and FOV."""
    norm_name = normalize_image_name(name)
    cam_name = cam or (norm_name.split("/", 1)[0] if "/" in norm_name else f"cam{int(camera_id)}")
    rot = np.asarray(R_cw, dtype=np.float64).reshape(3, 3)
    center = np.asarray(C, dtype=np.float64).reshape(3)
    forward = _normalize_unit(rot.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64))
    param_tuple = tuple(float(v) for v in params)
    return CameraView(
        name=norm_name,
        cam=cam_name,
        camera_id=int(camera_id),
        model=str(model).upper(),
        width=int(width),
        height=int(height),
        params=param_tuple,
        R_cw=rot,
        C=center,
        forward=forward,
        half_fov_rad=effective_half_fov(model, width, height, param_tuple),
        timestamp=float(timestamp) if timestamp is not None and math.isfinite(timestamp) else None,
        frame_index=_extract_frame_index(norm_name) if frame_index is None else int(frame_index),
        sharpness=float(sharpness) if sharpness is not None and math.isfinite(sharpness) else None,
        image_path=Path(image_path) if image_path is not None else None,
    )


def _chronological_order(views: Sequence[CameraView]) -> list[int]:
    return sorted(
        range(len(views)),
        key=lambda i: (
            views[i].timestamp if views[i].timestamp is not None else float(views[i].frame_index),
            views[i].frame_index,
            views[i].cam,
            views[i].name,
        ),
    )


def median_camera_spacing(views: Sequence[CameraView]) -> float:
    """Compute representative nearest-neighbor camera spacing within each camera stream.

    Computing spacing per camera stream prevents multi-lens rig offsets (e.g. ~3 cm between
    cam0 and cam1 on a 360 camera) from collapsing the spatial distance scale.
    """
    if len(views) < 2:
        return 1.0

    by_cam: dict[str, list[np.ndarray]] = {}
    for v in views:
        by_cam.setdefault(v.cam, []).append(v.C)

    nearest_dists: list[float] = []
    for centers_list in by_cam.values():
        if len(centers_list) < 2:
            continue
        pts = np.asarray(centers_list, dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        pos = np.where(dist > 1e-4, dist, np.inf)
        mins = np.min(pos, axis=1)
        finite = mins[np.isfinite(mins)]
        if len(finite):
            nearest_dists.extend(finite.tolist())

    if not nearest_dists:
        pts = np.asarray([v.C for v in views], dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        mins = np.min(np.where(dist > 1e-4, dist, np.inf), axis=1)
        finite = mins[np.isfinite(mins)]
        if not len(finite):
            return 1.0
        nearest_dists = finite.tolist()

    arr = np.sort(np.asarray(nearest_dists, dtype=np.float64))
    spacing = float(np.median(arr))
    if spacing < 0.15:
        spacing = float(np.percentile(arr, 75))
    return max(spacing, 0.20)


def compute_overlap_matrix(
    views: Sequence[CameraView],
    distance_scale_m: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute vectorized pairwise overlap score in [0, 100] and spacing (meters)."""
    n = len(views)
    spacing = median_camera_spacing(views)
    if n == 0:
        return np.empty((0, 0), dtype=np.float64), spacing
    if n == 1:
        return np.array([[100.0]], dtype=np.float64), spacing

    forwards = np.asarray([v.forward for v in views], dtype=np.float64)
    centers = np.asarray([v.C for v in views], dtype=np.float64)
    hfovs = np.asarray([v.half_fov_rad for v in views], dtype=np.float64)
    is_equi = np.asarray([v.model == "EQUIRECTANGULAR" for v in views], dtype=bool)

    dots = np.clip(forwards @ forwards.T, -1.0, 1.0)
    angles = np.arccos(dots)
    fov_sum = np.maximum(hfovs[:, None] + hfovs[None, :], 1e-6)
    angular_overlap = np.maximum(0.0, 1.0 - angles / fov_sum)
    if np.any(is_equi):
        both_equi = is_equi[:, None] & is_equi[None, :]
        angular_overlap = np.where(both_equi, 1.0, angular_overlap)

    diff = centers[:, None, :] - centers[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)
    scale = max(float(distance_scale_m) if distance_scale_m is not None else spacing * 1.5, 1e-3)
    proximity = 1.0 / (1.0 + (dist_mat / scale) ** 2)
    overlap = 100.0 * angular_overlap * proximity
    np.fill_diagonal(overlap, 100.0)
    return overlap, spacing


def _local_sharpness_weights(views: Sequence[CameraView], window: int = 11) -> np.ndarray:
    """Compute bounded relative sharpness weights in [0.85, 1.15] per camera stream."""
    weights = np.ones(len(views), dtype=np.float64)
    by_cam: dict[str, list[int]] = {}
    for idx, view in enumerate(views):
        if view.sharpness is not None:
            by_cam.setdefault(view.cam, []).append(idx)

    for indices in by_cam.values():
        indices.sort(
            key=lambda i: (
                views[i].timestamp if views[i].timestamp is not None else float(views[i].frame_index),
                views[i].frame_index,
                views[i].name,
            )
        )
        vals = np.asarray([views[i].sharpness for i in indices], dtype=np.float64)
        if len(vals) < 3:
            continue
        loc_med = median_filter(vals, size=min(window, len(vals)), mode="nearest")
        ratio = np.divide(vals, np.maximum(loc_med, 1e-6))
        clipped = np.clip(ratio, 0.5, 2.0)
        # Map [0.5, 2.0] smoothly to [0.85, 1.15] centered at ratio=1.0 -> 1.0;
        # strongly penalize motion-blurred frames (< 0.5x local median) so sharp neighbors win.
        mapped = np.where(clipped >= 1.0, 1.0 + 0.15 * (clipped - 1.0), 1.0 - 0.30 * (1.0 - clipped))
        mapped = np.where(ratio < 0.5, 0.15, mapped)
        for idx, weight in zip(indices, mapped):
            weights[idx] = float(weight)
    return weights


def _sibling_lookup(views: Sequence[CameraView]) -> dict[tuple[int, str], list[int]]:
    """Map (frame_index, cam) and frame_index -> view indices for rig-pair preservation."""
    by_frame: dict[int, list[int]] = {}
    for idx, view in enumerate(views):
        if view.cam in ("cam0", "cam1"):
            by_frame.setdefault(view.frame_index, []).append(idx)
    return by_frame  # type: ignore[return-value]


def _add_rig_siblings(
    picked_set: set[int],
    idx: int,
    views: Sequence[CameraView],
    rig_by_frame: dict[int, list[int]],
) -> list[int]:
    added = []
    if views[idx].cam in ("cam0", "cam1"):
        for sib in rig_by_frame.get(views[idx].frame_index, ()):
            if sib not in picked_set:
                picked_set.add(sib)
                added.append(sib)
    return added


def select_distinct_cameras(
    views: Sequence[CameraView],
    *,
    overlap_threshold: float = 65.0,
    min_distance_m: float | None = None,
    min_angle_deg: float | None = None,
    distance_scale_m: float | None = None,
    prefer_sharp: bool = True,
    max_images: int | None = None,
    keep_rig_pairs: bool = False,
) -> SelectionResult:
    """Select poses that are distinct enough from one another (pose-only overlap suppression)."""
    n = len(views)
    threshold = max(0.0, min(100.0, float(overlap_threshold)))
    params = {
        "overlap_threshold": threshold,
        "min_distance_m": min_distance_m,
        "min_angle_deg": min_angle_deg,
        "distance_scale_m": distance_scale_m,
        "prefer_sharp": bool(prefer_sharp),
        "max_images": max_images,
        "keep_rig_pairs": bool(keep_rig_pairs),
    }
    if n == 0:
        return SelectionResult([], 0, 0, "distinct", params, {"spacing_m": 0.0, "reduction_pct": 0.0})

    overlap_mat, spacing = compute_overlap_matrix(views, distance_scale_m=distance_scale_m)
    q_weights = _local_sharpness_weights(views) if prefer_sharp else np.ones(n, dtype=np.float64)
    chrono = _chronological_order(views)
    chrono_rank = {idx: pos for pos, idx in enumerate(chrono)}

    if prefer_sharp and any(v.sharpness is not None for v in views):
        # Quantize slightly so nearly identical sharpness preserves chronological stability
        order = sorted(range(n), key=lambda i: (-round(q_weights[i], 3), chrono_rank[i]))
    else:
        order = chrono

    centers = np.asarray([v.C for v in views], dtype=np.float64)
    forwards = np.asarray([v.forward for v in views], dtype=np.float64)
    min_dist = float(min_distance_m) if min_distance_m is not None else None
    min_cos = math.cos(math.radians(float(min_angle_deg))) if min_angle_deg is not None else None
    rig_by_frame = _sibling_lookup(views) if keep_rig_pairs else {}

    picked: list[int] = []
    picked_set: set[int] = set()
    per_view_scores: dict[str, float] = {}

    for idx in order:
        if idx in picked_set:
            continue
        if max_images is not None and len(picked) >= max(1, int(max_images)):
            break
        if picked:
            p_arr = np.asarray(picked, dtype=np.int64)
            max_ov = float(np.max(overlap_mat[idx, p_arr]))
            if max_ov >= threshold:
                continue
            if min_dist is not None or min_cos is not None:
                dists = np.linalg.norm(centers[p_arr] - centers[idx], axis=1)
                if min_dist is not None and float(np.min(dists)) < min_dist:
                    if min_cos is None:
                        continue
                    dots = np.clip(forwards[p_arr] @ forwards[idx], -1.0, 1.0)
                    # Only skip if BOTH too close and pointing within min_angle_deg
                    if np.any((dists < min_dist) & (dots > min_cos)):
                        continue
            distinct_score = max(0.0, 100.0 - max_ov)
        else:
            distinct_score = 100.0

        picked.append(idx)
        picked_set.add(idx)
        per_view_scores[views[idx].name] = round(distinct_score * float(q_weights[idx]), 2)
        if keep_rig_pairs:
            for sib in _add_rig_siblings(picked_set, idx, views, rig_by_frame):
                picked.append(sib)
                per_view_scores[views[sib].name] = per_view_scores[views[idx].name]

    picked.sort(key=lambda i: chrono_rank[i])
    selected_names = [views[i].name for i in picked]
    reduction = 100.0 * (1.0 - len(selected_names) / n)
    per_cam: dict[str, int] = {}
    for i in picked:
        per_cam[views[i].cam] = per_cam.get(views[i].cam, 0) + 1

    return SelectionResult(
        selected_names=selected_names,
        total_count=n,
        selected_count=len(selected_names),
        mode="distinct",
        params=params,
        metrics={
            "spacing_m": round(spacing, 3),
            "reduction_pct": round(reduction, 1),
            "per_camera_counts": per_cam,
        },
        per_view_scores=per_view_scores,
    )


def _voxelize_points(points_xyz: np.ndarray, target_points: int = 8000) -> np.ndarray:
    """Subsample a 3D point cloud to at most `target_points` spatial voxels."""
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) <= target_points or len(pts) == 0:
        return pts

    mins = np.min(pts, axis=0)
    span = np.maximum(np.max(pts, axis=0) - mins, 1e-3)
    volume = float(np.prod(span))
    # Initial voxel size heuristic from bounding box + surface-area estimate
    bbox_surface = 2.0 * (span[0] * span[1] + span[1] * span[2] + span[0] * span[2])
    voxel = max(0.05, math.sqrt(max(bbox_surface, volume ** (2.0 / 3.0)) / max(target_points, 1)) * 0.6)

    for _ in range(8):
        coords = np.floor((pts - mins) / voxel).astype(np.int64)
        # Hash 3D coordinates into single 64-bit integers for fast np.unique
        keys = (
            (coords[:, 0] & 0x1FFFFF)
            | ((coords[:, 1] & 0x1FFFFF) << 21)
            | ((coords[:, 2] & 0x1FFFFF) << 42)
        )
        _, first_idx = np.unique(keys, return_index=True)
        if len(first_idx) <= target_points * 1.25:
            out = pts[first_idx]
            if len(out) > target_points:
                step = np.linspace(0, len(out) - 1, target_points, dtype=np.int64)
                out = out[step]
            return out
        voxel *= math.sqrt(len(first_idx) / max(target_points, 1))

    rng = np.random.default_rng(0)
    pick = rng.choice(len(pts), size=target_points, replace=False)
    return pts[pick]


def _project_points_for_view(
    view: CameraView,
    voxels: np.ndarray,
    *,
    max_range_m: float = 12.0,
    grid_size: int = 48,
) -> np.ndarray:
    """Return 1D int32 indices of voxels visible from `view` (FOV + coarse Z-buffer occlusion)."""
    d = voxels - view.C
    Xc = d @ view.R_cw.T
    ranges = np.linalg.norm(Xc, axis=1)
    in_range = (ranges > 0.25) & (ranges <= max_range_m)
    cand = np.flatnonzero(in_range)
    if not len(cand):
        return np.empty(0, dtype=np.int32)

    P = Xc[cand]
    r = ranges[cand]
    model = view.model

    if model == "EQUIRECTANGULAR":
        az = np.arctan2(P[:, 0], P[:, 2])  # [-pi, pi]
        el = np.arcsin(np.clip(-P[:, 1] / r, -1.0, 1.0))  # [-pi/2, pi/2]
        gw = grid_size
        gh = max(8, grid_size // 2)
        ug = np.clip(np.floor((az + math.pi) / (2.0 * math.pi) * gw).astype(np.int32), 0, gw - 1)
        vg = np.clip(np.floor((math.pi * 0.5 - el) / math.pi * gh).astype(np.int32), 0, gh - 1)
        flat = vg * gw + ug
        nbins = gw * gh
    elif model.endswith("FISHEYE") or model == "FOV":
        rho = np.hypot(P[:, 0], P[:, 1])
        theta = np.arctan2(rho, P[:, 2])
        max_theta = min(view.half_fov_rad, 1.50)
        keep = theta <= max_theta
        if not np.any(keep):
            return np.empty(0, dtype=np.int32)
        cand, P, r, rho, theta = cand[keep], P[keep], r[keep], rho[keep], theta[keep]
        scale = theta / np.maximum(rho, 1e-9)
        u_norm = (P[:, 0] * scale) / (2.0 * max_theta) + 0.5
        v_norm = (P[:, 1] * scale) / (2.0 * max_theta) + 0.5
        inside = (u_norm >= 0.0) & (u_norm < 1.0) & (v_norm >= 0.0) & (v_norm < 1.0)
        if not np.any(inside):
            return np.empty(0, dtype=np.int32)
        cand, r = cand[inside], r[inside]
        ug = np.clip(np.floor(u_norm[inside] * grid_size).astype(np.int32), 0, grid_size - 1)
        vg = np.clip(np.floor(v_norm[inside] * grid_size).astype(np.int32), 0, grid_size - 1)
        flat = vg * grid_size + ug
        nbins = grid_size * grid_size
    else:
        front = P[:, 2] > 0.25
        if not np.any(front):
            return np.empty(0, dtype=np.int32)
        cand, P, r = cand[front], P[front], r[front]
        w = max(float(view.width), 1.0)
        h = max(float(view.height), 1.0)
        p = view.params
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = p[0] if len(p) >= 1 else w
            cx = p[1] if len(p) >= 2 else w * 0.5
            cy = p[2] if len(p) >= 3 else h * 0.5
        else:
            fx = p[0] if len(p) >= 1 else w
            fy = p[1] if len(p) >= 2 else fx
            cx = p[2] if len(p) >= 3 else w * 0.5
            cy = p[3] if len(p) >= 4 else h * 0.5
        u = fx * (P[:, 0] / P[:, 2]) + cx
        v = fy * (P[:, 1] / P[:, 2]) + cy
        inside = (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(inside):
            return np.empty(0, dtype=np.int32)
        cand, r = cand[inside], r[inside]
        ug = np.clip(np.floor(u[inside] / w * grid_size).astype(np.int32), 0, grid_size - 1)
        vg = np.clip(np.floor(v[inside] / h * grid_size).astype(np.int32), 0, grid_size - 1)
        flat = vg * grid_size + ug
        nbins = grid_size * grid_size

    # Coarse Z-buffer occlusion: reject points behind foreground surfaces in the same angular bin
    min_r = np.full(nbins, np.inf, dtype=np.float64)
    np.minimum.at(min_r, flat, r)
    vis = r <= min_r[flat] * 1.18 + 0.35
    return cand[vis].astype(np.int32, copy=False)


def _compute_visibility(
    views: Sequence[CameraView],
    voxels: np.ndarray,
    *,
    max_range_m: float = 12.0,
    grid_size: int = 48,
) -> list[np.ndarray]:
    return [
        _project_points_for_view(view, voxels, max_range_m=max_range_m, grid_size=grid_size)
        for view in views
    ]


def evaluate_selection_coverage(
    views: Sequence[CameraView],
    selected_names: Iterable[str],
    points_xyz: np.ndarray | None,
    *,
    views_per_point: int = 3,
    max_range_m: float = 12.0,
    voxel_target_points: int = 6000,
) -> dict[str, Any]:
    """Compute surface coverage & redundancy metrics for an arbitrary image selection."""
    selected_set = {normalize_image_name(n) for n in selected_names}
    total = len(views)
    sel_count = sum(1 for v in views if v.name in selected_set)
    spacing = median_camera_spacing(views) if views else 0.0
    metrics: dict[str, Any] = {
        "spacing_m": round(spacing, 3),
        "reduction_pct": round(100.0 * (1.0 - sel_count / total), 1) if total else 0.0,
    }
    if points_xyz is None or len(points_xyz) < 10 or not views:
        return metrics

    voxels = _voxelize_points(points_xyz, voxel_target_points)
    vis_list = _compute_visibility(views, voxels, max_range_m=max_range_m)
    total_seen = np.zeros(len(voxels), dtype=np.int32)
    sel_seen = np.zeros(len(voxels), dtype=np.int32)
    for view, vis in zip(views, vis_list):
        if len(vis):
            total_seen[vis] += 1
            if view.name in selected_set:
                sel_seen[vis] += 1

    achievable = total_seen > 0
    n_achievable = int(np.count_nonzero(achievable))
    if n_achievable == 0:
        return metrics

    target_k = max(1, int(views_per_point))
    w_lut = np.array([0.5 ** c for c in range(target_k)] + [0.0], dtype=np.float64)
    # Cumulative utility lookup for k views: cum_lut[k] = sum_{c=0}^{k-1} w_lut[c]
    cum_lut = np.zeros(target_k + 1, dtype=np.float64)
    for c in range(1, target_k + 1):
        cum_lut[c] = cum_lut[c - 1] + w_lut[c - 1]

    max_util = float(cum_lut[np.minimum(total_seen[achievable], target_k)].sum())
    cur_util = float(cum_lut[np.minimum(sel_seen[achievable], target_k)].sum())
    surface_pct = 100.0 * float(np.count_nonzero(sel_seen[achievable] > 0)) / n_achievable
    multi_target = np.minimum(total_seen[achievable], target_k)
    multi_pct = 100.0 * float(np.count_nonzero(sel_seen[achievable] >= multi_target)) / n_achievable
    weighted_pct = 100.0 * cur_util / max(max_util, 1e-9)

    metrics.update({
        "surface_coverage_pct": round(surface_pct, 1),
        "multi_view_coverage_pct": round(multi_pct, 1),
        "weighted_coverage_pct": round(weighted_pct, 1),
        "mean_views_per_point": round(float(np.mean(sel_seen[achievable])), 2),
        "voxels_evaluated": int(len(voxels)),
        "achievable_voxels": n_achievable,
    })
    return metrics


def _estimate_scene_depth(
    views: Sequence[CameraView],
    voxels: np.ndarray,
    vis_list: Sequence[np.ndarray],
    *,
    max_range_m: float,
) -> float:
    """Estimate effective camera-to-surface depth clamped to [2.5, 6.0] m."""
    if not views or not len(voxels):
        return 4.0
    step = max(1, len(views) // 64)
    meds: list[float] = []
    for idx in range(0, len(views), step):
        vis = vis_list[idx]
        if not len(vis):
            continue
        dists = np.linalg.norm(voxels[vis] - views[idx].C, axis=1)
        dists = dists[(dists > 0.25) & (dists <= max_range_m)]
        if len(dists):
            meds.append(float(np.median(dists)))
    if not meds:
        return 4.0
    return float(max(2.5, min(6.0, float(np.median(meds)))))


def _fill_trajectory_continuity(
    views: Sequence[CameraView],
    voxels: np.ndarray,
    vis_list: Sequence[np.ndarray],
    *,
    picked: list[int],
    picked_set: set[int],
    seen: np.ndarray,
    cum_lut: np.ndarray,
    target_k: int,
    max_possible_utility: float,
    current_utility: float,
    per_view_scores: dict[str, float],
    q_weights: np.ndarray,
    centers: np.ndarray,
    threshold: float,
    max_range_m: float,
    min_distance_m: float | None,
    time_window: float | None,
    keep_rig_pairs: bool,
    rig_by_frame: dict[int, list[int]],
    limit: int,
) -> tuple[float, int, float, float | None]:
    """Bridge large spatial, angular, or temporal gaps along each camera stream."""
    depth_scale = _estimate_scene_depth(views, voxels, vis_list, max_range_m=max_range_m)
    non_ov = max(0.10, min(0.95, 1.0 - float(threshold) / 100.0))
    max_time_gap_s = (
        max(1.0, float(time_window) * 0.75)
        if time_window is not None and float(time_window) > 0.0
        else None
    )
    min_dist = float(min_distance_m) if min_distance_m is not None else None

    chrono = _chronological_order(views)
    by_cam: dict[str, list[int]] = {}
    for idx in chrono:
        by_cam.setdefault(views[idx].cam, []).append(idx)

    added_count = 0
    reported_max_step = 0.0

    def _accept_index(idx: int) -> None:
        nonlocal current_utility, added_count
        batch = [idx]
        picked_set.add(idx)
        if keep_rig_pairs:
            batch.extend(_add_rig_siblings(picked_set, idx, views, rig_by_frame))
        for item in batch:
            vis = vis_list[item]
            raw_gain = 0.0
            if len(vis):
                c_vals = np.minimum(seen[vis], target_k)
                before_u = float(cum_lut[c_vals].sum())
                raw_gain = float((cum_lut[np.minimum(seen[vis] + 1, target_k)] - cum_lut[c_vals]).sum())
                seen[vis] += 1
                after_u = float(cum_lut[np.minimum(seen[vis], target_k)].sum())
                current_utility += after_u - before_u
            picked.append(item)
            per_view_scores.setdefault(
                views[item].name,
                round(100.0 * raw_gain / max(max_possible_utility, 1e-9), 3),
            )
            added_count += 1

    def _gap_exceeds(
        a_idx: int,
        b_idx: int,
        max_step_m: float,
        max_angle_deg: float,
        factor_s: float = 1.0,
        factor_t: float = 1.0,
    ) -> tuple[bool, bool, bool]:
        va, vb = views[a_idx], views[b_idx]
        dist = float(np.linalg.norm(vb.C - va.C))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(va.forward, vb.forward))))))
        spatial_hit = (dist >= max_step_m * factor_s) or (ang >= max_angle_deg * factor_s)
        time_hit = False
        if max_time_gap_s is not None and va.timestamp is not None and vb.timestamp is not None:
            if (vb.timestamp - va.timestamp) >= max_time_gap_s * factor_t:
                time_hit = True
        return (spatial_hit or time_hit), spatial_hit, time_hit

    def _choose_candidate(
        stream: list[int],
        lo_pos: int,
        hi_pos: int,
        target_pos: int,
        *,
        respect_min_dist: bool,
    ) -> int | None:
        best_pos = None
        best_key = None
        for pos in range(lo_pos, hi_pos + 1):
            idx = stream[pos]
            if idx in picked_set:
                continue
            if respect_min_dist and min_dist is not None and picked:
                if float(np.min(np.linalg.norm(centers[picked] - centers[idx], axis=1))) < min_dist:
                    continue
            key = (round(float(q_weights[idx]), 4), -abs(pos - target_pos), -pos)
            if best_key is None or key > best_key:
                best_key = key
                best_pos = pos
        return best_pos

    for cam_name in sorted(by_cam):
        if len(picked) >= limit:
            break
        stream = by_cam[cam_name]
        if not stream:
            continue
        stream_hfov = float(np.median([views[i].half_fov_rad for i in stream]))
        fov_factor = max(
            0.4,
            min(1.0, math.tan(min(stream_hfov, math.radians(60.0))) / math.tan(math.radians(60.0))),
        )
        max_step_m = depth_scale * non_ov * fov_factor
        if min_dist is not None:
            max_step_m = max(max_step_m, min_dist)
        max_step_m = max(0.5, min(6.0, max_step_m))
        max_angle_deg = max(20.0, min(75.0, math.degrees(2.0 * stream_hfov) * non_ov * 0.75))
        reported_max_step = max(reported_max_step, max_step_m)

        anchors = [pos for pos, idx in enumerate(stream) if idx in picked_set]
        if not anchors:
            start_pos = _choose_candidate(
                stream, 0, min(2, len(stream) - 1), 0, respect_min_dist=True
            )
            if start_pos is None:
                continue
            _accept_index(stream[start_pos])
            anchors = [start_pos]
        elif anchors[0] > 0 and len(picked) < limit:
            need_start, spatial_hit, _ = _gap_exceeds(
                stream[0], stream[anchors[0]], max_step_m, max_angle_deg
            )
            if need_start:
                start_pos = _choose_candidate(
                    stream, 0, min(2, anchors[0] - 1), 0, respect_min_dist=spatial_hit
                )
                if start_pos is not None:
                    _accept_index(stream[start_pos])
                    anchors.insert(0, start_pos)

        seg_ends: list[int | None] = list(anchors[1:]) + [None]
        for a_pos, b_pos in zip(anchors, seg_ends):
            if len(picked) >= limit:
                break
            cur_pos = a_pos
            stop_pos = (b_pos - 1) if b_pos is not None else (len(stream) - 1)
            while cur_pos < stop_pos and len(picked) < limit:
                if b_pos is not None:
                    exceeds_end, _, _ = _gap_exceeds(
                        stream[cur_pos], stream[b_pos], max_step_m, max_angle_deg,
                        factor_s=1.25, factor_t=1.15,
                    )
                    if not exceeds_end:
                        break
                trigger_pos = None
                spatial_hit = False
                for p in range(cur_pos + 1, stop_pos + 1):
                    hit, s_hit, _ = _gap_exceeds(stream[cur_pos], stream[p], max_step_m, max_angle_deg)
                    if hit:
                        trigger_pos = p
                        spatial_hit = s_hit
                        break
                if trigger_pos is None:
                    break
                lo = max(cur_pos + 1, trigger_pos - 1)
                hi = min(stop_pos, trigger_pos + 1)
                chosen_pos = _choose_candidate(
                    stream, lo, hi, trigger_pos, respect_min_dist=spatial_hit
                )
                if chosen_pos is None and hi < stop_pos:
                    chosen_pos = _choose_candidate(
                        stream, trigger_pos, stop_pos, trigger_pos, respect_min_dist=spatial_hit
                    )
                if chosen_pos is None:
                    break
                _accept_index(stream[chosen_pos])
                cur_pos = chosen_pos

    return current_utility, added_count, round(reported_max_step, 3), (
        round(max_time_gap_s, 3) if max_time_gap_s is not None else None
    )


def select_smart_coverage(
    views: Sequence[CameraView],
    *,
    points_xyz: np.ndarray | None = None,
    overlap_threshold: float = 65.0,
    views_per_point: int = 3,
    target_coverage_pct: float = 95.0,
    min_gain_pct: float = 0.20,
    max_images: int | None = None,
    min_distance_m: float | None = None,
    distance_scale_m: float | None = None,
    prefer_sharp: bool = True,
    max_range_m: float = 12.0,
    voxel_target_points: int = 12000,
    keep_rig_pairs: bool = False,
    time_window: float | None = None,
) -> SelectionResult:
    """LiDAR-guided greedy submodular selection balancing surface coverage, multi-view redundancy, and sharpness."""
    n = len(views)
    target_k = max(1, int(views_per_point))
    threshold = max(0.0, min(100.0, float(overlap_threshold)))
    target_pct = max(1.0, min(100.0, float(target_coverage_pct)))
    tw_val = float(time_window) if time_window is not None and float(time_window) > 0.0 else None
    params = {
        "overlap_threshold": threshold,
        "views_per_point": target_k,
        "target_coverage_pct": target_pct,
        "min_gain_pct": float(min_gain_pct),
        "max_images": max_images,
        "min_distance_m": min_distance_m,
        "distance_scale_m": distance_scale_m,
        "prefer_sharp": bool(prefer_sharp),
        "max_range_m": float(max_range_m),
        "keep_rig_pairs": bool(keep_rig_pairs),
        "time_window": tw_val,
    }

    if n == 0:
        return SelectionResult([], 0, 0, "auto", params, {"spacing_m": 0.0, "reduction_pct": 0.0})

    if points_xyz is None or len(points_xyz) < 100:
        fallback = select_distinct_cameras(
            views,
            overlap_threshold=threshold,
            min_distance_m=min_distance_m,
            distance_scale_m=distance_scale_m,
            prefer_sharp=prefer_sharp,
            max_images=max_images,
            keep_rig_pairs=keep_rig_pairs,
        )
        fallback.mode = "auto"
        fallback.params = params
        fallback.metrics["fallback_reason"] = "no_point_cloud"
        return fallback

    voxels = _voxelize_points(points_xyz, voxel_target_points)
    vis_list = _compute_visibility(views, voxels, max_range_m=max_range_m, grid_size=64)

    total_views = np.zeros(len(voxels), dtype=np.int32)
    for vis in vis_list:
        if len(vis):
            total_views[vis] += 1
    achievable = total_views > 0
    n_achievable = int(np.count_nonzero(achievable))
    if n_achievable == 0:
        fallback = select_distinct_cameras(
            views,
            overlap_threshold=threshold,
            min_distance_m=min_distance_m,
            distance_scale_m=distance_scale_m,
            prefer_sharp=prefer_sharp,
            max_images=max_images,
            keep_rig_pairs=keep_rig_pairs,
        )
        fallback.mode = "auto"
        fallback.params = params
        fallback.metrics["fallback_reason"] = "no_visible_voxels"
        return fallback

    w_lut = np.array([0.5 ** c for c in range(target_k)] + [0.0], dtype=np.float64)
    cum_lut = np.zeros(target_k + 1, dtype=np.float64)
    for c in range(1, target_k + 1):
        cum_lut[c] = cum_lut[c - 1] + w_lut[c - 1]

    max_possible_utility = float(cum_lut[np.minimum(total_views[achievable], target_k)].sum())
    overlap_mat, spacing = compute_overlap_matrix(views, distance_scale_m=distance_scale_m)
    q_weights = _local_sharpness_weights(views) if prefer_sharp else np.ones(n, dtype=np.float64)
    centers = np.asarray([v.C for v in views], dtype=np.float64)
    min_dist = float(min_distance_m) if min_distance_m is not None else None
    rig_by_frame = _sibling_lookup(views) if keep_rig_pairs else {}

    seen = np.zeros(len(voxels), dtype=np.int32)
    max_ov = np.zeros(n, dtype=np.float64)
    picked: list[int] = []
    picked_set: set[int] = set()
    remaining = set(range(n))
    per_view_scores: dict[str, float] = {}
    current_utility = 0.0

    min_keep = min(3, n)
    limit = max(1, int(max_images)) if max_images is not None else n

    while remaining and len(picked) < limit:
        best_idx = -1
        best_score = 0.0
        best_raw_gain = 0.0
        to_drop: list[int] = []

        for idx in remaining:
            vis = vis_list[idx]
            if not len(vis):
                to_drop.append(idx)
                continue
            c_vals = np.minimum(seen[vis], target_k)
            raw_gain = float(w_lut[c_vals].sum())
            if raw_gain <= 1e-9:
                to_drop.append(idx)
                continue

            new_cnt = int(np.count_nonzero(seen[vis] == 0))
            if min_dist is not None and picked:
                min_d = float(np.min(np.linalg.norm(centers[picked] - centers[idx], axis=1)))
                if min_d < min_dist and new_cnt == 0:
                    continue

            if picked and max_ov[idx] >= threshold:
                if new_cnt <= 0:
                    continue
                score = 0.15 * float(new_cnt) * float(q_weights[idx])
            else:
                ov_ratio = max_ov[idx] / max(threshold, 1.0)
                baseline_bonus = 1.0 - 0.5 * (ov_ratio * ov_ratio) if picked else 1.0
                score = raw_gain * baseline_bonus * float(q_weights[idx])

            if score > best_score:
                best_score = score
                best_idx = idx
                best_raw_gain = raw_gain

        for idx in to_drop:
            remaining.discard(idx)

        if best_idx < 0:
            break

        # Accept chosen view (and sibling lens if keep_rig_pairs)
        batch = [best_idx]
        picked_set.add(best_idx)
        remaining.discard(best_idx)
        if keep_rig_pairs:
            for sib in _add_rig_siblings(picked_set, best_idx, views, rig_by_frame):
                remaining.discard(sib)
                batch.append(sib)

        for idx in batch:
            vis = vis_list[idx]
            if len(vis):
                before_u = float(cum_lut[np.minimum(seen[vis], target_k)].sum())
                seen[vis] += 1
                after_u = float(cum_lut[np.minimum(seen[vis], target_k)].sum())
                current_utility += after_u - before_u
            max_ov = np.maximum(max_ov, overlap_mat[:, idx])
            picked.append(idx)
            per_view_scores[views[idx].name] = round(100.0 * best_raw_gain / max(max_possible_utility, 1e-9), 3)

        weighted_pct = 100.0 * current_utility / max(max_possible_utility, 1e-9)
        surface_pct = 100.0 * float(np.count_nonzero(seen[achievable] > 0)) / n_achievable
        gain_pct = 100.0 * best_raw_gain / max(max_possible_utility, 1e-9)

        if len(picked) >= min_keep and weighted_pct >= target_pct and (
            surface_pct >= min(99.5, target_pct) or gain_pct < float(min_gain_pct)
        ):
            break

    continuity_added = 0
    max_step_m_used = 0.0
    max_time_gap_used = None
    if len(picked) < limit:
        current_utility, continuity_added, max_step_m_used, max_time_gap_used = _fill_trajectory_continuity(
            views,
            voxels,
            vis_list,
            picked=picked,
            picked_set=picked_set,
            seen=seen,
            cum_lut=cum_lut,
            target_k=target_k,
            max_possible_utility=max_possible_utility,
            current_utility=current_utility,
            per_view_scores=per_view_scores,
            q_weights=q_weights,
            centers=centers,
            threshold=threshold,
            max_range_m=max_range_m,
            min_distance_m=min_distance_m,
            time_window=tw_val,
            keep_rig_pairs=keep_rig_pairs,
            rig_by_frame=rig_by_frame,
            limit=limit,
        )

    chrono = _chronological_order(views)
    chrono_rank = {idx: pos for pos, idx in enumerate(chrono)}
    picked.sort(key=lambda i: chrono_rank[i])
    selected_names = [views[i].name for i in picked]

    surface_pct = 100.0 * float(np.count_nonzero(seen[achievable] > 0)) / n_achievable
    multi_target = np.minimum(total_views[achievable], target_k)
    multi_pct = 100.0 * float(np.count_nonzero(seen[achievable] >= multi_target)) / n_achievable
    weighted_pct = 100.0 * current_utility / max(max_possible_utility, 1e-9)
    per_cam: dict[str, int] = {}
    for i in picked:
        per_cam[views[i].cam] = per_cam.get(views[i].cam, 0) + 1

    return SelectionResult(
        selected_names=selected_names,
        total_count=n,
        selected_count=len(selected_names),
        mode="auto",
        params=params,
        metrics={
            "surface_coverage_pct": round(surface_pct, 1),
            "multi_view_coverage_pct": round(multi_pct, 1),
            "weighted_coverage_pct": round(weighted_pct, 1),
            "mean_views_per_point": round(float(np.mean(seen[achievable])), 2),
            "spacing_m": round(spacing, 3),
            "reduction_pct": round(100.0 * (1.0 - len(selected_names) / n), 1),
            "per_camera_counts": per_cam,
            "voxels_evaluated": int(len(voxels)),
            "achievable_voxels": n_achievable,
            "continuity_added": int(continuity_added),
            "max_step_m": max_step_m_used,
            "max_time_gap_s": max_time_gap_used,
        },
        per_view_scores=per_view_scores,
    )


def select_every_n_cameras(
    views: Sequence[CameraView],
    *,
    every_n: int = 2,
    per_camera: bool = True,
) -> SelectionResult:
    """Select every N-th camera in chronological order (per stream by default)."""
    n = len(views)
    step = max(1, int(every_n))
    params = {"every_n": step, "per_camera": bool(per_camera)}
    if n == 0:
        return SelectionResult([], 0, 0, "every_n", params, {"reduction_pct": 0.0})

    chrono = _chronological_order(views)
    picked_set: set[int] = set()
    if per_camera:
        by_cam: dict[str, list[int]] = {}
        for idx in chrono:
            by_cam.setdefault(views[idx].cam, []).append(idx)
        for cam_indices in by_cam.values():
            picked_set.update(cam_indices[::step])
    else:
        picked_set.update(chrono[::step])

    picked = [idx for idx in chrono if idx in picked_set]
    selected_names = [views[i].name for i in picked]
    per_cam: dict[str, int] = {}
    for i in picked:
        per_cam[views[i].cam] = per_cam.get(views[i].cam, 0) + 1

    return SelectionResult(
        selected_names=selected_names,
        total_count=n,
        selected_count=len(selected_names),
        mode="every_n",
        params=params,
        metrics={
            "reduction_pct": round(100.0 * (1.0 - len(selected_names) / n), 1),
            "per_camera_counts": per_cam,
        },
    )


def select_random_cameras(
    views: Sequence[CameraView],
    *,
    percentage: float = 50.0,
    seed: int = 42,
    stratified_by_camera: bool = True,
) -> SelectionResult:
    """Select a reproducible random percentage of cameras."""
    n = len(views)
    pct = max(0.0, min(100.0, float(percentage)))
    params = {"percentage": pct, "seed": int(seed), "stratified_by_camera": bool(stratified_by_camera)}
    if n == 0 or pct <= 0.0:
        return SelectionResult([], n, 0, "random", params, {"reduction_pct": 100.0 if n else 0.0})

    rng = np.random.default_rng(int(seed))
    chrono = _chronological_order(views)
    picked_set: set[int] = set()
    if stratified_by_camera:
        by_cam: dict[str, list[int]] = {}
        for idx in chrono:
            by_cam.setdefault(views[idx].cam, []).append(idx)
        for cam_indices in by_cam.values():
            k = min(len(cam_indices), int(math.floor((len(cam_indices) * pct / 100.0) + 0.5)))
            if k > 0:
                chosen = rng.choice(cam_indices, size=k, replace=False)
                picked_set.update(int(x) for x in chosen)
    else:
        k = min(n, int(math.floor((n * pct / 100.0) + 0.5)))
        if k > 0:
            chosen = rng.choice(chrono, size=k, replace=False)
            picked_set.update(int(x) for x in chosen)

    picked = [idx for idx in chrono if idx in picked_set]
    selected_names = [views[i].name for i in picked]
    per_cam: dict[str, int] = {}
    for i in picked:
        per_cam[views[i].cam] = per_cam.get(views[i].cam, 0) + 1

    return SelectionResult(
        selected_names=selected_names,
        total_count=n,
        selected_count=len(selected_names),
        mode="random",
        params=params,
        metrics={
            "reduction_pct": round(100.0 * (1.0 - len(selected_names) / n), 1),
            "per_camera_counts": per_cam,
        },
    )


def camera_cropbox_coverage(view: CameraView, sample_points: np.ndarray) -> float:
    """Estimate fraction (%) of the image frame covered by a 3D box's projected sample points."""
    Xc = (sample_points - view.C) @ view.R_cw.T
    model = view.model
    w = max(float(view.width), 1.0)
    h = max(float(view.height), 1.0)

    if model == "EQUIRECTANGULAR":
        r = np.linalg.norm(Xc, axis=1)
        valid = r > 1e-4
        if not np.any(valid):
            return 0.0
        P = Xc[valid]
        r = r[valid]
        az = np.arctan2(P[:, 0], P[:, 2])
        el = np.arcsin(np.clip(-P[:, 1] / r, -1.0, 1.0))
        u = (az + math.pi) / (2.0 * math.pi) * w
        v = (math.pi * 0.5 - el) / math.pi * h
    elif model.endswith("FISHEYE") or model == "FOV":
        rho = np.hypot(Xc[:, 0], Xc[:, 1])
        theta = np.arctan2(rho, Xc[:, 2])
        max_theta = min(view.half_fov_rad, 1.55)
        valid = theta <= max_theta
        if not np.any(valid):
            return 0.0
        P = Xc[valid]
        rho = rho[valid]
        theta = theta[valid]
        s = theta / np.maximum(rho, 1e-9)
        p = view.params
        fx = p[0] if len(p) >= 1 and p[0] > 0 else w / (2.0 * max_theta)
        fy = p[1] if len(p) >= 2 and p[1] > 0 else fx
        cx = p[2] if len(p) >= 3 else w * 0.5
        cy = p[3] if len(p) >= 4 else h * 0.5
        if model in ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            fy = fx
            cx = p[1] if len(p) >= 2 else w * 0.5
            cy = p[2] if len(p) >= 3 else h * 0.5
        u = fx * (P[:, 0] * s) + cx
        v = fy * (P[:, 1] * s) + cy
    else:
        valid = Xc[:, 2] > 1e-4
        if not np.any(valid):
            return 0.0
        P = Xc[valid]
        p = view.params
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = p[0] if len(p) >= 1 and p[0] > 0 else w
            cx = p[1] if len(p) >= 2 else w * 0.5
            cy = p[2] if len(p) >= 3 else h * 0.5
        else:
            fx = p[0] if len(p) >= 1 and p[0] > 0 else w
            fy = p[1] if len(p) >= 2 and p[1] > 0 else fx
            cx = p[2] if len(p) >= 3 else w * 0.5
            cy = p[3] if len(p) >= 4 else h * 0.5
        u = fx * (P[:, 0] / P[:, 2]) + cx
        v = fy * (P[:, 1] / P[:, 2]) + cy

    min_u, max_u = max(0.0, float(np.min(u))), min(w, float(np.max(u)))
    min_v, max_v = max(0.0, float(np.min(v))), min(h, float(np.max(v)))
    cw = max(0.0, max_u - min_u)
    ch = max(0.0, max_v - min_v)
    return 100.0 * (cw * ch) / max(w * h, 1e-6)


def select_cropbox_cameras(
    views: Sequence[CameraView],
    *,
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    min_coverage_pct: float = 25.0,
) -> SelectionResult:
    """Select cameras whose projected view covers at least `min_coverage_pct` of a 3D crop box."""
    bmin = np.minimum(np.asarray(bounds_min, dtype=np.float64), np.asarray(bounds_max, dtype=np.float64))
    bmax = np.maximum(np.asarray(bounds_min, dtype=np.float64), np.asarray(bounds_max, dtype=np.float64))
    threshold = max(0.0, min(100.0, float(min_coverage_pct)))
    params = {
        "bounds_min": [round(float(x), 4) for x in bmin],
        "bounds_max": [round(float(x), 4) for x in bmax],
        "min_coverage_pct": threshold,
    }
    n = len(views)
    if n == 0:
        return SelectionResult([], 0, 0, "cropbox", params, {"reduction_pct": 0.0})

    xs = np.linspace(bmin[0], bmax[0], 3)
    ys = np.linspace(bmin[1], bmax[1], 3)
    zs = np.linspace(bmin[2], bmax[2], 3)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    sample_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    chrono = _chronological_order(views)
    picked: list[int] = []
    scores: dict[str, float] = {}
    for idx in chrono:
        cov = camera_cropbox_coverage(views[idx], sample_points)
        scores[views[idx].name] = round(cov, 2)
        if cov > 0.0 and cov >= threshold:
            picked.append(idx)

    selected_names = [views[i].name for i in picked]
    per_cam: dict[str, int] = {}
    for i in picked:
        per_cam[views[i].cam] = per_cam.get(views[i].cam, 0) + 1

    return SelectionResult(
        selected_names=selected_names,
        total_count=n,
        selected_count=len(selected_names),
        mode="cropbox",
        params=params,
        metrics={
            "reduction_pct": round(100.0 * (1.0 - len(selected_names) / n), 1),
            "per_camera_counts": per_cam,
        },
        per_view_scores=scores,
    )


def select_cameras(
    views: Sequence[CameraView],
    *,
    mode: str = "auto",
    points_xyz: np.ndarray | None = None,
    cropbox: tuple[Sequence[float], Sequence[float]] | None = None,
    cropbox_coverage: float = 25.0,
    overlap_threshold: float = 65.0,
    views_per_point: int = 3,
    target_coverage_pct: float = 95.0,
    min_gain_pct: float = 0.20,
    every_n: int = 2,
    percentage: float = 50.0,
    seed: int = 42,
    max_images: int | None = None,
    min_distance_m: float | None = None,
    min_angle_deg: float | None = None,
    distance_scale_m: float | None = None,
    prefer_sharp: bool = True,
    keep_rig_pairs: bool = False,
    time_window: float | None = None,
) -> SelectionResult:
    """Unified dispatcher across automatic, distinct, stride, random, and cropbox modes."""
    mode_norm = str(mode or "auto").strip().lower()
    if mode_norm not in ("auto", "distinct", "every_n", "random", "cropbox"):
        raise ValueError(f"Unsupported selection mode: {mode!r}")

    total_original = len(views)
    working_views = list(views)
    crop_info = None
    if cropbox is not None:
        bmin, bmax = cropbox
        crop_res = select_cropbox_cameras(
            working_views, bounds_min=bmin, bounds_max=bmax, min_coverage_pct=cropbox_coverage
        )
        if mode_norm == "cropbox":
            return crop_res
        allowed_crop = set(crop_res.selected_names)
        working_views = [v for v in working_views if v.name in allowed_crop]
        crop_info = {
            "bounds_min": crop_res.params["bounds_min"],
            "bounds_max": crop_res.params["bounds_max"],
            "min_coverage_pct": crop_res.params["min_coverage_pct"],
            "matched_count": len(working_views),
        }

    if mode_norm == "auto":
        res = select_smart_coverage(
            working_views,
            points_xyz=points_xyz,
            overlap_threshold=overlap_threshold,
            views_per_point=views_per_point,
            target_coverage_pct=target_coverage_pct,
            min_gain_pct=min_gain_pct,
            max_images=max_images,
            min_distance_m=min_distance_m,
            distance_scale_m=distance_scale_m,
            prefer_sharp=prefer_sharp,
            keep_rig_pairs=keep_rig_pairs,
            time_window=time_window,
        )
    elif mode_norm == "distinct":
        res = select_distinct_cameras(
            working_views,
            overlap_threshold=overlap_threshold,
            min_distance_m=min_distance_m,
            min_angle_deg=min_angle_deg,
            distance_scale_m=distance_scale_m,
            prefer_sharp=prefer_sharp,
            max_images=max_images,
            keep_rig_pairs=keep_rig_pairs,
        )
        if points_xyz is not None and len(points_xyz) >= 100 and working_views:
            res.metrics.update(
                evaluate_selection_coverage(
                    working_views, res.selected_names, points_xyz, views_per_point=views_per_point
                )
            )
    elif mode_norm == "every_n":
        res = select_every_n_cameras(working_views, every_n=every_n)
        if points_xyz is not None and len(points_xyz) >= 100 and working_views:
            res.metrics.update(
                evaluate_selection_coverage(
                    working_views, res.selected_names, points_xyz, views_per_point=views_per_point
                )
            )
    elif mode_norm == "random":
        res = select_random_cameras(working_views, percentage=percentage, seed=seed)
        if points_xyz is not None and len(points_xyz) >= 100 and working_views:
            res.metrics.update(
                evaluate_selection_coverage(
                    working_views, res.selected_names, points_xyz, views_per_point=views_per_point
                )
            )
    else:
        raise ValueError("cropbox mode requires cropbox=(bounds_min, bounds_max)")

    if crop_info is not None:
        res.total_count = total_original
        res.params["cropbox"] = crop_info
        res.metrics["reduction_pct"] = round(
            100.0 * (1.0 - res.selected_count / max(total_original, 1)), 1
        )
    return res


# ---------------------------------------------------------------------------
# Persistence & Dataset Loading
# ---------------------------------------------------------------------------

def save_camera_selection(path: Path, result: SelectionResult | dict[str, Any]) -> Path:
    """Atomically write camera_selection.json via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict() if isinstance(result, SelectionResult) else dict(result)
    payload.setdefault("schema", SELECTION_SCHEMA)
    payload.setdefault("version", SELECTION_VERSION)
    payload["selected_images"] = [
        normalize_image_name(n) for n in payload.get("selected_images", []) if str(n).strip()
    ]
    payload["selected_count"] = len(payload["selected_images"])
    if "total_count" not in payload:
        payload["total_count"] = payload["selected_count"]
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def load_camera_selection(path: Path) -> dict[str, Any]:
    """Load and validate a camera_selection.json file."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Camera selection file not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("selected_images"), list):
        raise ValueError(f"Invalid camera selection file {src}: missing 'selected_images' list")
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in data["selected_images"]:
        norm = normalize_image_name(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    data["selected_images"] = cleaned
    data["selected_count"] = len(cleaned)
    return data


def _load_frame_timestamps(dataset_dir: Path) -> dict[str, float]:
    frames_json = Path(dataset_dir) / "images" / "frames.json"
    if not frames_json.is_file():
        return {}
    try:
        raw = json.loads(frames_json.read_text(encoding="utf-8")).get("timestamps", {})
        return {normalize_image_name(k): float(v) for k, v in raw.items()}
    except (OSError, ValueError, TypeError):
        return {}


def _colmap_camera_model_name(cam: dict[str, Any]) -> str:
    """Resolve the COLMAP camera model name from a camera record."""
    if cam.get("model_name"):
        return str(cam["model_name"])
    if "model_id" in cam:
        from raven_app.third_camera import _COLMAP_CAMERA_MODEL_NAMES

        model_id = int(cam["model_id"])
        return _COLMAP_CAMERA_MODEL_NAMES.get(model_id, f"MODEL_{model_id}")
    raise KeyError("model_name")


def _load_colmap_views(
    colmap_dir: Path,
    images_dir: Path | None = None,
    *,
    timestamps: dict[str, float] | None = None,
) -> list[CameraView]:
    from raven_app.openmvs_dense import read_colmap_text

    sparse = Path(colmap_dir) / "sparse" / "0"
    if not (sparse / "images.txt").is_file() and (Path(colmap_dir) / "images.txt").is_file():
        sparse = Path(colmap_dir)

    if (sparse / "images.txt").is_file() and (sparse / "cameras.txt").is_file():
        cameras, images = read_colmap_text(sparse)
        img_root = Path(images_dir) if images_dir is not None else (
            colmap_dir / "images" if (colmap_dir / "images").is_dir() else None
        )
        ts_map = timestamps or {}
        views: list[CameraView] = []
        for name, cid, R_cw, C in images:
            if cid not in cameras:
                continue
            model, w, h, params = cameras[cid]
            norm = normalize_image_name(name)
            img_path = (img_root / norm) if img_root is not None else None
            if img_path is not None and not img_path.is_file():
                continue
            views.append(
                make_camera_view(
                    name=norm,
                    camera_id=cid,
                    model=model,
                    width=w,
                    height=h,
                    params=params,
                    R_cw=R_cw,
                    C=C,
                    timestamp=ts_map.get(norm),
                    image_path=img_path,
                )
            )
        return views

    if (sparse / "images.bin").is_file() and (sparse / "cameras.bin").is_file():
        from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_cameras, load_colmap_images

        cams_bin = load_colmap_cameras(sparse / "cameras.bin")
        imgs_bin = load_colmap_images(sparse / "images.bin")
        img_root = Path(images_dir) if images_dir is not None else (
            colmap_dir / "images" if (colmap_dir / "images").is_dir() else None
        )
        ts_map = timestamps or {}
        views = []
        for im in imgs_bin:
            cid = int(im["cam_id"])
            if cid not in cams_bin:
                continue
            cam = cams_bin[cid]
            norm = normalize_image_name(im["name"])
            img_path = (img_root / norm) if img_root is not None else None
            if img_path is not None and not img_path.is_file():
                continue
            views.append(
                make_camera_view(
                    name=norm,
                    camera_id=cid,
                    model=_colmap_camera_model_name(cam),
                    width=int(cam["width"]),
                    height=int(cam["height"]),
                    params=cam["params"],
                    R_cw=im["R_cw"],
                    C=im["C"],
                    timestamp=ts_map.get(norm),
                    image_path=img_path,
                )
            )
        return views

    return []


def _load_aligned_sfm_views(dataset_dir: Path, timestamps: dict[str, float]) -> list[CameraView] | None:
    align_json = dataset_dir / "colmap_to_lidar_alignment.json"
    if not align_json.is_file():
        return None
    try:
        al = json.loads(align_json.read_text(encoding="utf-8"))
        if al.get("quality_status") == "rejected" or al.get("valid") is False:
            return None
        scale = float(al.get("scale", 0.0))
        R_sim = np.asarray(al.get("R"), dtype=np.float64)
        t_sim = np.asarray(al.get("t"), dtype=np.float64)
        if not (math.isfinite(scale) and scale > 0 and R_sim.shape == (3, 3) and t_sim.shape == (3,)):
            return None
    except (OSError, ValueError, TypeError):
        return None

    sparse_dir = dataset_dir / "sparse" / "0"
    if not (sparse_dir / "images.bin").is_file():
        alt = dataset_dir / "spirula_out" / "workspace" / "sparse" / "0"
        if (alt / "images.bin").is_file():
            sparse_dir = alt
        else:
            return None

    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_cameras, load_colmap_images

    cams = load_colmap_cameras(sparse_dir / "cameras.bin")
    imgs = load_colmap_images(sparse_dir / "images.bin")
    accepted_val = al.get("accepted_image_names")
    accepted = {normalize_image_name(n) for n in accepted_val} if isinstance(accepted_val, list) else None
    rejected = {normalize_image_name(n) for n in al.get("rejected_image_names", [])}
    images_dir = dataset_dir / "images"

    views: list[CameraView] = []
    for im in imgs:
        norm = normalize_image_name(im["name"])
        if accepted is not None and norm.startswith(("cam0/", "cam1/")) and norm not in accepted:
            continue
        if accepted is None and norm in rejected:
            continue
        cid = int(im["cam_id"])
        if cid not in cams:
            continue
        img_path = images_dir / norm
        if not img_path.is_file():
            continue
        cam = cams[cid]
        C_lidar = scale * (R_sim @ im["C"]) + t_sim
        R_cw_lidar = im["R_cw"] @ R_sim.T
        views.append(
            make_camera_view(
                name=norm,
                camera_id=cid,
                model=cam["model_name"],
                width=int(cam["width"]),
                height=int(cam["height"]),
                params=cam["params"],
                R_cw=R_cw_lidar,
                C=C_lidar,
                timestamp=timestamps.get(norm),
                image_path=img_path,
            )
        )
    return views or None


def _load_direct_rig_views(
    dataset_dir: Path,
    *,
    fps: float = 2.0,
    dt_sync: float | None = None,
    calib_path: Path | None = None,
    third_cameras: Sequence[Any] | None = None,
    timestamps: dict[str, float] | None = None,
) -> list[CameraView]:
    from raven_app.project import active_slam_dir, find_trajectory
    from raven_app.video import frame_time
    from raven_app.workflow import _colmap_model_parameters, _validate_rigid_transform

    trj_path = find_trajectory(dataset_dir)
    if trj_path is None:
        slam = active_slam_dir(dataset_dir)
        if slam is not None and (slam / "result").is_dir():
            txts = sorted((slam / "result").glob("*.txt"))
            trj_path = txts[0] if txts else None
    if trj_path is None or not trj_path.is_file():
        return []

    traj = np.loadtxt(trj_path, ndmin=2)
    if traj.ndim != 2 or traj.shape[1] < 8 or len(traj) < 2:
        return []
    t_slam = traj[:, 0]
    pos_slam = traj[:, 1:4]
    slerp = Slerp(t_slam, Rot.from_quat(traj[:, 4:8]))

    resolved_calib = Path(calib_path) if calib_path is not None else None
    if resolved_calib is None or not resolved_calib.is_file():
        for cand in (
            dataset_dir / "rig_calibration.json",
            dataset_dir / "rig_profile_adapted.json",
            dataset_dir / "calibracao_rigida_auto.json",
        ):
            if cand.is_file():
                resolved_calib = cand
                break
    if resolved_calib is None or not resolved_calib.is_file():
        return []

    calib = json.loads(resolved_calib.read_text(encoding="utf-8"))
    dt = float(dt_sync) if dt_sync is not None else float(calib.get("dt_sync_seconds", 0.0) or 0.0)

    images_dir = dataset_dir / "images"
    ts_map = timestamps or {}
    views: list[CameraView] = []

    is_equirect = not (images_dir / "cam1").is_dir() and "cam1_rear_intrinsics" not in calib
    primary_specs = ((1, "cam0", "cam0_front_intrinsics"),) if is_equirect else (
        (1, "cam0", "cam0_front_intrinsics"),
        (2, "cam1", "cam1_rear_intrinsics"),
    )
    for cid, cam_name, intr_key in primary_specs:
        cam_dir = images_dir / cam_name
        if not cam_dir.is_dir():
            continue
        intr = calib.get(intr_key, calib.get(cam_name, {}))
        t_key = f"T_lidar_to_{cam_name}_rigid_4x4"
        if not intr or t_key not in calib:
            continue
        model, w, h, params = _colmap_model_parameters(intr, calib.get("lens_model"), cid)
        T_lc = _validate_rigid_transform(calib[t_key], f"LiDAR-to-{cam_name}")
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
        for img_path in sorted(cam_dir.glob("*.jpg")):
            norm = f"{cam_name}/{img_path.name}"
            try:
                v_time = frame_time(dataset_dir, norm, fps)
            except (KeyError, OSError, ValueError):
                continue
            t_q = t_slam[0] + (v_time - dt)
            if not (t_slam[0] <= t_q <= t_slam[-1]):
                continue
            idx = int(np.clip(np.searchsorted(t_slam, t_q), 1, len(t_slam) - 1))
            w_interp = (t_q - t_slam[idx - 1]) / max(t_slam[idx] - t_slam[idx - 1], 1e-9)
            p_l = (1.0 - w_interp) * pos_slam[idx - 1] + w_interp * pos_slam[idx]
            R_l = slerp(t_q).as_matrix()
            p_cam = p_l + R_l @ t_lc
            R_cw = (R_l @ R_lc).T
            views.append(
                make_camera_view(
                    name=norm,
                    camera_id=cid,
                    model=model,
                    width=w,
                    height=h,
                    params=params,
                    R_cw=R_cw,
                    C=p_cam,
                    timestamp=ts_map.get(norm, v_time),
                    image_path=img_path,
                )
            )

    aux_list = list(third_cameras or ())
    if not aux_list and (dataset_dir / "third_camera_calibrated.json").is_file():
        try:
            from raven_app.third_camera import load_third_camera_configs
            aux_list = load_third_camera_configs(dataset_dir / "third_camera_calibrated.json")
        except Exception:
            aux_list = []

    for aux_cid, cam_cfg in enumerate(aux_list, start=3):
        if not getattr(cam_cfg, "enabled", True):
            continue
        cam_name = str(getattr(cam_cfg, "camera_name", f"cam{aux_cid - 1}"))
        rep = getattr(cam_cfg, "calibration_report", {}) or {}
        if (rep.get("extrinsics", {}).get("status") == "calibrated"
                and getattr(cam_cfg, "T_lidar_to_cam2_rigid_4x4", None) is not None):
            try:
                model, w, h, params = _colmap_model_parameters(
                    getattr(cam_cfg, "intrinsics", {}) or {},
                    getattr(cam_cfg, "camera_model", "PINHOLE"),
                    aux_cid,
                )
                T_lc = _validate_rigid_transform(cam_cfg.T_lidar_to_cam2_rigid_4x4, cam_name)
                R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
                offset = float(getattr(cam_cfg, "time_offset_s", 0.0) or 0.0)
                cam_dir = images_dir / cam_name
                for img_path in sorted(cam_dir.glob("*.jpg")) if cam_dir.is_dir() else ():
                    norm = f"{cam_name}/{img_path.name}"
                    try:
                        v_time = frame_time(dataset_dir, norm, getattr(cam_cfg, "fps", None) or fps)
                    except (KeyError, OSError, ValueError):
                        continue
                    t_q = t_slam[0] + (v_time - dt - offset)
                    if not (t_slam[0] <= t_q <= t_slam[-1]):
                        continue
                    idx = int(np.clip(np.searchsorted(t_slam, t_q), 1, len(t_slam) - 1))
                    w_interp = (t_q - t_slam[idx - 1]) / max(t_slam[idx] - t_slam[idx - 1], 1e-9)
                    p_l = (1.0 - w_interp) * pos_slam[idx - 1] + w_interp * pos_slam[idx]
                    R_l = slerp(t_q).as_matrix()
                    views.append(
                        make_camera_view(
                            name=norm,
                            camera_id=aux_cid,
                            model=model,
                            width=w,
                            height=h,
                            params=params,
                            R_cw=(R_l @ R_lc).T,
                            C=p_l + R_l @ t_lc,
                            timestamp=ts_map.get(norm, v_time),
                            image_path=img_path,
                        )
                    )
            except Exception:
                continue
        else:
            try:
                from raven_app.auxiliary_pose_support import load_camera_pose_support
                support = load_camera_pose_support(
                    dataset_dir, cam_name,
                    camera_model=getattr(cam_cfg, "camera_model", None),
                    intrinsics=getattr(cam_cfg, "intrinsics", None),
                    trajectory_path=trj_path,
                )
                if support is not None:
                    model, w, h, params = _colmap_model_parameters(
                        support["intrinsics"], support["camera_model"], aux_cid
                    )
                    for pose in support["poses"]:
                        norm = normalize_image_name(pose["name"])
                        img_path = Path(pose["image_path"])
                        if img_path.is_file():
                            views.append(
                                make_camera_view(
                                    name=norm,
                                    camera_id=aux_cid,
                                    model=model,
                                    width=w,
                                    height=h,
                                    params=params,
                                    R_cw=np.asarray(pose["R_cw"], dtype=np.float64),
                                    C=np.asarray(pose["C"], dtype=np.float64),
                                    timestamp=float(pose.get("video_time", ts_map.get(norm, 0.0))),
                                    image_path=img_path,
                                )
                            )
            except Exception:
                continue
    return views


def _load_poses_json_views(dataset_dir: Path, timestamps: dict[str, float]) -> list[CameraView]:
    from raven_app.workflow import _colmap_model_parameters

    poses_file = dataset_dir / "cameras" / "poses.json"
    if not poses_file.is_file():
        return []
    doc = json.loads(poses_file.read_text(encoding="utf-8"))
    intrinsics = doc.get("intrinsics") or {}
    default_model = str(doc.get("lens_model") or "THIN_PRISM_FISHEYE")
    cam_specs: dict[str, tuple[int, str, int, int, list[float]]] = {}
    for cid, (cam_name, spec) in enumerate(intrinsics.items(), start=1):
        model, w, h, params = _colmap_model_parameters(spec, default_model, cid)
        cam_specs[cam_name] = (cid, model, w, h, params)

    images_dir = dataset_dir / "images"
    views: list[CameraView] = []
    for entry in doc.get("images", []):
        norm = normalize_image_name(entry["image"])
        cam_name = str(entry["cam"])
        if cam_name not in cam_specs:
            continue
        cid, model, w, h, params = cam_specs[cam_name]
        rot_wc = Rot.from_quat(np.asarray(entry["q_world_cam"], dtype=np.float64))
        C = np.asarray(entry["position"], dtype=np.float64)
        img_path = images_dir / norm if (images_dir / norm).is_file() else None
        views.append(
            make_camera_view(
                name=norm,
                camera_id=cid,
                model=model,
                width=w,
                height=h,
                params=params,
                R_cw=rot_wc.inv().as_matrix(),
                C=C,
                cam=cam_name,
                timestamp=float(entry.get("t")) if "t" in entry else timestamps.get(norm),
                frame_index=int(entry.get("frame", _extract_frame_index(norm))),
                image_path=img_path,
            )
        )
    return views


def _load_subsampled_cloud(dataset_dir: Path, target_points: int = 25000) -> tuple[np.ndarray | None, str | None]:
    from raven_app.cloud_io import load_cloud
    from raven_app.project import active_slam_dir, find_colored_cloud

    candidates: list[Path] = []
    slam = active_slam_dir(dataset_dir)
    if slam is not None:
        candidates.append(slam / "pcd" / "all_raw_points.pcd")
    candidates.extend([
        dataset_dir / "colmap_3dgs" / "points3D.ply",
        dataset_dir / "colmap_3dgs" / "sparse" / "0" / "points3D.ply",
        dataset_dir / "points3D.ply",
        dataset_dir / "sparse" / "0" / "points3D.ply",
    ])
    colored = find_colored_cloud(dataset_dir)
    if colored is not None:
        candidates.append(colored)

    for cand in candidates:
        if cand is not None and cand.is_file():
            try:
                cloud = load_cloud(cand)
                pts = _voxelize_points(cloud.points, target_points=target_points)
                if len(pts):
                    return pts, str(cand)
            except Exception:
                continue
    return None, None


def load_dataset_cameras(
    dataset_dir: Path,
    *,
    fps: float = 2.0,
    dt_sync: float | None = None,
    calib_path: Path | None = None,
    third_cameras: Sequence[Any] | None = None,
    prefer_sfm: bool = True,
    include_sharpness: bool = True,
    load_cloud: bool = True,
) -> tuple[list[CameraView], np.ndarray | None, dict[str, Any]]:
    """Load camera poses and optional subsampled LiDAR cloud from any run, COLMAP, or .lc360 folder."""
    root = Path(dataset_dir).resolve()
    timestamps = _load_frame_timestamps(root)
    views: list[CameraView] = []
    pose_source = "none"
    colmap_dir: Path | None = None
    images_dir: Path | None = root / "images" if (root / "images").is_dir() else None

    is_standalone_colmap = (
        (root / "sparse" / "0" / "images.txt").is_file()
        and (root / "images").is_dir()
        and (root.name == "colmap_3dgs" or not (root / "colmap_to_lidar_alignment.json").is_file())
    )
    if is_standalone_colmap:
        views = _load_colmap_views(root, root / "images", timestamps=timestamps)
        if views:
            pose_source = "colmap"
            colmap_dir = root

    if not views and prefer_sfm:
        sfm_views = _load_aligned_sfm_views(root, timestamps)
        if sfm_views:
            views = sfm_views
            pose_source = "sfm"
            resolved_dt = dt_sync
            align_json = root / "colmap_to_lidar_alignment.json"
            if align_json.is_file():
                try:
                    al_dt = json.loads(align_json.read_text(encoding="utf-8")).get("dt_sync_seconds")
                    if al_dt is not None and math.isfinite(float(al_dt)):
                        resolved_dt = float(al_dt)
                except (OSError, ValueError, TypeError):
                    pass
            direct_views = _load_direct_rig_views(
                root,
                fps=fps,
                dt_sync=resolved_dt,
                calib_path=calib_path,
                third_cameras=third_cameras,
                timestamps=timestamps,
            )
            if direct_views:
                sfm_names = {v.name for v in views}
                missing = [v for v in direct_views if v.name not in sfm_names]
                if missing:
                    views.extend(missing)

    if not views:
        rig_views = _load_direct_rig_views(
            root,
            fps=fps,
            dt_sync=dt_sync,
            calib_path=calib_path,
            third_cameras=third_cameras,
            timestamps=timestamps,
        )
        if rig_views:
            views = rig_views
            pose_source = "direct"

    if not views and (root / "colmap_3dgs" / "sparse" / "0").is_dir():
        c3d = root / "colmap_3dgs"
        c_views = _load_colmap_views(c3d, c3d / "images", timestamps=timestamps)
        if c_views:
            views = c_views
            pose_source = "colmap_3dgs"
            colmap_dir = c3d
            images_dir = c3d / "images"

    if not views and (root / "cameras" / "poses.json").is_file():
        p_views = _load_poses_json_views(root, timestamps)
        if p_views:
            views = p_views
            pose_source = "poses_json"

    if include_sharpness and views and (root / "images").is_dir():
        try:
            from raven_app.frame_quality import sharpness_scores

            disk_names = [v.name for v in views if (root / "images" / v.name).is_file()]
            if disk_names:
                scores = sharpness_scores(root, names=disk_names)
                for v in views:
                    if v.name in scores:
                        v.sharpness = float(scores[v.name])
        except Exception:
            pass

    cloud_xyz, cloud_source = _load_subsampled_cloud(root) if load_cloud else (None, None)
    meta = {
        "dataset_dir": str(root),
        "pose_source": pose_source,
        "images_dir": str(images_dir) if images_dir is not None else None,
        "colmap_dir": str(colmap_dir) if colmap_dir is not None else None,
        "cloud_source": cloud_source,
    }
    return views, cloud_xyz, meta


# ---------------------------------------------------------------------------
# Filtered COLMAP Export
# ---------------------------------------------------------------------------

def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_filtered_colmap(
    source_dir: Path,
    out_dir: Path,
    selected_names: Iterable[str],
    *,
    selection_report: dict[str, Any] | None = None,
    log=print,
) -> Path:
    """Create an atomic filtered COLMAP/3DGS dataset containing only `selected_names`.

    Supports both COLMAP datasets (``sparse/0/images.txt`` or ``images.bin``) and
    packaged ``.lc360`` project folders (``cameras/poses.json``). Never mutates `source_dir`.
    """
    src = Path(source_dir).resolve()
    dst = Path(out_dir).resolve()
    if src == dst or src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError(f"Filtered export destination ({dst}) must not overlap source ({src})")

    allowed = {normalize_image_name(n) for n in selected_names if str(n).strip()}
    if not allowed:
        raise ValueError("Cannot export filtered COLMAP dataset with 0 selected images")

    if not (src / "sparse" / "0" / "images.txt").is_file() and (src / "cameras" / "poses.json").is_file():
        from raven_app.project import colmap_from_poses

        return colmap_from_poses(src, dst, include_images=allowed, log=log)

    src_sparse = src / "sparse" / "0"
    if not src_sparse.is_dir():
        raise FileNotFoundError(f"COLMAP sparse/0 folder not found in {src}")
    src_images = src / "images"
    if not src_images.is_dir():
        raise FileNotFoundError(f"COLMAP images folder not found in {src}")
    src_masks = src / "masks" if (src / "masks").is_dir() else None

    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{dst.name}.stage-", dir=str(dst.parent)))
    try:
        from raven_app.workflow import _sync_colmap_text_binary, setup_sparse_compatibility

        stage_sparse = stage / "sparse" / "0"
        stage_images = stage / "images"
        stage_sparse.mkdir(parents=True, exist_ok=True)
        stage_images.mkdir(parents=True, exist_ok=True)

        if (src_sparse / "cameras.txt").is_file():
            _link_or_copy(src_sparse / "cameras.txt", stage_sparse / "cameras.txt")
        else:
            from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_cameras
            from raven_app.project import _format_colmap_camera

            cams = load_colmap_cameras(src_sparse / "cameras.bin")
            cam_lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
            for cid, cam in sorted(cams.items()):
                model_name = _colmap_camera_model_name(cam)
                spec = {
                    "model": model_name,
                    "width": cam["width"],
                    "height": cam["height"],
                }
                from raven_app.project import _COLMAP_CAMERA_PARAM_KEYS
                keys = _COLMAP_CAMERA_PARAM_KEYS.get(model_name, ())
                for k, val in zip(keys, cam["params"]):
                    spec[k] = val
                cam_lines.append(_format_colmap_camera(cid, spec))
            (stage_sparse / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

        filtered_lines = [
            "# Image list with two lines of data per image:",
            "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
            "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        ]
        kept_count = 0
        if (src_sparse / "images.txt").is_file():
            rows = [
                line.rstrip("\r\n")
                for line in (src_sparse / "images.txt").read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("#")
            ]
            idx = 0
            while idx < len(rows):
                header = rows[idx].strip()
                if not header:
                    idx += 1
                    continue
                parts = header.split(maxsplit=9)
                obs = rows[idx + 1] if idx + 1 < len(rows) else ""
                idx += 2
                if len(parts) < 10:
                    continue
                name = normalize_image_name(parts[9])
                if name not in allowed:
                    continue
                src_img = src_images / name
                if not src_img.is_file():
                    continue
                _link_or_copy(src_img, stage_images / name)
                if src_masks is not None:
                    for cand_rel in (f"{name}.png", Path(name).with_suffix(".png").as_posix()):
                        if (src_masks / cand_rel).is_file():
                            _link_or_copy(src_masks / cand_rel, stage / "masks" / cand_rel)
                            break
                kept_count += 1
                parts[0] = str(kept_count)
                parts[9] = name
                filtered_lines.append(" ".join(parts))
                filtered_lines.append(obs)
        elif (src_sparse / "images.bin").is_file():
            from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images

            for im in load_colmap_images(src_sparse / "images.bin"):
                name = normalize_image_name(im["name"])
                if name not in allowed:
                    continue
                src_img = src_images / name
                if not src_img.is_file():
                    continue
                _link_or_copy(src_img, stage_images / name)
                if src_masks is not None:
                    for cand_rel in (f"{name}.png", Path(name).with_suffix(".png").as_posix()):
                        if (src_masks / cand_rel).is_file():
                            _link_or_copy(src_masks / cand_rel, stage / "masks" / cand_rel)
                            break
                kept_count += 1
                q_cw = Rot.from_matrix(im["R_cw"]).as_quat()
                t_cw = -np.asarray(im["R_cw"], dtype=np.float64) @ np.asarray(im["C"], dtype=np.float64)
                filtered_lines.append(
                    f"{kept_count} {q_cw[3]:.17g} {q_cw[0]:.17g} {q_cw[1]:.17g} {q_cw[2]:.17g} "
                    f"{t_cw[0]:.17g} {t_cw[1]:.17g} {t_cw[2]:.17g} {im['cam_id']} {name}"
                )
                filtered_lines.append("")
        else:
            raise FileNotFoundError(f"No images.txt or images.bin found in {src_sparse}")

        if kept_count == 0:
            raise ValueError(f"None of the selected images matched COLMAP entries in {src}")

        (stage_sparse / "images.txt").write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")

        for fname in ("points3D.txt", "points3D.ply", "points3D.bin"):
            if (src_sparse / fname).is_file():
                _link_or_copy(src_sparse / fname, stage_sparse / fname)
        if not (stage_sparse / "points3D.txt").is_file():
            (stage_sparse / "points3D.txt").write_text(
                "# 3D point list with one line of data per point:\n"
                "# Number of points: 0, mean track length: 0\n",
                encoding="utf-8",
            )
        if (src / "points3D.ply").is_file():
            _link_or_copy(src / "points3D.ply", stage / "points3D.ply")
        elif (stage_sparse / "points3D.ply").is_file():
            _link_or_copy(stage_sparse / "points3D.ply", stage / "points3D.ply")

        _sync_colmap_text_binary(stage_sparse)
        setup_sparse_compatibility(stage)

        report_path = src / "colmap_export_report.json"
        report_data: dict[str, Any] = {}
        if report_path.is_file():
            try:
                report_data = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report_data = {}
        report_data["camera_selection"] = selection_report or {
            "selected_count": kept_count,
        }
        (stage / "colmap_export_report.json").write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        if dst.exists():
            shutil.rmtree(dst)
        os.replace(stage, dst)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    log(f"[+] Exported filtered COLMAP dataset ({kept_count} image(s)) to {dst}")
    return dst
