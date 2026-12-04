"""Unit and integration tests for post-SfM smart image selection by coverage."""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from raven_app import camera_selector as cs
from raven_app import cli, project, workflow


def _look_matrix(forward_xyz, world_up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Build world->camera R_cw with camera +Z = forward, +X = right, +Y = down."""
    f = np.asarray(forward_xyz, dtype=np.float64)
    f = f / np.linalg.norm(f)
    up = np.asarray(world_up, dtype=np.float64)
    if abs(np.dot(f, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(f, up)
    right = right / np.linalg.norm(right)
    down = np.cross(f, right)
    return np.vstack([right, down, f])


def _make_view(
    name: str,
    pos,
    forward=(1.0, 0.0, 0.0),
    *,
    model: str = "THIN_PRISM_FISHEYE",
    width: int = 1000,
    height: int = 1000,
    params=None,
    sharpness: float | None = None,
    frame_index: int | None = None,
    image_path: Path | None = None,
) -> cs.CameraView:
    if params is None:
        if model == "EQUIRECTANGULAR":
            params = (float(width), float(height))
        elif model.endswith("FISHEYE"):
            params = (320.0, 320.0, width * 0.5, height * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            params = (800.0, 800.0, width * 0.5, height * 0.5)
    R_cw = _look_matrix(forward)
    cid = 1 if name.startswith("cam0/") else (2 if name.startswith("cam1/") else 3)
    return cs.make_camera_view(
        name=name,
        camera_id=cid,
        model=model,
        width=width,
        height=height,
        params=params,
        R_cw=R_cw,
        C=np.asarray(pos, dtype=np.float64),
        frame_index=frame_index,
        sharpness=sharpness,
        image_path=image_path,
    )


def _write_dummy_colmap(colmap_dir: Path, views: list[cs.CameraView], points_xyz: np.ndarray, *, with_masks: bool = False):
    sparse = colmap_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    imgs_dir = colmap_dir / "images"
    masks_dir = colmap_dir / "masks"

    cam_lines = ["# Camera list:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    seen_cids = {}
    for v in views:
        if v.camera_id not in seen_cids:
            seen_cids[v.camera_id] = v
            p_str = " ".join(format(float(x), ".12g") for x in v.params)
            cam_lines.append(f"{v.camera_id} {v.model} {v.width} {v.height} {p_str}")
    (sparse / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    img_lines = ["# Image list:", "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "#   POINTS2D[]"]
    for idx, v in enumerate(views, start=1):
        q = Rot.from_matrix(v.R_cw).as_quat()
        t = -v.R_cw @ v.C
        img_lines.append(
            f"{idx} {q[3]:.12g} {q[0]:.12g} {q[1]:.12g} {q[2]:.12g} "
            f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {v.camera_id} {v.name}"
        )
        img_lines.append("")
        p = imgs_dir / v.name
        p.parent.mkdir(parents=True, exist_ok=True)
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(p), img)
        if with_masks:
            mp = masks_dir / f"{v.name}.png"
            mp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mp), np.full((64, 64), 255, dtype=np.uint8))

    (sparse / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")
    (sparse / "points3D.txt").write_text("# Points\n", encoding="utf-8")

    from raven_app.dense_fusion import write_ply
    rgb = np.full((len(points_xyz), 3), 200, dtype=np.uint8)
    write_ply(sparse / "points3D.ply", points_xyz, rgb)
    write_ply(colmap_dir / "points3D.ply", points_xyz, rgb)
    workflow._sync_colmap_text_binary(sparse)
    workflow.setup_sparse_compatibility(colmap_dir)


def test_effective_half_fov_models():
    assert cs.effective_half_fov("EQUIRECTANGULAR", 3840, 1920, [3840, 1920]) == pytest.approx(math.pi)
    fov_fish = cs.effective_half_fov("THIN_PRISM_FISHEYE", 3840, 3840, [1200.0, 1200.0, 1920.0, 1920.0])
    assert math.radians(60) < fov_fish < math.radians(100)
    fov_pin = cs.effective_half_fov("PINHOLE", 1920, 1080, [1600.0, 1600.0, 960.0, 540.0])
    assert math.radians(25) < fov_pin < math.radians(40)


def test_select_distinct_suppresses_stationary_keeps_dual_lenses_and_prefers_sharp():
    views = []
    # Stationary burst of 8 frames at x=0 (frame 4 is sharpest!) plus walking frames along X
    for i in range(8):
        sharp = 500.0 if i == 4 else 100.0
        views.append(_make_view(f"cam0/frame_{i + 1:06d}.jpg", [0.01 * i, 0.0, 0.0], (1, 0, 0), sharpness=sharp, frame_index=i + 1))
        views.append(_make_view(f"cam1/frame_{i + 1:06d}.jpg", [-0.03 + 0.01 * i, 0.0, 0.0], (-1, 0, 0), sharpness=sharp, frame_index=i + 1))

    for step in range(1, 6):
        fi = 8 + step
        views.append(_make_view(f"cam0/frame_{fi:06d}.jpg", [step * 2.0, 0.0, 0.0], (1, 0, 0), sharpness=300.0, frame_index=fi))
        views.append(_make_view(f"cam1/frame_{fi:06d}.jpg", [step * 2.0 - 0.03, 0.0, 0.0], (-1, 0, 0), sharpness=300.0, frame_index=fi))

    res_strict = cs.select_distinct_cameras(views, overlap_threshold=55.0, prefer_sharp=True)
    res_loose = cs.select_distinct_cameras(views, overlap_threshold=85.0, prefer_sharp=True)

    assert res_strict.selected_count < len(views)
    assert res_strict.selected_count <= res_loose.selected_count
    # Opposite cam0/cam1 lenses must both be retained!
    assert any(n.startswith("cam0/") for n in res_strict.selected_names)
    assert any(n.startswith("cam1/") for n in res_strict.selected_names)
    # Sharpest stationary frame (#5 -> frame_000005.jpg) should beat blurry stationary neighbors
    stationary_cam0 = [n for n in res_strict.selected_names if n.startswith("cam0/frame_00000") and int(n[-10:-4]) <= 8]
    assert "cam0/frame_000005.jpg" in stationary_cam0


def test_smart_coverage_reduces_redundant_frames_preserving_surface_coverage():
    rng = np.random.default_rng(7)
    # Corridor walls at y=-3 and y=+3, floor z=-1.2, ceiling z=+2.5, x in [0, 20], plus dividing wall at x=10 (doorway y in [-1,1])
    pts = []
    xs = np.linspace(0.0, 20.0, 80)
    zs = np.linspace(-1.2, 2.5, 25)
    gx, gz = np.meshgrid(xs, zs)
    pts.append(np.column_stack([gx.ravel(), np.full(gx.size, -3.0), gz.ravel()]))
    pts.append(np.column_stack([gx.ravel(), np.full(gx.size, 3.0), gz.ravel()]))
    gx2, gy2 = np.meshgrid(xs, np.linspace(-3.0, 3.0, 24))
    pts.append(np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, -1.2)]))
    pts.append(np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, 2.5)]))
    # Occluding partition wall at x=10 with door gap
    wy, wz = np.meshgrid(np.concatenate([np.linspace(-3.0, -1.0, 12), np.linspace(1.0, 3.0, 12)]), zs)
    pts.append(np.column_stack([np.full(wy.size, 10.0), wy.ravel(), wz.ravel()]))
    cloud = np.vstack(pts)

    # Dense walk: 40 frames (including stationary dwell around x=2 and x=15), dual fisheye cam0 + cam1 = 80 views
    views = []
    xs_traj = np.concatenate([
        np.full(10, 2.0) + rng.normal(0, 0.02, 10),
        np.linspace(2.2, 18.0, 20),
        np.full(10, 18.0) + rng.normal(0, 0.02, 10),
    ])
    for idx, x in enumerate(xs_traj, start=1):
        views.append(_make_view(f"cam0/frame_{idx:06d}.jpg", [x, 0.0, 0.0], (1, 0, 0), sharpness=200.0 + idx, frame_index=idx))
        views.append(_make_view(f"cam1/frame_{idx:06d}.jpg", [x - 0.03, 0.0, 0.0], (-1, 0, 0), sharpness=200.0 + idx, frame_index=idx))

    res = cs.select_smart_coverage(
        views,
        points_xyz=cloud,
        overlap_threshold=65.0,
        views_per_point=2,
        target_coverage_pct=94.0,
    )
    assert res.selected_count < len(views) * 0.55
    assert res.metrics["surface_coverage_pct"] >= 92.0
    assert res.metrics["reduction_pct"] > 40.0

    # Fallback without point cloud still succeeds cleanly
    res_nocloud = cs.select_smart_coverage(views, points_xyz=None)
    assert res_nocloud.mode == "auto"
    assert res_nocloud.metrics.get("fallback_reason") == "no_point_cloud"
    assert 0 < res_nocloud.selected_count < len(views)


def test_every_n_random_and_cropbox_modes():
    views = [
        _make_view(f"cam0/frame_{i:06d}.jpg", [i * 1.0, 0.0, 0.0], (1, 0, 0), frame_index=i)
        for i in range(1, 11)
    ] + [
        _make_view(f"cam2/frame_{i:06d}.jpg", [i * 1.0, 0.0, 0.0], (0, 1, 0), model="PINHOLE", width=1280, height=720, frame_index=i)
        for i in range(1, 11)
    ]

    r_stride = cs.select_every_n_cameras(views, every_n=3, per_camera=True)
    # 10 items stride 3 -> indices 0,3,6,9 = 4 per camera -> 8 total
    assert r_stride.selected_count == 8

    r_rand1 = cs.select_random_cameras(views, percentage=40.0, seed=123)
    r_rand2 = cs.select_random_cameras(views, percentage=40.0, seed=123)
    assert r_rand1.selected_names == r_rand2.selected_names
    assert r_rand1.selected_count == 8

    # Cropbox centered around x in [2.5, 4.5], y in [3.0, 6.0], z in [-1, 2] should select cam2 looking +Y near x=3..4
    r_crop = cs.select_cropbox_cameras(views, bounds_min=[2.5, 3.0, -1.0], bounds_max=[4.5, 6.0, 2.0], min_coverage_pct=15.0)
    assert r_crop.selected_count > 0
    assert any(n.startswith("cam2/") for n in r_crop.selected_names)


def test_selection_roundtrip_and_filtered_colmap_and_project_export(tmp_path):
    pts = np.array([[5.0, 0.0, 0.0], [5.0, 1.0, 0.5], [10.0, -1.0, 0.0], [10.0, 0.5, -0.5]], dtype=np.float64)
    views = [
        _make_view(f"cam0/frame_{i:06d}.jpg", [float(i), 0.0, 0.0], (1, 0, 0), frame_index=i)
        for i in range(1, 6)
    ]
    colmap_src = tmp_path / "colmap_3dgs"
    _write_dummy_colmap(colmap_src, views, pts, with_masks=True)

    sel_res = cs.SelectionResult(
        selected_names=["cam0/frame_000001.jpg", "cam0/frame_000003.jpg", "cam0/frame_000005.jpg"],
        total_count=5,
        selected_count=3,
        mode="manual",
        metrics={"surface_coverage_pct": 98.5},
    )
    sel_file = cs.save_camera_selection(tmp_path / cs.SELECTION_FILE, sel_res)
    loaded = cs.load_camera_selection(sel_file)
    assert loaded["selected_images"] == sel_res.selected_names
    assert loaded["selected_count"] == 3

    filtered_out = tmp_path / "colmap_filtered"
    cs.export_filtered_colmap(colmap_src, filtered_out, loaded["selected_images"], selection_report=loaded)

    # Source must remain untouched (still 5 images)
    assert len(list((colmap_src / "images" / "cam0").glob("*.jpg"))) == 5
    # Filtered export must have exactly 3 images and 3 masks + updated report
    assert sorted(p.name for p in (filtered_out / "images" / "cam0").glob("*.jpg")) == [
        "frame_000001.jpg", "frame_000003.jpg", "frame_000005.jpg"
    ]
    assert sorted(p.name for p in (filtered_out / "masks" / "cam0").glob("*.png")) == [
        "frame_000001.jpg.png", "frame_000003.jpg.png", "frame_000005.jpg.png"
    ]
    report = json.loads((filtered_out / "colmap_export_report.json").read_text(encoding="utf-8"))
    assert report["camera_selection"]["selected_count"] == 3

    # Also verify project.colmap_from_poses(..., include_images=...)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    poses_doc = project.poses_from_colmap(colmap_src / "sparse" / "0")
    (proj_dir / "cameras").mkdir()
    (proj_dir / "cameras" / "poses.json").write_text(json.dumps(poses_doc), encoding="utf-8")
    (proj_dir / "images").mkdir()
    for v in views:
        dst = proj_dir / "images" / v.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), np.full((32, 32, 3), 128, dtype=np.uint8))
    proj_colmap = tmp_path / "proj_colmap"
    project.colmap_from_poses(proj_dir, proj_colmap, include_images=["cam0/frame_000002.jpg", "cam0/frame_000004.jpg"])
    assert sorted(p.name for p in (proj_colmap / "images" / "cam0").glob("*.jpg")) == [
        "frame_000002.jpg", "frame_000004.jpg"
    ]


def test_workflow_build_colmap_respects_include_images(tmp_path):
    ds = tmp_path / "run"
    slam_pcd_dir = ds / "slam_out" / "pcd"
    slam_res_dir = ds / "slam_out" / "result"
    slam_pcd_dir.mkdir(parents=True)
    slam_res_dir.mkdir(parents=True)
    from raven_app.dense_fusion import write_ply
    pts = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0]], dtype=np.float64)
    write_ply(ds / "deliverables_cloud.ply", pts, np.full((3, 3), 200, dtype=np.uint8))
    # Write ASCII PCD
    (slam_pcd_dir / "all_raw_points.pcd").write_text(
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 3\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\nDATA ascii\n"
        "1.0 0.0 0.0\n2.0 0.0 0.0\n3.0 1.0 0.0\n",
        encoding="utf-8",
    )
    (slam_res_dir / "Raven_3DMakerPro_Scan.txt").write_text(
        "0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "5.0 5.0 0.0 0.0 0.0 0.0 0.0 1.0\n",
        encoding="utf-8",
    )
    (ds / "active_slam.json").write_text(json.dumps({"relative_directory": "slam_out"}), encoding="utf-8")

    timestamps = {}
    for c in ("cam0", "cam1"):
        (ds / "images" / c).mkdir(parents=True)
        for i in range(1, 5):
            name = f"{c}/frame_{i:06d}.jpg"
            timestamps[name] = float(i)
            cv2.imwrite(str(ds / "images" / name), np.full((64, 64, 3), 150, dtype=np.uint8))
    (ds / "images" / "frames.json").write_text(json.dumps({"timestamps": timestamps}), encoding="utf-8")

    calib = {
        "lens_model": "THIN_PRISM_FISHEYE",
        "cam0_front_intrinsics": {"width": 64, "height": 64, "fx": 30.0, "fy": 30.0, "cx": 32.0, "cy": 32.0},
        "cam1_rear_intrinsics": {"width": 64, "height": 64, "fx": 30.0, "fy": 30.0, "cx": 32.0, "cy": 32.0},
        "T_lidar_to_cam0_rigid_4x4": np.eye(4).tolist(),
        "T_lidar_to_cam1_rigid_4x4": np.eye(4).tolist(),
    }
    calib_path = ds / "rig_calibration.json"
    calib_path.write_text(json.dumps(calib), encoding="utf-8")

    out_colmap = workflow.export_colmap_3dgs(
        ds, calib_path, fps=1.0, dt_sync=0.0, pose_source="direct",
        include_images=["cam0/frame_000001.jpg", "cam1/frame_000003.jpg"],
        selection_report={"mode": "manual", "selected_count": 2},
    )
    assert (out_colmap / "images" / "cam0" / "frame_000001.jpg").is_file()
    assert not (out_colmap / "images" / "cam0" / "frame_000002.jpg").is_file()
    assert (out_colmap / "images" / "cam1" / "frame_000003.jpg").is_file()
    rep = json.loads((out_colmap / "colmap_export_report.json").read_text(encoding="utf-8"))
    assert rep["exported_images_by_camera"] == {"cam0": 1, "cam1": 1}
    assert rep["camera_selection"]["selected_count"] == 2


def test_cli_parse_and_select_cameras_command(tmp_path):
    a_wf = cli.parse([
        "workflow", "--bag", "a.bag", "--insv", "b.insv", "--output", "out",
        "--coverage-mode", "auto", "--coverage-scope", "export_only",
        "--coverage-overlap", "70", "--coverage-views", "2",
    ])
    assert a_wf.coverage_mode == "auto"
    assert a_wf.coverage_scope == "export_only"
    assert a_wf.coverage_overlap == pytest.approx(70.0)
    assert a_wf.coverage_views == 2

    a_col = cli.parse(["colorize", "--dataset", "ds", "--coverage-mode", "distinct", "--coverage-overlap", "55"])
    assert a_col.coverage_mode == "distinct"

    a_den = cli.parse(["dense", "--colmap", "c3d", "--coverage-mode", "every_n", "--coverage-every-n", "3"])
    assert a_den.coverage_mode == "every_n"
    assert a_den.coverage_every_n == 3

    # End-to-end CLI select-cameras on synthetic colmap_3dgs
    pts = np.column_stack([np.linspace(0, 12, 60), np.full(60, 2.0), np.zeros(60)])
    views = [
        _make_view(f"cam0/frame_{i:06d}.jpg", [0.1 * i if i <= 5 else float(i), 0.0, 0.0], (0, 1, 0), frame_index=i)
        for i in range(1, 11)
    ]
    colmap_dir = tmp_path / "colmap_3dgs"
    _write_dummy_colmap(colmap_dir, views, pts)
    filtered_dst = tmp_path / "colmap_sel"
    exit_code = cli.main([
        "select-cameras", "--dataset", str(colmap_dir), "--mode", "every_n", "--every-n", "2",
        "--export-colmap", str(filtered_dst),
    ])
    assert exit_code == 0
    assert (colmap_dir / cs.SELECTION_FILE).is_file()
    assert len(list((filtered_dst / "images" / "cam0").glob("*.jpg"))) == 5


def test_camera_selection_dialog_offscreen_smoke(tmp_path):
    pts = np.column_stack([np.linspace(0, 10, 40), np.full(40, 2.0), np.zeros(40)])
    views = [
        _make_view(f"cam0/frame_{i:06d}.jpg", [float(i) * 0.5, 0.0, 0.0], (0, 1, 0), frame_index=i)
        for i in range(1, 9)
    ]
    colmap_dir = tmp_path / "colmap_3dgs"
    _write_dummy_colmap(colmap_dir, views, pts)

    code = (
        "import os, sys; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "from PyQt6.QtWidgets import QApplication; "
        "from raven_app.camera_selection_dialog import CameraSelectionDialog; "
        f"app = QApplication([]); dlg = CameraSelectionDialog(r'{colmap_dir}'); "
        "assert len(dlg._views) == 8; "
        "dlg._run_auto_selection(apply_changes=False); "
        "dlg._run_auto_selection(apply_changes=True); "
        "assert 1 <= len(dlg.selected_names()) <= 8; "
        "dlg._invert_selection(); "
        "dlg._enable_all(); "
        "assert len(dlg.selected_names()) == 8; "
        "dlg._save_and_accept(); "
        "assert dlg.selection_path() is not None and dlg.selection_path().is_file(); "
        "print('DIALOG_SMOKE_OK'); "
        "dlg.close(); dlg.deleteLater(); app.processEvents(); del dlg; app.quit()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "DIALOG_SMOKE_OK" in proc.stdout


def test_load_aligned_sfm_views_and_binary_colmap_cameras(tmp_path):
    from scripts import pipeline_auto_calibrator_and_colorizer as pipeline

    ds = tmp_path / "dataset"
    sparse = ds / "sparse" / "0"
    sparse.mkdir(parents=True)

    # Write binary-only cameras.bin (model_id=10 THIN_PRISM_FISHEYE and model_id=1 PINHOLE)
    prism_params = (1080.0, 1080.0, 1440.0, 1440.0) + (0.0,) * 8
    pinhole_params = (3072.0, 3072.0, 1920.0, 1080.0)
    with (sparse / "cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", 2))
        stream.write(struct.pack("<iiQQ12d", 1, 10, 2880, 2880, *prism_params))
        stream.write(struct.pack("<iiQQ4d", 2, 1, 3840, 2160, *pinhole_params))

    # Write binary-only images.bin and matching dummy images
    entries = [
        (1, "cam0/frame_000001.jpg", _look_matrix((1.0, 0.0, 0.0)), np.array([1.0, 0.0, 0.0])),
        (2, "cam2/frame_000001.jpg", _look_matrix((0.0, 1.0, 0.0)), np.array([2.0, 0.0, 0.0])),
    ]
    with (sparse / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(entries)))
        for idx, (cid, name, r_cw, center) in enumerate(entries, start=1):
            qx, qy, qz, qw = Rot.from_matrix(r_cw).as_quat()
            tvec = -r_cw @ center
            stream.write(struct.pack("<I4d3dI", idx, qw, qx, qy, qz, *tvec, cid))
            stream.write(name.encode("ascii") + b"\0")
            stream.write(struct.pack("<Q", 0))
            img_path = ds / "images" / name
            img_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_path), np.full((32, 32, 3), 128, dtype=np.uint8))

    (ds / "colmap_to_lidar_alignment.json").write_text(
        json.dumps({
            "quality_status": "accepted",
            "valid": True,
            "scale": 1.0,
            "R": np.eye(3).tolist(),
            "t": [0.0, 0.0, 0.0],
        }),
        encoding="utf-8",
    )

    cams = pipeline.load_colmap_cameras(sparse / "cameras.bin")
    assert cams[1]["model_name"] == "THIN_PRISM_FISHEYE"
    assert cams[2]["model_name"] == "PINHOLE"
    assert cs._colmap_camera_model_name({"model_id": 10}) == "THIN_PRISM_FISHEYE"

    views, _, meta = cs.load_dataset_cameras(
        ds, prefer_sfm=True, include_sharpness=False, load_cloud=False
    )
    assert meta["pose_source"] == "sfm"
    assert len(views) == 2
    by_name = {v.name: v for v in views}
    assert by_name["cam0/frame_000001.jpg"].model == "THIN_PRISM_FISHEYE"
    assert by_name["cam2/frame_000001.jpg"].model == "PINHOLE"

    colmap_views = cs._load_colmap_views(ds, ds / "images")
    assert {v.name: v.model for v in colmap_views} == {
        "cam0/frame_000001.jpg": "THIN_PRISM_FISHEYE",
        "cam2/frame_000001.jpg": "PINHOLE",
    }

    filtered_out = tmp_path / "filtered_bin"
    cs.export_filtered_colmap(ds, filtered_out, [views[0].name])
    assert (filtered_out / "sparse" / "0" / "cameras.txt").is_file()
    assert (filtered_out / "sparse" / "0" / "images.txt").is_file()
    assert (filtered_out / "images" / "cam0" / "frame_000001.jpg").is_file()


def test_smart_coverage_enforces_spatial_and_time_window_continuity():
    # 100m outdoor walk over 200s (1 Hz dual-fisheye = 200 views), including a stationary pause and a blurred frame.
    pts = []
    xs = np.linspace(0.0, 100.0, 160)
    zs = np.linspace(-1.0, 3.0, 12)
    gx, gz = np.meshgrid(xs, zs)
    pts.append(np.column_stack([gx.ravel(), np.full(gx.size, -5.0), gz.ravel()]))
    pts.append(np.column_stack([gx.ravel(), np.full(gx.size, 5.0), gz.ravel()]))
    cloud = np.vstack(pts)

    views = []
    blurred_name = "cam0/frame_000030.jpg"
    for i in range(1, 101):
        # Stationary dwell at x=15..25 for frames 16..35, then steady 1.25 m/frame walk
        if i <= 15:
            x = float(i)
        elif i <= 35:
            x = 15.0 + 0.02 * (i - 15)
        else:
            x = 15.0 + 1.25 * (i - 35)
        sharp_cam0 = 30.0 if i == 30 else 300.0
        views.append(
            cs.make_camera_view(
                name=f"cam0/frame_{i:06d}.jpg",
                camera_id=1,
                model="THIN_PRISM_FISHEYE",
                width=1000,
                height=1000,
                params=(320.0, 320.0, 500.0, 500.0) + (0.0,) * 8,
                R_cw=_look_matrix((1.0, 0.0, 0.0)),
                C=np.array([x, 0.0, 0.0]),
                timestamp=float(i * 2),
                frame_index=i,
                sharpness=sharp_cam0,
            )
        )
        views.append(
            cs.make_camera_view(
                name=f"cam1/frame_{i:06d}.jpg",
                camera_id=2,
                model="THIN_PRISM_FISHEYE",
                width=1000,
                height=1000,
                params=(320.0, 320.0, 500.0, 500.0) + (0.0,) * 8,
                R_cw=_look_matrix((-1.0, 0.0, 0.0)),
                C=np.array([x - 0.03, 0.0, 0.0]),
                timestamp=float(i * 2),
                frame_index=i,
                sharpness=300.0,
            )
        )

    time_window = 6.0
    res = cs.select_smart_coverage(
        views,
        points_xyz=cloud,
        overlap_threshold=65.0,
        views_per_point=3,
        target_coverage_pct=95.0,
        time_window=time_window,
    )
    assert res.selected_count >= 50
    assert res.metrics["reduction_pct"] > 40.0
    assert blurred_name not in res.selected_names

    by_name = {v.name: v for v in views}
    max_step_m = res.metrics["max_step_m"]
    for cam in ("cam0", "cam1"):
        cam_sel = sorted(
            [by_name[n] for n in res.selected_names if n.startswith(f"{cam}/")],
            key=lambda v: v.timestamp or 0.0,
        )
        assert len(cam_sel) >= 20
        dt_gaps = np.diff([v.timestamp for v in cam_sel])
        assert float(np.max(dt_gaps)) <= time_window * 1.15
        pos_gaps = np.linalg.norm(np.diff([v.C for v in cam_sel], axis=0), axis=1)
        assert float(np.max(pos_gaps)) <= max_step_m * 1.5

    capped = cs.select_smart_coverage(
        views,
        points_xyz=cloud,
        overlap_threshold=65.0,
        views_per_point=3,
        time_window=time_window,
        max_images=25,
    )
    assert capped.selected_count <= 25
