"""Comprehensive tests for single-file .lc360 archives, full stage reuse, incremental deliverables, and dynamic UI progress."""
import json
import os
import time
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from raven_app import config as app_config
from raven_app import project as lc_project
from raven_app import project_archive as pa
from raven_app import workflow
from raven_app.dense_fusion import write_ply
from raven_app.gui import RavenMainWindow
from raven_app.i18n import set_language
from raven_app.project_validate import validate_project
from raven_app.stage_cache import inspect_project_artifacts
from raven_app.workflow_progress import parse_progress_line, plan_workflow_stages

APP = QApplication.instance() or QApplication([])


def _build_rich_workspace(root: Path) -> Path:
    """Create a realistic processed workspace containing duplicated media & stale caches."""
    (root / "deliverables").mkdir(parents=True)
    pts = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 1.0], [1.0, 2.0, 1.0]])
    rgb = np.full((4, 3), 160, np.uint8)
    write_ply(root / "deliverables" / "cloud_colorized.ply", pts, rgb)

    # Active SLAM + superseded SLAM
    for sname in ("slam_raw_old", "slam_refined_active"):
        (root / sname / "pcd").mkdir(parents=True)
        (root / sname / "result").mkdir(parents=True)
        (root / sname / "pcd" / "all_raw_points.pcd").write_bytes(b"POINTS 4\nDATA binary\n1234")
        (root / sname / "result" / "traj.txt").write_text("100.0 0 0 0 0 0 0 1\n102.0 1 0 0 0 0 0 1\n")
    (root / "active_slam.json").write_text(json.dumps({"relative_directory": "slam_refined_active"}))

    # Raw images + photo_alignment aligned images + sfm_masks + colmap_3dgs
    for sub, color in (("images/cam0", 100), ("photo_alignment/images/cam0", 220), ("colmap_3dgs/images/cam0", 220)):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        for i in range(1, 3):
            cv2.imwrite(str(d / f"frame_{i:06d}.jpg"), np.full((64, 64, 3), color, np.uint8))
    (root / "images" / "frames.json").write_text(
        json.dumps({"timestamps": {"cam0/frame_000001.jpg": 0.5, "cam0/frame_000002.jpg": 1.0}})
    )
    (root / "photo_alignment" / "alignment.json").write_text(json.dumps({"version": 1, "report": {"held_out_px": 0.6}}))

    for msub in ("masks/cam0", "photo_alignment/masks/cam0", "sfm_masks/cam0", "colmap_3dgs/masks/cam0"):
        d = root / msub
        d.mkdir(parents=True, exist_ok=True)
        for i in range(1, 3):
            cv2.imwrite(str(d / f"frame_{i:06d}.jpg.png"), np.full((64, 64), 255, np.uint8))
    (root / "masks" / "manifest.json").write_text(json.dumps({"schema": 1, "inference": {"backend": "tensorrt"}}))

    # Stale cache directories that must NOT enter the .lc360 archive
    (root / "sparse.previous_20261204").mkdir()
    (root / "sparse.previous_20261204" / "stale.bin").write_bytes(b"stale")
    (root / "features").mkdir()
    (root / "features" / "huge.bin").write_bytes(b"features")

    # COLMAP sparse
    sparse = root / "colmap_3dgs" / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text(
        "1 THIN_PRISM_FISHEYE 64 64 20 20 32 32 0 0 0 0 0 0 0 0\n", encoding="utf-8"
    )
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 cam0/frame_000001.jpg\n\n"
        "2 1 0 0 0 -0.5 0 0 1 cam0/frame_000002.jpg\n\n",
        encoding="utf-8",
    )
    (sparse / "points3D.txt").write_text("# empty\n", encoding="utf-8")
    write_ply(root / "colmap_3dgs" / "points3D.ply", pts, rgb)

    lc_project.write_project(root, dt_sync=0.25, scanner="raven", app_version="0.5.0")
    return root


def test_single_file_lc360_archive_deduplicates_media_and_validates(tmp_path, monkeypatch):
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "cache"))
    ws = _build_rich_workspace(tmp_path / "run_ws")
    archive = pa.pack_lc360_archive(ws, tmp_path / "RiverMall.lc360", log=lambda *_: None)

    assert archive.is_file()
    assert pa.is_lc360_archive(archive)
    report = validate_project(archive)
    assert report.ok and report.level == 2

    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        # Single canonical image & mask trees — no duplicates or transient caches!
        img_entries = [n for n in names if n.endswith(".jpg")]
        assert sorted(img_entries) == ["images/cam0/frame_000001.jpg", "images/cam0/frame_000002.jpg"]
        assert not any(n.startswith(("photo_alignment/", "sfm_masks/", "colmap_3dgs/", "features/", "sparse.previous")) for n in names)
        assert not any("slam_raw_old" in n for n in names)
        assert "slam/pcd/all_raw_points.pcd" in names
        assert "images/frames.json" in names
        assert "cameras/poses.json" in names
        assert "cameras/colmap_sparse/images.txt" in names
        assert "cameras/colmap_sparse/points3D.txt" in names

        # Verify aligned image pixels (220) were chosen over raw (100)
        img_buf = np.frombuffer(zf.read("images/cam0/frame_000001.jpg"), np.uint8)
        decoded = cv2.imdecode(img_buf, cv2.IMREAD_COLOR)
        assert float(decoded.mean()) > 180.0

        # Verify smart compression: JPEGs/thumbnail stored uncompressed, PLYs & JSON deflated
        assert zf.getinfo("images/cam0/frame_000001.jpg").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("cloud/cloud_colorized.ply").compress_type == zipfile.ZIP_DEFLATED
        assert zf.getinfo("project.json").compress_type == zipfile.ZIP_DEFLATED
        assert "thumbnail.png" in names
        assert zf.getinfo("thumbnail.png").compress_type == zipfile.ZIP_STORED

    # Read embedded thumbnail without unpacking
    thumb = pa.read_lc360_thumbnail(archive)
    assert thumb is not None and thumb.startswith(b"\x89PNG")

    # Inspect archive without extracting
    info = pa.inspect_lc360_archive(archive)
    assert info["artifacts"]["has_thumbnail"]
    assert info["artifacts"]["has_colored_ply"]
    assert info["artifacts"]["has_colmap"]
    assert info["artifacts"]["has_frames"]
    assert info["artifacts"]["image_count"] == 2
    assert not info["artifacts"]["has_dense_cloud"]
    assert info["artifacts"]["can_run_incremental_deliverables"]

    # Open into managed cache workspace & verify second call reuses instantaneously
    unpacked = pa.open_lc360_workspace(archive)
    assert pa.is_workspace_synced_to_archive(unpacked, archive)
    assert (unpacked / "deliverables" / "cloud_colorized.ply").is_file()
    assert (unpacked / "colmap_3dgs" / "images" / "cam0" / "frame_000001.jpg").is_file()
    marker_mtime = (unpacked / pa.ARCHIVE_SYNC_MARKER).stat().st_mtime_ns
    unpacked_again = pa.open_lc360_workspace(archive)
    assert unpacked_again == unpacked
    assert (unpacked_again / pa.ARCHIVE_SYNC_MARKER).stat().st_mtime_ns == marker_mtime

    # write_archive_sync_marker creates a missing workspace directory safely
    fresh_ws = tmp_path / "brand_new_ws_dir"
    assert not pa.is_workspace_synced_to_archive(fresh_ws, archive)
    pa.write_archive_sync_marker(fresh_ws, archive)
    assert pa.is_workspace_synced_to_archive(fresh_ws, archive)

    # Export formats directly from the single-file .lc360 archive
    exp = lc_project.export_from_project(archive, ["ply", "pcd", "colmap", "trajectory"], dest=tmp_path / "exp", log=lambda *_: None)
    assert Path(exp["ply"][0]).is_file()
    assert Path(exp["pcd"][0]).is_file()
    assert (Path(exp["colmap"][0]) / "sparse" / "0" / "images.txt").is_file()
    assert len(exp["trajectory"]) == 2


def test_lc360_archive_validation_edge_cases(tmp_path):
    # Corrupt / non-zip file
    bad = tmp_path / "corrupt.lc360"
    bad.write_bytes(b"not a zip file")
    assert not pa.is_lc360_archive(bad)
    assert validate_project(bad).codes() == {"E_JSON"}

    # Empty pre-run project archive
    empty = pa.create_empty_lc360_archive(tmp_path / "Empty.lc360", {"fps": 1.5})
    assert empty.is_file() and pa.is_lc360_archive(empty)
    assert lc_project.load_workspace_state(empty)["fps"] == 1.5

    # Archive with path-traversal asset in project.json fails with E_PATH_ESCAPE
    evil = tmp_path / "evil.lc360"
    evil_manifest = {
        "schema": "lc360-project", "version": "1.1",
        "created_by": {"app": "t", "version": "1"},
        "units": "m", "frame": {"name": "w", "up": "+Z"},
        "assets": {"cloud": "../outside.ply"},
    }
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("project.json", json.dumps(evil_manifest))
    assert "E_PATH_ESCAPE" in validate_project(evil).codes()

    # Archive with missing asset fails with E_MISSING_ASSET
    missing = tmp_path / "missing.lc360"
    missing_manifest = {
        "schema": "lc360-project", "version": "1.1",
        "created_by": {"app": "t", "version": "1"},
        "units": "m", "frame": {"name": "w", "up": "+Z"},
        "assets": {"cloud": "cloud/does_not_exist.ply"},
    }
    with zipfile.ZipFile(missing, "w") as zf:
        zf.writestr("project.json", json.dumps(missing_manifest))
    assert "E_MISSING_ASSET" in validate_project(missing).codes()


def test_day1_ply_3dgs_then_day2_dense_mesh_reuses_all_stages_even_without_raw_inputs(tmp_path, monkeypatch):
    """Exact user scenario: Day 1 builds PLY + 3DGS into .lc360; Day 2 adds Dense + Textured Mesh + Draco GLB."""
    from tests.test_sample_rig_workflow import _dataset, _install_sample_calibration
    import scripts.pipeline_auto_calibrator_and_colorizer as pac
    import raven_app.openmvs_dense as od
    import raven_app.glb_optimize as glb_opt

    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    output, bag, video = _dataset(tmp_path / "raw_session", monkeypatch)
    _install_sample_calibration(monkeypatch, {}, [])

    # Ensure valid SLAM trajectory, PCD, frames & frames.json exist for real COLMAP export
    (output / "slam_out" / "result" / "Raven_3DMakerPro_Scan.txt").write_text(
        "100.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "101.0 0.5 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "102.0 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n",
        encoding="utf-8",
    )
    timestamps = {}
    for cam in ("cam0", "cam1"):
        cam_dir = output / "images" / cam
        cam_dir.mkdir(parents=True, exist_ok=True)
        for idx, ts in ((1, 0.5), (2, 1.0)):
            fname = f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(cam_dir / fname), np.full((64, 64, 3), 128, np.uint8))
            timestamps[f"{cam}/{fname}"] = ts
    (output / "images" / "frames.json").write_text(
        json.dumps({"timestamps": timestamps}), encoding="utf-8"
    )

    calls = {"sync": 0, "colorize": 0, "colmap": 0, "openmvs": 0, "glb_opt": 0}
    orig_sync = workflow.auto_sync_imu_gyro
    orig_colmap = workflow.export_colmap_3dgs

    def spy_sync(*a, **k):
        calls["sync"] += 1
        return orig_sync(*a, **k)

    def fake_colorize(dataset, calib_path, **kwargs):
        calls["colorize"] += 1
        deliv = Path(dataset) / "deliverables"
        deliv.mkdir(exist_ok=True)
        write_ply(
            deliv / "cloud_colorized.ply",
            np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 1.0]]),
            np.full((3, 3), 150, np.uint8),
        )

    def spy_colmap(*a, **k):
        calls["colmap"] += 1
        return orig_colmap(*a, **k)

    def fake_openmvs(colmap_dir, binary, *, quality="balanced", mesh=None, optimize_glb=False, **kwargs):
        calls["openmvs"] += 1
        out = Path(colmap_dir) / "dense_openmvs"
        out.mkdir(parents=True, exist_ok=True)
        pts = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        rgb = np.full((3, 3), 180, np.uint8)
        write_ply(out / "dense_photo.ply", pts, rgb)
        write_ply(out / "dense_fused.ply", pts, rgb)
        rep = {"quality": quality, "mode": "fused"}
        if mesh:
            (out / "mesh.ply").write_bytes(b"ply\n")
            (out / f"mesh_textured.{mesh}").write_bytes(b"glTF-binary-content")
            rep["mesh"] = {"faces": 12, "area_m2": 2.0, "optimized": bool(optimize_glb)}
        (out / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    def fake_glb_opt(path, **kwargs):
        calls["glb_opt"] += 1
        Path(path).write_bytes(b"glTF-draco-optimized")
        return {"optimized": True}

    monkeypatch.setattr(workflow, "auto_sync_imu_gyro", spy_sync)
    monkeypatch.setattr(pac, "colorize_via_direct_rigid", fake_colorize)
    monkeypatch.setattr(workflow, "export_colmap_3dgs", spy_colmap)
    monkeypatch.setattr(od, "densify_openmvs", fake_openmvs)
    monkeypatch.setattr(glb_opt, "optimize_glb", fake_glb_opt)

    project_file = tmp_path / "RiverMall.lc360"
    ext_deliv = tmp_path / "RiverMall_deliverables"

    # DAY 1: Only PLY + 3DGS dataset -> final outputs go OUTSIDE .lc360 in RiverMall_deliverables/
    rc1 = workflow.execute_unified_workflow(
        bag, video, output,
        project_file=project_file,
        method="direct", lio=False, recalibrate=False,
        export_ply=True, export_pcd=False, export_colmap=True,
        densify="off",
        scanner="raven",
    )
    assert rc1 == 0
    assert project_file.is_file() and pa.is_lc360_archive(project_file)
    assert calls == {"sync": 1, "colorize": 1, "colmap": 1, "openmvs": 0, "glb_opt": 0}
    assert not list(output.glob("colmap_3dgs.previous-*"))
    assert (ext_deliv / "cloud_colorized.ply").is_file()
    assert (ext_deliv / "colmap_3dgs" / "sparse" / "0" / "images.txt").is_file()
    with zipfile.ZipFile(project_file, "r") as zf:
        z1 = set(zf.namelist())
        assert not any(n.startswith(("mesh/", "georef/")) for n in z1)
        assert not any(n.startswith("cloud/") and n.endswith(".pcd") for n in z1)

    # DAY 2A (with raw inputs still present): Add Dense + Unoptimized GLB Mesh -> ZERO upstream re-runs!
    rc2 = workflow.execute_unified_workflow(
        bag, video, output,
        project_file=project_file,
        method="direct", lio=False, recalibrate=False,
        export_ply=True, export_pcd=False, export_colmap=True,
        densify="openmvs", dense_quality="balanced", dense_mesh="glb", optimize_glb=False,
        scanner="raven",
    )
    assert rc2 == 0
    assert calls == {"sync": 1, "colorize": 1, "colmap": 1, "openmvs": 1, "glb_opt": 0}
    art2 = pa.inspect_lc360_archive(project_file)["artifacts"]
    assert art2["has_dense_cloud"] and art2["has_textured_mesh"] and not art2["has_optimized_glb"]
    assert (ext_deliv / "dense" / "dense_fused.ply").is_file()
    assert (ext_deliv / "mesh" / "mesh_textured.glb").is_file()
    with zipfile.ZipFile(project_file, "r") as zf:
        z2 = set(zf.namelist())
        assert "cloud/dense_fused.ply" in z2
        assert "cloud/dense_photo.ply" not in z2  # no redundant duplicate dense cloud
        assert not any(n.startswith("mesh/") for n in z2)  # final mesh stays external!

    # DAY 2B: Turn on ONLY Optimize GLB -> OpenMVS is NOT re-run, ONLY glb_optimize runs!
    rc3 = workflow.execute_unified_workflow(
        bag, video, output,
        project_file=project_file,
        method="direct", lio=False, recalibrate=False,
        export_ply=True, export_pcd=False, export_colmap=False,
        densify="openmvs", dense_quality="balanced", dense_mesh="glb", optimize_glb=True,
        scanner="raven",
    )
    assert rc3 == 0
    assert calls == {"sync": 1, "colorize": 1, "colmap": 1, "openmvs": 1, "glb_opt": 1}
    assert pa.inspect_lc360_archive(project_file)["artifacts"]["has_optimized_glb"]
    assert (ext_deliv / "mesh" / "mesh_textured.glb").read_bytes() == b"glTF-draco-optimized"

    # DAY 2C: Delete raw bag, raw video, and workspace folder -> open ONLY the .lc360 file and build High Dense + PCD!
    import shutil
    shutil.rmtree(tmp_path / "raw_session")
    pa.clean_workspace_cache()
    assert not bag.exists() and not video.exists()

    rc4 = workflow.execute_unified_workflow(
        None, None, None,
        project_file=project_file,
        export_ply=False, export_pcd=True, export_colmap=False,
        densify="openmvs", dense_quality="high", dense_mesh="glb", optimize_glb=True,
    )
    assert rc4 == 0
    assert calls["sync"] == 1 and calls["colorize"] == 1 and calls["openmvs"] == 2
    art4 = pa.inspect_lc360_archive(project_file)["artifacts"]
    assert art4["has_colored_pcd"] and art4["has_dense_cloud"] and art4["dense_quality"] == "high"
    assert (ext_deliv / "cloud_colorized.pcd").is_file()
    assert validate_project(project_file).ok
    with zipfile.ZipFile(project_file, "r") as zf:
        z4 = set(zf.namelist())
        assert not any(n.startswith("cloud/") and n.endswith(".pcd") for n in z4)
        assert not any(n.startswith("mesh/") for n in z4)

    # Extract dense_ply and textured_mesh via export_from_project (resolves external mesh seamlessly)
    exp = lc_project.export_from_project(project_file, ["dense_ply", "textured_mesh"], dest=tmp_path / "day2_out", log=lambda *_: None)
    assert Path(exp["dense_ply"][0]).is_file()
    assert Path(exp["textured_mesh"][0]).name == "mesh_textured.glb"


def test_colorize_cache_invalidates_on_rebuild_or_parameter_change(tmp_path, monkeypatch):
    from tests.test_sample_rig_workflow import _dataset, _install_sample_calibration
    import scripts.pipeline_auto_calibrator_and_colorizer as pac

    output, bag, video = _dataset(tmp_path / "inv_session", monkeypatch)
    _install_sample_calibration(monkeypatch, {}, [])
    (output / "slam_out" / "result" / "Raven_3DMakerPro_Scan.txt").write_text(
        "100.0 0 0 0 0 0 0 1\n102.0 1 0 0 0 0 0 1\n", encoding="utf-8"
    )
    color_calls = []

    def fake_colorize(dataset, calib_path, **kwargs):
        color_calls.append(kwargs.get("time_window"))
        deliv = Path(dataset) / "deliverables"
        deliv.mkdir(exist_ok=True)
        write_ply(deliv / "cloud_colorized.ply", np.array([[0.0, 1.0, 0.0]]), np.array([[100, 100, 100]], np.uint8))

    monkeypatch.setattr(pac, "colorize_via_direct_rigid", fake_colorize)

    kwargs = dict(
        method="direct", lio=False, recalibrate=False,
        export_ply=True, export_pcd=False, export_colmap=False,
        rig_refine="none", time_window=6.0,
    )
    assert workflow.execute_unified_workflow(bag, video, output, **kwargs) == 0
    assert len(color_calls) == 1
    # Identical second run reuses cached colorization
    assert workflow.execute_unified_workflow(bag, video, output, **kwargs) == 0
    assert len(color_calls) == 1
    # Changing a colorization parameter invalidates the cache and re-runs colorization
    assert workflow.execute_unified_workflow(bag, video, output, **{**kwargs, "time_window": 3.0}) == 0
    assert len(color_calls) == 2
    # Explicit rebuild=('colorize',) forces re-run even with unchanged parameters
    assert workflow.execute_unified_workflow(bag, video, output, **{**kwargs, "time_window": 3.0, "rebuild": ("colorize",)}) == 0
    assert len(color_calls) == 3


def test_gui_new_save_reopen_single_file_lc360(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    proj_file = tmp_path / "FreshSurvey.lc360"
    win = RavenMainWindow()
    try:
        created = win.new_project(proj_file)
        assert created == proj_file.resolve()
        assert proj_file.is_file() and pa.is_lc360_archive(proj_file)
        assert win.current_project_file == proj_file.resolve()
        assert "FreshSurvey.lc360" in win.windowTitle()

        win.workflow_view.fps_spin.setValue(1.25)
        win.workflow_view.seed_percent_spin.setValue(60)
        saved = win.save_project()
        assert saved == proj_file.resolve()

        win.close_project()
        assert win.current_project_file is None
        assert win.workflow_view.fps_spin.value() == 2.0

        reopened = win.open_project(proj_file)
        assert reopened == proj_file.resolve()
        assert win.workflow_view.fps_spin.value() == 1.25
        assert win.workflow_view.seed_percent_spin.value() == 60
        assert app_config.get_recent_projects()[0] == str(proj_file.resolve())
    finally:
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_dynamic_workflow_progress_plan_and_ui_updates(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    # Verify dynamic protocol line parsing
    plan_ev = parse_progress_line('[WORKFLOW_PLAN] {"stages": [{"id": "colorize", "label": "Colorize", "status": "cached"}, {"id": "dense_openmvs", "label": "Dense", "status": "pending"}]}')
    assert plan_ev["kind"] == "plan" and len(plan_ev["stages"]) == 2
    assert parse_progress_line("[STEP_START] dense_openmvs | Dense photogrammetry") == {
        "kind": "step_start", "id": "dense_openmvs", "label": "Dense photogrammetry"
    }
    assert parse_progress_line("[STEP_CACHED] colorize | Point-cloud colorization | Reusing cloud.ply")["kind"] == "step_cached"
    assert parse_progress_line("[STEP_PROGRESS] dense_openmvs | 55.0 | pass 1/2")["fraction"] == pytest.approx(0.55)
    assert parse_progress_line("[STEP_DONE] dense_openmvs | complete")["kind"] == "step_done"

    ws = _build_rich_workspace(tmp_path / "proj_ws")
    archive = pa.pack_lc360_archive(ws, tmp_path / "DynamicUI.lc360", log=lambda *_: None)

    # Plan for Day-2 Dense + Mesh on this archive marks upstream stages cached & only dense/mesh/save pending
    stages = plan_workflow_stages(
        ws, None, None,
        use_masks=True, export_ply=True, export_colmap=True,
        densify="openmvs", dense_quality="balanced", dense_mesh="glb", optimize_glb=True,
        project_file=archive,
    )
    by_id = {s["id"]: s["status"] for s in stages}
    assert by_id["frames"] == "cached"
    assert by_id["slam"] == "cached"
    assert by_id["colorize"] == "cached"
    assert by_id["colmap_3dgs"] == "cached"
    assert by_id["dense_openmvs"] == "pending"
    assert by_id["mesh_openmvs"] == "pending"
    assert by_id["optimize_glb"] == "pending"

    # GUI dynamic steps test
    fake_openmvs = tmp_path / "openmvs"
    fake_openmvs.mkdir()
    for exe in ("DensifyPointCloud.exe", "ReconstructMesh.exe", "TextureMesh.exe",
                "DensifyPointCloud", "ReconstructMesh", "TextureMesh"):
        (fake_openmvs / exe).write_bytes(b"exe")
    monkeypatch.setattr("raven_app.views.unified_workflow_view.get_openmvs_bin", lambda: fake_openmvs / ("DensifyPointCloud.exe" if os.name == "nt" else "DensifyPointCloud"))
    monkeypatch.setattr("raven_app.views.unified_workflow_view.has_programs", lambda _p: True)

    set_language("en")
    win = RavenMainWindow()
    try:
        win.resize(1200, 820)
        win.show()
        win.open_project(archive)
        APP.processEvents()
        wf = win.workflow_view
        assert wf.active_project_file == archive.resolve()
        assert wf.project_banner_label.isVisible()
        assert wf.badge_ply.isVisible()
        assert wf.badge_colmap.isVisible()
        assert not wf.badge_dense.isVisible()

        # Dense photogrammetry can be checked independently even when 3DGS is unchecked!
        wf.chk_colmap.setChecked(False)
        assert wf.chk_dense.isEnabled()
        wf.chk_dense.setChecked(True)
        wf.chk_dense_mesh.setChecked(True)
        wf.chk_dense_mesh_opt.setChecked(True)
        APP.processEvents()

        # Cached stages are summarized cleanly; ONLY pending steps appear as rows!
        assert wf.cached_stages_label.isVisible()
        assert "dense_openmvs" in wf._dynamic_stage_widgets
        assert "mesh_openmvs" in wf._dynamic_stage_widgets
        assert "optimize_glb" in wf._dynamic_stage_widgets
        assert "colorize" not in wf._dynamic_stage_widgets

        # Simulate live dynamic progress updates (step 1/4, OpenMVS depth maps, step done)
        wf._workflow_started_at = time.monotonic()
        wf._update_workflow_progress_from_line("[STEP_START] dense_openmvs | Dense photogrammetry (OpenMVS · balanced)")
        wf._update_workflow_progress_from_line("[OpenMVS] Densify depth maps (pass 1/2): 50/100")
        assert wf._dynamic_stage_widgets["dense_openmvs"]["bar"].value() > 0
        assert "(1/" in wf.current_step_label.text()
        assert "/7" not in wf.current_step_label.text()
        wf._update_workflow_progress_from_line("[STEP_DONE] dense_openmvs | balanced ready")
        assert wf._dynamic_stage_widgets["dense_openmvs"]["bar"].value() == 100

        # Test pt-BR retranslation doesn't crash and translates dynamic labels
        set_language("pt-BR")
        APP.processEvents()
        assert "Reaproveitado" in wf.cached_stages_label.text()
    finally:
        set_language("en")
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_day2_unpack_with_raw_inputs_reuses_lio_slam_masks_colorize_and_mesh_from_dense(tmp_path, monkeypatch):
    """Real Day-2 scenario: clear workspace cache, unpack .lc360 WITH raw bag/insv still on disk.

    Verifies:
    1. LIO SLAM (unpacked into slam_cached/), sync, RF-DETR masks (despite new mtime_ns),
       colorize, and COLMAP/3DGS all hit cache with ZERO re-runs.
    2. Day-2A builds Dense Cloud ONLY (densify_openmvs).
    3. Day-2B requests Textured Mesh (GLB) -> reuses dense_fused.ply via mesh_from_dense_cloud
       without re-running densify_openmvs (DensifyPointCloud)!
    """
    from tests.test_sample_rig_workflow import _dataset, _install_sample_calibration
    import scripts.pipeline_auto_calibrator_and_colorizer as pac
    import raven_app.openmvs_dense as od
    import raven_app.person_masks as pm

    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    output, bag, video = _dataset(tmp_path / "raw_session", monkeypatch)
    _install_sample_calibration(monkeypatch, {}, [])

    timestamps = {}
    for cam in ("cam0", "cam1"):
        cam_dir = output / "images" / cam
        cam_dir.mkdir(parents=True, exist_ok=True)
        for idx, ts in ((1, 0.5), (2, 1.0)):
            fname = f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(cam_dir / fname), np.full((64, 64, 3), 128, np.uint8))
            timestamps[f"{cam}/{fname}"] = ts
    (output / "images" / "frames.json").write_text(
        json.dumps({"timestamps": timestamps}), encoding="utf-8"
    )

    calls = {"frames": 0, "slam": 0, "sync": 0, "masks": 0, "colorize": 0, "colmap": 0, "dense": 0, "mesh_only": 0}
    orig_sync = workflow.auto_sync_imu_gyro
    orig_colmap = workflow.export_colmap_3dgs

    def fake_extract(insv_p, out_dir, fps=2.0, **kwargs):
        out_p = Path(out_dir)
        fm = out_p / "images" / "frames.json"
        if fm.is_file() and (out_p / "images" / "cam0" / "frame_000001.jpg").is_file():
            return True
        calls["frames"] += 1
        ts_map = {}
        for cam in ("cam0", "cam1"):
            cam_dir = out_p / "images" / cam
            cam_dir.mkdir(parents=True, exist_ok=True)
            for idx, ts in ((1, 0.5), (2, 1.0)):
                fname = f"frame_{idx:06d}.jpg"
                cv2.imwrite(str(cam_dir / fname), np.full((64, 64, 3), 128, np.uint8))
                ts_map[f"{cam}/{fname}"] = ts
        fm.write_text(json.dumps({"timestamps": ts_map}), encoding="utf-8")
        return True

    monkeypatch.setattr(workflow, "extract_insv_frames", fake_extract)

    # Fake native SLAM engine that writes valid pcd + trajectory + scan_ranges
    fake_eng = tmp_path / "fake_fastlivo2.exe"
    fake_eng.write_bytes(b"fake-engine")
    monkeypatch.setattr(workflow, "engine", lambda: fake_eng)
    monkeypatch.setattr(workflow, "level_slam_output", lambda *a, **k: {"status": "skipped_test"})

    class _FakeProc:
        def __init__(self, cmd, **kwargs):
            calls["slam"] += 1
            out_idx = cmd.index("--output") + 1
            sdir = Path(cmd[out_idx])
            (sdir / "pcd").mkdir(parents=True, exist_ok=True)
            (sdir / "result").mkdir(parents=True, exist_ok=True)
            (sdir / "pcd" / "all_raw_points.pcd").write_bytes(b"POINTS 3\nDATA binary\n123456")
            (sdir / "result" / "Raven_3DMakerPro_Scan.txt").write_text(
                "100.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
                "101.0 0.5 0.0 0.0 0.0 0.0 0.0 1.0\n"
                "102.0 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n",
                encoding="utf-8",
            )
            self.stdin = mock.MagicMock()
            self.stdout = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return 0

    monkeypatch.setattr(workflow.subprocess, "Popen", lambda cmd, **kw: _FakeProc(cmd, **kw))
    monkeypatch.setattr(workflow, "export_bags", lambda *a, **k: None)
    monkeypatch.setattr("raven_app.bag_io.inspect_bags", lambda *a, **k: {"connections": []})
    monkeypatch.setattr("raven_app.bag_io.imu_motion_at_start", lambda *a, **k: {})

    def spy_sync(*a, **k):
        calls["sync"] += 1
        return orig_sync(*a, **k)

    def fake_masks(dataset, **kwargs):
        calls["masks"] += 1
        mdir = Path(dataset) / "masks"
        for cam in ("cam0", "cam1"):
            (mdir / cam).mkdir(parents=True, exist_ok=True)
            for idx in (1, 2):
                cv2.imwrite(str(mdir / cam / f"frame_{idx:06d}.jpg.png"), np.full((64, 64), 255, np.uint8))
        (mdir / "manifest.json").write_text(json.dumps({"schema": 4, "inference": {"version": 1}}), encoding="utf-8")
        return mdir

    def fake_colorize(dataset, calib_path, **kwargs):
        calls["colorize"] += 1
        deliv = Path(dataset) / "deliverables"
        deliv.mkdir(exist_ok=True)
        write_ply(
            deliv / "cloud_colorized.ply",
            np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 1.0]]),
            np.full((3, 3), 150, np.uint8),
        )

    def spy_colmap(*a, **k):
        calls["colmap"] += 1
        return orig_colmap(*a, **k)

    def fake_dense(colmap_dir, binary, *, quality="balanced", mesh=None, optimize_glb=False, **kwargs):
        calls["dense"] += 1
        out = Path(colmap_dir) / "dense_openmvs"
        out.mkdir(parents=True, exist_ok=True)
        pts = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        rgb = np.full((3, 3), 180, np.uint8)
        write_ply(out / "dense_photo.ply", pts, rgb)
        write_ply(out / "dense_fused.ply", pts, rgb)
        rep = {"quality": quality, "mode": "fused"}
        (out / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    def fake_mesh_only(colmap_dir, binary, *, quality="balanced", mesh="glb", optimize_glb=False, **kwargs):
        calls["mesh_only"] += 1
        out = Path(colmap_dir) / "dense_openmvs"
        (out / "mesh.ply").write_bytes(b"ply\n")
        (out / f"mesh_textured.{mesh}").write_bytes(b"glTF-mesh-from-cached-dense")
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        rep["reused_dense_cloud"] = True
        rep["mesh"] = {"faces": 24, "area_m2": 3.0, "optimized": bool(optimize_glb)}
        (out / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    monkeypatch.setattr(workflow, "auto_sync_imu_gyro", spy_sync)
    monkeypatch.setattr(pm, "generate_person_masks", fake_masks)
    monkeypatch.setattr(pac, "colorize_via_direct_rigid", fake_colorize)
    monkeypatch.setattr(workflow, "export_colmap_3dgs", spy_colmap)
    monkeypatch.setattr(od, "densify_openmvs", fake_dense)
    monkeypatch.setattr(od, "mesh_from_dense_cloud", fake_mesh_only)

    project_file = tmp_path / "RiverMall_LIO.lc360"

    # DAY 1: LIO SLAM + Masks + PLY + 3DGS into .lc360 (no Dense/Mesh yet)
    rc1 = workflow.execute_unified_workflow(
        bag, video, None,
        project_file=project_file,
        method="direct", lio=True, recalibrate=False, revisit_refinement=False,
        rig_refine="none",
        mask_persons=True, mask_backend="vulkan",
        export_ply=True, export_pcd=False, export_colmap=True,
        densify="off", scanner="raven",
    )
    assert rc1 == 0
    assert calls == {"frames": 1, "slam": 1, "sync": 1, "masks": 1, "colorize": 1, "colmap": 1, "dense": 0, "mesh_only": 0}

    # Wipe the workspace cache so Day 2A MUST unpack fresh from .lc360 (slam_cached/, new mtimes!)
    pa.clean_workspace_cache()

    # DAY 2A: Raw bag & video STILL exist; add Dense Cloud ONLY -> ZERO upstream re-runs!
    rc2 = workflow.execute_unified_workflow(
        bag, video, None,
        project_file=project_file,
        method="direct", lio=True, recalibrate=False, revisit_refinement=False,
        rig_refine="none",
        mask_persons=True, mask_backend="vulkan",
        export_ply=True, export_pcd=False, export_colmap=True,
        densify="openmvs", dense_quality="balanced", dense_mesh=None,
        scanner="raven",
    )
    assert rc2 == 0
    assert calls == {"frames": 1, "slam": 1, "sync": 1, "masks": 1, "colorize": 1, "colmap": 1, "dense": 1, "mesh_only": 0}

    # Wipe cache again so Day 2B unpacks fresh from updated .lc360
    pa.clean_workspace_cache()

    # DAY 2B: Add Textured Mesh (GLB) -> reuses dense_fused.ply via mesh_from_dense_cloud, NEVER re-runs dense!
    rc3 = workflow.execute_unified_workflow(
        bag, video, None,
        project_file=project_file,
        method="direct", lio=True, recalibrate=False, revisit_refinement=False,
        rig_refine="none",
        mask_persons=True, mask_backend="vulkan",
        export_ply=True, export_pcd=False, export_colmap=True,
        densify="openmvs", dense_quality="balanced", dense_mesh="glb", optimize_glb=True,
        scanner="raven",
    )
    assert rc3 == 0
    assert calls == {"frames": 1, "slam": 1, "sync": 1, "masks": 1, "colorize": 1, "colmap": 1, "dense": 1, "mesh_only": 1}
    art = pa.inspect_lc360_archive(project_file)["artifacts"]
    assert art["has_dense_cloud"] and art["has_textured_mesh"] and art["has_optimized_glb"]


def test_archive_preserves_gps_georef_dynamic_filter_colmap_report_and_dt_sync(tmp_path, monkeypatch):
    """Verify full archive asset completeness + photo_alignment canonical reuse + GUI save preserves dt_sync."""
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    ws = _build_rich_workspace(tmp_path / "full_ws")
    # Add GPS, LAZ georef, dynamic_filter, points3D.bin, colmap_export_report.json, mask_settings.json
    (ws / "deliverables" / "gps").mkdir(parents=True, exist_ok=True)
    (ws / "deliverables" / "gps" / "track.gpx").write_text("<gpx/>", encoding="utf-8")
    (ws / "deliverables" / "cloud_georef.laz").write_bytes(b"LAZ-DATA")
    (ws / "dynamic_filter").mkdir(exist_ok=True)
    (ws / "dynamic_filter" / "report.json").write_text(json.dumps({"removed": 42}), encoding="utf-8")
    (ws / "colmap_3dgs" / "sparse" / "0" / "points3D.bin").write_bytes(b"\x00" * 8)
    (ws / "colmap_3dgs" / "colmap_export_report.json").write_text(
        json.dumps({"pose_source": "aligned", "photo_alignment": {"held_out_px": 0.6}}), encoding="utf-8"
    )
    (ws / "mask_settings.json").write_text(json.dumps({"rectangles": {}}), encoding="utf-8")
    # Write a real-structured photo_alignment/alignment.json
    (ws / "photo_alignment" / "alignment.json").write_text(
        json.dumps({
            "version": 1, "signature": "orig-sig", "masks": True,
            "report": {"held_out_px": 0.55},
            "cameras": {"cam0": ["THIN_PRISM_FISHEYE", 64, 64, [20, 20, 32, 32, 0, 0, 0, 0, 0, 0, 0, 0]]},
            "poses": {
                "cam0/frame_000001.jpg": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]],
                "cam0/frame_000002.jpg": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.5, 0, 0]],
            },
        }),
        encoding="utf-8",
    )

    # Default pack keeps reusable GPS/dynamic_filter/COLMAP/thumbnail and excludes redundant LAZ/PCD/mesh bakes
    archive = pa.pack_lc360_archive(ws, tmp_path / "Complete.lc360", log=lambda *_: None)
    with zipfile.ZipFile(archive, "r") as zf:
        znames = set(zf.namelist())
        assert "cameras/colmap_sparse/points3D.bin" in znames
        assert "cameras/colmap_sparse/points3D.txt" not in znames
        assert "thumbnail.png" in znames
        assert "georef/cloud_georef.laz" not in znames
    info = pa.inspect_lc360_archive(archive)
    assert info["artifacts"]["has_gps"]

    # Legacy opt-in pack preserves deliverable bakes too
    archive_full = pa.pack_lc360_archive(
        ws, tmp_path / "CompleteWithBakes.lc360", include_deliverable_bakes=True, include_mesh=True, log=lambda *_: None
    )
    with zipfile.ZipFile(archive_full, "r") as zf:
        assert "georef/cloud_georef.laz" in set(zf.namelist())

    unpacked = pa.open_lc360_workspace(archive_full, force_refresh=True)
    assert (unpacked / "deliverables" / "gps" / "track.gpx").is_file()
    assert (unpacked / "deliverables" / "cloud_georef.laz").is_file()
    assert (unpacked / "dynamic_filter" / "report.json").is_file()
    assert (unpacked / "colmap_3dgs" / "sparse" / "0" / "points3D.bin").is_file()
    p3d_txt = unpacked / "colmap_3dgs" / "sparse" / "0" / "points3D.txt"
    p3d_txt_compat = unpacked / "colmap_3dgs" / "sparse" / "points3D.txt"
    assert p3d_txt.is_file() and p3d_txt_compat.is_file()
    assert p3d_txt.read_text(encoding="utf-8").startswith("# 3D point list")
    assert (unpacked / "colmap_3dgs" / "colmap_export_report.json").is_file()
    assert (unpacked / "mask_settings.json").is_file()

    # Verify photo_alignment._load reuses canonical unpacked images without recomputing!
    from raven_app.photo_alignment import _load as load_aligned
    loaded_aligned = load_aligned(unpacked / "photo_alignment", signature="completely-different-mtime-sig")
    assert loaded_aligned is not None
    assert len(loaded_aligned.poses) == 2

    # Verify GUI save_project preserves dt_sync_seconds (0.25) and _assign_default_project_for_bag sets .lc360!
    win = RavenMainWindow()
    try:
        win.open_project(archive)
        win.save_project()
        saved_manifest = json.loads((win.current_project_dir / "project.json").read_text(encoding="utf-8"))
        assert saved_manifest["dt_sync_seconds"] == pytest.approx(0.25)

        win.close_project()
        fake_bag = tmp_path / "LIDAR_20261205Survey.bag"
        fake_bag.write_bytes(b"bag")
        win.workflow_view._assign_default_project_for_bag(fake_bag)
        assert win.workflow_view.active_project_file == (tmp_path / "20261205Survey.lc360").resolve()
        assert win.current_project_file == (tmp_path / "20261205Survey.lc360").resolve()
    finally:
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_mesh_from_dense_cloud_reuses_dense_ply_without_densify_binary(tmp_path, monkeypatch):
    """Directly exercise openmvs_dense.mesh_from_dense_cloud on a cached dense_fused.ply."""
    import raven_app.openmvs_dense as od
    from raven_app import openmvs_mesh

    colmap_dir = tmp_path / "colmap_3dgs"
    sparse = colmap_dir / "sparse" / "0"
    sparse.mkdir(parents=True)
    img_dir = colmap_dir / "images" / "cam0"
    img_dir.mkdir(parents=True)
    for i in range(1, 4):
        cv2.imwrite(str(img_dir / f"frame_{i:06d}.jpg"), np.full((64, 64, 3), 140, np.uint8))

    (sparse / "cameras.txt").write_text(
        "1 THIN_PRISM_FISHEYE 64 64 20 20 32 32 0 0 0 0 0 0 0 0\n", encoding="utf-8"
    )
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 cam0/frame_000001.jpg\n\n"
        "2 1 0 0 0 -0.5 0 0 1 cam0/frame_000002.jpg\n\n"
        "3 1 0 0 0 -1.0 0 0 1 cam0/frame_000003.jpg\n\n",
        encoding="utf-8",
    )
    pts = np.array([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0], [1.0, 0.0, 2.0], [0.5, 0.5, 2.0]])
    rgb = np.full((4, 3), 170, np.uint8)
    write_ply(colmap_dir / "points3D.ply", pts, rgb)
    dense_dir = colmap_dir / "dense_openmvs"
    dense_dir.mkdir(parents=True)
    write_ply(dense_dir / "dense_fused.ply", pts, rgb)
    (dense_dir / "report.json").write_text(json.dumps({"quality": "draft", "mode": "fused", "photos": 3}), encoding="utf-8")

    fake_bin = tmp_path / "DensifyPointCloud.exe"
    fake_bin.write_bytes(b"bin")
    monkeypatch.setattr(od, "check_binary", lambda p, *a, **k: Path(p))
    monkeypatch.setattr(openmvs_mesh, "check_programs", lambda b, fmt="glb": (fake_bin, fake_bin))
    monkeypatch.setattr(od, "run_openmvs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("DensifyPointCloud must NOT run!")))

    mesh_calls = []

    def fake_build_mesh(binary, work, out, size, images, xyz, rgb_in, views, *, fmt="glb", optimize_glb=False, **kwargs):
        mesh_calls.append((len(xyz), fmt, bool(optimize_glb)))
        (Path(out) / "mesh.ply").write_bytes(b"ply\n")
        (Path(out) / f"mesh_textured.{fmt}").write_bytes(b"glTF")
        return {"faces": 10, "area_m2": 1.5, "optimized": bool(optimize_glb)}

    monkeypatch.setattr(openmvs_mesh, "build_mesh", fake_build_mesh)

    report = od.mesh_from_dense_cloud(
        colmap_dir, fake_bin, quality="draft", mesh="glb", optimize_glb=True, keep_work=False, log=lambda *_: None
    )
    assert mesh_calls == [(4, "glb", True)]
    assert report["reused_dense_cloud"] is True
    assert report["mesh"]["faces"] == 10
    assert report["mesh"]["optimized"] is True
    assert (dense_dir / "mesh_textured.glb").is_file()
    assert not (dense_dir / "work").exists()


def test_fast_metadata_only_save_noop_and_update(tmp_path, monkeypatch):
    """Verify Ctrl+S metadata-only updates skip no-ops and patch JSON without repacking media/clouds."""
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "cache"))
    ws = _build_rich_workspace(tmp_path / "meta_ws")
    archive = pa.pack_lc360_archive(ws, tmp_path / "MetaProject.lc360", workspace_state={"fps": 2.0}, log=lambda *_: None)
    unpacked = pa.open_lc360_workspace(archive)

    # Identical state -> no-op, archive mtime untouched
    mtime_before = archive.stat().st_mtime_ns
    _, changed_noop = pa.update_lc360_metadata(
        archive, workspace_state={"fps": 2.0, "output_dir": str(unpacked)}, workspace_dir=unpacked
    )
    assert not changed_noop
    assert archive.stat().st_mtime_ns == mtime_before

    # Changed state -> patches workspace.json & project.json metadata while preserving all binary assets
    _, changed_real = pa.update_lc360_metadata(
        archive,
        workspace_state={"fps": 1.25, "output_dir": str(unpacked)},
        manifest_updates={"dt_sync_seconds": 0.75},
        workspace_dir=unpacked,
    )
    assert changed_real
    assert pa.is_workspace_synced_to_archive(unpacked, archive)
    assert lc_project.load_workspace_state(archive)["fps"] == 1.25
    info = pa.inspect_lc360_archive(archive)
    assert info["manifest"]["dt_sync_seconds"] == pytest.approx(0.75)
    assert info["artifacts"]["has_colored_ply"] and info["artifacts"]["image_count"] == 2
    assert validate_project(archive).ok


def test_project_storage_stats_and_reduce_size(tmp_path, monkeypatch):
    """Verify LichtFeld-inspired storage breakdown, cleanup planning, and archive compaction."""
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "cache"))
    ws = _build_rich_workspace(tmp_path / "bloated_ws")
    # Add large repetitive PLY cloud + redundant PCD + georef + dense + mesh so compaction savings are real
    rng = np.random.default_rng(7)
    big_pts = np.zeros((25000, 3), dtype=np.float32)
    big_pts[:, 0] = np.arange(25000, dtype=np.float32) * 0.001
    big_rgb = np.full((25000, 3), 128, dtype=np.uint8)
    write_ply(ws / "deliverables" / "cloud_colorized.ply", big_pts, big_rgb)
    (ws / "deliverables" / "cloud_colorized.pcd").write_bytes(b"PCD_DATA" * 4000)
    (ws / "deliverables" / "cloud_georef.laz").write_bytes(b"LAZ_DATA" * 4000)
    dense_dir = ws / "colmap_3dgs" / "dense_openmvs"
    dense_dir.mkdir(parents=True, exist_ok=True)
    write_ply(dense_dir / "dense_fused.ply", big_pts[:5000], big_rgb[:5000])
    (dense_dir / "mesh.ply").write_bytes(b"MESH_PLY" * 3000)
    (dense_dir / "mesh_textured.glb").write_bytes(b"GLB_DATA" * 3000)
    (dense_dir / "report.json").write_text(json.dumps({"quality": "balanced"}), encoding="utf-8")

    # Simulate a legacy bloated archive (uncompressed PLY + embedded bakes + embedded mesh)
    bloated = pa.pack_lc360_archive(
        ws,
        tmp_path / "Bloated.lc360",
        include_mesh=True,
        include_deliverable_bakes=True,
        compress_clouds=False,
        log=lambda *_: None,
    )
    stats = pa.project_storage_stats(bloated)
    assert stats["stored_ply_bytes"] > 0
    assert stats["categories"]["redundant_bakes"]["file_count"] == 2
    assert stats["categories"]["mesh"]["file_count"] == 2
    assert stats["categories"]["dense"]["file_count"] >= 2

    plan = pa.plan_reduce_lc360_size(bloated)
    assert plan["recommended_savings_bytes"] > 0
    assert plan["options"]["drop_redundant_bakes"]["recommended"]
    assert plan["options"]["drop_mesh"]["recommended"]
    assert plan["options"]["recompress_clouds"]["recommended"]

    # Compact to copy keeping dense/slam/images/masks
    compact_copy = tmp_path / "Bloated-compact.lc360"
    res = pa.reduce_lc360_size(
        bloated,
        dest_archive=compact_copy,
        drop_redundant_bakes=True,
        drop_mesh=True,
        recompress_clouds=True,
        log=lambda *_: None,
    )
    assert res["after_bytes"] < res["before_bytes"]
    assert res["freed_bytes"] > 0
    assert validate_project(compact_copy).ok
    with zipfile.ZipFile(compact_copy, "r") as zf:
        cnames = set(zf.namelist())
        assert not any(n.startswith(("mesh/", "georef/")) for n in cnames)
        assert not any(n.startswith("cloud/") and n.endswith(".pcd") for n in cnames)
        assert zf.getinfo("cloud/cloud_colorized.ply").compress_type == zipfile.ZIP_DEFLATED
        assert "cloud/dense_fused.ply" in cnames

    # Compact in place also dropping dense + slam
    res2 = pa.reduce_lc360_size(
        compact_copy,
        drop_redundant_bakes=True,
        drop_mesh=True,
        drop_dense=True,
        drop_slam=True,
        recompress_clouds=True,
        log=lambda *_: None,
    )
    assert res2["after_bytes"] < res["after_bytes"]
    rep2 = validate_project(compact_copy)
    assert rep2.ok and rep2.level == 2


def test_export_from_project_builds_missing_dense_and_mesh_on_demand(tmp_path, monkeypatch):
    """Verify export_from_project(..., build_missing=True) runs ONLY missing OpenMVS dense/mesh steps."""
    import raven_app.openmvs_dense as od
    import raven_app.glb_optimize as glb_opt

    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    ws = _build_rich_workspace(tmp_path / "day1_ws")
    archive = pa.pack_lc360_archive(ws, tmp_path / "Day1Only.lc360", log=lambda *_: None)
    assert not pa.inspect_lc360_archive(archive)["artifacts"]["has_dense_cloud"]

    fake_bin = tmp_path / "DensifyPointCloud.exe"
    fake_bin.write_bytes(b"exe")
    monkeypatch.setattr("raven_app.config.get_openmvs_bin", lambda: fake_bin)

    calls = {"dense": 0, "mesh_only": 0, "glb_opt": 0}

    def fake_densify(colmap_dir, binary, *, quality="balanced", mesh=None, optimize_glb=False, **kwargs):
        calls["dense"] += 1
        out = Path(colmap_dir) / "dense_openmvs"
        out.mkdir(parents=True, exist_ok=True)
        pts = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        rgb = np.full((3, 3), 180, np.uint8)
        write_ply(out / "dense_fused.ply", pts, rgb)
        rep = {"quality": quality, "mode": "fused"}
        if mesh:
            (out / "mesh.ply").write_bytes(b"ply\n")
            (out / f"mesh_textured.{mesh}").write_bytes(b"glTF-raw")
            rep["mesh"] = {"faces": 16, "area_m2": 2.0, "optimized": bool(optimize_glb)}
        (out / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    def fake_mesh_only(colmap_dir, binary, *, quality="balanced", mesh="glb", optimize_glb=False, **kwargs):
        calls["mesh_only"] += 1
        out = Path(colmap_dir) / "dense_openmvs"
        (out / "mesh.ply").write_bytes(b"ply\n")
        (out / f"mesh_textured.{mesh}").write_bytes(b"OBJ-mesh-content" if mesh == "obj" else b"glTF-raw")
        if mesh == "obj":
            (out / "mesh_textured.mtl").write_text("newmtl mat\n", encoding="utf-8")
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        rep["reused_dense_cloud"] = True
        rep["mesh"] = {"faces": 20, "area_m2": 2.5, "optimized": bool(optimize_glb)}
        (out / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    def fake_glb_opt(path, **kwargs):
        calls["glb_opt"] += 1
        Path(path).write_bytes(b"glTF-draco-optimized")
        return {"optimized": True}

    monkeypatch.setattr(od, "densify_openmvs", fake_densify)
    monkeypatch.setattr(od, "mesh_from_dense_cloud", fake_mesh_only)
    monkeypatch.setattr(glb_opt, "optimize_glb", fake_glb_opt)

    # First export: builds dense cloud + GLB mesh + Draco optimization, exports to out1, syncs dense cache to .lc360
    out1 = tmp_path / "export_out_1"
    made1 = lc_project.export_from_project(
        archive,
        ["dense_ply", "textured_mesh"],
        dest=out1,
        build_missing=True,
        dense_quality="balanced",
        mesh_format="glb",
        optimize_glb=True,
        log=lambda *_: None,
    )
    assert calls == {"dense": 1, "mesh_only": 0, "glb_opt": 0}  # fake_densify handled mesh+opt inline
    assert (out1 / "dense_fused.ply").is_file()
    assert (out1 / "mesh_textured.glb").is_file()
    assert Path(made1["textured_mesh"][0]).name == "mesh_textured.glb"
    with zipfile.ZipFile(archive, "r") as zf:
        znames = set(zf.namelist())
        assert "cloud/dense_fused.ply" in znames
        assert not any(n.startswith("mesh/") for n in znames)
    assert validate_project(archive).ok

    # Second export (OBJ mesh + dense PCD after clearing cache): reuses cached dense_fused.ply, ZERO densify re-runs!
    pa.clean_workspace_cache()
    out2 = tmp_path / "export_out_2"
    made2 = lc_project.export_from_project(
        archive,
        ["dense_pcd", "textured_mesh"],
        dest=out2,
        build_missing=True,
        dense_quality="balanced",
        mesh_format="obj",
        log=lambda *_: None,
    )
    assert calls == {"dense": 1, "mesh_only": 1, "glb_opt": 0}
    assert (out2 / "dense_fused.pcd").is_file()
    assert (out2 / "mesh_textured.obj").is_file()
    assert (out2 / "mesh_textured.mtl").is_file()
    assert len(made2["textured_mesh"]) >= 2
