"""Targeted regression and edge-case tests for v0.5.0 fixes (#1-#7)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from raven_app import dataset_trim as dt
from raven_app import openmvs_dense as od
from raven_app import openmvs_mesh as om
from raven_app import photo_refine as pr
from raven_app import project
from raven_app.dense_fusion import write_ply
from raven_app.project_validate import validate_project
from raven_app.workflow_progress import estimate_stage_seconds, parse_progress_line


# --- #3 OpenMVS pinhole support & radial distortion fold-back ------------------------------------
def test_pinhole_radial_distortion_does_not_fold_back():
    # Real FIEC Xiaomi cam3 OPENCV parameters: negative k2 caused 5,455 ghost pixels at theta >= 0.7
    params = [3306.9054, 3304.6104, 1920.0, 1080.0, 0.021928, -0.033844, -0.000992, 9.905e-5]
    _, _, inside = od.build_remap('OPENCV', 3840, 2160, params, 512)
    _, theta = od.equidistant_rays(512)
    assert (inside & (theta < 0.7)).sum() > 10_000
    assert (inside & (theta >= 0.7)).sum() == 0


def test_camera_specs_preserve_pinhole_aspect_and_fisheye_square():
    cameras = {
        1: ('THIN_PRISM_FISHEYE', 2880, 2880, [793.4, 794.2, 1440.0, 1440.0] + [0.0] * 8),
        3: ('OPENCV', 3840, 2160, [3306.9, 3304.6, 1920.0, 1080.0, 0.02, -0.03, 0.0, 0.0]),
    }
    specs = od.camera_specs_for(cameras, 1664, preserve_pinhole=True)
    assert specs[1]['kind'] == 'fisheye' and specs[1]['width'] == 1664 and specs[1]['height'] == 1664
    assert specs[3]['kind'] == 'pinhole' and specs[3]['width'] == 1664 and specs[3]['height'] == 936
    assert specs[3]['fx'] == pytest.approx(3306.9 * (1664 / 3840), rel=1e-4)
    # Build pinhole remap and confirm center pixel maps back to source center (1919.5, 1079.5)
    mx, my, inside = od.build_pinhole_remap(*cameras[3], specs[3])
    assert mx.shape == (936, 1664) and inside.mean() > 0.95
    assert abs(mx[936 // 2, 1664 // 2] - 1920.0) < 3.0
    assert abs(my[936 // 2, 1664 // 2] - 1080.0) < 3.0


def test_pinhole_sky_mask_masks_open_sky_and_keeps_wall():
    spec = {'kind': 'pinhole', 'width': 640, 'height': 360, 'fx': 520.0, 'fy': 520.0, 'cx': 319.5, 'cy': 179.5}
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # looks along +y, z up
    rays, _ = od.pinhole_rays(spec['width'], spec['height'], spec['fx'], spec['fy'], spec['cx'], spec['cy'])
    world_rays = rays @ R
    t = 5.0 / np.maximum(world_rays[:, 1], 1e-6)
    built = ((world_rays * t[:, None])[:, 2] < 1.2) & (world_rays[:, 1] > 0.05)
    ground = world_rays[:, 2] < 0
    photo = np.full((360 * 640, 3), (250, 210, 160), np.uint8)
    photo[built] = (230, 230, 230)
    photo[ground] = (90, 95, 100)
    photo = photo.reshape(360, 640, 3)
    x, z = (a.ravel() for a in np.meshgrid(np.arange(-15, 15, 0.05), np.arange(-1.5, 1.2, 0.05)))
    surface = np.column_stack([x, np.full(x.size, 5.0), z])
    sky = od.sky_mask(photo, R, np.zeros(3), surface, None, None, spec=spec)
    open_sky = (~built).reshape(360, 640) & (world_rays[:, 2].reshape(360, 640) > 0.25)
    assert sky[open_sky].mean() > 0.90
    assert sky[built.reshape(360, 640)].mean() < 0.03
    assert not sky[ground.reshape(360, 640)].any()


def test_write_mvs_multi_platform_fisheye_and_pinhole(tmp_path):
    cameras = {
        1: ('THIN_PRISM_FISHEYE', 400, 400, [114.0, 114.0, 200.0, 200.0] + [0.0] * 8),
        2: ('OPENCV', 640, 360, [520.0, 520.0, 320.0, 180.0, 0.0, 0.0, 0.0, 0.0]),
    }
    specs = od.camera_specs_for(cameras, 320, preserve_pinhole=True)
    images = [
        ('cam0/0.jpg', 1, np.eye(3), np.array([0.0, 0.0, 0.0])),
        ('cam0/1.jpg', 1, np.eye(3), np.array([0.5, 0.0, 0.0])),
        ('cam2/0.jpg', 2, np.eye(3), np.array([0.2, 0.0, 0.0])),
    ]
    xyz = np.array([[0.0, 0.0, 2.0], [0.2, 0.0, 2.0]])
    rgb = np.full((2, 3), 120, np.uint8)
    views = np.array([[0, 1, 2], [0, 2, -1]], np.int32)
    mvs_path = tmp_path / 'scene.mvs'
    n = od.write_mvs(mvs_path, 320, images, xyz, rgb, views, camera_specs=specs)
    data = mvs_path.read_bytes()
    assert n == 2 and data[:4] == b'MVSI'
    n_platforms = struct.unpack_from('<Q', data, 12)[0]
    assert n_platforms == 2


# --- #5 fuse_with_lidar no-hole guarantee ---------------------------------------------------------
def test_fuse_with_lidar_does_not_carve_holes_around_sparse_photo_points():
    # Dense 2 cm wall at y=0, plus one isolated stray photo point at (5.0, 0.0, 0.0)
    g = np.arange(0, 1, 0.02)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    dense_patch = np.column_stack([x, y, np.zeros(x.size)])
    photo = np.vstack([dense_patch, [[5.0, 0.0, 0.0]]])
    # LiDAR has points on the dense patch (1.5 cm offset -> suppressed), AND points 4 cm and 8 cm from the stray point
    lidar = np.array([
        [0.5, 0.5, 0.015],      # covered by dense photo wall -> should be dropped
        [5.04, 0.0, 0.0],       # 4 cm from isolated photo point -> MUST be kept (no hole!)
        [5.08, 0.0, 0.0],       # 8 cm from isolated photo point -> MUST be kept (no hole!)
        [5.02, 0.0, 0.0],       # 2 cm from isolated photo point -> MUST be kept (spacing > 5 cm -> radius 1.5 cm!)
    ])
    keep = od.fuse_with_lidar(lidar, photo)
    assert keep.tolist() == [1, 2, 3]


def test_fuse_with_lidar_edge_cases():
    empty = np.zeros((0, 3), float)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert od.fuse_with_lidar(empty, pts).tolist() == []
    assert od.fuse_with_lidar(pts, empty).tolist() == [0, 1]
    # Single photo point at origin: point at (0,0,0) dropped, point at 5 cm kept
    assert od.fuse_with_lidar(np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]])).tolist() == [1]


# --- #2 photo_refine outlier-frame gate -----------------------------------------------------------
def test_photo_refine_reverts_single_outlier_frame_instead_of_rejecting_rig(tmp_path, monkeypatch):
    from tests.test_photo_refine import LENS, SIZE, make_run, quiet
    images = make_run(tmp_path)
    colmap = tmp_path / 'colmap_3dgs'
    colmap.mkdir()
    (colmap / 'colmap_export_report.json').write_text(json.dumps({'dt_sync_seconds': -0.7}))
    (colmap / 'upright_rotation.json').write_text(json.dumps({'camera_ids': [2]}))
    cameras = {c: ('THIN_PRISM_FISHEYE', SIZE, SIZE, list(LENS)) for c in (1, 2)}

    # Inject a 0.45 m shift on a single frame during optimization to simulate an unconstrained outlier frame
    orig_step = pr._Adjustment.step

    def step_with_one_outlier(self, X, a, planes):
        out = orig_step(self, X, a, planes)
        self.df[0, 3:] = [0.45, 0.0, 0.0]
        return out

    monkeypatch.setattr(pr._Adjustment, 'step', step_with_one_outlier)
    _, new_images, shutter, report = pr.refine_photos(colmap, cameras, images, log=quiet)
    assert report['status'] == 'accepted'
    assert report['frame_shift_cm']['reverted_frames'] == 1
    assert report['frame_shift_cm']['max_raw'] >= 40.0
    assert report['frame_shift_cm']['max'] <= pr.MAX_SHIFT_M * 100.0
    assert shutter is not None
    # Outlier frame 0 was reverted back to its original LiDAR pose (cam0 and cam1 of frame 0)
    np.testing.assert_allclose(new_images[0][3], images[0][3], atol=1e-2)


def test_photo_refine_still_rejects_when_many_frames_diverge(tmp_path, monkeypatch):
    from tests.test_photo_refine import LENS, SIZE, make_run, quiet
    images = make_run(tmp_path)
    colmap = tmp_path / 'colmap_3dgs'
    colmap.mkdir()
    (colmap / 'colmap_export_report.json').write_text(json.dumps({'dt_sync_seconds': -0.7}))
    (colmap / 'upright_rotation.json').write_text(json.dumps({'camera_ids': [2]}))
    cameras = {c: ('THIN_PRISM_FISHEYE', SIZE, SIZE, list(LENS)) for c in (1, 2)}

    orig_step = pr._Adjustment.step

    def step_diverged(self, X, a, planes):
        out = orig_step(self, X, a, planes)
        self.df[:6, 3:] = [0.50, 0.0, 0.0]  # 25% of frames diverged (> 10% limit)
        return out

    monkeypatch.setattr(pr._Adjustment, 'step', step_diverged)
    _, _, shutter, report = pr.refine_photos(colmap, cameras, images, log=quiet)
    assert report['status'] == 'rejected' and shutter is None


# --- #1 Auxiliary camera trim/crop ----------------------------------------------------------------
def test_estimate_aux_wallclock_offset_and_tight_trim(tmp_path, monkeypatch):
    assert dt.estimate_aux_wallclock_offset(
        'VID_20260929_100233_00_291.insv', 'VID_20260929_100320.mp4'
    ) == pytest.approx(-47.0)
    assert dt.estimate_aux_wallclock_offset('2026-09-29_10-02-33.insv', '2026-09-29_10-03-20.mp4') == pytest.approx(-47.0)
    assert dt.estimate_aux_wallclock_offset('no_timestamp.insv', 'VID_20260929_100320.mp4') is None
    assert dt.estimate_aux_wallclock_offset('VID_20260929_100000.insv', 'VID_20260929_200000.mp4') is None

    # End-to-end cut_auxiliary_cameras on the FIEC timing scenario (bag 10..130s, dt_sync=16.03s, phone +47s later)
    calls = []
    monkeypatch.setattr(dt, 'get_video_duration', lambda p: 1338.0)

    def fake_slice(src, dst, start_sec, duration_sec, ffmpeg_bin='ffmpeg'):
        calls.append((src.name, dst.name, start_sec, duration_sec))
        return {'duration_seconds': duration_sec}

    monkeypatch.setattr(dt, 'slice_video', fake_slice)
    pri = tmp_path / 'VID_20260929_100233_00_291.insv'
    aux = tmp_path / 'VID_20260929_100320.mp4'
    pri.write_bytes(b'x')
    aux.write_bytes(b'x')
    from raven_app.third_camera import ThirdCameraConfig
    cfg = ThirdCameraConfig(camera_name='cam2', source_path=str(aux), time_offset_s=0.0)
    out = dt.cut_auxiliary_cameras([cfg], tmp_path / 'out', 'trimmed', 10.0, 120.0, 16.03, 22.69, primary_video=pri)
    assert len(calls) == 1
    _, _, a, dur = calls[0]
    # start = 10 + 16.03 - 47 = -20.97 -> a = 0.0, b = -20.97 + 120 + 30 = 129.03
    # (covers 100% of real FIEC overlap up to 123.1s despite 21.3s device clock skew, while trimming 77s excess!)
    assert a == pytest.approx(0.0)
    assert dur == pytest.approx(129.03, abs=0.1)
    assert out[0].calibration_report['time_offset']['status'] == 'estimated'
    # Verify clock mapping invariance: at original bag t=60s (trimmed t=50s), phone time matches!
    dt_sync_trimmed = 16.03 - 22.69 + 10.0
    before = 60.0 + 16.03 - 47.0
    after = 50.0 + dt_sync_trimmed + out[0].time_offset_s + a
    assert after == pytest.approx(before)


# --- #4 OpenMVS progress parsing & ETA ------------------------------------------------------------
def test_openmvs_progress_lines_are_monotonic_and_detailed():
    lines = [
        '[+] COLMAP 3DGS dataset generation complete: /tmp/colmap_3dgs',
        '[+] 226 fisheye (1664x1664 px) + 413 pinhole (up to 1664 px) photos prepared; 12 % of them is sky, left out',
        '[+] LiDAR guidance: 377,323 points seen by 2 or more photos',
        '[OpenMVS] Densify depth maps (pass 1/2): 100/639',
        '[OpenMVS] Densify depth maps (pass 1/2): 639/639',
        '[OpenMVS] Densify depth maps (pass 2/2): 320/639',
        '[OpenMVS] Densify depth maps (pass 2/2): 639/639',
        '[OpenMVS] Densify: fusing depth maps',
        '[OpenMVS] ReconstructMesh: tetrahedralization complete (1/4)',
        '[OpenMVS] ReconstructMesh: surface complete (4/4)',
        '[OpenMVS] TextureMesh: visibility listed (1/4)',
        '[OpenMVS] TextureMesh: texture atlas complete (4/4)',
    ]
    events = [parse_progress_line(line) for line in lines]
    assert all(e is not None and e['kind'] == 'stage_fraction' and e.get('detail') for e in events)
    fractions = [e['fraction'] for e in events]
    assert fractions == sorted(fractions) and fractions[0] > 0 and fractions[-1] < 1.0


def test_stage7_eta_accounts_for_openmvs_quality_mesh_and_aux_images(tmp_path):
    for cam, count in (('cam0', 100), ('cam1', 100), ('cam2', 200)):
        d = tmp_path / 'images' / cam
        d.mkdir(parents=True)
        for i in range(count):
            (d / f'f_{i:04d}.jpg').write_bytes(b'')
    base = estimate_stage_seconds(tmp_path, None, None, export_colmap=True, densify='off')[6]
    draft = estimate_stage_seconds(tmp_path, None, None, export_colmap=True, densify='openmvs', dense_quality='draft')[6]
    bal = estimate_stage_seconds(tmp_path, None, None, export_colmap=True, densify='openmvs', dense_quality='balanced')[6]
    mesh = estimate_stage_seconds(tmp_path, None, None, export_colmap=True, densify='openmvs',
                                  dense_quality='balanced', dense_mesh='glb')[6]
    assert base < draft < bal < mesh
    assert bal > base + 400  # 400 images @ balanced takes hundreds of seconds


# --- #6 .dmap cache reuse & sky mask export -------------------------------------------------------
def test_openmvs_dmap_cache_reuse_and_sky_mask_export(tmp_path, monkeypatch):
    from tests.test_photogrammetry import LENS, W
    colmap = tmp_path / 'colmap_3dgs'
    sparse = colmap / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (colmap / 'images' / 'cam0').mkdir(parents=True)
    (sparse / 'cameras.txt').write_text(f'1 THIN_PRISM_FISHEYE {W} {W} ' + ' '.join(map(str, LENS)) + '\n')
    lines = []
    for i in range(3):
        name = f'cam0/frame_{i:06d}.jpg'
        lines += [f'{i + 1} 1 0 0 0 {-0.5 * i} 0 0 1 {name}', '']
        cv2.imwrite(str(colmap / 'images' / name), np.full((W, W, 3), 180, np.uint8))
    (sparse / 'images.txt').write_text('\n'.join(lines) + '\n')
    g = np.arange(-1, 1, 0.05)
    x, y = np.meshgrid(g, g)
    write_ply(sparse / 'points3D.ply', np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 2.0)]),
              np.full((x.size, 3), 120, np.uint8))

    fake_bin = tmp_path / 'DensifyPointCloud.exe'
    fake_bin.write_bytes(od.PATCH_MARK)
    monkeypatch.setitem(od.QUALITY, 'draft', 128)

    def fake_run(binary, work, size, **_):
        # Create fake .dmap files as OpenMVS does
        for i in range(3):
            (work / f'depth{i:04d}.dmap').write_bytes(b'D2stub')
        return work

    monkeypatch.setattr(od, 'run_openmvs', fake_run)
    monkeypatch.setattr(od, 'read_dense_ply', lambda w: (
        np.array([[0.0, 0.0, 2.0], [0.1, 0.0, 2.0]]), np.full((2, 3), 100, np.uint8), np.array([[0, 1], [1, 2]])
    ))

    # First run with keep_work=True + export_sky_masks=True
    rep1 = od.densify_openmvs(colmap, fake_bin, quality='draft', refine=False,
                              keep_work=True, export_sky_masks=True, log=lambda *_: None)
    assert rep1['reused_dmaps'] == 0
    assert (colmap / 'dense_openmvs' / 'sky_masks' / 'cam0' / 'frame_000000.jpg.png').is_file()
    assert (colmap / 'dense_openmvs' / 'work' / 'depth0000.dmap').is_file()

    # Second run with reuse_dmaps=True must NOT wipe depth*.dmap and must report reused_dmaps == 3
    monkeypatch.setattr(od, 'prepare_images', lambda *a, **k: pytest.fail('should reuse cached images & dmaps'))
    rep2 = od.densify_openmvs(colmap, fake_bin, quality='draft', refine=False,
                              keep_work=True, reuse_dmaps=True, log=lambda *_: None)
    assert rep2['reused_dmaps'] == 3


# --- #7 .lc360 v1.1 mixed cameras, packaging, audit & cleanup -------------------------------------
def test_lc360_mixed_cameras_package_and_workspace_cleanup(tmp_path):
    root = tmp_path / 'capture_run'
    (root / 'deliverables').mkdir(parents=True)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rgb = np.full((3, 3), 128, np.uint8)
    write_ply(root / 'deliverables' / 'cloud_colorized.ply', pts, rgb)
    (root / 'rig_calibration.json').write_text('{}', encoding='utf-8')
    # Active refined SLAM + superseded raw SLAM
    for name in ('slam_raw_old', 'slam_refined_new'):
        (root / name / 'result').mkdir(parents=True)
        (root / name / 'result' / 'traj.txt').write_text('100.0 0 0 0 0 0 0 1\n110.0 1 0 0 0 0 0 1\n')
    (root / 'active_slam.json').write_text(json.dumps({'relative_directory': 'slam_refined_new'}))
    # Mixed COLMAP model (THIN_PRISM_FISHEYE + OPENCV smartphone) + OpenMVS dense/mesh outputs
    sparse = root / 'colmap_3dgs' / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam0').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam2').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam0' / 'frame_000001.jpg').write_bytes(b'jpg0')
    (root / 'colmap_3dgs' / 'images' / 'cam2' / 'frame_000001.jpg').write_bytes(b'jpg2')
    (root / 'colmap_3dgs' / 'masks' / 'cam0').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'masks' / 'cam0' / 'frame_000001.jpg.png').write_bytes(b'png')
    (sparse / 'cameras.txt').write_text(
        '1 THIN_PRISM_FISHEYE 2880 2880 793 794 1440 1440 0 0 0 0 0 0 0 0\n'
        '2 OPENCV 3840 2160 3307 3305 1920 1080 0.02 -0.03 0 0\n',
        encoding='utf-8',
    )
    (sparse / 'images.txt').write_text(
        '1 1 0 0 0 0 0 0 1 cam0/frame_000001.jpg\n\n'
        '2 1 0 0 0 -1 0 0 2 cam2/frame_000001.jpg\n\n',
        encoding='utf-8',
    )
    dense = root / 'colmap_3dgs' / 'dense_openmvs'
    dense.mkdir(parents=True)
    write_ply(dense / 'dense_fused.ply', pts, rgb)
    (dense / 'mesh.ply').write_bytes(b'mesh')
    (dense / 'mesh_textured.glb').write_bytes(b'glb')
    # Intermediate caches to be audited and cleaned
    (root / 'features').mkdir()
    (root / 'features' / 'f.bin').write_bytes(b'0' * 1000)
    (root / 'matches.bin').write_bytes(b'1' * 500)
    (root / '.resume').mkdir()
    (root / '.resume' / 'state.json').write_text('{}')
    (root / 'calibracao_rigida_auto.json').write_text('{}')

    manifest = project.write_project(root, dt_sync=1.5, scanner='raven', app_version='0.5.0')
    assert manifest['version'] == '1.1'
    assert manifest['capture']['scanner'] == 'raven'
    assert manifest['capture']['duration_s'] == pytest.approx(10.0)
    assert manifest['assets']['dense_cloud'] == 'colmap_3dgs/dense_openmvs/dense_fused.ply'
    assert manifest['assets']['textured_mesh'] == 'colmap_3dgs/dense_openmvs/mesh_textured.glb'
    assert validate_project(root).ok
    poses = json.loads((root / manifest['assets']['camera_poses']).read_text(encoding='utf-8'))
    assert poses['intrinsics']['cam0']['model'] == 'THIN_PRISM_FISHEYE'
    assert poses['intrinsics']['cam2']['model'] == 'OPENCV'
    assert len(poses['images']) == 2  # blank 2D-point lines in images.txt must not drop every second pose

    # Export clean portable .lc360 package + dense_pcd
    made = project.export_from_project(root, ['lc360', 'dense_pcd'], log=lambda *_: None)
    pkg = Path(made['lc360'][0])
    assert pkg.is_dir() and pkg.suffix == '.lc360'
    assert validate_project(pkg).level == 2
    assert (pkg / 'cloud' / 'dense_fused.ply').is_file()
    assert (pkg / 'mesh' / 'mesh_textured.glb').is_file()
    assert not (pkg / 'features').exists() and not (pkg / 'matches.bin').exists()
    assert Path(made['dense_pcd'][0]).is_file()

    # Audit & cleanup workspace via API and CLI
    from raven_app.cli import main as cli_main
    assert cli_main(['--headless', 'clean', '--project', str(root), '--dry-run']) == 0
    assert (root / 'features').exists()  # dry-run touches nothing

    dry = project.cleanup_workspace(root, dry_run=True, log=lambda *_: None)
    assert 'features' in dry['removed'] and 'matches.bin' in dry['removed'] and 'slam_raw_old' in dry['removed']
    assert 'slam_refined_new' in dry['kept_core']

    cleaned = project.cleanup_workspace(root, dry_run=False, log=lambda *_: None)
    assert 'features' in cleaned['removed'] and cleaned['reclaimed_bytes'] >= 1500
    assert not (root / 'features').exists() and not (root / 'matches.bin').exists()
    assert not (root / 'slam_raw_old').exists()
    assert (root / 'slam_refined_new').is_dir() and (root / 'project.json').is_file()
    assert validate_project(root).ok


def test_real_openmvs_mixed_fisheye_pinhole_and_progress_stream(tmp_path, monkeypatch):
    """End-to-end verification with bundled OpenMVS binaries (skipped when openmvs/ is absent)."""
    binary = Path(__file__).resolve().parent.parent / 'openmvs' / 'DensifyPointCloud.exe'
    if not binary.is_file():
        pytest.skip('bundled openmvs binaries not present')
    colmap = tmp_path / 'colmap_3dgs'
    sparse = colmap / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (colmap / 'images' / 'cam0').mkdir(parents=True)
    (colmap / 'images' / 'cam2').mkdir(parents=True)
    rng = np.random.default_rng(7)
    tex = rng.integers(30, 225, (600, 800, 3), np.uint8)
    tex = cv2.GaussianBlur(tex, (5, 5), 1.0)
    for x in range(0, 800, 20):
        cv2.line(tex, (x, 0), (x, 600), (20, 200, 240), 2)
    for y in range(0, 600, 20):
        cv2.line(tex, (0, y), (800, y), (240, 40, 40), 2)

    W_f, W_p, H_p = 320, 320, 240
    f_f = W_f / od.FISHEYE_FOV
    (sparse / 'cameras.txt').write_text(
        f'1 THIN_PRISM_FISHEYE {W_f} {W_f} {f_f} {f_f} {W_f / 2} {W_f / 2} 0 0 0 0 0 0 0 0\n'
        f'2 OPENCV {W_p} {H_p} 260 260 {W_p / 2} {H_p / 2} 0 0 0 0\n',
        encoding='utf-8',
    )
    # Horizontal cameras looking along +Y at a textured vertical wall at y = 3.0 (Z-up world)
    R_horiz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], float)
    from scipy.spatial.transform import Rotation as Rot
    q_xyzw = Rot.from_matrix(R_horiz).as_quat()
    qw, qx, qy, qz = q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]

    def synth(is_fish, W, H, fx, fy, cx, cy, C):
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        if is_fish:
            nx, ny = (u - cx) / fx, (v - cy) / fy
            th = np.hypot(nx, ny)
            s = np.sinc(th / np.pi)
            rc = np.stack([nx * s, ny * s, np.cos(th)], axis=-1)
        else:
            rc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
            rc /= np.linalg.norm(rc, axis=-1, keepdims=True)
        rw = rc @ R_horiz
        t = (3.0 - C[1]) / np.maximum(rw[..., 1], 1e-6)
        wx, wz = C[0] + t * rw[..., 0], C[2] + t * rw[..., 2]
        tx = np.clip(((wx + 2.0) / 4.0 * 799), 0, 799).astype(np.float32)
        ty = np.clip(((1.5 - wz) / 3.0 * 599), 0, 599).astype(np.float32)
        img = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR)
        img[rw[..., 1] <= 0.1] = 0
        return img

    img_lines = []
    entries = [
        (1, 'cam0/0.jpg', True, W_f, W_f, f_f, f_f, (W_f - 1) / 2, (W_f - 1) / 2, np.array([-0.35, 0.0, 0.0])),
        (1, 'cam0/1.jpg', True, W_f, W_f, f_f, f_f, (W_f - 1) / 2, (W_f - 1) / 2, np.array([0.35, 0.0, 0.0])),
        (2, 'cam2/0.jpg', False, W_p, H_p, 260.0, 260.0, (W_p - 1) / 2, (H_p - 1) / 2, np.array([-0.2, 0.0, 0.05])),
        (2, 'cam2/1.jpg', False, W_p, H_p, 260.0, 260.0, (W_p - 1) / 2, (H_p - 1) / 2, np.array([0.2, 0.0, 0.05])),
    ]
    for idx, (cid, name, is_fish, W, H, fx, fy, cx, cy, C) in enumerate(entries, 1):
        cv2.imwrite(str(colmap / 'images' / name), synth(is_fish, W, H, fx, fy, cx, cy, C))
        tvec = -(R_horiz @ C)
        img_lines += [f'{idx} {qw} {qx} {qy} {qz} {tvec[0]} {tvec[1]} {tvec[2]} {cid} {name}', '']
    (sparse / 'images.txt').write_text('\n'.join(img_lines) + '\n', encoding='utf-8')
    gx, gz = np.meshgrid(np.linspace(-1.5, 1.5, 30), np.linspace(-1.0, 1.0, 22))
    write_ply(sparse / 'points3D.ply', np.column_stack([gx.ravel(), np.full(gx.size, 3.0), gz.ravel()]),
              np.full((gx.size, 3), 128, np.uint8))

    monkeypatch.setitem(od.QUALITY, 'draft', 320)
    monkeypatch.setattr(om, 'MIN_PART', 1)
    logs: list[str] = []
    report = od.densify_openmvs(colmap, binary, quality='draft', refine=False, mesh='glb',
                                keep_work=True, log=logs.append)
    assert report['fisheye_photos'] == 2 and report['pinhole_photos'] == 2
    assert report['photo_points'] > 500
    assert (colmap / 'dense_openmvs' / 'dense_fused.ply').is_file()
    # Verify monotonic OpenMVS progress across all draft passes (1 initial + 1 geometric) plus fusion & meshing
    parsed = [parse_progress_line(ln) for ln in logs]
    fracs = [e['fraction'] for e in parsed if e is not None and e.get('kind') == 'stage_fraction']
    assert fracs == sorted(fracs), f'OpenMVS progress jumped backwards: {fracs}'
    assert any('pass 2/2' in ln for ln in logs), f'missing 2nd pass in {logs}'
    assert any('[OpenMVS] Densify: fusing depth maps' in ln for ln in logs), f'missing fusion log in {logs}'
    assert (colmap / 'dense_openmvs' / 'work' / 'depth0000.dmap').is_file()
    # Second run reuses cached dense.ply & .dmap files directly without re-running PatchMatch!
    logs2: list[str] = []
    report2 = od.densify_openmvs(colmap, binary, quality='draft', refine=False,
                                 keep_work=True, reuse_dmaps=True, log=logs2.append)
    assert report2['reused_dmaps'] >= 4
    assert report2['photo_points'] == report['photo_points']
    assert not any('[OpenMVS] Densify depth maps' in ln for ln in logs2)


def test_pinhole_sky_mask_original_coords_inverts_distortion():
    # Strong barrel distortion (k1 = -0.35): near the upper-left corner, ideal sky shifts >20 px inward
    w, h = 640, 360
    params = [500.0, 500.0, 320.0, 180.0, -0.35, 0.0, 0.0, 0.0]
    spec = od.camera_specs_for({1: ('OPENCV', w, h, params)}, 640, preserve_pinhole=True)[1]
    sky_prep = np.zeros((spec['height'], spec['width']), bool)
    sky_prep[10:35, :] = True
    orig_sky = od._sky_mask_original_coords(sky_prep, 'OPENCV', w, h, params, spec)
    # Forward-project the ideal ray at corner (x=40, y=22) through distorted OPENCV
    u_ideal = (40.0 - spec['cx']) / spec['fx']
    v_ideal = (22.0 - spec['cy']) / spec['fy']
    r2 = u_ideal ** 2 + v_ideal ** 2
    u_dist = u_ideal * (1.0 - 0.35 * r2)
    v_dist = v_ideal * (1.0 - 0.35 * r2)
    x_dist = int(round(500.0 * u_dist + 320.0 - 0.5))
    y_dist = int(round(500.0 * v_dist + 180.0 - 0.5))
    assert y_dist > 40  # distorted pixel shifted >18 px inward from ideal y=22
    assert orig_sky[y_dist, x_dist], f'expected distorted pixel ({x_dist},{y_dist}) to be marked sky'
    assert not orig_sky[15, x_dist], 'un-inverted ideal coordinate y=15 should NOT be marked sky under barrel distortion'


def test_lc360_package_exports_trajectory_obj_companions_and_preserves_aux_support(tmp_path):
    root = tmp_path / 'run_obj'
    (root / 'deliverables').mkdir(parents=True)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rgb = np.full((3, 3), 128, np.uint8)
    write_ply(root / 'deliverables' / 'cloud.ply', pts, rgb)
    (root / 'slam_raw_1' / 'result').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd' / 'all_raw_points.pcd').write_bytes(b'pcd')
    (root / 'slam_raw_1' / 'result' / 'traj.txt').write_text('100.0 0 0 0 0 0 0 1\n105.0 1 0 0 0 0 0 1\n')
    (root / 'rig_calibration.json').write_text('{}', encoding='utf-8')
    # Auxiliary pose support inside calibration/ must survive cleanup_workspace
    (root / 'calibration').mkdir()
    (root / 'calibration' / 'auxiliary_pose_support.json').write_text('{"cameras": {}}', encoding='utf-8')
    # Textured OBJ mesh with companion MTL + texture PNG
    dense = root / 'colmap_3dgs' / 'dense_openmvs'
    dense.mkdir(parents=True)
    (dense / 'mesh_textured.obj').write_text('mtllib mesh_textured.mtl\n')
    (dense / 'mesh_textured.mtl').write_text('map_Kd mesh_textured_material_0_map_Kd.png\n')
    (dense / 'mesh_textured_material_0_map_Kd.png').write_bytes(b'pngdata')
    # COLMAP with flat + spaced names
    sparse = root / 'colmap_3dgs' / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam 0').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam 0' / 'frame 001.jpg').write_bytes(b'x')
    (sparse / 'cameras.txt').write_text('1 PINHOLE 640 480 500 500 320 240\n', encoding='utf-8')
    (sparse / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 cam 0/frame 001.jpg\n\n', encoding='utf-8')

    manifest = project.write_project(root, dt_sync=0.0, app_version='0.5.0')
    assert manifest['assets']['textured_mesh'] == 'colmap_3dgs/dense_openmvs/mesh_textured.obj'
    assert validate_project(root).level == 2

    # Package to .lc360: OBJ companions copied, AND export trajectory directly from the packaged .lc360!
    pkg = project.package_lc360(root, tmp_path / 'out.lc360', log=lambda *_: None)
    assert (pkg / 'mesh' / 'mesh_textured.obj').is_file()
    assert (pkg / 'mesh' / 'mesh_textured.mtl').is_file()
    assert (pkg / 'mesh' / 'mesh_textured_material_0_map_Kd.png').is_file()
    assert project.find_trajectory(pkg) == (pkg / 'trajectory' / 'trajectory.txt')
    traj_made = project.export_from_project(pkg, ['trajectory'], dest=tmp_path / 'traj_exp', log=lambda *_: None)
    assert len(traj_made['trajectory']) == 2

    # Cleanup preserves calibration/auxiliary_pose_support.json
    project.cleanup_workspace(root, dry_run=False, log=lambda *_: None)
    assert (root / 'calibration' / 'auxiliary_pose_support.json').is_file()

    # Deleting colmap_3dgs and re-running write_project prunes stale asset entries cleanly
    import shutil
    shutil.rmtree(root / 'colmap_3dgs')
    manifest2 = project.write_project(root, dt_sync=0.0, app_version='0.5.0')
    assert 'textured_mesh' not in manifest2['assets']
    assert validate_project(root).level == 2


def test_estimated_wallclock_offset_still_triggers_auto_offset_search(tmp_path, monkeypatch):
    from raven_app import third_camera as tc
    cfg = tc.ThirdCameraConfig(camera_name='cam2', source_path='aux.mp4', time_offset_s=-24.3)
    cfg.calibration_report['time_offset'] = {'status': 'estimated', 'source': 'filename_wallclock'}
    called = []
    # Minimal mock to reach motion-profile time-offset search in align_third_camera_to_rig
    (tmp_path / 'sparse' / '0').mkdir(parents=True)
    for fname in ('cameras.bin', 'images.bin', 'points3D.bin'):
        (tmp_path / 'sparse' / '0' / fname).write_bytes(struct.pack('<Q', 0))
    (tmp_path / 'colmap_to_lidar_alignment.json').write_text(json.dumps({
        'scale': 1.0, 'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0],
        'dt_sync_seconds': 3.0, 'quality_status': 'accepted',
    }))
    (tmp_path / 'slam_raw_1' / 'result').mkdir(parents=True)
    traj_lines = [f'{100.0 + i * 0.5} {i * 0.1} 0 0 0 0 0 1' for i in range(20)]
    (tmp_path / 'slam_raw_1' / 'result' / 'traj.txt').write_text('\n'.join(traj_lines) + '\n')
    (tmp_path / 'images').mkdir()
    (tmp_path / 'images' / 'frames.json').write_text(json.dumps({
        'timestamps': {f'cam2/f_{i}.jpg': float(i) for i in range(8)}
    }))
    fake_imgs = [{'name': f'cam2/f_{i}.jpg', 'R_cw': np.eye(3), 'C': np.array([0.1 * i, 0.0, 0.0])} for i in range(8)]
    monkeypatch.setattr(tc, 'calibrate_third_camera_intrinsics', lambda d, c: c)
    import scripts.pipeline_auto_calibrator_and_colorizer as pac
    monkeypatch.setattr(pac, 'load_colmap_images', lambda p: fake_imgs)
    monkeypatch.setattr(pac, 'get_slam_trajectory_path', lambda d: tmp_path / 'slam_raw_1' / 'result' / 'traj.txt')

    def fake_search(*args, **kwargs):
        called.append(True)
        return None, {'reason': 'handheld'}

    monkeypatch.setattr(tc, '_estimate_auxiliary_time_offset', fake_search)
    alignment = {
        'calibration_version': pac.CALIBRATION_VERSION,
        'scale': 1.0, 'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0],
        'dt_sync_seconds': 3.0, 'quality_status': 'accepted',
    }
    monkeypatch.setattr(pac, 'current_alignment', lambda *a, **k: alignment)
    res = tc.align_third_camera_to_rig(
        tmp_path, cfg, alignment_data=alignment, trajectory_path=tmp_path / 'slam_raw_1' / 'result' / 'traj.txt'
    )
    assert called, 'estimated wallclock offset must still trigger motion-profile time-offset search'
    assert res.calibration_report['sample_sfm_pose_support']['registered_views'] == 8


# --- Audit follow-up #1: workflow.py scanner NameError & CLI wiring -------------------------------
def test_workflow_writes_project_json_with_scanner_and_cli_wiring(tmp_path, monkeypatch):
    from unittest.mock import patch
    from raven_app import cli, workflow
    from tests.test_sample_rig_workflow import _dataset, _install_sample_calibration

    # 1. CLI passes --scanner through to execute_unified_workflow
    args = cli.parse(['workflow', '--bag', 'bag', '--insv', 'v.insv', '--output', 'out', '--scanner', 'eagle'])
    with patch('raven_app.workflow.execute_unified_workflow', return_value=0) as mocked:
        assert cli.run(args) == 0
    assert mocked.call_args.kwargs['scanner'] == 'eagle'

    # 2. Direct execute_unified_workflow writes valid project.json (previously failed silently with NameError)
    output, bag, video = _dataset(tmp_path, monkeypatch)
    _install_sample_calibration(monkeypatch, {}, [])

    def fake_colorize(dataset, calib_path, **kwargs):
        deliverables = Path(dataset) / 'deliverables'
        deliverables.mkdir(exist_ok=True)
        write_ply(deliverables / 'cloud_colorized.ply',
                  np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                  np.full((2, 3), 120, np.uint8))

    import scripts.pipeline_auto_calibrator_and_colorizer as pac
    monkeypatch.setattr(pac, 'colorize_via_direct_rigid', fake_colorize)

    rc = workflow.execute_unified_workflow(
        bag, video, output,
        method='direct', lio=False, recalibrate=True,
        export_ply=True, export_pcd=False, export_colmap=False,
        scanner='raven',
    )
    assert rc == 0
    proj_file = output / 'project.json'
    assert proj_file.is_file(), 'project.json must be written at the end of execute_unified_workflow'
    manifest = json.loads(proj_file.read_text(encoding='utf-8'))
    assert manifest['capture']['scanner'] == 'raven'
    assert validate_project(output).ok

    # 3. Auto-detection: fresh project.json with scanner='auto' records bag_detected['scanner_type']
    import raven_app.bag_io as bag_io
    proj_file.unlink()
    monkeypatch.setattr(
        bag_io, 'detect_bag_topics',
        lambda *a, **k: {
            'has_lidar': True, 'lidar_topic': '/livox/lidar', 'imu_topic': '/livox/imu',
            'scanner_type': 'eagle',
        },
    )
    rc2 = workflow.execute_unified_workflow(
        bag, video, output,
        method='direct', lio=False, recalibrate=True,
        export_ply=True, export_pcd=False, export_colmap=False,
        scanner='auto',
    )
    assert rc2 == 0 and validate_project(output).ok
    manifest_auto = json.loads(proj_file.read_text(encoding='utf-8'))
    assert manifest_auto['capture']['scanner'] == 'eagle'

    # 4. Default scanner='' with generic bag leaves capture.scanner omitted cleanly
    proj_file.unlink()
    monkeypatch.setattr(
        bag_io, 'detect_bag_topics',
        lambda *a, **k: {
            'has_lidar': True, 'lidar_topic': '/points', 'imu_topic': '/imu',
            'scanner_type': 'generic',
        },
    )
    rc3 = workflow.execute_unified_workflow(
        bag, video, output,
        method='direct', lio=False, recalibrate=True,
        export_ply=True, export_pcd=False, export_colmap=False,
    )
    assert rc3 == 0 and validate_project(output).ok
    manifest_generic = json.loads(proj_file.read_text(encoding='utf-8'))
    assert 'scanner' not in manifest_generic['capture']


# --- Audit follow-up #2: prepare_images clips sky mask to inside ----------------------------------
def test_prepare_images_clips_sky_mask_to_inside_for_distorted_pinhole(tmp_path, monkeypatch):
    # Pincushion distortion (k1 = +0.45): ideal corners project outside the source frame (non-full inside)
    w, h = 640, 360
    params = [460.0, 460.0, 320.0, 180.0, 0.45, 0.0, 0.0, 0.0]
    cameras = {1: ('OPENCV', w, h, params)}
    spec = od.camera_specs_for(cameras, 640, preserve_pinhole=True)[1]
    _, _, inside = od.build_pinhole_remap(*cameras[1], spec)
    assert not inside.all() and (~inside).sum() > 5000, 'test requires non-full inside mask'

    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # looks along +Y, Z up
    C = np.zeros(3)
    colmap = tmp_path / 'colmap_3dgs'
    (colmap / 'images' / 'cam2').mkdir(parents=True)
    # Bright blue sky across top half, dark grey ground across bottom half
    photo = np.full((h, w, 3), (250, 215, 165), np.uint8)
    photo[h // 2:, :] = (80, 85, 90)
    cv2.imwrite(str(colmap / 'images' / 'cam2' / 'f0.jpg'), photo)

    x, z = (a.ravel() for a in np.meshgrid(np.arange(-12, 12, 0.1), np.arange(-1.5, 0.4, 0.1)))
    surface = np.column_stack([x, np.full(x.size, 5.0), z])

    # Spy on _sky_mask_original_coords to confirm sky passed to it is strictly clipped to inside
    seen_sky: list[np.ndarray] = []
    orig_fn = od._sky_mask_original_coords

    def spy_orig(sky_prepared, *args, **kwargs):
        seen_sky.append(sky_prepared.copy())
        return orig_fn(sky_prepared, *args, **kwargs)

    monkeypatch.setattr(od, '_sky_mask_original_coords', spy_orig)

    logs: list[str] = []
    work = tmp_path / 'work'
    sky_out = tmp_path / 'sky_masks'
    od.prepare_images(
        colmap, cameras, [('cam2/f0.jpg', 1, R, C)], 640, work, threads=1,
        surface=surface, preserve_pinhole=True, export_sky_masks_dir=sky_out, log=logs.append,
    )
    assert len(seen_sky) == 1
    assert seen_sky[0].any()
    assert not seen_sky[0][~inside].any(), 'sky mask must be clipped to inside (no BORDER_REPLICATE leak)'
    assert (sky_out / 'cam2' / 'f0.jpg.png').is_file()

    # Even if sky_mask returns all-True, prepare_images must clip with & inside so reported sky % <= 100%
    monkeypatch.setattr(od, 'sky_mask', lambda img, *a, **k: np.ones(img.shape[:2], bool))
    seen_sky.clear()
    logs_forced: list[str] = []
    od.prepare_images(
        colmap, cameras, [('cam2/f0.jpg', 1, R, C)], 640, tmp_path / 'work2', threads=1,
        surface=surface, preserve_pinhole=True, export_sky_masks_dir=tmp_path / 'sky2', log=logs_forced.append,
    )
    assert len(seen_sky) == 1 and not seen_sky[0][~inside].any()
    assert any('100 %' in ln for ln in logs_forced)
    assert not any('101 %' in ln or '11' in ln and '% of them is sky' in ln for ln in logs_forced)

    # Restore sky_mask & verify empty, uint8, and mismatched-shape valid_mask edge cases
    monkeypatch.undo()
    empty_valid = np.zeros((spec['height'], spec['width']), bool)
    prep_img = cv2.imread(str(work / 'images' / '00000.jpg'))
    assert not od.sky_mask(prep_img, R, C, surface, None, None, spec=spec, valid_mask=empty_valid).any()
    uint8_valid = inside.astype(np.uint8) * 255
    sky_u8 = od.sky_mask(prep_img, R, C, surface, None, None, spec=spec, valid_mask=uint8_valid)
    assert sky_u8.dtype == bool and not sky_u8[~inside].any()
    with pytest.raises(ValueError, match='valid_mask shape'):
        od.sky_mask(prep_img, R, C, surface, None, None, spec=spec, valid_mask=np.ones((10, 10), bool))


# --- Audit follow-up #3: self-contained .lc360 re-export (colmap + realityscan + metashape) -------
def test_packaged_lc360_self_contained_colmap_and_photogrammetry_reexport(tmp_path):
    from scipy.spatial.transform import Rotation as Rot

    root = tmp_path / 'workspace'
    (root / 'deliverables').mkdir(parents=True)
    pts = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 1.0], [1.0, 2.0, 1.0]])
    rgb = np.full((4, 3), 140, np.uint8)
    write_ply(root / 'deliverables' / 'cloud_colorized.ply', pts, rgb)
    (root / 'slam_raw_1' / 'result').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd' / 'all_raw_points.pcd').write_bytes(b'pcd')
    (root / 'slam_raw_1' / 'result' / 'traj.txt').write_text('100.0 0 0 0 0 0 0 1\n102.0 1 0 0 0 0 0 1\n')
    (root / 'active_slam.json').write_text(json.dumps({'relative_directory': 'slam_raw_1'}))

    sparse = root / 'colmap_3dgs' / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam0').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'images' / 'cam2').mkdir(parents=True)
    (root / 'colmap_3dgs' / 'masks' / 'cam0').mkdir(parents=True)
    cv2.imwrite(str(root / 'colmap_3dgs' / 'images' / 'cam0' / 'frame_000001.jpg'), np.full((120, 120, 3), 180, np.uint8))
    cv2.imwrite(str(root / 'colmap_3dgs' / 'images' / 'cam2' / 'frame_000001.jpg'), np.full((90, 160, 3), 160, np.uint8))
    cv2.imwrite(str(root / 'colmap_3dgs' / 'masks' / 'cam0' / 'frame_000001.jpg.png'), np.full((120, 120), 255, np.uint8))

    (sparse / 'cameras.txt').write_text(
        '1 THIN_PRISM_FISHEYE 120 120 35 35 60 60 0.01 -0.02 0 0 0 0 0 0\n'
        '2 OPENCV 160 90 130 130 80 45 0.02 -0.03 0.001 -0.001\n',
        encoding='utf-8',
    )
    R_cw = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    q_xyzw = Rot.from_matrix(R_cw).as_quat()
    qw, qx, qy, qz = q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]
    C0 = np.array([0.25, -0.5, 1.2])
    C2 = np.array([0.75, -0.4, 1.3])
    t0, t2 = -(R_cw @ C0), -(R_cw @ C2)
    (sparse / 'images.txt').write_text(
        f'1 {qw} {qx} {qy} {qz} {t0[0]} {t0[1]} {t0[2]} 1 cam0/frame_000001.jpg\n\n'
        f'2 {qw} {qx} {qy} {qz} {t2[0]} {t2[1]} {t2[2]} 2 cam2/frame_000001.jpg\n\n',
        encoding='utf-8',
    )

    project.write_project(root, dt_sync=0.5, scanner='raven', app_version='0.5.0')
    pkg = project.package_lc360(root, tmp_path / 'portable.lc360', log=lambda *_: None)
    assert not (pkg / 'active_slam.json').exists()
    assert not (pkg / 'images' / 'frames.json').exists()
    assert not (pkg / 'colmap_3dgs').exists()
    pkg_files_before = sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob('*'))

    # 1. Re-export colmap + realityscan directly from the self-contained .lc360 package
    out_exp = tmp_path / 'reexport'
    made = project.export_from_project(pkg, ['colmap', 'realityscan'], dest=out_exp, log=lambda *_: None)
    colmap_dir = Path(made['colmap'][0])
    rs_dir = Path(made['realityscan'][0])

    assert (colmap_dir / 'sparse' / '0' / 'cameras.txt').is_file()
    assert (colmap_dir / 'sparse' / '0' / 'images.txt').is_file()
    assert (colmap_dir / 'sparse' / '0' / 'cameras.bin').is_file()
    assert (colmap_dir / 'sparse' / '0' / 'images.bin').is_file()
    assert (colmap_dir / 'sparse' / '0' / 'points3D.bin').is_file()
    assert (colmap_dir / 'sparse' / '0' / 'points3D.ply').is_file()
    assert (colmap_dir / 'sparse' / 'cameras.bin').is_file()
    assert (colmap_dir / 'sparse' / 'images.bin').is_file()
    assert (colmap_dir / 'sparse' / 'points3D.bin').is_file()
    assert (colmap_dir / 'points3D.ply').is_file()
    assert (colmap_dir / 'images' / 'cam0' / 'frame_000001.jpg').is_file()
    assert (colmap_dir / 'images' / 'cam2' / 'frame_000001.jpg').is_file()
    assert (colmap_dir / 'masks' / 'cam0' / 'frame_000001.jpg.png').is_file()

    # Verify binary COLMAP files parse cleanly with internal loaders and points3D.bin has all 4 cloud points
    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images
    bin_imgs = load_colmap_images(colmap_dir / 'sparse' / '0' / 'images.bin')
    assert len(bin_imgs) == 2
    n_pts_bin = struct.unpack('<Q', (colmap_dir / 'sparse' / '0' / 'points3D.bin').read_bytes()[:8])[0]
    assert n_pts_bin == len(pts)

    # Verify mixed camera models and poses round-trip accurately
    rec_cams, rec_imgs = od.read_colmap_text(colmap_dir / 'sparse' / '0')
    assert len(rec_cams) == 2 and len(rec_imgs) == 2
    by_name = {name: (cid, R, C) for name, cid, R, C in rec_imgs}
    assert rec_cams[by_name['cam0/frame_000001.jpg'][0]][0] == 'THIN_PRISM_FISHEYE'
    assert rec_cams[by_name['cam2/frame_000001.jpg'][0]][0] == 'OPENCV'
    np.testing.assert_allclose(by_name['cam0/frame_000001.jpg'][1], R_cw, atol=1e-4)
    np.testing.assert_allclose(by_name['cam0/frame_000001.jpg'][2], C0, atol=1e-3)
    np.testing.assert_allclose(by_name['cam2/frame_000001.jpg'][2], C2, atol=1e-3)

    # Verify RealityScan export produced XMP priors, masks, and LiDAR LAS
    assert (rs_dir / 'images' / 'cam0_frame_000001.xmp').is_file()
    assert (rs_dir / 'images' / 'cam2_frame_000001.xmp').is_file()
    assert (rs_dir / 'images' / 'cam0_frame_000001.jpg.mask.png').is_file()
    assert (rs_dir / 'lidar.las').is_file()

    # 2. Direct metashape re-export from pkg WITHOUT listing 'colmap' also works and leaves pkg untouched
    out_ms = tmp_path / 'reexport_ms'
    made_ms = project.export_from_project(pkg, ['metashape'], dest=out_ms, log=lambda *_: None)
    ms_dir = Path(made_ms['metashape'][0])
    assert (ms_dir / 'cameras.json').is_file() and (ms_dir / 'lidar.ply').is_file()
    assert not (out_ms / 'colmap_3dgs').exists()
    assert sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob('*')) == pkg_files_before

    # 3. Error edge case: missing images raises ValueError and leaves no partial colmap dir
    broken_pkg = tmp_path / 'broken.lc360'
    import shutil
    shutil.copytree(pkg, broken_pkg)
    shutil.rmtree(broken_pkg / 'images' / 'cam0')
    shutil.rmtree(broken_pkg / 'images' / 'cam2')
    with pytest.raises(ValueError, match='none of the posed images'):
        project.colmap_from_poses(broken_pkg, tmp_path / 'should_not_exist', log=lambda *_: None)
    assert not (tmp_path / 'should_not_exist').exists()

    # 4. Self-overwrite / overlap protection & non-doubling .lc360 packaging
    dense_dir = root / 'colmap_3dgs' / 'dense_openmvs'
    dense_dir.mkdir(parents=True, exist_ok=True)
    write_ply(dense_dir / 'dense_fused.ply', pts, rgb)
    project.write_project(root, dt_sync=0.5, scanner='raven', app_version='0.5.0')
    with pytest.raises(ValueError, match='must not overwrite or contain'):
        project.export_from_project(root, ['colmap'], dest=root, log=lambda *_: None)
    assert (dense_dir / 'dense_fused.ply').is_file(), 'failed overlapping export must preserve dense_openmvs'
    with pytest.raises(ValueError, match='must not overwrite or contain'):
        project.colmap_from_poses(root, root.parent, log=lambda *_: None)
    re_pkg = project.package_lc360(pkg, tmp_path / 'repack_dir', log=lambda *_: None)
    assert re_pkg.name == 'portable.lc360'


def test_colmap_from_poses_all_camera_models_and_v10_intrinsics(tmp_path):
    """All 10 COLMAP camera models plus v1.0 intrinsics (no per-camera `model`) round-trip cleanly."""
    model_lines = [
        (1, 'SIMPLE_PINHOLE', 320, 240, [250.0, 160.0, 120.0]),
        (2, 'PINHOLE', 320, 240, [250.0, 255.0, 160.0, 120.0]),
        (3, 'SIMPLE_RADIAL', 320, 240, [250.0, 160.0, 120.0, -0.05]),
        (4, 'RADIAL', 320, 240, [250.0, 160.0, 120.0, -0.05, 0.01]),
        (5, 'OPENCV', 320, 240, [250.0, 255.0, 160.0, 120.0, 0.02, -0.03, 0.001, -0.002]),
        (6, 'OPENCV_FISHEYE', 320, 240, [140.0, 141.0, 160.0, 120.0, 0.01, -0.02, 0.003, -0.001]),
        (7, 'FULL_OPENCV', 320, 240, [250.0, 255.0, 160.0, 120.0, 0.01, -0.02, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006]),
        (8, 'SIMPLE_RADIAL_FISHEYE', 320, 240, [140.0, 160.0, 120.0, -0.04]),
        (9, 'RADIAL_FISHEYE', 320, 240, [140.0, 160.0, 120.0, -0.04, 0.008]),
        (10, 'THIN_PRISM_FISHEYE', 320, 320, [100.0, 101.0, 160.0, 160.0, 0.01, -0.02, 0.001, -0.001, 0.002, -0.002, 0.0005, -0.0005]),
    ]
    root = tmp_path / 'all_models'
    (root / 'deliverables').mkdir(parents=True)
    write_ply(root / 'deliverables' / 'cloud.ply',
              np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), np.full((2, 3), 120, np.uint8))
    sparse = root / 'colmap_3dgs' / 'sparse' / '0'
    sparse.mkdir(parents=True)
    cam_txt, img_txt = [], []
    for cid, model, w, h, params in model_lines:
        cam_txt.append(f'{cid} {model} {w} {h} ' + ' '.join(map(str, params)))
        rel = f'cam{cid}/f_0001.jpg'
        img_path = root / 'colmap_3dgs' / 'images' / rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_path), np.full((h, w, 3), 128, np.uint8))
        img_txt += [f'{cid} 1 0 0 0 {-0.1 * cid} 0 0 {cid} {rel}', '']
    (sparse / 'cameras.txt').write_text('\n'.join(cam_txt) + '\n', encoding='utf-8')
    (sparse / 'images.txt').write_text('\n'.join(img_txt) + '\n', encoding='utf-8')

    project.write_project(root, app_version='0.5.0')
    pkg = project.package_lc360(root, tmp_path / 'all_models.lc360', log=lambda *_: None)
    assert validate_project(pkg).level == 2
    rebuilt = project.colmap_from_poses(pkg, tmp_path / 'rebuilt_all', log=lambda *_: None)
    cams, imgs = od.read_colmap_text(rebuilt / 'sparse' / '0')
    assert len(cams) == 10 and len(imgs) == 10
    assert (rebuilt / 'sparse' / '0' / 'cameras.bin').is_file()
    assert (rebuilt / 'sparse' / '0' / 'images.bin').is_file()
    by_model = {spec[0]: spec for spec in cams.values()}
    for _, model, w, h, params in model_lines:
        assert model in by_model
        assert by_model[model][1] == w and by_model[model][2] == h
        np.testing.assert_allclose(by_model[model][3], params, atol=1e-9)

    # Also test v1.0 poses.json where intrinsics entries omit per-camera `model`
    v10_pkg = tmp_path / 'v10.lc360'
    import shutil
    shutil.copytree(pkg, v10_pkg)
    poses_p = v10_pkg / 'cameras' / 'poses.json'
    poses_doc = json.loads(poses_p.read_text(encoding='utf-8'))
    poses_doc['intrinsics'] = {'cam10': {k: v for k, v in poses_doc['intrinsics']['cam10'].items() if k != 'model'}}
    poses_doc['images'] = [im for im in poses_doc['images'] if im['cam'] == 'cam10']
    poses_p.write_text(json.dumps(poses_doc), encoding='utf-8')
    assert validate_project(v10_pkg).level == 2
    rebuilt_v10 = project.colmap_from_poses(v10_pkg, tmp_path / 'rebuilt_v10', log=lambda *_: None)
    cams_v10, imgs_v10 = od.read_colmap_text(rebuilt_v10 / 'sparse' / '0')
    assert len(cams_v10) == 1 and next(iter(cams_v10.values()))[0] == 'THIN_PRISM_FISHEYE'
    assert len(imgs_v10) == 1


def _write_colmap_bin_for_test(sparse_dir: Path, cams: list[tuple], imgs: list[tuple]) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    with open(sparse_dir / 'cameras.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(cams)))
        for cid, mid, w, h, params in cams:
            f.write(struct.pack('<iiQQ', cid, mid, w, h))
            f.write(struct.pack(f'<{len(params)}d', *params))
    with open(sparse_dir / 'images.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(imgs)))
        for iid, cid, name in imgs:
            f.write(struct.pack('<I4d3dI', iid, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cid))
            f.write(name.encode('utf-8') + b'\x00')
            f.write(struct.pack('<Q', 0))


def test_adapt_calibration_to_frames_sfm_and_scaled(tmp_path):
    from raven_app.photometric_rig import calibration_frame_mismatch
    from raven_app.workflow import adapt_calibration_to_frames

    profile_path = Path('configs/profiles/raven_x4_montagem_1.json').resolve()
    profile_orig_bytes = profile_path.read_bytes()

    # 1. Without sparse/0: 3840x3840 profile adapts by proportional scaling to 2880x2880
    out1 = tmp_path / 'scaled_run'
    for cam in ('cam0', 'cam1'):
        (out1 / 'images' / cam).mkdir(parents=True)
        cv2.imwrite(str(out1 / 'images' / cam / 'frame_000001.jpg'), np.zeros((2880, 2880, 3), np.uint8))

    adapted1 = adapt_calibration_to_frames(profile_path, out1)
    assert adapted1 == out1 / 'rig_profile_adapted.json'
    d1 = json.loads(adapted1.read_text(encoding='utf-8'))
    assert d1['intrinsics_source'] == 'scaled'
    assert calibration_frame_mismatch(d1, out1) == ''
    assert d1['cam0_front_intrinsics']['width'] == 2880
    assert d1['cam0_front_intrinsics']['height'] == 2880
    assert abs(d1['cam0_front_intrinsics']['cx'] - 1440.0) < 1e-6
    assert abs(d1['cam0_front_intrinsics']['fx'] - 1081.4854986194812 * 0.75) < 1e-3
    assert profile_path.read_bytes() == profile_orig_bytes

    # 2. With 2880x2880 SfM cameras.bin: exact SfM intrinsics + profile extrinsics
    out2 = tmp_path / 'sfm_run'
    for cam in ('cam0', 'cam1'):
        (out2 / 'images' / cam).mkdir(parents=True)
        cv2.imwrite(str(out2 / 'images' / cam / 'frame_000001.jpg'), np.zeros((2880, 2880, 3), np.uint8))
    p0 = [793.43, 794.21, 1440.0, 1440.0, 0.082, -0.029, -0.0005, 0.0012, 0.011, -0.0028, -0.0021, 0.0007]
    p1 = [791.51, 791.67, 1440.0, 1440.0, 0.082, -0.030, -0.0006, 0.0007, 0.011, -0.0029, 0.0005, 0.0027]
    _write_colmap_bin_for_test(
        out2 / 'sparse' / '0',
        [(1, 10, 2880, 2880, p0), (2, 10, 2880, 2880, p1)],
        [(1, 1, 'cam0/frame_000001.jpg'), (2, 2, 'cam1/frame_000001.jpg')],
    )
    adapted2 = adapt_calibration_to_frames(profile_path, out2)
    d2 = json.loads(adapted2.read_text(encoding='utf-8'))
    assert d2['intrinsics_source'] == 'sfm'
    assert calibration_frame_mismatch(d2, out2) == ''
    assert abs(d2['cam0_front_intrinsics']['fx'] - 793.43) < 1e-6
    assert abs(d2['cam1_rear_intrinsics']['fx'] - 791.51) < 1e-6
    orig_prof = json.loads(profile_path.read_text(encoding='utf-8'))
    assert d2['T_lidar_to_cam0_rigid_4x4'] == orig_prof['T_lidar_to_cam0_rigid_4x4']


def test_direct_poses_with_rejected_rig_does_not_crash_or_touch_alignment(tmp_path):
    from raven_app.timelapse_calibration import direct_poses

    root = tmp_path / 'rejected_rig_run'
    for cam in ('cam0', 'cam1'):
        (root / 'images' / cam).mkdir(parents=True)
        cv2.imwrite(str(root / 'images' / cam / 'frame_000001.jpg'), np.zeros((2880, 2880, 3), np.uint8))
    (root / 'images' / 'frames.json').write_text(json.dumps({
        'time_source': 'insv_timelapse',
        'timestamps': {'cam0/frame_000001.jpg': 5.0, 'cam1/frame_000001.jpg': 5.0},
    }), encoding='utf-8')
    (root / 'slam_raw_1' / 'result').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd').mkdir(parents=True)
    (root / 'slam_raw_1' / 'pcd' / 'all_raw_points.pcd').write_bytes(b'pcd')
    (root / 'slam_raw_1' / 'result' / 'traj.txt').write_text(
        '100.0 0.0 0.0 0.0 0 0 0 1\n110.0 1.0 0.0 0.0 0 0 0 1\n', encoding='utf-8'
    )
    (root / 'active_slam.json').write_text(json.dumps({'relative_directory': 'slam_raw_1'}), encoding='utf-8')
    align_path = root / 'colmap_to_lidar_alignment.json'
    align_content = json.dumps({'quality_status': 'accepted', 'dt_sync_seconds': 3.0})
    align_path.write_text(align_content, encoding='utf-8')
    align_mtime = align_path.stat().st_mtime_ns
    (root / 'rig_calibration.rejected.json').write_text(json.dumps({'quality_status': 'rejected'}), encoding='utf-8')

    poses = direct_poses(root, {'dt_sync_seconds': 3.0}, ['cam0/frame_000001.jpg', 'cam1/frame_000001.jpg'])
    assert 'cam0/frame_000001.jpg' in poses and poses['cam0/frame_000001.jpg'] is not None
    assert 'cam1/frame_000001.jpg' in poses and poses['cam1/frame_000001.jpg'] is not None
    assert align_path.stat().st_mtime_ns == align_mtime
    assert (root / 'rig_profile_adapted.json').is_file()

