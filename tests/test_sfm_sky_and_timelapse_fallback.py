"""Unit and regression tests for pre-SfM sky masking and timelapse fallback."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from raven_app import openmvs_dense as od
from raven_app import workflow
from raven_app.dense_fusion import write_ply
from raven_app.sky_masks import prepare_sfm_sky_masks

PROFILE = json.loads(
    (Path(__file__).resolve().parents[1] / 'configs' / 'profiles' / 'raven_x4_montagem_1.json')
    .read_text(encoding='utf-8')
)


def _write_pcd(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    header = (
        '# .PCD v0.7 - Point Cloud Data file format\n'
        'VERSION 0.7\n'
        'FIELDS x y z\n'
        'SIZE 4 4 4\n'
        'TYPE F F F\n'
        'COUNT 1 1 1\n'
        f'WIDTH {len(pts)}\n'
        'HEIGHT 1\n'
        'VIEWPOINT 0 0 0 1 0 0 0\n'
        f'POINTS {len(pts)}\n'
        'DATA binary\n'
    ).encode('ascii')
    path.write_bytes(header + pts.tobytes())


def _write_trajectory(path: Path, count: int = 21) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        t = float(i) * 0.5
        rows.append(f'{t:.6f} 0.0 0.0 0.0 0.0 0.0 0.0 1.0')
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')


def _street_scene():
    size = od.SKY_SIZE
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    rays = od.equidistant_rays(size)[0] @ R
    t = 5.0 / np.maximum(rays[:, 1], 1e-6)
    built = ((rays * t[:, None])[:, 2] < 3.0) & (rays[:, 1] > 0.02)
    ground = rays[:, 2] < 0.0
    photo = np.full((size * size, 3), (245, 220, 190), np.uint8)
    photo[built] = (140, 130, 120)
    photo[ground] = (80, 85, 90)
    x, z = (a.ravel() for a in np.meshgrid(np.arange(-30, 30, 0.1), np.arange(-1.5, 3.0, 0.1)))
    wall = np.column_stack([x, np.full(x.size, 5.0), z])
    return photo.reshape(size, size, 3), R, wall


def _adapted_fisheye_calib(path: Path, size: int = 416) -> Path:
    cal = json.loads(json.dumps(PROFILE))
    f = size / od.FISHEYE_FOV
    intr = {
        'camera_model': 'THIN_PRISM_FISHEYE',
        'width': size,
        'height': size,
        'fx': f,
        'fy': f,
        'cx': size / 2.0,
        'cy': size / 2.0,
        'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0,
        'k3': 0.0, 'k4': 0.0, 'sx1': 0.0, 'sy1': 0.0,
    }
    cal['cam0_front_intrinsics'] = dict(intr)
    cal['cam1_rear_intrinsics'] = dict(intr)
    # Place cam0 looking along +Y (horizontal) and cam1 looking along -Y
    T0 = np.eye(4)
    T0[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    T1 = np.eye(4)
    T1[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    cal['T_lidar_to_cam0_rigid_4x4'] = T0.tolist()
    cal['T_lidar_to_cam1_rigid_4x4'] = T1.tolist()
    path.write_text(json.dumps(cal), encoding='utf-8')
    return path


def _encode_jpg(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.jpg', image)
    assert ok
    data.tofile(str(path))


def _encode_png(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', mask)
    assert ok
    data.tofile(str(path))


def test_sky_lidar_support_and_mask_reuse():
    photo, R, wall = _street_scene()
    rays, theta = od.equidistant_rays(od.SKY_SIZE)
    inside = theta <= od.FISHEYE_FOV / 2.0

    assert od.sky_lidar_support(R, np.zeros(3), np.zeros((0, 3)), rays, theta, valid_mask=inside) is None
    gx, gy = np.meshgrid(np.arange(-20, 20, 0.08), np.arange(-20, 20, 0.08))
    ceiling = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 2.0)])
    assert od.sky_lidar_support(R, np.zeros(3), np.vstack([wall, ceiling]), rays, theta, valid_mask=inside) is None

    support = od.sky_lidar_support(R, np.zeros(3), wall, rays, theta, valid_mask=inside)
    assert support is not None
    m_direct = od.sky_mask(photo, R, np.zeros(3), wall, rays, theta, valid_mask=inside)
    m_cached = od.sky_mask(photo, R, np.zeros(3), wall, rays, theta, valid_mask=inside, lidar_support=support)
    assert m_direct.any()
    np.testing.assert_array_equal(m_direct, m_cached)


def test_prepare_sfm_sky_masks_indoor_fast_path_skips_jpeg_decode(tmp_path, monkeypatch):
    dataset = tmp_path / 'índice_indoor'
    _write_trajectory(dataset / 'slam_out' / 'result' / 'Raven_3DMakerPro_Scan.txt')
    gx, gy = np.meshgrid(np.arange(-16, 16, 0.08), np.arange(-16, 16, 0.08))
    ceiling = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 2.0)])
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.5)])
    _write_pcd(dataset / 'slam_out' / 'pcd' / 'all_raw_points.pcd', np.vstack([ceiling, floor]))

    W = 416
    timestamps = {}
    for idx in (1, 2):
        for cam in ('cam0', 'cam1'):
            rel = f'{cam}/frame_{idx:06d}.jpg'
            _encode_jpg(dataset / 'images' / rel, np.full((W, W, 3), 200, np.uint8))
            timestamps[rel] = float(idx)
    (dataset / 'images' / 'frames.json').write_text(
        json.dumps({'time_source': 'insv', 'fps': 2.0, 'timestamps': timestamps}), encoding='utf-8'
    )
    base_masks = dataset / 'masks'
    _encode_png(base_masks / 'cam0' / 'frame_000001.jpg.png', np.full((W, W), 255, np.uint8))
    calib = _adapted_fisheye_calib(dataset / 'rig_profile_adapted.json', size=W)

    def fail_decode(*_args, **_kwargs):
        raise AssertionError('JPEG decode should not run on an enclosed indoor scene')

    monkeypatch.setattr(od, '_read_image', fail_decode)
    result = prepare_sfm_sky_masks(dataset, calib, fps=2.0, dt_sync=0.0, base_masks_dir=base_masks, threads=2)
    assert result == base_masks.resolve()
    assert not (dataset / 'sfm_masks').exists()


def test_prepare_sfm_sky_masks_outdoor_combines_and_caches(tmp_path, monkeypatch):
    dataset = tmp_path / 'çan_outdoor'
    _write_trajectory(dataset / 'slam_out' / 'result' / 'Raven_3DMakerPro_Scan.txt')
    photo, _R, wall = _street_scene()
    gx, gy = np.meshgrid(np.arange(-10, 10, 0.25), np.arange(-10, 10, 0.25))
    back_wall = np.column_stack([gx.ravel(), np.full(gx.size, -5.0), (gy.ravel() % 2.0) - 0.5])
    _write_pcd(dataset / 'slam_out' / 'pcd' / 'all_raw_points.pcd', np.vstack([wall, back_wall]))

    W = od.SKY_SIZE
    calib = _adapted_fisheye_calib(dataset / 'rig_profile_adapted.json', size=W)
    timestamps = {}
    for cam in ('cam0', 'cam1'):
        rel = f'{cam}/frame_000001.jpg'
        _encode_jpg(dataset / 'images' / rel, photo)
        timestamps[rel] = 2.0
    (dataset / 'images' / 'frames.json').write_text(
        json.dumps({'time_source': 'insv_timelapse', 'fps': 2.0, 'timestamps': timestamps}), encoding='utf-8'
    )

    base_masks = dataset / 'masks'
    person_mask = np.full((W, W), 255, np.uint8)
    person_mask[W - 80:, W // 2 - 40:W // 2 + 40] = 0
    _encode_png(base_masks / 'cam0' / 'frame_000001.jpg.png', person_mask)
    _encode_png(base_masks / 'cam2' / 'frame_000001.jpg.png', np.full((64, 64), 255, np.uint8))

    out_masks = prepare_sfm_sky_masks(dataset, calib, fps=2.0, dt_sync=0.0, base_masks_dir=base_masks, threads=2)
    assert out_masks == dataset / 'sfm_masks'
    assert (out_masks / 'manifest.json').is_file()
    assert (out_masks / 'cam2' / 'frame_000001.jpg.png').is_file()

    # Original person mask stays untouched (no sky baked into base_masks)
    orig_base = od._read_image(base_masks / 'cam0' / 'frame_000001.jpg.png', cv2.IMREAD_GRAYSCALE)
    assert orig_base[W // 5, W // 2] == 255

    # Combined sfm mask zeros both person box and upper sky while preserving bottom ground/wall corners
    combined = od._read_image(out_masks / 'cam0' / 'frame_000001.jpg.png', cv2.IMREAD_GRAYSCALE)
    assert combined[W - 20, W // 2] == 0
    assert combined[W // 4, W // 2] == 0
    assert combined[W // 2 + 40, W // 2 + 60] == 255

    # Cache hit on second run avoids re-running sky_mask
    monkeypatch.setattr(od, 'sky_mask', lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('expected cache')))
    out_masks2 = prepare_sfm_sky_masks(dataset, calib, fps=2.0, dt_sync=0.0, base_masks_dir=base_masks, threads=2)
    assert out_masks2 == out_masks


def _setup_timelapse_workflow_stub(tmp_path, monkeypatch, *, gyro_dt):
    dataset = tmp_path / 'timelapse_run'
    (dataset / 'slam_out' / 'pcd').mkdir(parents=True)
    (dataset / 'slam_out' / 'result').mkdir(parents=True)
    _write_pcd(dataset / 'slam_out' / 'pcd' / 'all_raw_points.pcd', np.array([[1.0, 2.0, 0.5], [2.0, 1.0, 0.5]]))
    _write_trajectory(dataset / 'slam_out' / 'result' / 'Raven_3DMakerPro_Scan.txt')
    bag = tmp_path / 'scan.bag'
    video = tmp_path / 'camera.insv'
    bag.touch()
    video.touch()

    monkeypatch.setattr(
        'raven_app.bag_io.detect_bag_topics',
        lambda *_args, **_kwargs: {'has_lidar': True, 'has_imu': True, 'has_image': False, 'scanner_type': 'raven'},
    )

    def extract(_video, destination, fps, **_kwargs):
        images = Path(destination) / 'images'
        (images / 'cam0').mkdir(parents=True, exist_ok=True)
        (images / 'cam1').mkdir(parents=True, exist_ok=True)
        (images / 'frames.json').write_text(
            json.dumps({'time_source': 'insv_timelapse', 'fps': fps, 'timestamps': {'cam0/frame_000001.jpg': 1.0}}),
            encoding='utf-8',
        )
        return True

    def fake_sfm(dataset_dir, **_kwargs):
        sparse = Path(dataset_dir) / 'sparse' / '0'
        sparse.mkdir(parents=True, exist_ok=True)
        for fname in ('cameras.bin', 'images.bin', 'points3D.bin'):
            (sparse / fname).write_bytes(b'stub')
        return True

    import scripts.pipeline_auto_calibrator_and_colorizer as pipeline
    monkeypatch.setattr(workflow, 'extract_insv_frames', extract)
    monkeypatch.setattr(workflow, 'auto_sync_imu_gyro', lambda *_args, **_kwargs: gyro_dt)
    monkeypatch.setattr(pipeline, 'run_spirula_sfm_auto', fake_sfm)
    monkeypatch.setattr(
        pipeline,
        'align_colmap_to_lidar',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError('Insufficient consistent timelapse poses after refinement: 100/200 within 0.50 m')
        ),
    )
    calls = {'sfm_colorize': 0, 'recalibrate': 0, 'direct_colorize': 0, 'export': []}
    monkeypatch.setattr(
        pipeline,
        'recalibrate_from_sfm',
        lambda *_args, **_kwargs: calls.__setitem__('recalibrate', calls['recalibrate'] + 1),
    )
    monkeypatch.setattr(
        pipeline,
        'colorize_via_spirula_sfm',
        lambda *_args, **_kwargs: calls.__setitem__('sfm_colorize', calls['sfm_colorize'] + 1),
    )

    def fake_direct(dataset_dir, calib_path, **kwargs):
        calls['direct_colorize'] += 1
        deliv = Path(dataset_dir) / 'deliverables'
        deliv.mkdir(exist_ok=True)
        write_ply(deliv / 'lidar_colored_direct.ply', np.array([[0.0, 0.0, 0.0]]), np.array([[255, 255, 255]], np.uint8))

    monkeypatch.setattr(pipeline, 'colorize_via_direct_rigid', fake_direct)
    monkeypatch.setattr(
        workflow,
        'export_colmap_3dgs',
        lambda *args, **kwargs: calls['export'].append((args, kwargs)),
    )
    return dataset, bag, video, calls


def test_timelapse_falls_back_to_direct_when_gyro_sync_and_profile_are_valid(tmp_path, monkeypatch):
    dataset, bag, video, calls = _setup_timelapse_workflow_stub(tmp_path, monkeypatch, gyro_dt=4.2537)
    rc = workflow.execute_unified_workflow(
        bag,
        video,
        output_dir=dataset,
        method='sfm',
        lio=False,
        recalibrate=True,
        rig_refine='none',
        run_spirula=True,
        mask_persons=False,
        export_ply=True,
        export_pcd=False,
        export_colmap=True,
        process_gps=False,
    )
    assert rc == 0
    assert calls['sfm_colorize'] == 0
    assert calls['recalibrate'] == 0
    assert calls['direct_colorize'] == 1
    assert len(calls['export']) == 1
    assert calls['export'][0][1]['pose_source'] == 'direct'

    align_data = json.loads((dataset / 'colmap_to_lidar_alignment.json').read_text(encoding='utf-8'))
    assert align_data['quality_status'] == 'rejected'
    assert align_data['valid'] is False

    saved_run = json.loads((dataset / 'workflow_config.json').read_text(encoding='utf-8'))['runs'][-1]
    assert saved_run['status'] == 'complete'
    assert saved_run['timelapse_direct_fallback']['stage'] == 'alignment'
    assert saved_run['timelapse_direct_fallback']['dt_sync_seconds'] == pytest.approx(4.2537)


def test_timelapse_still_fails_when_dt_is_not_locked(tmp_path, monkeypatch):
    dataset, bag, video, calls = _setup_timelapse_workflow_stub(tmp_path, monkeypatch, gyro_dt=None)
    with pytest.raises(RuntimeError, match='Timelapse alignment failed'):
        workflow.execute_unified_workflow(
            bag,
            video,
            output_dir=dataset,
            method='sfm',
            lio=False,
            recalibrate=True,
            rig_refine='none',
            run_spirula=True,
            mask_persons=False,
            export_ply=True,
            export_pcd=False,
            export_colmap=True,
            process_gps=False,
        )
    assert calls['direct_colorize'] == 0
    assert calls['export'] == []
