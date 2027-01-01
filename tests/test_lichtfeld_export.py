"""Unit tests for the LichtFeld Studio LiDAR dataset exporter."""
from __future__ import annotations

import json
from pathlib import Path
import struct

import cv2
import numpy as np

from raven_app.lichtfeld_export import (
    estimate_oriented_normals,
    export_lichtfeld,
    extract_visual_anchors,
    map_lichtfeld_image_name,
    voxel_downsample_cloud,
    write_ply_xyz_rgb,
)


def _read_ply_header_and_count(ply_path: Path) -> tuple[list[str], int]:
    lines: list[str] = []
    vertex_count = 0
    with ply_path.open('rb') as f:
        while True:
            raw = f.readline()
            if not raw:
                raise AssertionError(f'Missing end_header in {ply_path}')
            line = raw.decode('ascii').strip()
            lines.append(line)
            if line.startswith('element vertex '):
                vertex_count = int(line.split()[-1])
            if line == 'end_header':
                break
    return lines, vertex_count


def test_map_lichtfeld_image_name():
    assert map_lichtfeld_image_name('cam0/frame_0001.jpg') == ('frame_0001_lens1.jpg', True)
    assert map_lichtfeld_image_name('cam1/frame_0001.jpg') == ('frame_0001_lens2.jpg', True)
    assert map_lichtfeld_image_name('front/img_02.png') == ('img_02_lens1.png', True)
    assert map_lichtfeld_image_name('back/img_02.png') == ('img_02_lens2.png', True)
    assert map_lichtfeld_image_name('cam2/aux_01.jpg') == ('cam2_aux_01.jpg', False)
    assert map_lichtfeld_image_name('flat_01.jpg') == ('flat_01.jpg', False)


def test_estimate_oriented_normals_planar_surface():
    rng = np.random.default_rng(42)
    xy = rng.uniform(-5.0, 5.0, size=(400, 2))
    pts = np.column_stack([xy, np.zeros(400, dtype=np.float64)])
    cameras = np.array([[0.0, 0.0, 2.5], [1.0, -1.0, 2.0]], dtype=np.float64)

    normals = estimate_oriented_normals(pts, cameras, k=12)
    assert normals.shape == (400, 3)
    assert normals.dtype == np.float32
    assert np.all(np.isfinite(normals))
    lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-4)
    # Plane z=0 with cameras at z>0 -> normals must point toward +Z.
    assert np.all(normals[:, 2] > 0.999)


def test_voxel_downsample_respects_max_points():
    rng = np.random.default_rng(7)
    pts = rng.uniform(-10.0, 10.0, size=(5000, 3))
    cols = rng.uniform(0.0, 1.0, size=(5000, 3)).astype(np.float32)

    out_pts, out_cols, eff_v = voxel_downsample_cloud(pts, cols, max_points=600)
    assert 0 < len(out_pts) <= 600
    assert len(out_cols) == len(out_pts)
    assert eff_v is not None and eff_v > 0.0
    assert np.all((out_cols >= 0.0) & (out_cols <= 1.0))


def test_extract_visual_anchors_excludes_lidar_voxels():
    lidar = np.array([[0.1, 0.1, 0.1], [1.0, 1.0, 1.0]], dtype=np.float64)
    visual = np.array([
        [0.12, 0.12, 0.12],  # inside 0.25m voxel of lidar[0]
        [25.0, 0.0, 10.0],   # far-field landmark
    ], dtype=np.float64)
    vrgb = np.array([[10, 20, 30], [200, 210, 220]], dtype=np.uint8)

    out_pts, out_rgb = extract_visual_anchors(visual, vrgb, lidar, voxel_size=0.25)
    assert len(out_pts) == 1
    assert np.allclose(out_pts[0], [25.0, 0.0, 10.0])
    assert tuple(out_rgb[0]) == (200, 210, 220)


def test_export_lichtfeld_end_to_end(tmp_path: Path):
    colmap_dir = tmp_path / 'colmap_3dgs'
    sparse_dir = colmap_dir / 'sparse' / '0'
    sparse_dir.mkdir(parents=True)
    (colmap_dir / 'images' / 'cam0').mkdir(parents=True)
    (colmap_dir / 'images' / 'cam1').mkdir(parents=True)
    (colmap_dir / 'masks' / 'cam0').mkdir(parents=True)
    (colmap_dir / 'masks' / 'cam1').mkdir(parents=True)

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    mask[:10, :] = 0
    for cam in ('cam0', 'cam1'):
        cv2.imwrite(str(colmap_dir / 'images' / cam / 'frame_000001.jpg'), img)
        cv2.imwrite(str(colmap_dir / 'masks' / cam / 'frame_000001.jpg.png'), mask)

    (sparse_dir / 'cameras.txt').write_text(
        '# Camera list with one line of data per camera:\n'
        '1 THIN_PRISM_FISHEYE 64 64 30 30 32 32 0.01 -0.005 0 0 0 0 0 0\n'
        '2 THIN_PRISM_FISHEYE 64 64 30 30 32 32 0.01 -0.005 0 0 0 0 0 0\n',
        encoding='utf-8',
    )
    (sparse_dir / 'images.txt').write_text(
        '# Image list with two lines of data per image:\n'
        '1 1 0 0 0 0 0 -2 1 cam0/frame_000001.jpg\n'
        '\n'
        '2 0 0 1 0 0 0 -2 2 cam1/frame_000001.jpg\n'
        '\n',
        encoding='utf-8',
    )

    # Pure LiDAR seed on z=0 plane + fused cloud containing far-field points.
    gx, gy = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
    lidar_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(100)])
    lidar_rgb = np.full((100, 3), 180, dtype=np.uint8)
    write_ply_xyz_rgb(sparse_dir / 'points3D_lidar_only.ply', lidar_pts, lidar_rgb)

    fused_pts = np.vstack([lidar_pts, np.array([[0.0, 0.0, 30.0], [10.0, -8.0, 20.0]])])
    fused_rgb = np.full((len(fused_pts), 3), 210, dtype=np.uint8)
    write_ply_xyz_rgb(sparse_dir / 'points3D.ply', fused_pts, fused_rgb)

    out_dir = export_lichtfeld(colmap_dir, out_dir=tmp_path / 'lfs_out', log=lambda *_: None)

    assert (out_dir / 'images' / 'frame_000001_lens1.jpg').is_file()
    assert (out_dir / 'images' / 'frame_000001_lens2.jpg').is_file()
    assert (out_dir / 'masks' / 'frame_000001_lens1.png').is_file()
    assert (out_dir / 'masks' / 'frame_000001_lens2.png').is_file()

    out_sparse = out_dir / 'sparse' / '0'
    for fname in ('cameras.txt', 'cameras.bin', 'images.txt', 'images.bin', 'points3D.txt', 'points3D.bin'):
        assert (out_sparse / fname).is_file()

    # Check binary images.bin starts with count=2.
    with (out_sparse / 'images.bin').open('rb') as f:
        assert struct.unpack('<Q', f.read(8))[0] == 2

    # Check points3D.ply has normals and 100% LiDAR count (100, excluding visual anchors).
    ply_hdr, vcount = _read_ply_header_and_count(out_sparse / 'points3D.ply')
    assert vcount == 100
    assert 'property float nx' in ply_hdr
    assert 'property float ny' in ply_hdr
    assert 'property float nz' in ply_hdr

    # Check Zone-B visual anchors written separately.
    vis_hdr, vis_count = _read_ply_header_and_count(out_sparse / 'points3D_visual.ply')
    assert vis_count == 2
    assert 'property float nx' not in vis_hdr

    report = json.loads((out_dir / 'lichtfeld_export_report.json').read_text(encoding='utf-8'))
    assert report['images'] == 2
    assert report['masks'] == 2
    assert report['coupled_rig_pairs'] == 1
    assert report['lidar_points_exported'] == 100
    assert report['visual_anchors'] == 2
    assert report['oriented_normals'] is True
    assert report['world_frame'] == 'colmap_y_down'


def test_export_lichtfeld_converts_z_up_to_colmap_y_down(tmp_path: Path):
    from scipy.spatial.transform import Rotation

    colmap_dir = tmp_path / 'colmap_3dgs'
    sparse_dir = colmap_dir / 'sparse' / '0'
    sparse_dir.mkdir(parents=True)
    (colmap_dir / 'images' / 'cam0').mkdir(parents=True)

    cv2.imwrite(str(colmap_dir / 'images' / 'cam0' / 'frame_000001.jpg'), np.full((64, 64, 3), 128, dtype=np.uint8))
    (sparse_dir / 'cameras.txt').write_text(
        '# Camera list with one line of data per camera:\n'
        '1 THIN_PRISM_FISHEYE 64 64 30 30 32 32 0 0 0 0 0 0 0 0\n',
        encoding='utf-8',
    )
    rot_orig = Rotation.from_euler('xyz', [25, -40, 70], degrees=True).as_matrix()
    q_orig = Rotation.from_matrix(rot_orig).as_quat()  # x, y, z, w
    t_orig = np.array([1.2, -0.5, 3.4], dtype=np.float64)
    (sparse_dir / 'images.txt').write_text(
        '# Image list\n'
        f'1 {q_orig[3]:.17g} {q_orig[0]:.17g} {q_orig[1]:.17g} {q_orig[2]:.17g} '
        f'{t_orig[0]:.17g} {t_orig[1]:.17g} {t_orig[2]:.17g} 1 cam0/frame_000001.jpg\n\n',
        encoding='utf-8',
    )

    # Plane z=0 with cameras at +Z height (t_cw fixed -> C_z_up = -rot_orig.T @ t_orig; put camera at z=+2.5)
    cam_c_z_up = np.array([0.0, 0.0, 2.5], dtype=np.float64)
    t_orig = -rot_orig @ cam_c_z_up
    (sparse_dir / 'images.txt').write_text(
        '# Image list\n'
        f'1 {q_orig[3]:.17g} {q_orig[0]:.17g} {q_orig[1]:.17g} {q_orig[2]:.17g} '
        f'{t_orig[0]:.17g} {t_orig[1]:.17g} {t_orig[2]:.17g} 1 cam0/frame_000001.jpg\n\n',
        encoding='utf-8',
    )

    gx, gy = np.meshgrid(np.linspace(-2, 2, 8), np.linspace(-3, 5, 8))
    lidar_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(64)])
    lidar_rgb = np.full((64, 3), 180, dtype=np.uint8)
    write_ply_xyz_rgb(sparse_dir / 'points3D.ply', lidar_pts, lidar_rgb)

    out_dir = export_lichtfeld(colmap_dir, out_dir=tmp_path / 'lfs_out', colmap_y_down=True, log=lambda *_: None)
    out_sparse = out_dir / 'sparse' / '0'

    # Read exported points3D.ply and verify (x, y, z) -> (x, -z, y) and normals point along -Y
    ply_path = out_sparse / 'points3D.ply'
    with ply_path.open('rb') as f:
        while f.readline().decode('ascii').strip() != 'end_header':
            pass
        dt = np.dtype([
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
            ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ], align=False)
        arr = np.fromfile(f, dtype=dt)

    pts_rot = np.column_stack([arr['x'], arr['y'], arr['z']]).astype(np.float64)
    np.testing.assert_allclose(pts_rot[:, 1], 0.0, atol=1e-5)
    assert np.all(arr['ny'] < -0.999)

    # Check camera projection invariance R_cw' @ X' + t_cw' == R_cw @ X + t_cw
    pose_line = [
        l.strip() for l in (out_sparse / 'images.txt').read_text(encoding='utf-8').splitlines()
        if l.strip() and not l.strip().startswith('#')
    ][0].split()
    qw, qx, qy, qz = map(float, pose_line[1:5])
    t_rot = np.array(list(map(float, pose_line[5:8])), dtype=np.float64)
    rot_new = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()

    xc_orig = (rot_orig @ lidar_pts.T).T + t_orig
    xc_new = (rot_new @ pts_rot.T).T + t_rot
    np.testing.assert_allclose(xc_new, xc_orig, atol=1e-5)
