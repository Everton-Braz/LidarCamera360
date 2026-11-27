"""Unit tests for auxiliary-camera alignment, fast/hardlink-safe sky masks, and OpenMVS .dmap export."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from raven_app import mesh_normals as mn
from raven_app import openmvs_dense as od
from raven_app import photo_refine as pr


def _write_images_bin(path: Path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(entries)))
        for iid, cid, name, pts2d, pids in entries:
            f.write(struct.pack('<I4d3dI', iid, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cid))
            f.write(name.encode('utf-8') + b'\x00')
            f.write(struct.pack('<Q', len(pids)))
            for (x, y), pid in zip(pts2d, pids):
                f.write(struct.pack('<ddq', float(x), float(y), int(pid)))


def _encode_oct_normals(n: np.ndarray) -> np.ndarray:
    l1 = np.abs(n).sum(axis=-1, keepdims=True)
    invalid = l1[..., 0] <= 0.0
    p = np.divide(n, l1, out=np.zeros_like(n), where=l1 > 0)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    folded = z < 0.0
    xf = np.where(folded, np.copysign(1.0 - np.abs(y), x), x)
    yf = np.where(folded, np.copysign(1.0 - np.abs(x), y), y)
    oct_n = np.floor(np.clip(np.stack([xf, yf], axis=-1), -1.0, 1.0) * 32767.0 + 0.5).astype(np.int16)
    oct_n[invalid] = -32768
    return oct_n


def _write_dmap_d2(path: Path, *, w: int, h: int, dw: int, dh: int, depth: np.ndarray,
                   normals: np.ndarray | None = None, conf: np.ndarray | None = None,
                   spherical: bool = False, depth_exp: int = -2):
    content = od._DMAP_HAS_DEPTH
    if normals is not None:
        content |= od._DMAP_HAS_NORMAL
    if conf is not None:
        content |= od._DMAP_HAS_CONF
    if spherical:
        content |= od._DMAP_SPHERICAL
    conf_scale = 2.0
    fname = b'images/00000.jpg'
    hdr = bytearray()
    hdr.extend(b'D2')
    hdr.extend(struct.pack('<Bb', content, depth_exp))
    hdr.extend(struct.pack('<4I', w, h, dw, dh))
    hdr.extend(struct.pack('<3f', 0.5, 20.0, conf_scale))
    hdr.extend(struct.pack('<H', len(fname)))
    hdr.extend(fname)
    hdr.extend(struct.pack('<I2I', 2, 0, 1))
    hdr.extend(np.eye(3, dtype='<f8').tobytes())
    hdr.extend(np.eye(3, dtype='<f8').tobytes())
    hdr.extend(np.zeros(3, dtype='<f8').tobytes())
    depth_f16 = np.ldexp(depth.astype(np.float32), -depth_exp).astype('<f2')
    hdr.extend(depth_f16.tobytes())
    if normals is not None:
        hdr.extend(_encode_oct_normals(normals).astype('<i2').tobytes())
    if conf is not None:
        u8 = np.clip(np.rint(conf / conf_scale * 255.0), 0, 255).astype(np.uint8)
        hdr.extend(u8.tobytes())
    path.write_bytes(bytes(hdr))


@pytest.mark.parametrize('aux_model,aux_params', [
    ('PINHOLE', [1600.0, 1600.0, 960.0, 540.0]),
    ('OPENCV', [1600.0, 1600.0, 960.0, 540.0, 0.02, -0.03, 0.0005, -0.0005]),
])
def test_refine_auxiliary_cameras_fixes_bow_and_ignores_bad_rig_frame(tmp_path, aux_model, aux_params):
    rng = np.random.default_rng(123)
    # Build dense planar LiDAR wall at y = 8.0 and ground at z = -1.0 (0.05 m spacing -> >=12 pts within r=0.25 m)
    gx, gz = np.meshgrid(np.linspace(-6.0, 18.0, 480), np.linspace(-1.5, 3.5, 100))
    lidar_wall = np.column_stack([gx.ravel(), np.full(gx.size, 8.0), gz.ravel()])
    gx2, gy2 = np.meshgrid(np.linspace(-6.0, 18.0, 480), np.linspace(1.0, 8.0, 140))
    lidar_ground = np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, -1.0)])
    lidar_xyz = np.vstack([lidar_wall, lidar_ground])

    # Create 3D feature points on wall and ground
    n_pts = 160
    pts_wall = np.column_stack([rng.uniform(-4.0, 16.0, n_pts // 2),
                                np.full(n_pts // 2, 8.0),
                                rng.uniform(-0.8, 3.0, n_pts // 2)])
    pts_ground = np.column_stack([rng.uniform(-4.0, 16.0, n_pts - n_pts // 2),
                                  rng.uniform(2.0, 7.5, n_pts - n_pts // 2),
                                  np.full(n_pts - n_pts // 2, -1.0)])
    X_true = np.vstack([pts_wall, pts_ground])

    # Camera rotation looking along +y (x_cam=+x_w, y_cam=-z_w, z_cam=+y_w)
    R_look_y = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [0.0, 1.0, 0.0]], dtype=np.float64)
    fish_params = [420.0, 420.0, 500.0, 500.0] + [0.0] * 8
    cameras = {
        1: ('THIN_PRISM_FISHEYE', 1000, 1000, fish_params),
        3: (aux_model, 1920, 1080, aux_params),
    }

    # Fixed primary cam0 frames along X in [0, 12], plus 1 mis-registered SfM frame
    images = []
    track_entries = []
    iid = 1
    for i, x_pos in enumerate(np.linspace(0.0, 12.0, 7)):
        C_true = np.array([x_pos, 0.0, 0.2])
        name = f'cam0/frame_{i + 1:06d}.jpg'
        images.append((name, 1, R_look_y.copy(), C_true.copy()))
        Xc = (X_true - C_true) @ R_look_y.T
        px = pr.project_thin_prism(Xc, np.tile(fish_params, (len(X_true), 1)))
        in_view = (Xc[:, 2] > 0.5) & (px[:, 0] > 20) & (px[:, 0] < 980) & (px[:, 1] > 20) & (px[:, 1] < 980)
        if i == 0:
            # Corrupt pixel observations of frame 1 to simulate a mis-registered SfM frame
            bad_px = px[in_view] + np.array([350.0, -240.0])
            track_entries.append((iid, 1, name, bad_px, np.flatnonzero(in_view)))
        else:
            track_entries.append((iid, 1, name, px[in_view], np.flatnonzero(in_view)))
        iid += 1

    # Auxiliary cam2 frames along X in [-1, 13], corrupted by +8 cm Z bow
    aux_xs = np.linspace(-1.0, 13.0, 15)
    for j, x_pos in enumerate(aux_xs):
        C_true = np.array([x_pos, 0.5, 0.0])
        name = f'cam2/frame_{j + 1:06d}.jpg'
        # Bow: +8 cm vertical error & 0.4 deg pitch bow in middle/ends
        bow_z = 0.08 * (0.6 + 0.4 * np.sin(np.pi * j / (len(aux_xs) - 1)))
        C_bow = C_true + np.array([0.02, -0.01, bow_z])
        images.append((name, 3, R_look_y.copy(), C_bow))
        Xc = (X_true - C_true) @ R_look_y.T
        px, ok = pr._project_aux(Xc, aux_model, aux_params)
        in_view = ok & (px[:, 0] > 10) & (px[:, 0] < 1910) & (px[:, 1] > 10) & (px[:, 1] < 1070)
        track_entries.append((iid, 3, name, px[in_view], np.flatnonzero(in_view)))
        iid += 1

    run_dir = tmp_path / 'run'
    _write_images_bin(run_dir / 'sparse' / '0' / 'images.bin', track_entries)

    new_images, report = pr.refine_auxiliary_cameras(cameras, images, run_dir=run_dir, lidar_xyz=lidar_xyz)
    assert report['status'] == 'accepted', report
    assert report['lidar_cm_before'] is not None and report['lidar_cm_before'] > 3.0
    assert report['lidar_p90_cm_before'] is not None and report['lidar_p90_cm_before'] > 5.0
    assert report['lidar_cm_after'] is not None and report['lidar_cm_after'] < 1.0
    assert report['held_out_px'] is not None and report['held_out_px'] < 1.0
    # Check that aux camera Z centres actually moved back toward true Z=0.0
    z_err_after = [abs(new_images[k][3][2] - 0.0) for k in range(len(images)) if new_images[k][0].startswith('cam2/')]
    assert np.median(z_err_after) < 0.015


def test_precomputed_sky_remap_equivalence_and_hardlink_safe_combine(tmp_path):
    # Check fisheye + pinhole equivalence between precomputed inv_remap and None
    spec_f = {'kind': 'fisheye', 'width': 200, 'height': 200, 'fx': 200 / od.FISHEYE_FOV,
              'fy': 200 / od.FISHEYE_FOV, 'cx': 99.5, 'cy': 99.5}
    params_f = [110.0, 110.0, 200.0, 200.0] + [0.0] * 8
    sky = np.zeros((200, 200), bool)
    sky[:70, :] = True
    inv_f = od.build_inverse_sky_remap('THIN_PRISM_FISHEYE', 400, 400, params_f, spec_f)
    m_ref = od._sky_mask_original_coords(sky, 'THIN_PRISM_FISHEYE', 400, 400, params_f, spec_f)
    m_fast = od._sky_mask_original_coords(sky, 'THIN_PRISM_FISHEYE', 400, 400, params_f, spec_f, inv_remap=inv_f)
    assert np.array_equal(m_ref, m_fast)

    spec_p = {'kind': 'pinhole', 'width': 320, 'height': 180, 'fx': 260.0, 'fy': 260.0, 'cx': 159.5, 'cy': 89.5}
    params_p = [520.0, 520.0, 320.0, 180.0, 0.02, -0.03, 0.0, 0.0]
    sky_p = np.zeros((180, 320), bool)
    sky_p[:60, :] = True
    inv_p = od.build_inverse_sky_remap('OPENCV', 640, 360, params_p, spec_p)
    mp_ref = od._sky_mask_original_coords(sky_p, 'OPENCV', 640, 360, params_p, spec_p)
    mp_fast = od._sky_mask_original_coords(sky_p, 'OPENCV', 640, 360, params_p, spec_p, inv_remap=inv_p)
    assert np.array_equal(mp_ref, mp_fast)

    # Hardlink safety: _write_image_safe must leave linked source file untouched
    src_mask = tmp_path / 'orig_mask.png'
    dst_mask = tmp_path / 'colmap_mask.png'
    orig_arr = np.full((64, 64), 255, np.uint8)
    od._write_image(src_mask, orig_arr)
    os.link(src_mask, dst_mask)
    new_arr = np.zeros((64, 64), np.uint8)
    new_arr[32:, :] = 255
    od._write_image_safe(dst_mask, new_arr, cv2.IMWRITE_PNG_COMPRESSION, 1)
    assert (cv2.imread(str(src_mask), cv2.IMREAD_GRAYSCALE) == 255).all()
    assert not (cv2.imread(str(dst_mask), cv2.IMREAD_GRAYSCALE)[:32, :] == 255).any()


def test_read_dmap_and_export_dmap_outputs(tmp_path):
    colmap_dir = tmp_path / 'colmap_3dgs'
    work = colmap_dir / 'dense_openmvs' / 'work'
    work.mkdir(parents=True)
    w, h = 640, 360
    dw, dh = 320, 180
    cameras = {1: ('OPENCV', w, h, [520.0, 520.0, 320.0, 180.0, 0.01, -0.02, 0.0, 0.0])}
    specs = od.camera_specs_for(cameras, 320, preserve_pinhole=True)
    pw, ph = specs[1]['width'], specs[1]['height']
    assert (pw, ph) == (320, 180)
    images = [('cam2/frame_000001.jpg', 1, np.eye(3), np.zeros(3))]

    depth = np.full((dh, dw), 4.25, np.float32)
    depth[:20, :] = 0.0
    normals = np.zeros((dh, dw, 3), np.float32)
    normals[20:, :] = [0.0, 0.0, -1.0]
    conf = np.full((dh, dw), 1.5, np.float32)
    dmap_path = work / 'depth0000.geo.dmap'
    _write_dmap_d2(dmap_path, w=pw, h=ph, dw=dw, dh=dh, depth=depth, normals=normals, conf=conf)

    parsed = od.read_dmap(dmap_path)
    assert parsed is not None and parsed['file_type'] == 'D2'
    assert np.allclose(parsed['depth_map'][40, 160], 4.25, atol=0.02)
    assert np.allclose(parsed['normal_map'][40, 160], [0.0, 0.0, -1.0], atol=0.01)
    assert np.allclose(parsed['confidence_map'][40, 160], 1.5, atol=0.02)

    res = od.export_dmap_outputs(work, colmap_dir, cameras, images, specs, export_depths=True, export_normals=True)
    assert res['depths'] == 1 and res['normals'] == 1
    out_dense = colmap_dir / 'dense_openmvs'
    meta = json.loads((out_dense / 'depths' / 'depth_metadata.json').read_text(encoding='utf-8'))
    assert meta['scale_to_meters'] == pytest.approx(0.001) and meta['camera_depth_type']['1'] == 'z'

    depth_png = cv2.imread(str(out_dense / 'depths' / 'cam2' / 'frame_000001.png'), cv2.IMREAD_UNCHANGED)
    assert depth_png.shape == (h, w) and depth_png.dtype == np.uint16
    assert abs(int(depth_png[h // 2, w // 2]) - 4250) < 30

    # Normal map must load identically through mesh_normals._read_map with n_z < 0
    nmap = mn._read_map(mn.normal_map_path(out_dense / 'normals', 'cam2/frame_000001.jpg'), w, h)
    assert nmap is not None and nmap.shape == (h, w, 3)
    assert np.allclose(nmap[h // 2, w // 2], [0.0, 0.0, -1.0], atol=0.03)


def test_fisheye_sky_mask_covers_full_fov_without_outer_ring(tmp_path):
    w = 320
    f = w / od.FISHEYE_FOV
    params = [f, f, w / 2.0, w / 2.0] + [0.0] * 8
    cameras = {1: ('THIN_PRISM_FISHEYE', w, w, params)}
    R_horiz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    images = [('cam0/0.jpg', 1, R_horiz, np.zeros(3))]

    colmap_dir = tmp_path / 'colmap'
    (colmap_dir / 'images' / 'cam0').mkdir(parents=True)
    (colmap_dir / 'masks' / 'cam0').mkdir(parents=True)
    work = tmp_path / 'work'

    # Paint bright blue sky across upper half (up to theta=1.70 rad) and dark grey ground below
    yy, xx = np.mgrid[0:w, 0:w]
    u = (xx + 0.5 - w / 2.0) / f
    v = (yy + 0.5 - w / 2.0) / f
    theta = np.hypot(u, v)
    img = np.zeros((w, w, 3), np.uint8)
    in_lens = theta <= 1.72
    upper = in_lens & (yy < w // 2 - 10)
    lower = in_lens & (yy >= w // 2 - 10)
    img[upper] = (240, 195, 145)
    img[lower] = (70, 72, 75)
    cv2.imwrite(str(colmap_dir / 'images' / 'cam0' / '0.jpg'), img)
    cv2.imwrite(str(colmap_dir / 'masks' / 'cam0' / '0.jpg.png'), np.full((w, w), 255, np.uint8))

    gx, gy = np.meshgrid(np.linspace(-6.0, 6.0, 120), np.linspace(0.5, 8.0, 80))
    surface = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)])
    od.prepare_images(colmap_dir, cameras, images, 256, work, surface=surface, preserve_pinhole=True,
                      export_sky_masks_dir=tmp_path / 'sky_masks', combine_sky_into_masks=True,
                      log=lambda *_: None)

    sky_out = cv2.imread(str(tmp_path / 'sky_masks' / 'cam0' / '0.jpg.png'), cv2.IMREAD_GRAYSCALE)
    merged = cv2.imread(str(colmap_dir / 'masks' / 'cam0' / '0.jpg.png'), cv2.IMREAD_GRAYSCALE)
    work_mask = cv2.imread(str(work / 'masks' / '00000.mask.png'), cv2.IMREAD_GRAYSCALE)

    # Ring band in upper sky (1.53 < theta < 1.68) must be masked out (0) in both sky_masks and merged masks!
    rim_sky = upper & (theta > 1.53) & (theta < 1.68)
    assert rim_sky.sum() > 200
    assert (sky_out[rim_sky] == 0).mean() > 0.90
    assert (merged[rim_sky] == 0).mean() > 0.90
    # OpenMVS internal working mask still crops at MAX_THETA = 1.5
    _, th_w = od.equidistant_rays(256)
    assert (work_mask[th_w > od.MAX_THETA + 0.05] == 0).all()
