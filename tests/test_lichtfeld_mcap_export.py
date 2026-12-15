"""Unit tests for the LichtFeld Studio LiDAR-SLAM MCAP exporter."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import zstandard as zstd

from raven_app.lichtfeld_mcap_export import (
    McapWriter,
    apply_rotate_180_to_camera_calib,
    build_tersus_calibration_json,
    detect_upside_down_lenses,
    encode_ros1_compressed_image,
    encode_ros1_imu,
    encode_ros1_livox_custom_msg,
    export_lichtfeld_mcap,
    fit_opencv_fisheye_from_intrinsics,
    update_calibration_from_lfs_slam,
)


def _read_u32_str(buf: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from('<I', buf, off)
    off += 4
    return buf[off:off + n].decode('utf-8'), off + n


def test_fit_opencv_fisheye_from_thin_prism():
    intr = {
        'fx': 946.738, 'fy': 945.751, 'cx': 1472.0, 'cy': 1440.0,
        'k1': 0.030519, 'k2': -0.017592, 'p1': 0.001478, 'p2': 0.000178,
        'k3': 0.000785, 'k4': -0.000244, 'sx1': -0.001288, 'sy1': -0.004617,
        'width': 2944, 'height': 2880, 'camera_model': 'THIN_PRISM_FISHEYE',
    }
    fitted, rms_px = fit_opencv_fisheye_from_intrinsics(intr)
    assert fitted['distortion']['model'] == 'OPENCV_FISHEYE'
    assert rms_px < 1.9
    # Joint fit shifts cx/cy to absorb thin-prism decentering (p1, p2, sx1, sy1).
    assert abs(fitted['intrinsic']['cx'] - intr['cx']) > 0.1 or abs(fitted['intrinsic']['cy'] - intr['cy']) > 0.1
    for key in ('k1', 'k2', 'k3', 'k4'):
        assert np.isfinite(fitted['distortion']['params'][key])


def test_build_tersus_calibration_inverts_rigid_extrinsics():
    R_lc = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t_lc = np.array([-0.03, 0.14, 0.10], dtype=np.float64)
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R_lc, t_lc
    T1 = np.eye(4)
    T1[:3, :3], T1[:3, 3] = -R_lc @ np.diag([1.0, -1.0, 1.0]), np.array([-0.07, 0.14, 0.10])

    intr = {
        'fx': 940.0, 'fy': 940.0, 'cx': 1472.0, 'cy': 1440.0,
        'k1': 0.02, 'k2': -0.01, 'k3': 0.0, 'k4': 0.0,
        'width': 2944, 'height': 2880, 'camera_model': 'OPENCV_FISHEYE',
    }
    calib = {
        'cam0_front_intrinsics': intr,
        'cam1_rear_intrinsics': intr,
        'T_lidar_to_cam0_rigid_4x4': T0.tolist(),
        'T_lidar_to_cam1_rigid_4x4': T1.tolist(),
    }
    out, stats = build_tersus_calibration_json(calib)
    assert stats['left_fit_rms_px'] == 0.0
    assert len(out['cameras']) == 2
    assert out['cameras'][0]['name'] == 'left'
    assert out['cameras'][1]['name'] == 'right'

    xf0 = out['cameras'][0]['transform_from_lidar']
    R_cl = np.asarray(xf0['rotation'], dtype=np.float64)
    t_cl = np.asarray(xf0['position'], dtype=np.float64)
    # p_cam = R_cl * p_lidar + t_cl == R_lc^T * (p_lidar - t_lc)
    assert np.allclose(R_cl, R_lc.T, atol=1e-12)
    assert np.allclose(-(R_cl.T @ t_cl), t_lc, atol=1e-12)


def test_mcap_writer_layout_and_ros1_payloads(tmp_path: Path):
    mcap_path = tmp_path / 'data_raw.mcap'
    t0 = 1_700_000_000_000_000_000
    xyz = np.array([[1.0, 2.0, 3.0], [4.0, -1.0, 0.5]], dtype=np.float32)
    off = np.array([0, 50_000_000], dtype=np.uint32)
    refl = np.array([100, 200], dtype=np.uint8)
    line = np.array([0, 15], dtype=np.uint8)

    imu_bytes = encode_ros1_imu(0, t0, (0.01, -0.02, 0.03), (0.1, 0.2, 9.81))
    lid_bytes = encode_ros1_livox_custom_msg(0, t0 + 10_000_000, xyz, off, refl, line)
    img_bytes = encode_ros1_compressed_image(0, t0 + 20_000_000, b'\xff\xd8\xff\xe0TESTJPG', frame_id='cam_left')

    with McapWriter(mcap_path, chunk_target_bytes=64 * 1024) as w:
        s_imu = w.register_schema('sensor_msgs/Imu')
        s_lid = w.register_schema('livox_ros_driver2/CustomMsg')
        s_img = w.register_schema('sensor_msgs/CompressedImage')
        c_imu = w.register_channel(s_imu, '/livox/imu')
        c_lid = w.register_channel(s_lid, '/livox/lidar')
        c_img = w.register_channel(s_img, '/camera/left/jpeg')
        w.add_message(c_imu, 0, t0, imu_bytes)
        w.add_message(c_lid, 0, t0 + 10_000_000, lid_bytes)
        w.add_message(c_img, 0, t0 + 20_000_000, img_bytes)

    raw = mcap_path.read_bytes()
    assert raw[:8] == b'\x89MCAP0\r\n'
    assert raw[-8:] == b'\x89MCAP0\r\n'

    fop, flen, sum_start, sum_off_start, _ = struct.unpack_from('<BQH', raw, len(raw) - 37) if False else (
        raw[len(raw) - 37],
        *struct.unpack_from('<QQQI', raw, len(raw) - 36),
    )
    assert fop == 0x02 and flen == 20 and sum_off_start == 0
    assert sum_start > 8

    # Walk summary records: verify Statistics + ChunkIndex + zstd decompression.
    pos = sum_start
    end = len(raw) - 37
    chunks = []
    stats_msg_count = None
    while pos < end:
        op, rlen = struct.unpack_from('<BQ', raw, pos)
        pos += 9
        body = raw[pos:pos + rlen]
        pos += rlen
        if op == 0x0B:
            stats_msg_count = struct.unpack_from('<Q', body, 0)[0]
        elif op == 0x08:
            c_start, c_end, c_off, c_len = struct.unpack_from('<QQQQ', body, 0)
            chunks.append((c_start, c_end, c_off, c_len))

    assert stats_msg_count == 3
    assert len(chunks) == 1
    _, _, c_off, c_len = chunks[0]
    c_op, c_rlen = struct.unpack_from('<BQ', raw, c_off)
    assert c_op == 0x06 and c_rlen + 9 == c_len
    c_body = raw[c_off + 9:c_off + 9 + c_rlen]
    _, _, uncomp_sz, _ = struct.unpack_from('<QQQI', c_body, 0)
    comp_name, coff = _read_u32_str(c_body, 28)
    assert comp_name == 'zstd'
    (recs_len,) = struct.unpack_from('<Q', c_body, coff)
    uncomp = zstd.ZstdDecompressor().decompress(c_body[coff + 8:coff + 8 + recs_len], max_output_size=uncomp_sz)
    assert len(uncomp) == uncomp_sz

    # Verify Livox tag==0 inside decompressed payload.
    assert b'/livox/lidar' in uncomp
    assert b'\xff\xd8\xff\xe0TESTJPG' in uncomp


def _project_opencv_fisheye(cam: dict, p_lidar: np.ndarray) -> np.ndarray:
    xf = cam['transform_from_lidar']
    R_cl = np.asarray(xf['rotation'], dtype=np.float64)
    t_cl = np.asarray(xf['position'], dtype=np.float64)
    p_cam = (R_cl @ p_lidar.T).T + t_cl
    z = p_cam[:, 2]
    assert np.all(z > 0.1)
    r_xy = np.hypot(p_cam[:, 0], p_cam[:, 1])
    theta = np.arctan2(r_xy, z)
    dp = cam['distortion']['params']
    t2 = theta * theta
    theta_d = theta * (1.0 + t2 * (dp['k1'] + t2 * (dp['k2'] + t2 * (dp['k3'] + t2 * dp['k4']))))
    scale = np.where(r_xy > 1e-12, theta_d / np.maximum(r_xy, 1e-12), 1.0)
    intr = cam['intrinsic']
    u = intr['fl_x'] * p_cam[:, 0] * scale + intr['cx']
    v = intr['fl_y'] * p_cam[:, 1] * scale + intr['cy']
    return np.column_stack([u, v])


def test_apply_rotate_180_to_camera_calib_projection_and_rotation():
    w, h = 640, 480
    # Camera facing +Z_lidar with image +Y_cam inverted (world +Y lidar points down in image).
    R_cl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_cl = np.array([0.05, -0.02, 0.10], dtype=np.float64)
    cam = {
        'name': 'left',
        'width': w,
        'height': h,
        'intrinsic': {'fl_x': 310.0, 'fl_y': 308.0, 'cx': 322.5, 'cy': 237.25},
        'distortion': {'model': 'OPENCV_FISHEYE', 'params': {'k1': 0.02, 'k2': -0.01, 'k3': 0.001, 'k4': -0.0002}},
        'transform_from_lidar': {'rotation': R_cl.tolist(), 'position': t_cl.tolist()},
    }
    rot = apply_rotate_180_to_camera_calib(cam)
    R_new = np.asarray(rot['transform_from_lidar']['rotation'], dtype=np.float64)
    assert np.isclose(np.linalg.det(R_new), 1.0, atol=1e-12)
    assert np.allclose(R_new @ R_new.T, np.eye(3), atol=1e-12)

    rng = np.random.default_rng(42)
    pts = np.column_stack([rng.uniform(-1.5, 1.5, 40), rng.uniform(-1.2, 1.2, 40), rng.uniform(2.0, 8.0, 40)])
    uv0 = _project_opencv_fisheye(cam, pts)
    uv1 = _project_opencv_fisheye(rot, pts)
    expected = np.column_stack([w - uv0[:, 0], h - uv0[:, 1]])
    assert np.allclose(uv1, expected, atol=1e-9)


def test_detect_upside_down_lenses_from_imu_gravity():
    # World +Z is up -> g_up = [0, 0, 9.81]. Left camera has +Y_cam = +Z_lidar (upside down).
    cam_left = {
        'name': 'left',
        'width': 640,
        'height': 480,
        'intrinsic': {'fl_x': 300.0, 'fl_y': 300.0, 'cx': 320.0, 'cy': 240.0},
        'transform_from_lidar': {
            'rotation': [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            'position': [0.0, 0.0, 0.0],
        },
    }
    cam_right = {
        'name': 'right',
        'width': 640,
        'height': 480,
        'intrinsic': {'fl_x': 300.0, 'fl_y': 300.0, 'cx': 320.0, 'cy': 240.0},
        'transform_from_lidar': {
            'rotation': [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            'position': [0.0, 0.0, 0.0],
        },
    }
    cal = {
        'imu': [{'is_calibrated': True, 'lidar_to_imu_transform': {'rotation': np.eye(3).tolist(), 'position': [0, 0, 0]}}],
        'cameras': [cam_left, cam_right],
    }
    assert detect_upside_down_lenses(cal, np.array([0.0, 0.0, 9.81])) == [True, True]
    cal['cameras'] = [apply_rotate_180_to_camera_calib(c) for c in cal['cameras']]
    assert detect_upside_down_lenses(cal, np.array([0.0, 0.0, 9.81])) == [False, False]


def test_end_to_end_export_rotates_180_and_exports_masks(tmp_path: Path):
    from rosbags.rosbag1 import Writer as Bag1Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    Header = ts.types['std_msgs/msg/Header']
    Time = ts.types['builtin_interfaces/msg/Time']
    Imu = ts.types['sensor_msgs/msg/Imu']
    Quat = ts.types['geometry_msgs/msg/Quaternion']
    Vec3 = ts.types['geometry_msgs/msg/Vector3']
    PointCloud2 = ts.types['sensor_msgs/msg/PointCloud2']
    PointField = ts.types['sensor_msgs/msg/PointField']

    proj = tmp_path / 'proj'
    (proj / 'images' / 'cam0').mkdir(parents=True)
    (proj / 'images' / 'cam1').mkdir(parents=True)
    (proj / 'masks' / 'cam0').mkdir(parents=True)
    (proj / 'masks' / 'cam1').mkdir(parents=True)

    bag_path = proj / 'LIDAR_test.bag'
    t0_ns = 1_700_000_000_000_000_000
    pts_data = np.array([1.0, 2.0, 3.0, 100.0, 2.0, -1.0, 1.5, 120.0], dtype='<f4').tobytes()
    fields = [
        PointField(name='x', offset=0, datatype=7, count=1),
        PointField(name='y', offset=4, datatype=7, count=1),
        PointField(name='z', offset=8, datatype=7, count=1),
        PointField(name='intensity', offset=12, datatype=7, count=1),
    ]
    cov0 = np.zeros(9, dtype=np.float64)
    with Bag1Writer(bag_path) as bw:
        c_imu = bw.add_connection('/vanjee_imu_packets', Imu.__msgtype__, typestore=ts)
        c_lid = bw.add_connection('/vanjee_722z', PointCloud2.__msgtype__, typestore=ts)
        for k in range(3):
            tns = t0_ns + k * 10_000_000
            hdr = Header(seq=k, stamp=Time(sec=tns // 1_000_000_000, nanosec=tns % 1_000_000_000), frame_id='imu')
            msg_imu = Imu(
                header=hdr,
                orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0),
                orientation_covariance=cov0,
                angular_velocity=Vec3(x=0.0, y=0.0, z=0.0),
                angular_velocity_covariance=cov0,
                linear_acceleration=Vec3(x=0.0, y=0.0, z=9.81),
                linear_acceleration_covariance=cov0,
            )
            bw.write(c_imu, tns, ts.serialize_ros1(msg_imu, Imu.__msgtype__))

        hdr_l = Header(seq=0, stamp=Time(sec=t0_ns // 1_000_000_000, nanosec=t0_ns % 1_000_000_000), frame_id='lidar')
        msg_lid = PointCloud2(
            header=hdr_l,
            height=1,
            width=2,
            fields=fields,
            is_bigendian=False,
            point_step=16,
            row_step=32,
            data=np.frombuffer(pts_data, dtype=np.uint8),
            is_dense=True,
        )
        bw.write(c_lid, t0_ns, ts.serialize_ros1(msg_lid, PointCloud2.__msgtype__))

    W, H = 64, 48
    img0 = np.full((H, W, 3), 20, dtype=np.uint8)
    img0[0:10, 0:10] = (0, 250, 0)       # bright green in top-left -> becomes bottom-right
    img0[H - 10:H, W - 10:W] = (0, 0, 250)  # bright red in bottom-right -> becomes top-left
    img1 = np.full((H, W, 3), 40, dtype=np.uint8)
    img1[H - 10:H, W - 10:W] = (250, 0, 0)

    cv2.imwrite(str(proj / 'images' / 'cam0' / 'frame_000001.jpg'), img0, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
    cv2.imwrite(str(proj / 'images' / 'cam1' / 'frame_000001.jpg'), img1, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

    mask0 = np.zeros((H, W), dtype=np.uint8)
    mask0[H - 12:H, W - 12:W] = 255
    mask1 = np.full((H, W), 255, dtype=np.uint8)
    mask1[0:8, 0:8] = 0
    cv2.imwrite(str(proj / 'masks' / 'cam0' / 'frame_000001.jpg.png'), mask0)
    cv2.imwrite(str(proj / 'masks' / 'cam1' / 'frame_000001.jpg.png'), mask1)

    (proj / 'images' / 'frames.json').write_text(
        json.dumps({
            'timestamps': {
                'cam0/frame_000001.jpg': 0.05,
                'cam1/frame_000001.jpg': 0.05,
            }
        }),
        encoding='utf-8',
    )
    intr = {'fx': 30.0, 'fy': 30.0, 'cx': 31.0, 'cy': 22.0, 'k1': 0.0, 'k2': 0.0, 'k3': 0.0, 'k4': 0.0,
            'width': W, 'height': H, 'camera_model': 'OPENCV_FISHEYE'}
    (proj / 'rig_calibration.json').write_text(
        json.dumps({
            'cam0_front_intrinsics': intr,
            'cam1_rear_intrinsics': intr,
            'T_lidar_to_cam0_rigid_4x4': np.eye(4).tolist(),
            'T_lidar_to_cam1_rigid_4x4': np.eye(4).tolist(),
        }),
        encoding='utf-8',
    )

    out_dir = tmp_path / 'out_mcap'
    export_lichtfeld_mcap(proj, out_dir=out_dir, rotate_180='always', include_masks=True)

    # Verify rotated mask PNG in masks/lens0/frame_000000.png
    out_m0 = cv2.imread(str(out_dir / 'masks' / 'lens0' / 'frame_000000.png'), cv2.IMREAD_GRAYSCALE)
    assert out_m0 is not None
    assert np.array_equal(out_m0, cv2.rotate(mask0, cv2.ROTATE_180))
    assert out_m0[0, 0] == 255 and out_m0[H - 1, W - 1] == 0

    manifest = json.loads((out_dir / 'masks' / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['counts'] == [1, 1]
    assert '0' in manifest['lenses'] and '1' in manifest['lenses']

    # Verify rotated JPEG payload inside MCAP (top-left of exported cam_left should be red, near (0,0,250) BGR).
    raw_mcap = (out_dir / 'data' / 'data_raw.mcap').read_bytes()
    # Extract the sole chunk and decompress to locate the JPEG magic bytes for cam_left & cam_right.
    sum_start = struct.unpack_from('<Q', raw_mcap, len(raw_mcap) - 28)[0]
    pos = sum_start
    c_off = None
    while pos < len(raw_mcap) - 37:
        op, rlen = struct.unpack_from('<BQ', raw_mcap, pos)
        if op == 0x08:
            c_off = struct.unpack_from('<QQQQ', raw_mcap, pos + 9)[2]
            break
        pos += 9 + rlen
    assert c_off is not None
    c_body = raw_mcap[c_off + 9:]
    uncomp_sz = struct.unpack_from('<Q', c_body, 16)[0]
    cname_len = struct.unpack_from('<I', c_body, 28)[0]
    recs_off = 32 + cname_len
    recs_len = struct.unpack_from('<Q', c_body, recs_off)[0]
    uncomp = zstd.ZstdDecompressor().decompress(
        c_body[recs_off + 8:recs_off + 8 + recs_len], max_output_size=uncomp_sz
    )
    marker = b'cam_left'
    idx = uncomp.find(marker)
    assert idx != -1
    soi = uncomp.find(b'\xff\xd8\xff', idx)
    eoi = uncomp.find(b'\xff\xd9', soi)
    assert soi != -1 and eoi != -1
    dec0 = cv2.imdecode(np.frombuffer(uncomp[soi:eoi + 2], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec0 is not None
    assert dec0[2, 2, 2] > 200 and dec0[2, 2, 1] < 40  # red moved to top-left!
    assert dec0[H - 3, W - 3, 1] > 200 and dec0[H - 3, W - 3, 2] < 40  # green moved to bottom-right!

    # Verify calibration.json principal point flipped around (W, H)
    cal_out = json.loads((out_dir / 'info' / 'calibration.json').read_text(encoding='utf-8'))
    assert np.isclose(cal_out['cameras'][0]['intrinsic']['cx'], W - 31.0)
    assert np.isclose(cal_out['cameras'][0]['intrinsic']['cy'], H - 22.0)

    # Verify run_lfs_slam.py is valid Python syntax and does not depend on numpy/cv2
    script_src = (out_dir / 'run_lfs_slam.py').read_text(encoding='utf-8')
    ast.parse(script_src)
    assert 'numpy' not in script_src and 'cv2' not in script_src


def _write_images_bin(path: Path, records: list[tuple[int, np.ndarray, np.ndarray, str]]) -> None:
    buf = bytearray(struct.pack('<Q', len(records)))
    for img_id, R_cw, t_cw, name in records:
        qx, qy, qz, qw = Rotation.from_matrix(R_cw).as_quat()
        buf.extend(struct.pack('<I4d3dI', img_id, qw, qx, qy, qz, *t_cw.tolist(), 1))
        buf.extend(name.encode('utf-8') + b'\x00')
        buf.extend(struct.pack('<Q', 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_update_calibration_from_lfs_slam_recovers_stereo_and_rigid_matrices(tmp_path: Path):
    intr = {
        'fx': 940.0, 'fy': 940.0, 'cx': 1472.0, 'cy': 1440.0,
        'k1': 0.02, 'k2': -0.01, 'k3': 0.0, 'k4': 0.0,
        'width': 2944, 'height': 2880, 'camera_model': 'OPENCV_FISHEYE',
    }
    T0_init = np.eye(4, dtype=np.float64)
    T0_init[:3, :3] = Rotation.from_euler('xyz', [10.0, 90.0, -5.0], degrees=True).as_matrix()
    T0_init[:3, 3] = np.array([-0.03, 0.14, 0.10])

    # Ground-truth cam1 has a +10mm translation & 0.5-deg perturbation relative to initial T1.
    T1_true = np.eye(4, dtype=np.float64)
    T1_true[:3, :3] = (
        Rotation.from_euler('xyz', [-10.0, -90.0, 5.0], degrees=True).as_matrix()
        @ Rotation.from_euler('xyz', [0.3, -0.4, 0.0], degrees=True).as_matrix()
    )
    T1_true[:3, 3] = np.array([-0.07, 0.14, 0.10]) + np.array([0.006, -0.008, 0.0])

    T1_init = np.eye(4, dtype=np.float64)
    T1_init[:3, :3] = Rotation.from_euler('xyz', [-10.0, -90.0, 5.0], degrees=True).as_matrix()
    T1_init[:3, 3] = np.array([-0.07, 0.14, 0.10])

    src_calib_path = tmp_path / 'rig_calibration.json'
    src_calib = {
        'cam0_front_intrinsics': intr,
        'cam1_rear_intrinsics': intr,
        'T_lidar_to_cam0_rigid_4x4': T0_init.tolist(),
        'T_lidar_to_cam1_rigid_4x4': T1_init.tolist(),
    }
    src_calib_path.write_text(json.dumps(src_calib), encoding='utf-8')

    # Simulate MCAP calibration.json with 180-deg rotation on both lenses.
    mcap_dir = tmp_path / 'mcap'
    (mcap_dir / 'info').mkdir(parents=True)
    cal_json, _ = build_tersus_calibration_json(src_calib)
    cal_json['cameras'] = [apply_rotate_180_to_camera_calib(c) for c in cal_json['cameras']]
    (mcap_dir / 'info' / 'calibration.json').write_text(json.dumps(cal_json), encoding='utf-8')
    (mcap_dir / 'mcap_export_report.json').write_text(
        json.dumps({'source_calibration': str(src_calib_path), 'rotated_180': [True, True]}),
        encoding='utf-8',
    )

    # True rotated camera-to-lidar transforms for the synthetic SLAM pairs.
    S4 = np.diag([-1.0, -1.0, 1.0, 1.0])
    T0_rot_true = T0_init @ S4
    T1_rot_true = T1_true @ S4

    records = []
    img_id = 1
    for pid in range(5):
        T_wl = np.eye(4, dtype=np.float64)
        T_wl[:3, :3] = Rotation.from_euler('z', pid * 15.0, degrees=True).as_matrix()
        T_wl[:3, 3] = np.array([pid * 0.5, 0.0, 0.0])
        for lens, T_lc_rot in ((0, T0_rot_true), (1, T1_rot_true)):
            T_wc = T_wl @ T_lc_rot
            T_cw = np.linalg.inv(T_wc)
            records.append((img_id, T_cw[:3, :3], T_cw[:3, 3], f'rig_{pid:012d}_lens{lens + 1}.jpg'))
            img_id += 1

    slam_dir = tmp_path / 'slam_out'
    _write_images_bin(slam_dir / 'sparse' / '0' / 'images.bin', records)

    out_path, summary = update_calibration_from_lfs_slam(slam_dir, mcap_dir)
    assert summary['method'] == 'symmetric_exact_stereo'
    updated = json.loads(out_path.read_text(encoding='utf-8'))

    for key in ('T_lidar_to_cam0_rigid_4x4', 'T_lidar_to_cam1_rigid_4x4'):
        T_m = np.asarray(updated[key], dtype=np.float64)
        assert T_m.shape == (4, 4)
        assert np.isclose(np.linalg.det(T_m[:3, :3]), 1.0, atol=1e-9)
        assert np.allclose(T_m[:3, :3] @ T_m[:3, :3].T, np.eye(3), atol=1e-9)

    # Re-export the updated calibration and rotate 180°: its stereo relative transform T_c0_c1 must match ground truth.
    cal_re, _ = build_tersus_calibration_json(updated)
    cal_re['cameras'] = [apply_rotate_180_to_camera_calib(c) for c in cal_re['cameras']]

    def _to_T_lc(cam: dict) -> np.ndarray:
        xf = cam['transform_from_lidar']
        R_cl = np.asarray(xf['rotation'], dtype=np.float64)
        t_cl = np.asarray(xf['position'], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_cl.T
        T[:3, 3] = -(R_cl.T @ t_cl)
        return T

    T_c0_c1_recovered = np.linalg.inv(_to_T_lc(cal_re['cameras'][0])) @ _to_T_lc(cal_re['cameras'][1])
    T_c0_c1_gt = np.linalg.inv(T0_rot_true) @ T1_rot_true
    err_trans_mm = np.linalg.norm(T_c0_c1_recovered[:3, 3] - T_c0_c1_gt[:3, 3]) * 1000.0
    err_rot_deg = Rotation.from_matrix(T_c0_c1_recovered[:3, :3].T @ T_c0_c1_gt[:3, :3]).magnitude() * 180.0 / np.pi
    assert err_trans_mm < 1e-4
    assert err_rot_deg < 1e-4


def test_moving_start_imu_leadin_and_stationary_no_leadin(tmp_path: Path):
    from rosbags.rosbag1 import Writer as Bag1Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    Header = ts.types['std_msgs/msg/Header']
    Time = ts.types['builtin_interfaces/msg/Time']
    Imu = ts.types['sensor_msgs/msg/Imu']
    Quat = ts.types['geometry_msgs/msg/Quaternion']
    Vec3 = ts.types['geometry_msgs/msg/Vector3']
    PointCloud2 = ts.types['sensor_msgs/msg/PointCloud2']
    PointField = ts.types['sensor_msgs/msg/PointField']

    fields = [
        PointField(name='x', offset=0, datatype=7, count=1),
        PointField(name='y', offset=4, datatype=7, count=1),
        PointField(name='z', offset=8, datatype=7, count=1),
        PointField(name='intensity', offset=12, datatype=7, count=1),
    ]
    pts_data = np.array([1.0, 2.0, 3.0, 100.0, 2.0, -1.0, 1.5, 120.0], dtype='<f4').tobytes()
    cov0 = np.zeros(9, dtype=np.float64)
    intr = {'fx': 30.0, 'fy': 30.0, 'cx': 32.0, 'cy': 24.0, 'k1': 0.0, 'k2': 0.0, 'k3': 0.0, 'k4': 0.0,
            'width': 64, 'height': 48, 'camera_model': 'OPENCV_FISHEYE'}

    def _build_proj(name: str, moving: bool) -> Path:
        proj = tmp_path / name
        (proj / 'images' / 'cam0').mkdir(parents=True)
        (proj / 'images' / 'cam1').mkdir(parents=True)
        img = np.full((48, 64, 3), 120, dtype=np.uint8)
        cv2.imwrite(str(proj / 'images' / 'cam0' / 'frame_000001.jpg'), img)
        cv2.imwrite(str(proj / 'images' / 'cam1' / 'frame_000001.jpg'), img)
        (proj / 'images' / 'frames.json').write_text(
            json.dumps({'timestamps': {'cam0/frame_000001.jpg': 0.05, 'cam1/frame_000001.jpg': 0.05}}),
            encoding='utf-8',
        )
        (proj / 'rig_calibration.json').write_text(
            json.dumps({
                'cam0_front_intrinsics': intr,
                'cam1_rear_intrinsics': intr,
                'T_lidar_to_cam0_rigid_4x4': np.eye(4).tolist(),
                'T_lidar_to_cam1_rigid_4x4': np.eye(4).tolist(),
            }),
            encoding='utf-8',
        )
        bag_path = proj / 'LIDAR_test.bag'
        t0_ns = 1_700_000_000_000_000_000
        with Bag1Writer(bag_path) as bw:
            c_imu = bw.add_connection('/vanjee_imu_packets', Imu.__msgtype__, typestore=ts)
            c_lid = bw.add_connection('/vanjee_722z', PointCloud2.__msgtype__, typestore=ts)
            for k in range(100):
                tns = t0_ns + k * 5_000_000
                gz = float(0.8 * np.sin(0.3 * k)) if moving else 0.0
                hdr = Header(seq=k, stamp=Time(sec=tns // 1_000_000_000, nanosec=tns % 1_000_000_000), frame_id='imu')
                msg_imu = Imu(
                    header=hdr,
                    orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0),
                    orientation_covariance=cov0,
                    angular_velocity=Vec3(x=0.0, y=0.0, z=gz),
                    angular_velocity_covariance=cov0,
                    linear_acceleration=Vec3(x=0.0, y=0.0, z=9.81),
                    linear_acceleration_covariance=cov0,
                )
                bw.write(c_imu, tns, ts.serialize_ros1(msg_imu, Imu.__msgtype__))
            hdr_l = Header(seq=0, stamp=Time(sec=t0_ns // 1_000_000_000, nanosec=t0_ns % 1_000_000_000), frame_id='lidar')
            msg_lid = PointCloud2(
                header=hdr_l, height=1, width=2, fields=fields, is_bigendian=False,
                point_step=16, row_step=32, data=np.frombuffer(pts_data, dtype=np.uint8), is_dense=True,
            )
            bw.write(c_lid, t0_ns, ts.serialize_ros1(msg_lid, PointCloud2.__msgtype__))
        return proj

    moving_proj = _build_proj('proj_moving', moving=True)
    stationary_proj = _build_proj('proj_stationary', moving=False)

    out_moving = export_lichtfeld_mcap(moving_proj, out_dir=tmp_path / 'out_moving', include_masks=False, rotate_180='never')
    rep_moving = json.loads((out_moving / 'mcap_export_report.json').read_text(encoding='utf-8'))
    assert rep_moving['imu_moving_start_leadin_samples'] == 100
    assert rep_moving['imu_samples'] == 200

    out_stat = export_lichtfeld_mcap(stationary_proj, out_dir=tmp_path / 'out_stat', include_masks=False, rotate_180='never')
    rep_stat = json.loads((out_stat / 'mcap_export_report.json').read_text(encoding='utf-8'))
    assert rep_stat['imu_moving_start_leadin_samples'] == 0
    assert rep_stat['imu_samples'] == 100
