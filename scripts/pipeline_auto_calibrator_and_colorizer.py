#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified pipeline: Auto-Calibração, Sincronização Temporal e Coloração LiDAR-Câmera 360
========================================================================================
Complete integration:
1. Executa o Spirula Studio SfM (spirula.exe) de forma headless (se solicitado ou se sparse não existir).
2. Realiza o alinhamento de alta precisão Sim(3) + ICP dos tie-points do COLMAP contra a nuvem LiDAR.
3. Automatically synchronize the exact time (Δt) entre o vídeo INSV e o SLAM (0 ms de erro) via SfM ou IMU Gyro.
4. Automatically recalibrate and compensate variações mecânicas de aperto do suporte (Yaw/Roll/Pitch).
5. Colorize the point cloud with occlusion via Z-Buffer (960x960) e ponderação de nitidez óptica.
6. Suporta os dois métodos:
   - Method A: SfM Spirula Alinhado (Padrão Ouro, 100% autônomo e aprumado).
   - Method B: Direto Rígido (Rápido, universal para qualquer dataset com o mesmo rig fixo).
"""

import os
import sys
import time
import struct
import json
import math
import argparse
import functools
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp
from scipy.ndimage import minimum_filter
from raven_app.video import frame_time
from raven_app.slam_source import active_slam_dir
from raven_app.person_masks import check_masks_match_frames, load_keep_mask, keep_samples, masked_operator_keep
from raven_app.vulkan_engine import get_vulkan_bin, colorize_views
from raven_app.time_gating import DEFAULT_TIME_WINDOW_S, point_scan_times, window_slice
from raven_app.dynamic_filter import load_static_keep, person_vote_keep, removal_fringe_keep

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SPIRULA_EXE = WORKSPACE_DIR / "spirula" / "spirula.exe"
DEFAULT_CALIB_JSON = WORKSPACE_DIR / "calibracao_rigida_raven_insta360.json"
CALIBRATION_VERSION = 3


def _active_slam_signature(dataset_dir, *, trajectory_path=None, cloud_path=None,
                           include_cloud=None):
    """Fingerprint the exact trajectory/cloud used for an alignment.

    Sample-SfM alignments may use the parent dataset's trajectory without
    copying a multi-gigabyte cloud. In that case the trajectory remains the
    full source signature and the cloud is deliberately omitted.
    """
    trajectory = Path(trajectory_path) if trajectory_path is not None else get_slam_trajectory_path(dataset_dir)
    signature = {'trajectory': str(trajectory.resolve()),
                 'trajectory_mtime_ns': trajectory.stat().st_mtime_ns}
    if include_cloud is None:
        include_cloud = cloud_path is not None
        if cloud_path is None:
            try:
                candidate = active_slam_dir(dataset_dir) / 'pcd' / 'all_raw_points.pcd'
                include_cloud = candidate.is_file()
            except (FileNotFoundError, ValueError):
                include_cloud = False
    if include_cloud:
        cloud = Path(cloud_path) if cloud_path is not None else (
            active_slam_dir(dataset_dir) / 'pcd' / 'all_raw_points.pcd')
        signature.update(cloud=str(cloud.resolve()), cloud_mtime_ns=cloud.stat().st_mtime_ns)
    return signature


# ==============================================================================
# LEITURA DE DADOS
# ==============================================================================

def load_pcd(path, return_mask=False):
    """Load finite XYZ points; with ``return_mask`` also return the per-raw-point finite mask."""
    print(f"[*] Loading PCD cloud: {path.name}...")
    with open(path, "rb") as f:
        header = {}
        for _ in range(100):
            raw_line = f.readline()
            if not raw_line:
                raise ValueError('Truncated PCD header')
            line = raw_line.decode('ascii').strip().split()
            if not line or line[0].startswith('#'):
                continue
            header[line[0]] = line[1:]
            if line[0] == 'DATA':
                break
        else:
            raise ValueError('PCD header exceeds 100 lines')
        if header.get('DATA') != ['binary']:
            raise ValueError('Expected uncompressed binary PCD')
        names = header['FIELDS']
        sizes = list(map(int, header['SIZE']))
        counts = list(map(int, header.get('COUNT', ['1'] * len(names))))
        types = {'F':'f', 'I':'i', 'U':'u'}
        if not (len(names) == len(sizes) == len(counts) == len(header['TYPE'])):
            raise ValueError('Inconsistent PCD field layout')
        formats = [('<' + types[t] + str(s), (c,)) if c != 1 else '<' + types[t] + str(s)
                   for t, s, c in zip(header['TYPE'], sizes, counts)]
        dtype = np.dtype(list(zip(names, formats)))
        n = int(header['POINTS'][0])
        if n <= 0 or not all(name in names for name in ('x','y','z')):
            raise ValueError('PCD must contain points with XYZ fields')
        if os.fstat(f.fileno()).st_size - f.tell() != n * dtype.itemsize:
            raise ValueError('PCD payload size does not match its header')
        data = np.fromfile(f, dtype=dtype, count=n)
        xyz = np.column_stack([data[name] for name in ('x','y','z')]).astype(np.float64)
        mask = np.isfinite(xyz).all(axis=1)
        xyz = xyz[mask]
    print(f"    Loaded points: {len(xyz):,}")
    return (xyz, mask) if return_mask else xyz


def _load_slam_points(dataset_dir, slam_pcd, time_window, remove_dynamic=False):
    """SLAM points (minus moving objects when requested), their scan times or None,
    and the removed points."""
    pts, finite_mask = load_pcd(slam_pcd, return_mask=True)
    times = (point_scan_times(active_slam_dir(dataset_dir), finite_mask)
             if time_window and time_window > 0 else None)
    removed = np.empty((0, 3))
    if remove_dynamic:
        keep = load_static_keep(dataset_dir, finite_mask)
        if keep is not None:
            removed = pts[~keep]
            pts = pts[keep]
            times = times[keep] if times is not None else None
    return pts, times, removed


def _remove_people(pts_lidar, colors, removed, operator_views, images_dir, masks_dir, operator_radius,
                   remove_dynamic, project):
    """Operator, standing-person and stranded-point removal on the coloured cloud."""
    removed = [removed]
    if operator_radius and masks_dir is not None:
        keep = masked_operator_keep(pts_lidar, operator_views, images_dir, masks_dir, operator_radius, project)
        removed.append(pts_lidar[~keep])
        pts_lidar, colors = pts_lidar[keep], colors[keep]
    if remove_dynamic and masks_dir is not None and operator_views:
        keep = person_vote_keep(pts_lidar, operator_views, images_dir, masks_dir, project)
        removed.append(pts_lidar[~keep])
        pts_lidar, colors = pts_lidar[keep], colors[keep]
    if remove_dynamic:
        keep = removal_fringe_keep(pts_lidar, np.concatenate(removed))
        pts_lidar, colors = pts_lidar[keep], colors[keep]
    return pts_lidar, colors


def get_slam_trajectory_path(dataset_dir):
    """Find the SLAM trajectory file dynamically regardless of scanner model."""
    result_dir = active_slam_dir(dataset_dir) / "result"
    for name in ("Eagle_Scan.txt", "Eagle_X6_Scan.txt", "Raven_3DMakerPro_Scan.txt", "trajectory.txt"):
        p = result_dir / name
        if p.is_file():
            return p
    if result_dir.is_dir():
        txts = sorted(result_dir.glob("*.txt"))
        if txts:
            return txts[0]
    return result_dir / "Eagle_Scan.txt"


def load_trajectory(path):
    path = Path(path)
    if not path.is_file():
        # Try finding any trajectory file in the same directory
        if path.parent.is_dir():
            txts = sorted(path.parent.glob("*.txt"))
            if txts:
                path = txts[0]
    print(f"[*] Loading SLAM trajectory: {path.name}...")
    data = np.loadtxt(path)
    timestamps = data[:, 0]
    positions = data[:, 1:4]
    rotations = Rot.from_quat(data[:, 4:8])
    print(f"    Total poses: {len(data):,}, Duration: {timestamps[-1] - timestamps[0]:.2f}s")
    return timestamps, positions, rotations


def load_colmap_cameras(cameras_bin):
    from raven_app.third_camera import _read_colmap_cameras
    return _read_colmap_cameras(cameras_bin)


def _colorization_camera_params(camera):
    """Pack mixed COLMAP models into the native/CPU projection protocol."""
    if camera['model_id'] == 10:
        return camera['params']
    from raven_app.third_camera import _third_camera_intrinsics_from_colmap
    model, intr = _third_camera_intrinsics_from_colmap(camera)
    marker = -999.0 if model == 'PINHOLE' else -998.0 if model == 'OPENCV' else 0.0
    return tuple(float(intr.get(key, 0.0)) for key in
                 ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4')) + (0.0, marker)


def _auxiliary_colorization_camera_params(camera):
    """Pack an auxiliary camera's selected model into the shared CPU/Vulkan protocol."""
    model = str(camera.camera_model or 'PINHOLE').strip().upper()
    intr = camera.intrinsics
    supported = {'PINHOLE', 'OPENCV', 'OPENCV_FISHEYE', 'THIN_PRISM_FISHEYE'}
    if model not in supported:
        raise ValueError(f'Unsupported auxiliary camera model: {camera.camera_model}')

    base = [float(intr[key]) for key in ('fx', 'fy', 'cx', 'cy')]
    if not np.isfinite(base).all() or min(base[:2]) <= 0:
        raise ValueError(f'Invalid auxiliary camera intrinsics for {camera.camera_name}')
    get = lambda key: float(intr.get(key, 0.0))

    if model == 'PINHOLE':
        distortion = [0.0] * 7 + [-999.0]
    elif model == 'OPENCV':
        distortion = [get('k1'), get('k2'), get('p1'), get('p2'), 0.0, 0.0, 0.0, -998.0]
    elif model == 'OPENCV_FISHEYE':
        distortion = [get('k1'), get('k2'), 0.0, 0.0,
                      get('k3'), get('k4'), 0.0, 0.0]
    else:
        distortion = [get(key) for key in
                      ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1')]

    params = tuple(base + distortion)
    if len(params) != 12 or not np.isfinite(params).all():
        raise ValueError(f'Invalid auxiliary camera distortion for {camera.camera_name}')
    return params


def load_colmap_images(images_bin):
    images = []
    with open(images_bin, "rb") as f:
        num_reg = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_reg):
            img_id = struct.unpack("<I", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name = ""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c.decode("ascii")
            n_pts = struct.unpack("<Q", f.read(8))[0]
            f.seek(n_pts * 24, 1)

            R_cw = Rot.from_quat([qx, qy, qz, qw]).as_matrix()
            C = -R_cw.T @ np.array(tvec)
            images.append({
                "img_id": img_id,
                "name": name,
                "cam_id": cam_id,
                "R_cw": R_cw,
                "C": C,
                "tvec": np.array(tvec)
            })
    return images


def load_colmap_points(points_bin):
    pts = []
    rgb = []
    with open(points_bin, "rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            c = struct.unpack("<3B", f.read(3))
            err = struct.unpack("<d", f.read(8))[0]
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(track_len * 8, 1)
            pts.append(xyz)
            rgb.append(c)
    return np.array(pts, dtype=np.float64), np.array(rgb, dtype=np.uint8)


# ==============================================================================
# ALGORITMOS MATEMÁTICOS (SIM3, THIN-PRISM, ICP)
# ==============================================================================

def solve_umeyama_sim3(X, Y):
    """Resolve Y = s * R * X + t (onde Y é métrico LiDAR e X é COLMAP)"""
    n = len(X)
    mu_X = X.mean(axis=0)
    mu_Y = Y.mean(axis=0)
    var_X = np.mean(np.sum((X - mu_X) ** 2, axis=1))

    Sigma = (Y - mu_Y).T @ (X - mu_X) / n
    U, D, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / var_X
    t = mu_Y - s * R @ mu_X

    Y_pred = (s * R @ X.T).T + t
    err = np.linalg.norm(Y - Y_pred, axis=1)
    rmse = np.sqrt(np.mean(err ** 2))
    return s, R, t, rmse


def project_thin_prism(P_v, params):
    """Projeção de pontos 3D da câmera no modelo fisheye Thin Prism de 12 parâmetros"""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = params
    x = P_v[:, 0] / np.maximum(P_v[:, 2], 1e-12)
    y = P_v[:, 1] / np.maximum(P_v[:, 2], 1e-12)
    if sy1 < -997.0:  # Auxiliary pinhole / OpenCV model marker for native RVC views.
        rd2 = x*x + y*y
        radial = 1 + rd2 * (k1 + rd2 * (k2 + rd2 * (k3 + rd2 * k4)))
        xd = x*radial + 2*p1*x*y + p2*(rd2 + 2*x*x)
        yd = y*radial + p1*(rd2 + 2*y*y) + 2*p2*x*y
        u, v = fx*xd + cx, fy*yd + cy
        r = np.hypot(u-cx, v-cy)
    else:
        r = np.hypot(P_v[:, 0], P_v[:, 1])
        theta = np.arctan2(r, P_v[:, 2])
        scale = np.divide(theta, r, out=np.zeros_like(theta), where=r > 1e-12)
        xd, yd = P_v[:, 0] * scale, P_v[:, 1] * scale
        rd2 = theta**2
        radial = 1 + rd2 * (k1 + rd2 * (k2 + rd2 * (k3 + rd2 * k4)))
        du = 2*p1*xd*yd + p2*(rd2 + 2*xd**2) + sx1*rd2
        dv = p1*(rd2 + 2*yd**2) + 2*p2*xd*yd + sy1*rd2
        u, v = fx*(xd*radial + du) + cx, fy*(yd*radial + dv) + cy
    return u, v, r


def project_equirectangular(P_v, width, height):
    """Projeção de pontos 3D da câmera em formato equirretangular (lon/lat 360x180)."""
    x, y, z = P_v[:, 0], P_v[:, 1], P_v[:, 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    r_safe = np.maximum(r, 1e-12)
    lon = np.arctan2(x, z)
    sin_lat = np.clip(y / r_safe, -1.0, 1.0)
    lat = np.arcsin(sin_lat)
    u = (lon / (2.0 * np.pi) + 0.5) * width
    v = (lat / np.pi + 0.5) * height
    return u, v, r


def visible_depths(distances, flat_indices, width, height):
    """Conservative radial-depth test, including adjacent sparse raster cells."""
    depth = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(depth, flat_indices, np.floor(distances * 1000).astype(np.float32) / 1000)
    nearest = minimum_filter(depth.reshape(height, width), size=3,
                             mode='constant', cval=np.inf).ravel()[flat_indices]
    return distances <= nearest + np.maximum(0.03, 0.01 * nearest)


def sample_bilinear(image, u, v):
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    dx, dy = (u-x)[:, None], (v-y)[:, None]
    value = ((1-dx)*(1-dy)*image[y,x] + dx*(1-dy)*image[y,x+1]
             + (1-dx)*dy*image[y+1,x] + dx*dy*image[y+1,x+1])
    return np.clip(value, 0, 255).astype(np.uint8)


def write_ply(path, points, colors_rgb):
    n = len(points)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    arr = np.empty(n, dtype=dt)
    arr["x"] = points[:, 0].astype(np.float32)
    arr["y"] = points[:, 1].astype(np.float32)
    arr["z"] = points[:, 2].astype(np.float32)
    arr["r"] = colors_rgb[:, 0]
    arr["g"] = colors_rgb[:, 1]
    arr["b"] = colors_rgb[:, 2]

    with open(path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    print(f"  [+] Saved PLY: {path.name} ({os.path.getsize(path)/1e6:.2f} MB)")


def write_pcd(path, points, colors_rgb):
    n = len(points)
    rgb_packed = (
        (colors_rgb[:, 0].astype(np.uint32) << 16)
        | (colors_rgb[:, 1].astype(np.uint32) << 8)
        | (colors_rgb[:, 2].astype(np.uint32))
    ).view(np.float32)

    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F U\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")

    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")]
    arr = np.empty(n, dtype=dt)
    arr["x"] = points[:, 0].astype(np.float32)
    arr["y"] = points[:, 1].astype(np.float32)
    arr["z"] = points[:, 2].astype(np.float32)
    arr["rgb"] = rgb_packed

    with open(path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    print(f"  [+] Saved PCD: {path.name} ({os.path.getsize(path)/1e6:.2f} MB)")


# ==============================================================================
# SINCRONIZAÇÃO AUTOMÁTICA VIA IMU GYRO (INSV + ROS BAG)
# ==============================================================================

def sync_via_gyro_cross_correlation(insv_path, bag_path, trj_path):
    """Sincronização temporal automática sub-milissegundo entre INSV e ROS Bag via IMU Gyro"""
    try:
        from rosbags.highlevel import AnyReader
        HEADER_SIZE = 72
        with open(insv_path, "rb") as fin:
            fin.seek(-HEADER_SIZE, 2)
            header = fin.read(HEADER_SIZE)
            extra_size = struct.unpack('<I', header[32:36])[0]
            file_size = fin.seek(0, 2)
            extra_start = file_size - extra_size

            fin.seek(-(HEADER_SIZE + 6 + 250), 2)
            offsets_data = fin.read(250)
            offsets = {}
            for i in range(0, len(offsets_data), 10):
                oid, ofmt, osize, ooff = struct.unpack('<BBII', offsets_data[i:i+10])
                if oid > 0:
                    offsets[oid] = (ofmt, osize, ooff)

            if 3 not in offsets or 4 not in offsets:
                return None
            _, g_size, g_off = offsets[3]
            fin.seek(extra_start + g_off)
            gyro_bytes = fin.read(g_size)

            _, e_size, e_off = offsets[4]
            fin.seek(extra_start + e_off)
            exp_bytes = fin.read(e_size)

        cam_imu = np.frombuffer(gyro_bytes, dtype=[('t', '<u8'), ('ax', '<u2'), ('ay', '<u2'), ('az', '<u2'), ('gx', '<u2'), ('gy', '<u2'), ('gz', '<u2')])
        cam_exp = np.frombuffer(exp_bytes, dtype=[('t', '<u8'), ('exp', '<f8')])
        t_exp0 = cam_exp['t'][0]
        t_cam_s = (cam_imu['t'].astype(np.float64) - t_exp0) / 1e6

        gx = cam_imu['gx'].astype(np.float64) - 32768.0
        gy = cam_imu['gy'].astype(np.float64) - 32768.0
        gz = cam_imu['gz'].astype(np.float64) - 32768.0
        cam_gyro_norm = np.sqrt(gx**2 + gy**2 + gz**2)

        lidar_t, lidar_wx, lidar_wy, lidar_wz = [], [], [], []
        with AnyReader([bag_path]) as reader:
            for conn, ts, raw in reader.messages():
                if 'imu' in conn.topic.lower():
                    msg = reader.deserialize(raw, conn.msgtype)
                    t_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    lidar_t.append(t_sec)
                    lidar_wx.append(msg.angular_velocity.x)
                    lidar_wy.append(msg.angular_velocity.y)
                    lidar_wz.append(msg.angular_velocity.z)

        lidar_t = np.array(lidar_t)
        lidar_norm = np.sqrt(np.array(lidar_wx)**2 + np.array(lidar_wy)**2 + np.array(lidar_wz)**2)

        trj = np.loadtxt(trj_path)
        t_slam_start = trj[0, 0]
        t_lidar_rel = lidar_t - t_slam_start

        fs = 200.0
        t_eval = np.arange(1.0, min(80.0, t_cam_s[-1] - 1.0), 1.0 / fs)
        cam_interp = np.interp(t_eval, t_cam_s, cam_gyro_norm)
        cam_interp -= np.median(cam_interp)

        shifts = np.arange(-30.0, 30.0, 0.005)
        corrs = []
        for shift in shifts:
            t_l_q = t_eval - shift
            valid = (t_l_q >= t_lidar_rel[0]) & (t_l_q <= t_lidar_rel[-1])
            if np.sum(valid) > 1000:
                lid_interp = np.interp(t_l_q[valid], t_lidar_rel, lidar_norm)
                lid_interp -= np.median(lid_interp)
                c = np.corrcoef(cam_interp[valid], lid_interp)[0, 1]
                corrs.append(c)
            else:
                corrs.append(0.0)

        corrs = np.array(corrs)
        best_idx = np.argmax(corrs)
        best_dt = shifts[best_idx]
        best_r = corrs[best_idx]
        if best_r > 0.5:
            print(f"[+] Sincronização IMU Gyro Cross-Correlation bem-sucedida: Δt = {best_dt:.4f}s (Pearson r = {best_r:.4f})")
            return float(best_dt)
        return None
    except Exception as e:
        print(f"[*] Gyro synchronization unavailable ({e}), proceeding...")
        return None


# ==============================================================================
# PIPELINE MÉTODO 1: SPIRULA SFM ALINHADO (PADRÃO OURO)
# ==============================================================================

def get_best_vulkan_device() -> int:
    """Retorna o índice do melhor dispositivo Vulkan (priorizando GPU discreta dedicada como NVIDIA/AMD)."""
    try:
        from raven_app.subprocess_utils import hidden_window_options
        res = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True,
                             timeout=5, **hidden_window_options())
        current_dev = -1
        dev_scores = {}
        for line in res.stdout.splitlines():
            line_str = line.strip()
            if line_str.startswith("GPU") and line_str.endswith(":") and len(line_str) <= 6:
                digits = "".join(filter(str.isdigit, line_str))
                if digits:
                    current_dev = int(digits)
                    dev_scores[current_dev] = 0
            elif current_dev >= 0:
                if "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" in line_str:
                    dev_scores[current_dev] += 100
                if any(k in line_str.lower() for k in ("nvidia", "geforce", "rtx", "radeon")):
                    dev_scores[current_dev] += 50
        if dev_scores:
            best = max(dev_scores, key=dev_scores.get)
            if dev_scores[best] > 0:
                return best
    except Exception:
        pass
    return -1


def _spirula_auxiliary_flags(dataset_dir, auxiliary_cameras=None):
    from raven_app.third_camera import load_third_camera_configs
    if auxiliary_cameras is None:
        config = Path(dataset_dir) / 'third_camera.json'
        auxiliary_cameras = load_third_camera_configs(config) if config.is_file() else []
    flags = []
    for camera in auxiliary_cameras:
        if not camera.enabled or not any((Path(dataset_dir) / 'images' / camera.camera_name).glob('*.jpg')):
            continue
        model = camera.camera_model.lower().replace('_', '-')
        if model not in ('pinhole', 'opencv', 'opencv-fisheye', 'thin-prism-fisheye'):
            raise ValueError(f'Unsupported auxiliary camera model: {camera.camera_model}')
        focal = float(camera.intrinsics['fx'])
        if not math.isfinite(focal) or focal <= 0:
            raise ValueError(f'Invalid focal length for {camera.camera_name}')
        flags.extend(['--camera-model', f'{camera.camera_name}={model}',
                      '--focal', f'{camera.camera_name}={focal:g}'])
        if model != 'pinhole':
            keys = {
                'opencv-fisheye': ('k1', 'k2', 'k3', 'k4'),
                'opencv': ('k1', 'k2', 'p1', 'p2'),
                'thin-prism-fisheye': (
                    'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1'),
            }[model]
            values = ','.join(f'{float(camera.intrinsics.get(key, 0)):g}' for key in keys)
            flags.extend(['--distortion', f'{camera.camera_name}={values}'])
        print(f'[*] SfM camera {camera.camera_name}: {model}, focal prior {focal:g} px')
    return flags


@functools.lru_cache(maxsize=8)
def _spirula_sfm_auto_flags(spirula_bin):
    """The options `sfm auto` accepts, read from its own --help (newer flags are passed only when known)."""
    try:
        from raven_app.subprocess_utils import hidden_window_options
        out = subprocess.run([str(spirula_bin), 'sfm', 'auto', '--help', '--lang', 'en'], capture_output=True,
                             text=True, encoding='utf-8', errors='replace', timeout=60, **hidden_window_options())
        return frozenset(re.findall(r'(--[a-z][a-z0-9-]+)', out.stdout + out.stderr))
    except (OSError, subprocess.SubprocessError, ImportError):
        return frozenset()


def run_spirula_sfm_auto(dataset_dir, quality="medium", auxiliary_cameras=None,
                         force_rebuild=False, allow_partial_calibration=False, masks_dir=None, matcher=None):
    """Executa o Spirula Studio via CLI se a pasta sparse/0 não existir.

    `masks_dir` (white keep, black ignore; `<image>.png`) keeps keypoints off the operator, who moves with
    the rig and would otherwise be matched as a static object. Dark captures get `--image-exposure auto`
    when the Spirula build supports it: only the detectors see the lift, point colours keep the files'."""
    # Optional matcher: SIFT stays the default. 'aliked-lightglue' (or LIDARCAMERA360_SFM_MATCHER) registers about
    # twice the images on CASA 374 and aligns better to the LiDAR, at the cost of a GPU model download and more time.
    matcher = (matcher or os.environ.get('LIDARCAMERA360_SFM_MATCHER') or 'sift').lower()
    dataset_dir = Path(dataset_dir)
    auxiliary_flags = _spirula_auxiliary_flags(dataset_dir, auxiliary_cameras)
    img_dir = dataset_dir / "images"
    sparse_dir = dataset_dir / "sparse" / "0"

    if not force_rebuild and all((sparse_dir / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        _validate_sfm_camera_models(sparse_dir, auxiliary_flags)
        print(f"[+] Existing SfM reconstruction found at: {sparse_dir}")
        return True

    try:
        from raven_app.config import get_spirula_bin
        spirula_bin = get_spirula_bin()
    except Exception:
        spirula_bin = SPIRULA_EXE

    if not spirula_bin.exists():
        print(f"[!] spirula.exe not found at: {spirula_bin}")
        return False

    vulkan_dev = get_best_vulkan_device()
    print("=" * 80)
    print(f" INICIANDO SPIRULA STUDIO SFM (VULKAN GPU HEADLESS, DEVICE: {vulkan_dev if vulkan_dev >= 0 else 'DEFAULT'})...")
    print(f" Executable: {spirula_bin}")
    print(f" Images:     {img_dir}")
    print(f" Quality:    {quality}")
    print("=" * 80)

    manifest_file = dataset_dir / "images" / "frames.json"
    is_equirect = False
    if manifest_file.is_file():
        try:
            is_equirect = json.loads(manifest_file.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
        except Exception:
            pass
    if not is_equirect and not (dataset_dir / "images" / "cam1").is_dir() and (dataset_dir / "images" / "cam0").is_dir():
        first_img = next((dataset_dir / "images" / "cam0").glob("*.jpg"), None)
        if first_img:
            from PIL import Image
            with Image.open(first_img) as im_probe:
                if im_probe.width == 2 * im_probe.height:
                    is_equirect = True

    if is_equirect:
        cmd = [
            str(spirula_bin), "sfm", "auto",
            str(img_dir),
            "-o", str(dataset_dir),
            "--data-type", "video",
            "--quality", quality,
            "--camera-mode", "folder",
            "--camera-model", "equirectangular"
        ]
    else:
        cmd = [
            str(spirula_bin), "sfm", "auto",
            str(img_dir),
            "-o", str(dataset_dir),
            "--data-type", "video",
            "--quality", quality,
            "--camera-mode", "folder",
            "--focal", "1080.19",
            "--camera-model", "thin-prism-fisheye"
        ]
    cmd.extend(auxiliary_flags)
    if matcher == 'aliked-lightglue':
        cmd.extend(["--features", "aliked-n32", "--matcher", "lightglue"])
        print(" Matcher:    ALIKED + LightGlue")
    cmd.extend(["--decode-threads", "4", "--decode-budget", "512"])
    supported = _spirula_sfm_auto_flags(str(spirula_bin))
    if masks_dir is not None and Path(masks_dir).is_dir():
        cmd.extend(["--masks", str(masks_dir)])
        print(f" Masks:      {masks_dir}")
    if '--image-exposure' in supported:
        cmd.extend(["--image-exposure", "auto"])
    if force_rebuild:
        cmd.append('--no-resume')
    if vulkan_dev >= 0:
        cmd.extend(["--device", str(vulkan_dev)])

    t0 = time.time()
    from raven_app.subprocess_utils import run_hidden_stream
    code = run_hidden_stream(cmd)
    model_files_present = all(
        (sparse_dir / name).is_file()
        for name in ("cameras.bin", "images.bin", "points3D.bin"))
    if code != 0:
        if code == 3 and allow_partial_calibration and model_files_present:
            cameras = load_colmap_cameras(sparse_dir / "cameras.bin")
            if not cameras:
                print("[!] Spirula partial sample has no valid COLMAP cameras")
                return False
            _validate_sfm_camera_models(sparse_dir, auxiliary_flags)
            print("[!] Spirula returned code 3; retaining sparse/0 only as a sample-calibration candidate. "
                  "Per-camera coverage and SLAM rig-calibration gates are still required.")
            return True
        print(f"[!] Spirula SFM exited with code {code}")
        return False
    if not model_files_present:
        print("[!] Spirula SFM did not produce a complete sparse/0 model")
        return False

    cameras = load_colmap_cameras(sparse_dir / "cameras.bin")
    if not cameras:
        return False
    _validate_sfm_camera_models(sparse_dir, auxiliary_flags)
    print(f"[+] Spirula SFM completed in {time.time() - t0:.1f}s!")
    return True


def _validate_sfm_camera_models(sparse_dir, auxiliary_flags):
    dataset_dir = sparse_dir.parents[1]
    manifest = dataset_dir / 'images' / 'frames.json'
    is_equirect = False
    if manifest.is_file():
        try:
            is_equirect = json.loads(manifest.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
        except Exception:
            pass
    cameras = load_colmap_cameras(sparse_dir / 'cameras.bin')
    expected = {'cam0': 17} if is_equirect else {'cam0': 10, 'cam1': 10}
    model_ids = {
        'pinhole': 1,
        'opencv': 4,
        'opencv-fisheye': 5,
        'thin-prism-fisheye': 10,
        'equirectangular': 17,
    }
    for index, flag in enumerate(auxiliary_flags):
        if flag == '--camera-model':
            prefix, model = auxiliary_flags[index + 1].split('=', 1)
            expected[prefix] = model_ids[model]
    for image in load_colmap_images(sparse_dir / 'images.bin'):
        prefix = image['name'].replace('\\', '/').split('/')[0]
        if prefix in expected and cameras[image['cam_id']]['model_id'] != expected[prefix]:
            raise ValueError(f'SfM camera model mismatch for {prefix}; rebuild SfM with the selected camera models')


def _resolve_alignment_lever_arms(dataset_dir, rot0, reference_profile=None):
    """Resolve nominal body->camera lever arm vectors for SfM trajectory alignment."""
    default_arm = rot0.inv().apply([0.0, 0.0, 0.185])
    manifest = Path(dataset_dir) / 'images' / 'frames.json'
    is_equirect = False
    if manifest.is_file():
        try:
            is_equirect = json.loads(manifest.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
        except Exception:
            pass

    ref_path = Path(reference_profile) if reference_profile else None
    if ref_path is None:
        profile_dir = Path(dataset_dir) / 'rig_profile'
        if profile_dir.is_dir():
            jsons = sorted(profile_dir.glob('*.json'))
            if len(jsons) == 1:
                ref_path = jsons[0]
    if ref_path is None or not ref_path.is_file():
        return {'default': default_arm}, default_arm

    from raven_app.rig_gates import load_reference, rig_transforms
    ref = load_reference(ref_path)
    if not isinstance(ref, dict):
        return {'default': default_arm}, default_arm
    ref_model = str(ref.get('lens_model') or '').upper()
    if (is_equirect and ref_model and ref_model != 'EQUIRECTANGULAR') or (
        not is_equirect and ref_model == 'EQUIRECTANGULAR'
    ):
        return {'default': default_arm}, default_arm
    T0, T1 = rig_transforms(ref)
    if T0 is None:
        return {'default': default_arm}, default_arm
    arms = {'default': T0[:3, 3].copy(), 'cam0': T0[:3, 3].copy()}
    if T1 is not None:
        arms['cam1'] = T1[:3, 3].copy()
    return arms, arms['cam0']


def align_colmap_to_lidar(dataset_dir, fps=2.0, dt_hint=None, *,
                          trajectory_path=None, use_icp=True, dt_search_halfwidth=2.0,
                          reference_profile=None):
    """Executa o alinhamento de alta precisão Sim(3) + ICP entre COLMAP e LiDAR"""
    manifest = dataset_dir / 'images/frames.json'
    if manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8')).get('time_source') == 'insv_timelapse':
        from raven_app.timelapse_calibration import align_dataset
        result = align_dataset(dataset_dir, dt_hint, trajectory_path=trajectory_path)
        source_trajectory = Path(trajectory_path) if trajectory_path is not None else get_slam_trajectory_path(dataset_dir)
        result['slam_source_signature'] = _active_slam_signature(
            dataset_dir, trajectory_path=source_trajectory, include_cloud=False)
        (dataset_dir / 'colmap_to_lidar_alignment.json').write_text(
            json.dumps(result, indent=2), encoding='utf-8')
        return result
    sparse_dir = dataset_dir / "sparse" / "0"
    slam_trj = Path(trajectory_path) if trajectory_path is not None else get_slam_trajectory_path(dataset_dir)
    slam_pcd = (active_slam_dir(dataset_dir) / "pcd" / "all_raw_points.pcd") if use_icp else None
    align_json = dataset_dir / "colmap_to_lidar_alignment.json"

    print("=" * 80)
    print(" METRIC ALIGNMENT: COLMAP (SPIRULA) -> LIDAR SLAM")
    print("=" * 80)

    pts_colmap, rgb_colmap = load_colmap_points(sparse_dir / "points3D.bin")
    pts_lidar = load_pcd(slam_pcd) if use_icp else None
    t_slam, pos_slam, rot_slam = load_trajectory(slam_trj)
    col_imgs = load_colmap_images(sparse_dir / "images.bin")

    def _prefix(name):
        norm = name.replace('\\', '/')
        return norm.split('/', 1)[0] if '/' in norm else ''

    has_cam0 = any(_prefix(im['name']) == 'cam0' for im in col_imgs)
    if has_cam0:
        primary_prefix = 'cam0'
        rig_prefixes = {'cam0', 'cam1'}
        rig_imgs = [im for im in col_imgs if _prefix(im['name']) in rig_prefixes]
    else:
        prefixes = sorted({_prefix(im['name']) for im in col_imgs if _prefix(im['name'])})
        if prefixes:
            primary_prefix = prefixes[0]
            rig_imgs = [im for im in col_imgs if _prefix(im['name']) == primary_prefix]
        else:
            primary_prefix = ''
            rig_imgs = list(col_imgs)

    def get_frame_num(name):
        digits = "".join(filter(str.isdigit, Path(name).stem))
        return int(digits) if digits else 0

    rig_imgs.sort(key=lambda x: (get_frame_num(x["name"]), _prefix(x["name"])))
    if not rig_imgs:
        raise RuntimeError("Could not align COLMAP trajectory against LiDAR SLAM.")

    t0_slam = t_slam[0]
    t1_slam = t_slam[-1]
    min_overlap = max(1, min(10, len(rig_imgs))) if len(rig_imgs) < 10 else max(10, int(len(rig_imgs) * 0.40))

    arms_map, c_L_phys = _resolve_alignment_lever_arms(dataset_dir, rot_slam[0], reference_profile=reference_profile)
    trajectory_slerp = Slerp(t_slam, rot_slam)

    t_vids = np.array([frame_time(dataset_dir, im["name"], fps) for im in rig_imgs], dtype=np.float64)
    X_all = np.asarray([im["C"] for im in rig_imgs], dtype=np.float64)
    R_cw_all = np.asarray([im["R_cw"] for im in rig_imgs], dtype=np.float64)
    arm_vecs = np.asarray([arms_map.get(_prefix(im["name"]), c_L_phys) for im in rig_imgs], dtype=np.float64)
    is_primary_rot = np.array([_prefix(im["name"]) == primary_prefix for im in rig_imgs], dtype=bool)
    if not np.any(is_primary_rot):
        is_primary_rot[:] = True

    def _eval_dt(dt, compute_rot=False):
        t_q = t0_slam + (t_vids - float(dt))
        valid = (t_q >= t0_slam) & (t_q <= t1_slam)
        if int(np.count_nonzero(valid)) < min_overlap:
            return None
        tq_v = np.asarray(t_q[valid], dtype=np.float64)
        idx = np.clip(np.searchsorted(t_slam, tq_v), 1, len(t_slam) - 1)
        t_lo = t_slam[idx - 1]
        w = (tq_v - t_lo) / (t_slam[idx] - t_lo)
        p_L = (1.0 - w)[:, None] * pos_slam[idx - 1] + w[:, None] * pos_slam[idx]
        R_L = trajectory_slerp(tq_v).as_matrix()
        Y = p_L + np.einsum('nij,nj->ni', R_L, arm_vecs[valid])
        s, R_sim, t_sim, rmse = solve_umeyama_sim3(X_all[valid], Y)
        if not np.isfinite(rmse):
            return None
        rot_med_rad = 0.0
        if compute_rot:
            sub = is_primary_rot[valid]
            if int(np.count_nonzero(sub)) >= 5:
                R_wc = np.transpose(R_cw_all[valid][sub] @ R_sim.T, (0, 2, 1))
                R_lc = np.einsum('nji,njk->nik', R_L[sub], R_wc)
                U, _, Vt = np.linalg.svd(R_lc.mean(axis=0))
                det = float(np.linalg.det(U @ Vt))
                D = np.diag([1.0, 1.0, 1.0 if det >= 0.0 else -1.0])
                R_mean = U @ D @ Vt
                rel = np.einsum('ji,njk->nik', R_mean, R_lc)
                traces = np.trace(rel, axis1=1, axis2=2)
                angs = np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0))
                rot_med_rad = float(np.median(angs))
        return float(rmse), float(s), R_sim, t_sim, rot_med_rad

    # Busca ótima do dt (coarse-to-fine adaptativa com consistência rotacional)
    print(f"[*] Searching for optimal time synchronization Δt (FPS = {fps:.1f}, hint = {dt_hint})...")
    best_rmse = 1e9
    best_rot_med_rad = 0.0
    best_dt = 0.0
    best_sim3 = None

    if dt_hint is not None and float(dt_search_halfwidth) == 0.0:
        res = _eval_dt(float(dt_hint), compute_rot=True)
        if res is not None:
            best_rmse, s0, R0, t0, best_rot_med_rad = res
            best_dt = float(dt_hint)
            best_sim3 = (s0, R0, t0)
    else:
        if dt_hint is not None:
            dt_lo = float(dt_hint) - float(dt_search_halfwidth)
            dt_hi = float(dt_hint) + float(dt_search_halfwidth)
            steps = max(1, int(round(float(dt_search_halfwidth) / 0.02)))
            dts = np.linspace(dt_lo, dt_hi, 2 * steps + 1)
        else:
            dt_lo, dt_hi = -100.0, 50.0
            dts = np.linspace(dt_lo, dt_hi, 1501)

        coarse_best_dt = None
        coarse_best_rmse = 1e9
        for dt in dts:
            res = _eval_dt(dt, compute_rot=False)
            if res is not None and res[0] < coarse_best_rmse:
                coarse_best_rmse = res[0]
                coarse_best_dt = float(dt)

        if coarse_best_dt is None:
            print("[!] Warning: Restricted search window found insufficient alignment. Widening search...")
            dt_lo, dt_hi = -150.0, 50.0
            dts = np.linspace(dt_lo, dt_hi, 2001)
            for dt in dts:
                res = _eval_dt(dt, compute_rot=False)
                if res is not None and res[0] < coarse_best_rmse:
                    coarse_best_rmse = res[0]
                    coarse_best_dt = float(dt)

        if coarse_best_dt is not None:
            fine_lo = max(dt_lo, coarse_best_dt - 0.25)
            fine_hi = min(dt_hi, coarse_best_dt + 0.25)
            fine_dts = list(np.arange(fine_lo, fine_hi + 1e-9, 0.005))
            if dt_hint is not None:
                fine_dts.append(float(dt_hint))
            best_score = 1e9
            for dt in fine_dts:
                res = _eval_dt(dt, compute_rot=True)
                if res is None:
                    continue
                rmse, s_c, R_c, t_c, rot_rad = res
                score = rmse + 0.5 * rot_rad
                if score < best_score:
                    best_score = score
                    best_rmse = rmse
                    best_rot_med_rad = rot_rad
                    best_dt = float(dt)
                    best_sim3 = (s_c, R_c, t_c)

            if best_sim3 is not None:
                polish_lo = max(dt_lo, best_dt - 0.015)
                polish_hi = min(dt_hi, best_dt + 0.015)
                for dt in np.arange(polish_lo, polish_hi + 1e-9, 0.001):
                    res = _eval_dt(dt, compute_rot=True)
                    if res is None:
                        continue
                    rmse, s_c, R_c, t_c, rot_rad = res
                    score = rmse + 0.5 * rot_rad
                    if score < best_score:
                        best_score = score
                        best_rmse = rmse
                        best_rot_med_rad = rot_rad
                        best_dt = float(dt)
                        best_sim3 = (s_c, R_c, t_c)

    if best_sim3 is None:
        raise RuntimeError("Could not align COLMAP trajectory against LiDAR SLAM.")

    s_init, R_init, t_init = best_sim3
    print(f"    Optimal synchronization: Δt = {best_dt:.4f}s | Trajectory RMSE: {best_rmse*100:.2f} cm "
          f"| Rot consistency: {np.degrees(best_rot_med_rad):.2f}° (Scale s = {s_init:.4f})")

    s_comp, R_comp, t_comp = s_init, R_init.copy(), t_init.copy()
    rmse_icp = best_rmse
    if use_icp:
        # Refinamento Trimmed ICP nos tie-points 3D
        step_lidar = max(1, len(pts_lidar) // 200000)
        sub_lidar = pts_lidar[::step_lidar]
        tree = cKDTree(sub_lidar)
        step_col = max(1, len(pts_colmap) // 50000)
        raw_sub_col = pts_colmap[::step_col].copy()
        current_pts = s_init * (R_init @ raw_sub_col.T).T + t_init
        print(f"[*] Running Trimmed ICP refinement ({len(raw_sub_col):,} tie-points)...")
        for _ in range(10):
            dists, idxs = tree.query(current_pts, k=1)
            thresh = min(0.35, float(np.percentile(dists, 70)))
            mask = dists < thresh
            if np.sum(mask) < 20:
                break
            try:
                s_cand, R_cand, t_cand, r_cand = solve_umeyama_sim3(
                    raw_sub_col[mask], sub_lidar[idxs[mask]])
                if np.isfinite(r_cand):
                    s_comp, R_comp, t_comp, rmse_icp = s_cand, R_cand, t_cand, r_cand
                    current_pts = s_comp * (R_comp @ raw_sub_col.T).T + t_comp
            except Exception:
                break
        print(f"[+] ICP converged: RMSE = {rmse_icp*100:.2f} cm, Scale s = {s_comp:.6f}")
    else:
        print(f"[+] Sample-SfM trajectory alignment accepted without cloud ICP: "
              f"RMSE = {best_rmse*100:.2f} cm, Scale s = {s_comp:.6f}")

    trj_rmse_cm = float(best_rmse * 100)
    icp_rmse_cm = float(rmse_icp * 100)
    MAX_SIM3_RMSE_CM = 40.0
    MAX_ICP_RMSE_CM = 35.0
    MAX_REL_DRIFT_PCT = 6.5
    # Trimmed ICP keeps its closest 70 % of tie-points, so its RMSE is small almost by construction.
    # It may confirm a near miss, never a trajectory that is metres off (a diverged SLAM run gave 20 m).
    MAX_ICP_RESCUE_TRAJECTORY_CM = 100.0

    # Compute total trajectory path length to assess relative visual odometry drift
    path_length_m = float(np.sum(np.linalg.norm(np.diff(pos_slam, axis=0), axis=1))) if len(pos_slam) > 1 else 1.0
    rel_drift_pct = (best_rmse / max(path_length_m, 1.0)) * 100.0

    # Multi-tier quality gate:
    # 1. Absolute Trajectory RMSE <= 40cm (short / medium sequences),
    # 2. Trimmed ICP Tie-point RMSE <= 35cm (high-confidence metric cloud lock),
    # 3. Relative Trajectory Drift <= 6.5% (unlooped visual odometry across hundreds of meters)
    is_accepted = bool(
        np.isfinite(s_comp) and (0.001 < s_comp < 1000.0) and (
            (trj_rmse_cm <= MAX_SIM3_RMSE_CM) or
            (use_icp and icp_rmse_cm <= MAX_ICP_RMSE_CM
             and trj_rmse_cm <= MAX_ICP_RESCUE_TRAJECTORY_CM) or
            (rel_drift_pct <= MAX_REL_DRIFT_PCT)
        )
    )
    quality_status = "accepted" if is_accepted else "rejected"
    rejection_reason = None if is_accepted else (
        f"Trajectory RMSE ({trj_rmse_cm:.2f} cm, {rel_drift_pct:.2f}% of {path_length_m:.1f}m) "
        f"and ICP RMSE ({icp_rmse_cm:.2f} cm) exceed physical limits"
    )

    if is_accepted:
        print(f"[+] Sim(3) Alignment ACCEPTED: Trajectory RMSE={trj_rmse_cm:.2f} cm (RelDrift={rel_drift_pct:.2f}%), ICP RMSE={icp_rmse_cm:.2f} cm, Scale={s_comp:.4f}")
    else:
        print(f"[QUALITY GATE - REJECTED] Sim(3) alignment failed physical validation: {rejection_reason}")

    effective_rmse_cm = min(trj_rmse_cm, icp_rmse_cm) if (use_icp and icp_rmse_cm <= MAX_ICP_RMSE_CM) else trj_rmse_cm

    align_data = {
        "calibration_version": CALIBRATION_VERSION,
        "quality_status": quality_status,
        "valid": is_accepted,
        "rejection_reason": rejection_reason,
        "slam_source_signature": _active_slam_signature(
            dataset_dir, trajectory_path=slam_trj, cloud_path=slam_pcd,
            include_cloud=use_icp),
        "frame_time_source": json.loads((dataset_dir / "images" / "frames.json").read_text(encoding="utf-8")).get("time_source", "video_pts") if (dataset_dir / "images" / "frames.json").is_file() else "legacy_frame_rate",
        "lever_aware": True,
        "initial_camera_lever_body_m": c_L_phys.tolist(),
        "rotation_consistency_med_deg": float(np.degrees(best_rot_med_rad)),
        "trajectory_rmse_m": float(best_rmse),
        "trajectory_rmse_cm": effective_rmse_cm,
        "raw_trajectory_rmse_cm": trj_rmse_cm,
        "relative_drift_percent": float(rel_drift_pct),
        "scale": float(s_comp),
        "R": R_comp.tolist(),
        "t": t_comp.tolist(),
        "rmse_cm": icp_rmse_cm,
        "dt_sync_seconds": float(best_dt),
        "alignment_method": "trajectory_only_sample_sfm" if not use_icp else "trajectory_and_cloud_icp",
    }
    with open(align_json, "w", encoding="utf-8") as f:
        json.dump(align_data, f, indent=2)

    return align_data


def current_alignment(dataset_dir, fps=2.0):
    """Upgrade alignments made with the old inverted lever initialization."""
    path = dataset_dir / "colmap_to_lidar_alignment.json"
    saved = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    saved_signature = saved.get('slam_source_signature') or {}
    trajectory = None
    cloud = None
    try:
        candidate = get_slam_trajectory_path(dataset_dir)
        if candidate.is_file():
            trajectory = candidate
    except (FileNotFoundError, ValueError):
        pass
    if trajectory is None and not (dataset_dir / 'active_slam.json').is_file():
        candidate = Path(saved_signature['trajectory']) if saved_signature.get('trajectory') else None
        if candidate is not None and candidate.is_file():
            trajectory = candidate

    uses_cloud = 'cloud' in saved_signature
    if not saved_signature:
        try:
            cloud = active_slam_dir(dataset_dir) / 'pcd' / 'all_raw_points.pcd'
            uses_cloud = cloud.is_file()
        except (FileNotFoundError, ValueError):
            uses_cloud = False
    if uses_cloud:
        try:
            candidate = active_slam_dir(dataset_dir) / 'pcd' / 'all_raw_points.pcd'
            if candidate.is_file():
                cloud = candidate
        except (FileNotFoundError, ValueError):
            pass
        if cloud is None and not (dataset_dir / 'active_slam.json').is_file():
            candidate = Path(saved_signature['cloud'])
            if candidate.is_file():
                cloud = candidate

    active_signature = None
    if trajectory is not None and (not uses_cloud or cloud is not None):
        active_signature = _active_slam_signature(
            dataset_dir, trajectory_path=trajectory, cloud_path=cloud,
            include_cloud=uses_cloud)
    if saved_signature and active_signature is not None and saved_signature != active_signature:
        if trajectory is None:
            trajectory = get_slam_trajectory_path(dataset_dir)
        return align_colmap_to_lidar(
            dataset_dir, fps, saved.get('dt_sync_seconds'),
            trajectory_path=trajectory, use_icp=uses_cloud)
    manifest = dataset_dir / "images" / "frames.json"
    source = json.loads(manifest.read_text(encoding='utf-8')).get('time_source', 'video_pts') if manifest.is_file() else 'legacy_frame_rate'
    if source == 'insv_timelapse':
        from raven_app.timelapse_calibration import VERSION
        kwargs = {}
        if trajectory is not None:
            kwargs['trajectory_path'] = trajectory
        if uses_cloud:
            kwargs['use_icp'] = uses_cloud
        if saved.get('timelapse_calibration_version') != VERSION or saved.get('quality_status') != 'accepted':
            return align_colmap_to_lidar(
                dataset_dir, fps, saved.get('dt_sync_seconds'),
                **kwargs)
    if saved.get('calibration_version') != CALIBRATION_VERSION:
        kwargs = {}
        if trajectory is not None:
            kwargs['trajectory_path'] = trajectory
        if uses_cloud:
            kwargs['use_icp'] = uses_cloud
        return align_colmap_to_lidar(
            dataset_dir, fps, saved.get('dt_sync_seconds'),
            **kwargs)
    return saved


def transform_colmap_to_metric(src_dir: Path, dst_dir: Path, s_sim: float, R_sim: np.ndarray,
                               t_sim: np.ndarray, include_images=None):
    """Transform COLMAP into LiDAR metric space, filtering poses without orphaned tracks."""
    from raven_app.third_camera import _COLMAP_CAMERA_MODEL_NAMES, _COLMAP_CAMERA_PARAM_COUNTS

    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    scale = float(s_sim)
    rotation = np.asarray(R_sim, dtype=np.float64)
    translation = np.asarray(t_sim, dtype=np.float64)
    if (not np.isfinite(scale) or scale <= 0 or rotation.shape != (3, 3)
            or translation.shape != (3,) or not np.all(np.isfinite(rotation))
            or not np.all(np.isfinite(translation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or np.linalg.det(rotation) <= 0):
        raise ValueError('Invalid Sim(3) alignment for COLMAP transform')
    allowed = None if include_images is None else {str(name).replace('\\', '/') for name in include_images}

    cameras = []
    with (src_dir / 'cameras.bin').open('rb') as stream:
        camera_count = struct.unpack('<Q', stream.read(8))[0]
        for _ in range(camera_count):
            header = stream.read(24)
            if len(header) != 24:
                raise ValueError('Truncated COLMAP cameras.bin')
            camera_id, model_id, width, height = struct.unpack('<iiQQ', header)
            param_count = _COLMAP_CAMERA_PARAM_COUNTS.get(model_id)
            if param_count is None:
                raise ValueError(f'Unsupported COLMAP camera model id: {model_id}')
            raw = stream.read(param_count * 8)
            if len(raw) != param_count * 8:
                raise ValueError('Truncated COLMAP camera parameters')
            params = struct.unpack(f'<{param_count}d', raw)
            cameras.append((camera_id, model_id, width, height, params))
    with (dst_dir / 'cameras.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(cameras)))
        for camera_id, model_id, width, height, params in cameras:
            stream.write(struct.pack('<iiQQ', camera_id, model_id, width, height))
            stream.write(struct.pack(f'<{len(params)}d', *params))
    with (dst_dir / 'cameras.txt').open('w', encoding='utf-8') as stream:
        stream.write('# Camera list with one line of data per camera:\n')
        stream.write('#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n')
        for camera_id, model_id, width, height, params in cameras:
            model = _COLMAP_CAMERA_MODEL_NAMES[model_id]
            stream.write(f"{camera_id} {model} {width} {height} "
                         f"{' '.join(format(value, '.17g') for value in params)}\n")

    images = []
    image_bin = src_dir / 'images.bin'
    if image_bin.is_file():
        with image_bin.open('rb') as stream:
            image_count = struct.unpack('<Q', stream.read(8))[0]
            for _ in range(image_count):
                image_id = struct.unpack('<I', stream.read(4))[0]
                qw, qx, qy, qz = struct.unpack('<4d', stream.read(32))
                tx, ty, tz = struct.unpack('<3d', stream.read(24))
                camera_id = struct.unpack('<I', stream.read(4))[0]
                name_bytes = bytearray()
                while True:
                    character = stream.read(1)
                    if not character:
                        raise ValueError('Truncated COLMAP image name')
                    if character == b'\x00':
                        break
                    name_bytes.extend(character)
                name = name_bytes.decode('ascii').replace('\\', '/')
                point_count = struct.unpack('<Q', stream.read(8))[0]
                points2d = []
                for _ in range(point_count):
                    x, y = struct.unpack('<2d', stream.read(16))
                    point_id = struct.unpack('<Q', stream.read(8))[0]
                    points2d.append([x, y, point_id])
                if allowed is not None and name not in allowed:
                    continue
                R_cw = Rot.from_quat([qx, qy, qz, qw]).as_matrix()
                center = -R_cw.T @ np.array([tx, ty, tz], dtype=np.float64)
                center_metric = scale * (rotation @ center) + translation
                R_metric = R_cw @ rotation.T
                t_metric = -R_metric @ center_metric
                q_metric = Rot.from_matrix(R_metric).as_quat()
                images.append({
                    'id': image_id, 'q': (q_metric[3], q_metric[0], q_metric[1], q_metric[2]),
                    't': tuple(t_metric), 'camera_id': camera_id, 'name': name,
                    'points2d': points2d,
                })

    used_camera_ids = {image['camera_id'] for image in images}
    camera_ids = {camera[0] for camera in cameras}
    if not used_camera_ids <= camera_ids:
        raise ValueError('COLMAP image references a missing camera record')
    cameras = [camera for camera in cameras if camera[0] in used_camera_ids]
    with (dst_dir / 'cameras.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(cameras)))
        for camera_id, model_id, width, height, params in cameras:
            stream.write(struct.pack('<iiQQ', camera_id, model_id, width, height))
            stream.write(struct.pack(f'<{len(params)}d', *params))
    with (dst_dir / 'cameras.txt').open('w', encoding='utf-8') as stream:
        stream.write('# Camera list with one line of data per camera:\n')
        stream.write('#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n')
        for camera_id, model_id, width, height, params in cameras:
            model = _COLMAP_CAMERA_MODEL_NAMES[model_id]
            stream.write(f"{camera_id} {model} {width} {height} "
                         f"{' '.join(format(value, '.17g') for value in params)}\n")

    image_by_id = {image['id']: image for image in images}
    retained_image_ids = set(image_by_id)
    points = []
    point_bin = src_dir / 'points3D.bin'
    if point_bin.is_file():
        with point_bin.open('rb') as stream:
            point_count = struct.unpack('<Q', stream.read(8))[0]
            for _ in range(point_count):
                point_id = struct.unpack('<Q', stream.read(8))[0]
                xyz = struct.unpack('<3d', stream.read(24))
                rgb = struct.unpack('<3B', stream.read(3))
                error = struct.unpack('<d', stream.read(8))[0]
                track_count = struct.unpack('<Q', stream.read(8))[0]
                tracks = [struct.unpack('<2I', stream.read(8)) for _ in range(track_count)]
                valid_tracks = []
                for image_id, point2d_index in tracks:
                    if image_id not in retained_image_ids:
                        continue
                    image = image_by_id[image_id]
                    if (point2d_index >= len(image['points2d'])
                            or image['points2d'][point2d_index][2] != point_id):
                        continue
                    valid_tracks.append((image_id, point2d_index))
                if allowed is not None and not valid_tracks:
                    continue
                xyz_metric = scale * (rotation @ np.asarray(xyz, dtype=np.float64)) + translation
                points.append({
                    'id': point_id, 'xyz': xyz_metric, 'rgb': rgb,
                    'error': scale * error, 'tracks': valid_tracks,
                })

    retained_point_ids = {point['id'] for point in points}
    invalid_id = (1 << 64) - 1
    for image in images:
        for point2d in image['points2d']:
            if point2d[2] != invalid_id and point2d[2] not in retained_point_ids:
                point2d[2] = invalid_id

    with (dst_dir / 'images.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(images)))
        for image in images:
            stream.write(struct.pack('<I', image['id']))
            stream.write(struct.pack('<4d', *image['q']))
            stream.write(struct.pack('<3d', *image['t']))
            stream.write(struct.pack('<I', image['camera_id']))
            stream.write(image['name'].encode('ascii') + b'\x00')
            stream.write(struct.pack('<Q', len(image['points2d'])))
            for x, y, point_id in image['points2d']:
                stream.write(struct.pack('<2dQ', x, y, point_id))
    with (dst_dir / 'images.txt').open('w', encoding='utf-8') as stream:
        stream.write('# Image list with two lines of data per image:\n')
        stream.write('#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n')
        stream.write('#   POINTS2D[] as (X, Y, POINT3D_ID)\n')
        for image in images:
            stream.write(f"{image['id']} {' '.join(format(v, '.17g') for v in image['q'])} "
                         f"{' '.join(format(v, '.17g') for v in image['t'])} "
                         f"{image['camera_id']} {image['name']}\n")
            stream.write(' '.join(
                f"{format(x, '.17g')} {format(y, '.17g')} {-1 if point_id == invalid_id else point_id}"
                for x, y, point_id in image['points2d']) + '\n')

    with (dst_dir / 'points3D.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(points)))
        for point in points:
            stream.write(struct.pack('<Q3d3BdQ', point['id'], *point['xyz'], *point['rgb'],
                                     point['error'], len(point['tracks'])))
            for track in point['tracks']:
                stream.write(struct.pack('<2I', *track))
    with (dst_dir / 'points3D.txt').open('w', encoding='utf-8') as stream:
        stream.write('# 3D point list with one line of data per point:\n')
        stream.write('#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n')
        for point in points:
            tracks = ' '.join(f'{image_id} {point2d_index}' for image_id, point2d_index in point['tracks'])
            stream.write(f"{point['id']} {' '.join(format(v, '.17g') for v in point['xyz'])} "
                         f"{' '.join(str(v) for v in point['rgb'])} {format(point['error'], '.17g')} {tracks}\n")

    header = (
        'ply\nformat binary_little_endian 1.0\n'
        f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n'
        'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
    ).encode('ascii')
    dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]
    cloud = np.empty(len(points), dtype=dtype)
    for index, point in enumerate(points):
        cloud[index] = (*point['xyz'], *point['rgb'])
    ply_path = dst_dir / 'points3D.ply'
    with ply_path.open('wb') as stream:
        stream.write(header)
        stream.write(cloud.tobytes())
    if dst_dir.parent.parent.exists():
        try:
            shutil.copy2(ply_path, dst_dir.parent.parent / 'points3D.ply')
        except OSError:
            pass

    print(f'[+] Metric COLMAP dataset for 3DGS generated successfully at: {dst_dir}')
    print(f'    Cameras:  {len(cameras)}')
    print(f'    Images:   {len(images)}')
    print(f'    Points3D: {len(points):,} metric tie-points')
    return dst_dir


def sync_via_gyro_cross_correlation(insv_path, bag_path, trj_path):
    """Calcula automaticamente com precisão de milissegundos o offset temporal Δt via correlação de giro IMU"""
    try:
        from rosbags.highlevel import AnyReader
    except ImportError:
        print("[!] rosbags not installed for direct IMU reading.")
        return None

    HEADER_SIZE = 72
    try:
        with open(insv_path, "rb") as fin:
            fin.seek(-HEADER_SIZE, 2)
            header = fin.read(HEADER_SIZE)
            extra_size = struct.unpack('<I', header[32:36])[0]
            file_size = fin.seek(0, 2)
            extra_start = file_size - extra_size

            fin.seek(-(HEADER_SIZE + 6 + 250), 2)
            offsets_data = fin.read(250)
            offsets = {}
            for i in range(0, len(offsets_data), 10):
                oid, ofmt, osize, ooff = struct.unpack('<BBII', offsets_data[i:i+10])
                if oid > 0:
                    offsets[oid] = (ofmt, osize, ooff)

            if 3 not in offsets or 4 not in offsets:
                print("[!] Gyro/Exposure records not found in INSV trailer.")
                return None

            _, g_size, g_off = offsets[3]
            fin.seek(extra_start + g_off)
            gyro_bytes = fin.read(g_size)

            _, e_size, e_off = offsets[4]
            fin.seek(extra_start + e_off)
            exp_bytes = fin.read(e_size)

        cam_imu_raw = np.frombuffer(gyro_bytes, dtype=[
            ('t', '<u8'), ('ax', '<u2'), ('ay', '<u2'), ('az', '<u2'),
            ('gx', '<u2'), ('gy', '<u2'), ('gz', '<u2')
        ])
        cam_exp_raw = np.frombuffer(exp_bytes, dtype=[('t', '<u8'), ('exp', '<f8')])

        t_exp0_us = cam_exp_raw['t'][0]
        t_cam_s = (cam_imu_raw['t'].astype(np.float64) - t_exp0_us) / 1e6
        cam_gx = cam_imu_raw['gx'].astype(np.float64) - 32768.0
        cam_gy = cam_imu_raw['gy'].astype(np.float64) - 32768.0
        cam_gz = cam_imu_raw['gz'].astype(np.float64) - 32768.0
        cam_gyro_norm = np.sqrt(cam_gx**2 + cam_gy**2 + cam_gz**2)

        lidar_t = []
        lidar_wx = []
        lidar_wy = []
        lidar_wz = []

        with AnyReader([Path(bag_path)]) as reader:
            for conn, ts, raw in reader.messages():
                if 'imu' in conn.topic.lower():
                    msg = reader.deserialize(raw, conn.msgtype)
                    t_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    lidar_t.append(t_sec)
                    lidar_wx.append(msg.angular_velocity.x)
                    lidar_wy.append(msg.angular_velocity.y)
                    lidar_wz.append(msg.angular_velocity.z)

        if len(lidar_t) == 0:
            print("[!] No IMU messages found in the .bag file.")
            return None

        lidar_t = np.array(lidar_t)
        lidar_gyro_norm = np.sqrt(np.array(lidar_wx)**2 + np.array(lidar_wy)**2 + np.array(lidar_wz)**2)

        trj = np.loadtxt(trj_path)
        t_slam_start = trj[0, 0]
        t_lidar_rel_slam = lidar_t - t_slam_start

        fs = 200.0
        t_eval = np.arange(1.0, min(90.0, t_cam_s[-1] - 1.0), 1.0 / fs)
        cam_norm_interp = np.interp(t_eval, t_cam_s, cam_gyro_norm)
        cam_norm_interp -= np.median(cam_norm_interp)

        shifts = np.arange(-5.0, 15.0, 0.01)
        corrs = []
        for shift in shifts:
            t_q = t_eval - shift
            valid = (t_q >= t_lidar_rel_slam[0]) & (t_q <= t_lidar_rel_slam[-1])
            if np.sum(valid) > 500:
                lid_interp = np.interp(t_q[valid], t_lidar_rel_slam, lidar_gyro_norm)
                lid_interp -= np.median(lid_interp)
                c = np.corrcoef(cam_norm_interp[valid], lid_interp)[0, 1]
                corrs.append(c)
            else:
                corrs.append(0.0)

        best_shift = shifts[np.argmax(corrs)]
        fine_shifts = np.arange(best_shift - 0.1, best_shift + 0.1, 0.0005)
        fine_corrs = []
        for shift in fine_shifts:
            t_q = t_eval - shift
            valid = (t_q >= t_lidar_rel_slam[0]) & (t_q <= t_lidar_rel_slam[-1])
            lid_interp = np.interp(t_q[valid], t_lidar_rel_slam, lidar_gyro_norm)
            lid_interp -= np.median(lid_interp)
            c = np.corrcoef(cam_norm_interp[valid], lid_interp)[0, 1]
            fine_corrs.append(c)

        best_exact = fine_shifts[np.argmax(fine_corrs)]
        max_corr = np.max(fine_corrs)
        print(f"  [+] Optimal IMU gyro synchronization: Δt = {best_exact:.4f}s (Pearson r = {max_corr:.4f})")
        return float(best_exact)
    except Exception as e:
        print(f"[!] Error computing IMU synchronization: {e}")
        return None


def recalibrate_from_sfm(dataset_dir, fps=2.0, alignment=None, write_outputs=True,
                         trajectory_path=None, reference_profile=None):
    """Recalibrate with high precision os parâmetros de montagem T_LC0 e T_LC1 usando as poses do SfM/Spirula"""
    sparse_dir = dataset_dir / "sparse" / "0"
    images_bin = sparse_dir / "images.bin"
    if images_bin.is_file():
        sfm_images = load_colmap_images(images_bin)
        has_cam0 = any(im['name'].replace('\\', '/').startswith('cam0/') for im in sfm_images)
        if not has_cam0:
            print("[*] No dual-fisheye cam0 images found in SfM model; skipping cam0/cam1 spatial recalibration.")
            return None
    slam_trj = trajectory_path or get_slam_trajectory_path(dataset_dir)
    align_json = dataset_dir / "colmap_to_lidar_alignment.json"

    al = alignment if alignment is not None else current_alignment(dataset_dir, fps)
    rmse_cm = float(al.get("trajectory_rmse_cm", al.get("trajectory_rmse_m", 0.0) * 100.0))
    if al.get("quality_status") == "rejected" or al.get("valid") is False or rmse_cm > 40.0:
        print(f"[QUALITY GATE] Aborting SfM rig recalibration: Sim(3) alignment is REJECTED (RMSE = {rmse_cm:.1f} cm > 40 cm).")
        stale_calib = dataset_dir / "rig_calibration.json"
        if stale_calib.exists():
            try:
                stale_calib.unlink()
            except Exception:
                pass
        return None

    s_sim = al["scale"]
    R_sim = np.array(al["R"])
    t_sim = np.array(al["t"])
    dt_sync = al.get("dt_sync_seconds", 0.0)

    t_slam, pos_slam, rot_slam = load_trajectory(slam_trj)
    slerp = Slerp(t_slam, rot_slam)
    images = load_colmap_images(sparse_dir / "images.bin")

    # A lever-aware Sim(3) already carries the physical camera lever arm in its translation.
    # Forcing a bare-body window-local Sim(3) per lens absorbs R_body @ arm into t_loc and
    # collapses the reconstructed lever arms and stereo baseline to ~0 on near-straight walks.
    raw_rmse_cm = float(al.get('raw_trajectory_rmse_cm', rmse_cm))
    use_global_sim3 = bool(
        al.get('lever_aware')
        or (al.get('frame_time_source') == 'insv_timelapse' and 'initial_camera_lever_body_m' in al)
        or ('initial_camera_lever_body_m' in al and raw_rmse_cm <= 15.0)
    )
    lever_aware = al.get('frame_time_source') == 'insv_timelapse' and 'initial_camera_lever_body_m' in al

    def get_fn(name):
        digits = "".join(filter(str.isdigit, Path(name).stem))
        return int(digits) if digits else 0

    joint_local_sim3 = None
    if not use_global_sim3:
        accepted = set(al['accepted_image_names']) if 'accepted_image_names' in al else None
        joint_imgs = [im for im in images if im["name"].replace('\\', '/').startswith(('cam0/', 'cam1/'))
                      and (accepted is None or im["name"] in accepted)]
        joint_imgs.sort(key=lambda x: (get_fn(x["name"]), x["name"]))
        window_size = min(len(joint_imgs), 70)
        joint_sub = joint_imgs[:window_size] if window_size >= 20 else joint_imgs
        arms_map, default_arm = _resolve_alignment_lever_arms(dataset_dir, rot_slam[0], reference_profile=reference_profile)
        X_win, Y_win = [], []
        for im in joint_sub:
            t_vid = frame_time(dataset_dir, im["name"], fps)
            t_q = t_slam[0] + (t_vid - dt_sync)
            if t_slam[0] <= t_q <= t_slam[-1]:
                R_L = slerp(t_q).as_matrix()
                idx = np.clip(np.searchsorted(t_slam, t_q), 1, len(t_slam) - 1)
                w = (t_q - t_slam[idx - 1]) / (t_slam[idx] - t_slam[idx - 1])
                p_L = (1.0 - w) * pos_slam[idx - 1] + w * pos_slam[idx]
                prefix = im["name"].replace('\\', '/').split('/', 1)[0]
                arm = arms_map.get(prefix, default_arm)
                X_win.append(im["C"])
                Y_win.append(p_L + R_L @ arm)
        if len(X_win) >= 8:
            s_j, R_j, t_j, _ = solve_umeyama_sim3(np.array(X_win), np.array(Y_win))
            if np.isfinite(s_j):
                joint_local_sim3 = (s_j, R_j, t_j)

    def solve_lens(cam_prefix):
        cam_imgs = [im for im in images if im["name"].startswith(cam_prefix)]
        if 'accepted_image_names' in al:
            accepted = set(al['accepted_image_names'])
            cam_imgs = [im for im in cam_imgs if im['name'] in accepted]
        cam_imgs.sort(key=lambda x: get_fn(x["name"]))

        if use_global_sim3:
            sub_imgs = cam_imgs
            s_loc, R_loc, t_loc = s_sim, R_sim, t_sim
        elif joint_local_sim3 is not None:
            window_size = min(len(cam_imgs), 35)
            sub_imgs = cam_imgs[:window_size] if window_size >= 10 else cam_imgs
            s_loc, R_loc, t_loc = joint_local_sim3
        else:
            sub_imgs = cam_imgs
            s_loc, R_loc, t_loc = s_sim, R_sim, t_sim

        R_list, t_list = [], []
        for im in sub_imgs:
            fn = get_fn(im["name"])
            t_vid = frame_time(dataset_dir, im["name"], fps)
            t_q = t_slam[0] + (t_vid - dt_sync)
            if t_slam[0] <= t_q <= t_slam[-1]:
                R_L = slerp(t_q).as_matrix()
                idx = np.clip(np.searchsorted(t_slam, t_q), 1, len(t_slam) - 1)
                w = (t_q - t_slam[idx - 1]) / (t_slam[idx] - t_slam[idx - 1])
                p_L = (1.0 - w) * pos_slam[idx - 1] + w * pos_slam[idx]

                C_lidar = s_loc * (R_loc @ im["C"]) + t_loc
                R_cw_lidar = im["R_cw"] @ R_loc.T
                R_wc_sfm = R_cw_lidar.T

                R_LC = R_L.T @ R_wc_sfm
                t_LC = R_L.T @ (C_lidar - p_L)
                R_list.append(R_LC)
                t_list.append(t_LC)
        if len(R_list) >= 3:
            mean_init = Rot.from_matrix(R_list).mean().as_matrix()
            angs = np.array([
                float(np.degrees(Rot.from_matrix(mean_init.T @ R_cand).magnitude()))
                for R_cand in R_list
            ])
            thresh = max(3.0 * float(np.median(angs)), 2.0)
            inliers = [i for i, ang in enumerate(angs) if ang <= thresh]
            if len(inliers) >= 3:
                R_list = [R_list[i] for i in inliers]
                t_list = [t_list[i] for i in inliers]
        mean_rot = Rot.from_matrix(R_list).mean()
        median_t = np.median(t_list, axis=0)
        return mean_rot, median_t

    manifest = dataset_dir / 'images' / 'frames.json'
    is_equirect = False
    if manifest.is_file():
        try:
            is_equirect = json.loads(manifest.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
        except Exception:
            pass

    has_cam0_images = any(im['name'].replace('\\', '/').startswith('cam0/') for im in images)
    if not has_cam0_images:
        print("[*] No dual-fisheye cam0 images found in SfM model; skipping cam0/cam1 spatial recalibration.")
        return None

    R0, t0 = solve_lens("cam0/")
    has_cam1_images = any(im['name'].startswith('cam1/') for im in images)
    if is_equirect and not has_cam1_images:
        T_LC0 = np.eye(4)
        T_LC0[:3, :3] = R0.as_matrix()
        T_LC0[:3, 3] = t0
        e0 = R0.as_euler("xyz", degrees=True)
        print("\n" + "=" * 80)
        print(" PHYSICAL RIG RE-CALIBRATION FROM SFM/SPIRULA COMPLETE (EQUIRECTANGULAR):")
        print(f" Cam0: Euler XYZ={e0} | Lever arm={t0*100} cm (norm {np.linalg.norm(t0)*100:.2f} cm)")
        print("=" * 80)
        calib_dict = {
            "calibration_version": CALIBRATION_VERSION,
            "timelapse_calibration_version": al.get('timelapse_calibration_version'),
            "scanner": "3DMakerPro_Raven_LiDAR",
            "camera": "Equirectangular_360",
            "lens_model": "EQUIRECTANGULAR",
            "T_lidar_to_cam0_rigid_4x4": T_LC0.tolist(),
            "lever_arm_cam0_meters": {
                "dx": float(t0[0]), "dy": float(t0[1]), "dz": float(t0[2]), "norm_distance_cm": float(np.linalg.norm(t0) * 100)
            },
            "rotation_euler_xyz_deg_cam0": {
                "roll": float(e0[0]), "pitch": float(e0[1]), "yaw": float(e0[2])
            },
            "dt_sync_seconds": float(dt_sync)
        }
        cameras = load_colmap_cameras(sparse_dir / "cameras.bin")
        ids = {im['cam_id'] for im in images if im['name'].startswith('cam0/')}
        if len(ids) != 1:
            raise ValueError(f"Expected one calibrated camera for cam0/, got {ids}")
        camera = cameras[ids.pop()]
        calib_dict["cam0_front_intrinsics"] = {
            "camera_model": "EQUIRECTANGULAR",
            "width": camera['width'],
            "height": camera['height'],
            "params": list(camera['params']),
        }
        calib_dict['transform_convention'] = 'camera_to_trajectory_body'
        if write_outputs:
            deliv_dir = dataset_dir / "deliverables"
            deliv_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            with open(dataset_dir / "rig_calibration.json", "w", encoding="utf-8") as f:
                json.dump(calib_dict, f, indent=2)
            with open(dataset_dir / "calibracao_rigida_auto.json", "w", encoding="utf-8") as f:
                json.dump(calib_dict, f, indent=2)
            with open(deliv_dir / f"rig_calibration_{ts}.json", "w", encoding="utf-8") as f:
                json.dump(calib_dict, f, indent=2)
            print(f"  [+] Dynamic calibration saved to: {dataset_dir / 'rig_calibration.json'}")
        return calib_dict

    R1, t1 = solve_lens("cam1/")
    if al.get('frame_time_source') == 'insv_timelapse':
        if any(not .08 <= np.linalg.norm(t) <= .30 for t in (t0, t1)) or np.linalg.norm(t0-t1) > .12:
            raise ValueError('Timelapse rig calibration rejected: implausible camera lever arm')
        if abs(np.degrees((R0.inv()*R1).magnitude())-180.) > 5.:
            raise ValueError('Timelapse rig calibration rejected: inconsistent front/rear rotations')

    T_LC0 = np.eye(4)
    T_LC0[:3, :3] = R0.as_matrix()
    T_LC0[:3, 3] = t0

    T_LC1 = np.eye(4)
    T_LC1[:3, :3] = R1.as_matrix()
    T_LC1[:3, 3] = t1

    rel_ang = np.linalg.norm((R0.inv() * R1).as_rotvec(degrees=True))
    e0 = R0.as_euler("xyz", degrees=True)
    e1 = R1.as_euler("xyz", degrees=True)

    c0_norm_cm = float(np.linalg.norm(t0) * 100)
    c1_norm_cm = float(np.linalg.norm(t1) * 100)
    MAX_LEVER_ARM_CM = 40.0

    print("\n" + "=" * 80)
    print(" PHYSICAL RIG RE-CALIBRATION FROM SFM/SPIRULA COMPLETE:")
    print(f" Cam0: Euler XYZ={e0} | Lever arm={t0*100} cm (norm {c0_norm_cm:.2f} cm)")
    print(f" Cam1: Euler XYZ={e1} | Lever arm={t1*100} cm (norm {c1_norm_cm:.2f} cm)")
    print(f" Relative angle between lenses: {rel_ang:.2f}° (Theoretical: 180°)")
    print("=" * 80)

    # A rigid mount does not change between captures: the SfM solve may only nudge
    # the hardware profile (lens baseline, angle between lenses, rotation, position).
    from raven_app.rig_gates import load_reference, rig_gate_failures
    if reference_profile is None:
        from raven_app.profile_manager import resolve_profile
        reference_profile = resolve_profile()
    gate_reasons = rig_gate_failures(
        {'lens_model': 'THIN_PRISM_FISHEYE', 'T_lidar_to_cam0_rigid_4x4': T_LC0.tolist(),
         'T_lidar_to_cam1_rigid_4x4': T_LC1.tolist()},
        load_reference(reference_profile), {'max_lever_arm_cm': MAX_LEVER_ARM_CM})
    if gate_reasons:
        reason = "Implausible SfM rig: " + "; ".join(gate_reasons)
        print(f"[QUALITY GATE - REJECTED] {reason}")
        print("[*] Quarantining spurious calibration to: rig_calibration.rejected.json")
        print(f"[*] Falling back to the hardware profile ({Path(reference_profile).name if reference_profile else 'factory calibration'})")

        rej_dict = {
            "calibration_version": CALIBRATION_VERSION,
            "quality_status": "rejected",
            "valid": False,
            "rejection_reason": reason,
            "cam0_lever_arm_cm": c0_norm_cm,
            "cam1_lever_arm_cm": c1_norm_cm,
            "T_lidar_to_cam0_rigid_4x4": T_LC0.tolist(),
            "T_lidar_to_cam1_rigid_4x4": T_LC1.tolist(),
        }
        with open(dataset_dir / "rig_calibration.rejected.json", "w", encoding="utf-8") as f:
            json.dump(rej_dict, f, indent=2)
        if not write_outputs:
            # Exploratory solve (e.g. a sample-SfM attempt): its alignment stays usable.
            return None

        for name in ["rig_calibration.json", "calibracao_rigida_auto.json"]:
            p = dataset_dir / name
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

        if align_json.is_file():
            try:
                with open(align_json, "r", encoding="utf-8") as f:
                    al_data = json.load(f)
                al_data["quality_status"] = "rejected"
                al_data["valid"] = False
                prev_reason = al_data.get("rejection_reason")
                al_data["rejection_reason"] = f"{prev_reason}; {reason}" if prev_reason else reason
                with open(align_json, "w", encoding="utf-8") as f:
                    json.dump(al_data, f, indent=2)
            except Exception:
                pass
        return None

    calib_dict = {
        "calibration_version": CALIBRATION_VERSION,
        "timelapse_calibration_version": al.get('timelapse_calibration_version'),
        "scanner": "3DMakerPro_Raven_LiDAR",
        "camera": "Insta360_X4_DualFisheye",
        "lens_model": "THIN_PRISM_FISHEYE",
        "T_lidar_to_cam0_rigid_4x4": T_LC0.tolist(),
        "T_lidar_to_cam1_rigid_4x4": T_LC1.tolist(),
        "lever_arm_cam0_meters": {
            "dx": float(t0[0]), "dy": float(t0[1]), "dz": float(t0[2]), "norm_distance_cm": float(np.linalg.norm(t0) * 100)
        },
        "lever_arm_cam1_meters": {
            "dx": float(t1[0]), "dy": float(t1[1]), "dz": float(t1[2]), "norm_distance_cm": float(np.linalg.norm(t1) * 100)
        },
        "rotation_euler_xyz_deg_cam0": {
            "roll": float(e0[0]), "pitch": float(e0[1]), "yaw": float(e0[2])
        },
        "rotation_euler_xyz_deg_cam1": {
            "roll": float(e1[0]), "pitch": float(e1[1]), "yaw": float(e1[2])
        },
        "relative_lens_angle_deg": float(rel_ang),
        "dt_sync_seconds": float(dt_sync)
    }

    # Extrinsics and intrinsics must describe the SAME reconstruction.
    cameras = load_colmap_cameras(sparse_dir / "cameras.bin")
    keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1')
    for prefix, field in (("cam0/", "cam0_front_intrinsics"),
                          ("cam1/", "cam1_rear_intrinsics")):
        ids = {im['cam_id'] for im in images if im['name'].startswith(prefix)}
        if len(ids) != 1:
            raise ValueError(f"Expected one calibrated camera for {prefix}, got {ids}")
        camera = cameras[ids.pop()]
        if camera['model_id'] != 10:
            raise ValueError(f'Expected THIN_PRISM_FISHEYE for {prefix}')
        calib_dict[field] = dict(zip(keys, camera['params']))
        calib_dict[field].update(width=camera['width'], height=camera['height'])
    calib_dict['transform_convention'] = 'camera_to_trajectory_body'

    if write_outputs:
        deliv_dir = dataset_dir / "deliverables"
        deliv_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(dataset_dir / "rig_calibration.json", "w", encoding="utf-8") as f:
            json.dump(calib_dict, f, indent=2)
        with open(dataset_dir / "calibracao_rigida_auto.json", "w", encoding="utf-8") as f:
            json.dump(calib_dict, f, indent=2)
        with open(deliv_dir / f"rig_calibration_{ts}.json", "w", encoding="utf-8") as f:
            json.dump(calib_dict, f, indent=2)
        print(f"  [+] Dynamic calibration saved to: {dataset_dir / 'rig_calibration.json'}")
    return calib_dict


def _with_unregistered_views(dataset_dir, images):
    """Add the extracted frames of the model's lenses that the SfM model lacks, with that lens' camera.

    Returns (images + additions, added names). Additions carry no SfM pose: callers supply one.
    """
    manifest = Path(dataset_dir) / 'images' / 'frames.json'
    try:
        names = list(json.loads(manifest.read_text(encoding='utf-8')).get('timestamps', {}))
    except (OSError, ValueError):
        return images, []
    registered = {im['name'].replace('\\', '/') for im in images}
    lens_camera = {}
    for im in images:
        lens_camera.setdefault(im['name'].replace('\\', '/').split('/')[0], im['cam_id'])
    extra = [n for n in names if n not in registered and n.split('/')[0] in lens_camera
             and (Path(dataset_dir) / 'images' / n).is_file()]
    added = [{'name': n, 'cam_id': lens_camera[n.split('/')[0]], 'C': np.zeros(3), 'R_cw': np.eye(3)}
             for n in extra]
    return images + added, extra


def _borrow_nearest_photometric(views, names):
    """Give each unfitted image the photometric correction of the nearest-in-time fitted frame of its lens
    (a timelapse's auto exposure drifts slowly), so registered and added views blend to one tone."""
    def frame_number(name):
        digits = ''.join(ch for ch in Path(name).stem if ch.isdigit())
        return int(digits) if digits else None
    by_lens = {}
    for key in views:
        number = frame_number(key)
        if number is not None:
            by_lens.setdefault(key.split('/')[0], []).append((number, key))
    for lens in by_lens:
        by_lens[lens].sort()
    out = dict(views)
    for name in names:
        fitted, number = by_lens.get(name.split('/')[0]), frame_number(name)
        if not fitted or number is None or name in out:
            continue
        numbers = [n for n, _ in fitted]
        i = int(np.searchsorted(numbers, number))
        candidates = [fitted[j] for j in (i - 1, i) if 0 <= j < len(fitted)]
        out[name] = views[min(candidates, key=lambda c: abs(c[0] - number))[1]]
    return out


def _aligned_view(aligned, name, pose, params):
    """(pose, lens parameters) of a photo: the aligned ones where the photo alignment has them."""
    if aligned is None or name not in aligned.poses:
        return pose, params
    return aligned.poses[name], tuple(float(v) for v in aligned.camera_of(name)[3])


def _aligned_trees(aligned, dataset_dir, masks_dir):
    """(aligned, photos root, masks root); an alignment without the masks that are asked for is not used."""
    if aligned is None or (masks_dir is not None and aligned.masks_dir is None):
        return None, dataset_dir / 'images', masks_dir
    return aligned, aligned.images_dir, masks_dir and aligned.masks_dir


def colorize_via_spirula_sfm(dataset_dir, fps=2.0, use_vulkan=True, masks_dir=None, operator_radius=0.0,
                           photometric='off', photometric_params=None, time_window=DEFAULT_TIME_WINDOW_S,
                           remove_dynamic=False, aligned=None, calib_json_path=None, include_images=None):
    """Executa a coloração de alta precisão projetando as poses alinhadas do SfM.

    With ``time_window`` > 0 each SfM view only colours (and occludes with) points
    scanned within ±time_window seconds of its capture (frame time - alignment dt).
    ``aligned`` (photo_alignment.AlignedPhotos) replaces the photos, poses and lenses it has.
    """
    if operator_radius > 0 and masks_dir is None:
        raise ValueError('Operator removal requires person masks (--mask-persons or --masks-dir); a trajectory radius alone can erase doors and walls')
    if masks_dir is not None:
        check_masks_match_frames(masks_dir, dataset_dir / "images")
    from raven_app.photometric import prepare, apply_rgb
    photo_views = prepare(dataset_dir, photometric, photometric_params, masks_dir)
    aligned, images_dir, view_masks = _aligned_trees(aligned, dataset_dir, masks_dir)
    sparse_dir = dataset_dir / "sparse" / "0"
    slam_pcd = active_slam_dir(dataset_dir) / "pcd" / "all_raw_points.pcd"
    align_json = dataset_dir / "colmap_to_lidar_alignment.json"

    al = current_alignment(dataset_dir, fps)
    s_sim = al["scale"]
    R_sim = np.array(al["R"])
    t_sim = np.array(al["t"])

    cameras = load_colmap_cameras(sparse_dir / "cameras.bin")
    images = load_colmap_images(sparse_dir / "images.bin")
    cam0 = cameras.get(1)
    if isinstance(cam0, dict):
        is_equirect_cam = (cam0.get('model_id') == 17 or cam0.get('model_name') == 'EQUIRECTANGULAR')
    elif cam0:
        is_equirect_cam = (getattr(cam0, 'model_id', None) == 17 or getattr(cam0, 'model_name', None) == 'EQUIRECTANGULAR')
    else:
        is_equirect_cam = False
    pose_overrides = {}
    if al.get('frame_time_source') == 'insv_timelapse':
        from raven_app.timelapse_calibration import direct_poses, rejected_pose_overrides
        rig = dataset_dir / 'rig_calibration.json'
        if not rig.is_file() and calib_json_path and Path(calib_json_path).is_file():
            rig = Path(calib_json_path)
        rig = rig if rig.is_file() else None
        pose_overrides = rejected_pose_overrides(dataset_dir, al, images, rig)
        images, extra = _with_unregistered_views(dataset_dir, images)
        if extra:
            # A dark or fragmented capture leaves most frames outside sparse/0 (CASA 374 Home3: 711 of 1,824),
            # and the rooms only they saw would stay grey. Their poses come from the SLAM trajectory and the
            # calibrated rig, the same poses the 3DGS export uses.
            pose_overrides.update(direct_poses(dataset_dir, al, extra, rig))
            if photo_views is not None:
                photo_views = _borrow_nearest_photometric(photo_views, extra)
            print(f"[*] {len(extra)} image(s) the SfM did not register are colorized from the SLAM "
                  "trajectory + calibrated rig")
        from raven_app.frame_quality import blurred_frames
        blurred = blurred_frames(dataset_dir, names=[im['name'].replace('\\', '/') for im in images])
        if blurred:
            images = [im for im in images if im['name'].replace('\\', '/') not in blurred]
            print(f"[*] Left out {len(blurred)} motion-blurred image(s) (sharpness < half of their neighbours')")
    if include_images is not None:
        from raven_app.camera_selector import normalize_image_name
        allowed_set = {normalize_image_name(n) for n in include_images}
        before_count = len(images)
        images = [im for im in images if normalize_image_name(im['name']) in allowed_set]
        if not images:
            raise ValueError("Image coverage selection left 0 SfM views for colorization")
        print(f"[*] Image coverage selection: using {len(images)} of {before_count} view(s) for SfM colorization")
    pts_lidar, point_times, carved_points = _load_slam_points(dataset_dir, slam_pcd, time_window, remove_dynamic)
    n_pts = len(pts_lidar)
    t_slam_start, dt_align = None, al.get('dt_sync_seconds')
    if point_times is not None and dt_align is None:
        print("[!] Time gating disabled: the SfM alignment has no dt_sync_seconds")
        point_times = None
    if point_times is not None:
        t_slam_start = float(load_trajectory(get_slam_trajectory_path(dataset_dir))[0][0])
        print(f"[*] Time-gated colorization: each view sees points scanned within ±{time_window:.1f}s")

    def view_time_of(name):
        if point_times is None:
            return None
        try:
            return t_slam_start + frame_time(dataset_dir, name, fps) - float(dt_align)
        except (KeyError, OSError, ValueError):
            return None

    operator_views = []
    gpu_views = [] if use_vulkan and get_vulkan_bin().is_file() and not is_equirect_cam else None
    gpu_view_times = []
    K_VIEWS = 3
    top_scores = np.zeros((n_pts if gpu_views is None else 0, K_VIEWS), dtype=np.float32)
    top_colors = np.zeros((n_pts if gpu_views is None else 0, K_VIEWS, 3), dtype=np.uint8)

    zbuf_w, zbuf_h = 960, 960
    scale_factor_zbuf = 3840.0 / zbuf_w

    print("\n" + "=" * 80)
    print(" PROJECTING SFM FRAMES ONTO LIDAR POINT CLOUD (TOP-3 CONSENSUS)...")
    print("=" * 80)

    t0 = time.time()
    images.sort(key=lambda x: x["name"])

    for count, im in enumerate(images, 1):
        img_path = images_dir / im["name"]
        if not img_path.exists():
            continue

        camera = cameras[im["cam_id"]]
        is_equirect_cam = (camera['model_id'] == 17)
        view_params = (float(camera['width']), float(camera['height'])) if is_equirect_cam else _colorization_camera_params(camera)

        # Posição e orientação da câmera no referencial LiDAR
        C_lidar = s_sim * (R_sim @ im["C"]) + t_sim
        R_cw_lidar = im["R_cw"] @ R_sim.T
        if im['name'] in pose_overrides:
            if pose_overrides[im['name']] is None:
                continue
            R_cw_lidar, C_lidar = pose_overrides[im['name']]
        (R_cw_lidar, C_lidar), view_params = _aligned_view(
            aligned, im['name'].replace('\\', '/'), (R_cw_lidar, C_lidar), view_params)

        if (operator_radius or remove_dynamic) and masks_dir is not None and not is_equirect_cam:
            operator_views.append((img_path, R_cw_lidar, C_lidar, view_params))
        view_time = view_time_of(im['name'])
        if gpu_views is not None and not is_equirect_cam:
            gpu_views.append((img_path, R_cw_lidar, C_lidar, view_params))
            gpu_view_times.append(view_time)
            continue

        window = (window_slice(point_times, view_time, time_window)
                  if view_time is not None else slice(0, n_pts))
        if window.stop <= window.start:
            continue
        P_cam = (R_cw_lidar @ (pts_lidar[window] - C_lidar).T).T
        if is_equirect_cam:
            d = np.linalg.norm(P_cam, axis=1)
            idx_valid = np.where(d > 0.15)[0]
            if len(idx_valid) == 0:
                continue
            P_v = P_cam[idx_valid]
            d = d[idx_valid]
            u, v, r = project_equirectangular(P_v, camera['width'], camera['height'])
            radius = np.hypot(camera['width'], camera['height']) / 2.0
            r_px = np.ones_like(u)
            mask_circle = (u >= 0.0) & (u < camera['width'] - 1) & (v >= 0.0) & (v < camera['height'] - 1)
        else:
            prism_params = view_params
            z_mask = P_cam[:, 2] > 0.15
            idx_valid = np.where(z_mask)[0]
            if len(idx_valid) == 0:
                continue

            P_v = P_cam[idx_valid]
            d = np.linalg.norm(P_v, axis=1)

            cx, cy = prism_params[2], prism_params[3]
            u, v, r = project_thin_prism(P_v, prism_params)

            r_px = np.hypot(u - cx, v - cy)
            radius = (1620.0 * min(camera['width'], camera['height']) / 3840.0
                      if (camera['model_id'] in (5, 10)
                          and not (masks_dir is not None and camera['width'] != camera['height']))
                      else np.hypot(camera['width'], camera['height']) / 2)
            mask_circle = ((r_px < radius) & (u >= 0.0) & (u < camera['width'] - 1)
                           & (v >= 0.0) & (v < camera['height'] - 1))
        if not np.any(mask_circle):
            continue

        u_c = u[mask_circle]
        v_c = v[mask_circle]
        d_c = d[mask_circle]
        r_c = r_px[mask_circle]
        idx_c = idx_valid[mask_circle] + window.start

        # Z-Buffer raster de oclusão
        ug = np.clip(np.floor(u_c * zbuf_w / camera['width']).astype(np.int32), 0, zbuf_w - 1)
        vg = np.clip(np.floor(v_c * zbuf_h / camera['height']).astype(np.int32), 0, zbuf_h - 1)
        flat_idx = vg * zbuf_w + ug

        vis_mask = visible_depths(d_c, flat_idx, zbuf_w, zbuf_h)
        if masks_dir is not None:
            keep_mask = load_keep_mask(img_path, images_dir, view_masks)
            source = cv2.imread(str(img_path))
            if source is None or keep_mask.shape != source.shape[:2]:
                raise ValueError(f"Person mask dimensions do not match {img_path}")
            vis_mask &= keep_samples(keep_mask, u_c, v_c)
        if not np.any(vis_mask):
            continue

        u_vis = u_c[vis_mask]
        v_vis = v_c[vis_mask]
        d_vis = d_c[vis_mask]
        r_vis = r_c[vis_mask]
        idx_vis = idx_c[vis_mask]

        scores = (1.0 - 0.5 * (r_vis / radius)**2) / (np.maximum(d_vis, 0.5)**1.5)

        min_top = np.min(top_scores[idx_vis], axis=1)
        can_insert = scores > min_top
        if not np.any(can_insert):
            continue

        idx_ins = idx_vis[can_insert]
        scores_ins = scores[can_insert]
        u_ins = u_vis[can_insert]
        v_ins = v_vis[can_insert]

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        rgb_ins = sample_bilinear(img_rgb, u_ins, v_ins)
        if photo_views is not None:
            rgb_ins = apply_rgb(rgb_ins, u_ins, v_ins, view_params,
                                photo_views.get(im['name'].replace('\\', '/')))

        worst_slot = np.argmin(top_scores[idx_ins], axis=1)
        top_scores[idx_ins, worst_slot] = scores_ins
        top_colors[idx_ins, worst_slot] = rgb_ins

        if count % 50 == 0 or count == len(images):
            cov = np.count_nonzero(np.any(top_scores > 0, axis=1)) / n_pts * 100
            print(f"    [{count:3d}/{len(images)}] Projected frames | LiDAR coverage: {cov:.1f}%")

    print("[*] Solving statistical consensus SfM...")
    if gpu_views is not None:
        colors = colorize_views(pts_lidar, gpu_views, dataset_dir, masks_dir=view_masks, images_dir=images_dir,
                                point_times=point_times, view_times=gpu_view_times,
                                time_window=time_window if point_times is not None else 0.0,
                                **({'photometric': photo_views} if photo_views is not None else {}))
        if colors is None:
            return colorize_via_spirula_sfm(dataset_dir, fps=fps, use_vulkan=False, masks_dir=masks_dir,
                                           operator_radius=operator_radius, photometric=photometric,
                                           photometric_params=photometric_params, time_window=time_window,
                                           remove_dynamic=remove_dynamic, aligned=aligned,
                                           calib_json_path=calib_json_path, include_images=include_images)
    else:
        colors = np.full((n_pts, 3), 180, dtype=np.uint8)
        n_obs = np.count_nonzero(top_scores > 0, axis=1)

        mask_1 = (n_obs == 1)
        if np.any(mask_1):
            idx_1 = np.where(mask_1)[0]
            best_slot = np.argmax(top_scores[idx_1], axis=1)
            colors[idx_1] = top_colors[idx_1, best_slot]

        mask_2 = (n_obs == 2)
        if np.any(mask_2):
            idx_2 = np.where(mask_2)[0]
            s2 = top_scores[idx_2]
            c2 = top_colors[idx_2].astype(np.float32)
            weights = s2 / np.sum(s2, axis=1, keepdims=True)
            avg2 = np.sum(c2 * weights[:, :, None], axis=1)
            # Two contradictory views cannot establish a consensus. Keep an
            # observed color rather than manufacturing a translucent blend.
            slots = np.argsort(-s2, axis=1)[:, :2]
            observed = np.take_along_axis(c2, slots[:, :, None], axis=1)
            disagree = np.linalg.norm(observed[:, 0] - observed[:, 1], axis=1) >= 45.0
            avg2[disagree] = observed[disagree, 0]
            colors[idx_2] = np.clip(np.round(avg2), 0, 255).astype(np.uint8)

        mask_3 = (n_obs == 3)
        if np.any(mask_3):
            idx_3 = np.where(mask_3)[0]
            c3 = top_colors[idx_3].astype(np.float32)
            s3 = top_scores[idx_3]
            med3 = np.median(c3, axis=1, keepdims=True)
            diff_from_med = np.linalg.norm(c3 - med3, axis=2)
            inliers = diff_from_med < 45.0
            weights = s3 * inliers.astype(np.float32)
            sum_w = np.sum(weights, axis=1, keepdims=True)
            fallback = (sum_w[:, 0] == 0)
            weights[fallback] = 0.0
            best = np.argmax(s3[fallback], axis=1)
            weights[np.where(fallback)[0], best] = 1.0
            sum_w[fallback] = 1.0
            norm_w = weights / sum_w
            final_c3 = np.sum(c3 * norm_w[:, :, None], axis=1)
            colors[idx_3] = np.clip(np.round(final_c3), 0, 255).astype(np.uint8)

    deliv_dir = dataset_dir / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_ply = deliv_dir / f"lidar_colored_sfm_consensus_{ts}.ply"
    out_pcd = deliv_dir / f"lidar_colored_sfm_consensus_{ts}.pcd"
    pts_lidar, colors = _remove_people(pts_lidar, colors, carved_points, operator_views, images_dir, view_masks,
                                       operator_radius, remove_dynamic, project_thin_prism)
    write_ply(out_ply, pts_lidar, colors)
    write_pcd(out_pcd, pts_lidar, colors)

    print(f"[+] Deliverables saved to: {deliv_dir}")
    print(f"    - {out_ply.name}")
    print(f"    - {out_pcd.name}")
    print(f"[+] Completed in {time.time() - t0:.1f}s!")
    return out_ply, out_pcd


# ==============================================================================
# PIPELINE MÉTODO 2: DIRETO RÍGIDO (SEM SFM)
# ==============================================================================

def _prepare_direct_photometric(dataset_dir, mode, params, masks_dir):
    """Use photometric fitting only when this dataset has the required SfM tracks."""
    if mode == 'off':
        return None
    dataset_dir = Path(dataset_dir)
    sparse = dataset_dir / 'sparse' / '0'
    has_sfm_tracks = all((sparse / name).is_file()
                         for name in ('cameras.bin', 'images.bin', 'points3D.bin'))
    if mode not in ('loglinear', 'ppisp-bilateral'):
        raise ValueError('Unsupported photometric mode')
    if not has_sfm_tracks:
        print(f'[!] {mode} needs COLMAP SfM tracks, which direct/trajectory mode does not create. '
              'Skipping photometric correction and continuing; select Reconstruction to fit it.')
        return None
    from raven_app.photometric import prepare
    return prepare(dataset_dir, mode, params, masks_dir)

def colorize_via_direct_rigid(dataset_dir, calib_json_path=None, fps=2.0, dt_override=None, use_vulkan=True, masks_dir=None, operator_radius=0.0,
                            photometric='off', photometric_params=None, third_camera=None,
                            time_window=DEFAULT_TIME_WINDOW_S, remove_dynamic=False, aligned=None, include_images=None):
    """Executa a coloração direta rápida usando matriz rígida e tempo calibrado.

    Poses come only from the SLAM trajectory and the rigid calibration. With
    ``time_window`` > 0 each view only colours (and occludes with) points scanned
    within ±time_window seconds of the view. ``aligned`` (photo_alignment.AlignedPhotos)
    replaces the photos, poses and lenses it has.
    """
    if masks_dir is not None:
        check_masks_match_frames(masks_dir, Path(dataset_dir) / "images")
    from raven_app.photometric import apply_rgb
    photo_views = _prepare_direct_photometric(
        dataset_dir, photometric, photometric_params, masks_dir)
    aligned, images_dir, view_masks = _aligned_trees(aligned, dataset_dir, masks_dir)
    if operator_radius > 0 and masks_dir is None:
        raise ValueError('Operator removal requires person masks (--mask-persons or --masks-dir); a trajectory radius alone can erase doors and walls')
    if calib_json_path is None:
        rig_json = dataset_dir / "rig_calibration.json"
        auto_json = dataset_dir / "calibracao_rigida_auto.json"
        azure_json = dataset_dir / "calibracao_rigida_azure_dataset.json"
        recalib_json = dataset_dir / "calibracao_rigida_recalibrada.json"
        if rig_json.exists():
            calib_json_path = rig_json
        elif auto_json.exists():
            calib_json_path = auto_json
        elif recalib_json.exists():
            calib_json_path = recalib_json
        elif azure_json.exists():
            calib_json_path = azure_json
        else:
            candidates = list(dataset_dir.glob("*calibrat*.json")) + list(dataset_dir.glob("calibracao_rigida*.json"))
            calib_json_path = candidates[0] if candidates else DEFAULT_CALIB_JSON

    print("=" * 80)
    print(" DIRECT RIGID COLORIZATION (WITHOUT SFM)")
    print(f" Calibration: {calib_json_path.name}")
    print("=" * 80)

    with open(calib_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    active_alignment = {}
    if (calib_json_path.name in ('rig_calibration.json', 'calibracao_rigida_auto.json')
            and (dataset_dir / 'sparse/0/images.bin').is_file()):
        active_alignment = current_alignment(dataset_dir, fps)
        if (cfg.get('calibration_version') != CALIBRATION_VERSION
                or cfg.get('timelapse_calibration_version') != active_alignment.get('timelapse_calibration_version')):
            cfg = recalibrate_from_sfm(dataset_dir, fps)

    # Support both schema formats: calibracao_rigida (cam0_front_intrinsics/T_lidar_to_cam0_rigid_4x4) and rig_profile (Cam0/Cam1 with T_lidar_cam)
    if 'Cam0' in cfg and 'T_lidar_cam' in cfg['Cam0']:
        T_LC0 = np.array(cfg['Cam0']['T_lidar_cam'], dtype=np.float64)
        T_LC1 = np.array(cfg.get('Cam1', {}).get('T_lidar_cam', np.eye(4)), dtype=np.float64)
        # Load intrinsics from Cam0/Cam1 if present, else fallback to nominal camera_raven
        k0 = cfg['Cam0']
        fx0 = float(k0.get('fx', 1123.516))
        fy0 = float(k0.get('fy', 1124.245))
        cx0 = float(k0.get('cx', 1542.597))
        cy0 = float(k0.get('cy', 2110.540))
        params0 = (fx0, fy0, cx0, cy0, float(k0.get('k1', -0.04268)), float(k0.get('k2', 0.00242)),
                   0.0, 0.0, float(k0.get('k3', -0.00087)), float(k0.get('k4', 0.00012)), 0.0, 0.0)
        k1 = cfg.get('Cam1', {})
        fx1 = float(k1.get('fx', 1123.516))
        fy1 = float(k1.get('fy', 1124.245))
        cx1 = float(k1.get('cx', 1542.597))
        cy1 = float(k1.get('cy', 2110.540))
        params1 = (fx1, fy1, cx1, cy1, float(k1.get('k1', -0.04268)), float(k1.get('k2', 0.00242)),
                   0.0, 0.0, float(k1.get('k3', -0.00087)), float(k1.get('k4', 0.00012)), 0.0, 0.0)
    else:
        p0 = cfg.get("cam0_front_intrinsics", {})
        params0 = (p0.get("fx", 0.0), p0.get("fy", 0.0), p0.get("cx", 0.0), p0.get("cy", 0.0),
                   p0.get("k1", 0.0), p0.get("k2", 0.0), p0.get("p1", 0.0), p0.get("p2", 0.0),
                   p0.get("k3", 0.0), p0.get("k4", 0.0), p0.get("sx1", 0.0), p0.get("sy1", 0.0))
        p1 = cfg.get("cam1_rear_intrinsics", {})
        params1 = (p1.get("fx", 0.0), p1.get("fy", 0.0), p1.get("cx", 0.0), p1.get("cy", 0.0),
                   p1.get("k1", 0.0), p1.get("k2", 0.0), p1.get("p1", 0.0), p1.get("p2", 0.0),
                   p1.get("k3", 0.0), p1.get("k4", 0.0), p1.get("sx1", 0.0), p1.get("sy1", 0.0))
        T_LC0 = np.array(cfg.get("T_lidar_to_cam0_rigid_4x4", np.eye(4)))
        T_LC1 = np.array(cfg.get("T_lidar_to_cam1_rigid_4x4", np.eye(4)))

    R_LC0 = T_LC0[:3, :3]
    t_LC0 = T_LC0[:3, 3]
    R_LC1 = T_LC1[:3, :3]
    t_LC1 = T_LC1[:3, 3]

    slam_pcd = active_slam_dir(dataset_dir) / "pcd" / "all_raw_points.pcd"
    slam_trj = get_slam_trajectory_path(dataset_dir)

    # Determinar sincronização temporal
    dt_sync = dt_override
    if dt_sync is None and "dt_sync_seconds" in cfg:
        dt_sync = cfg["dt_sync_seconds"]

    align_json = dataset_dir / "colmap_to_lidar_alignment.json"
    if dt_sync is None and align_json.exists():
        try:
            with open(align_json, "r", encoding="utf-8") as f:
                al = json.load(f)
                if al.get('quality_status') != 'rejected' and al.get('valid') is not False and al.get('trajectory_rmse_cm', 999.0) <= 40.0:
                    dt_sync = al.get("dt_sync_seconds", None)
                    if dt_sync is not None:
                        print(f"[*] Synchronization inherited from COLMAP Sim(3): Δt = {dt_sync:.4f}s")
        except Exception:
            pass

    if dt_sync is None:
        insv_files = list(dataset_dir.glob("*.insv"))
        bag_files = list(dataset_dir.glob("*.bag"))
        if insv_files and bag_files:
            print("[*] Synchronizing via Gyro Cross-Correlation...")
            dt_sync = sync_via_gyro_cross_correlation(insv_files[0], bag_files[0], slam_trj)

    if dt_sync is None:
        raise ValueError("No capture-specific time synchronization. Supply --dt or calibrate this dataset first.")
    else:
        print(f"[*] Active time synchronization: Δt = {dt_sync:.4f}s")

    pts_lidar, point_times, carved_points = _load_slam_points(dataset_dir, slam_pcd, time_window, remove_dynamic)
    n_pts = len(pts_lidar)
    if point_times is not None:
        print(f"[*] Time-gated colorization: each view sees points scanned within ±{time_window:.1f}s")

    t_slam, pos_slam, rot_slam = load_trajectory(slam_trj)
    t_slam_start = t_slam[0]
    t_slam_end = t_slam[-1]
    slerp = Slerp(t_slam, rot_slam)

    front = {p.name: p for p in (dataset_dir / "images" / "cam0").glob("*.jpg")} if (dataset_dir / "images" / "cam0").is_dir() else {}
    rear = {p.name: p for p in (dataset_dir / "images" / "cam1").glob("*.jpg")} if (dataset_dir / "images" / "cam1").is_dir() else {}
    manifest_path = dataset_dir / "images" / "frames.json"
    is_equirect = False
    if manifest_path.is_file():
        try:
            m_data = json.loads(manifest_path.read_text(encoding='utf-8'))
            is_equirect = m_data.get('video_mode') == 'equirectangular'
        except Exception:
            pass

    auxiliary_cameras = (third_camera if isinstance(third_camera, (list, tuple))
                         else [third_camera] if third_camera else [])
    has_aux = any(getattr(c, 'enabled', True) for c in auxiliary_cameras)

    if is_equirect:
        pairs = sorted(front.keys(), key=lambda name: frame_time(dataset_dir, "cam0/" + name, fps))
        if not pairs and not has_aux:
            raise ValueError("No equirectangular cam0 images found")
        cam0_files = [front[name] for name in pairs]
        cam1_files = []
        num_frames = len(cam0_files)
    else:
        pairs = sorted(front.keys() & rear.keys(),
                       key=lambda name: frame_time(dataset_dir, "cam0/" + name, fps))
        if not pairs and not has_aux:
            raise ValueError("No synchronized front/rear image pairs found and no auxiliary camera available")
        if front.keys() != rear.keys() and pairs:
            print(f"[!] Skipping {len(front.keys() ^ rear.keys())} unpaired lens images")
        cam0_files = [front[name] for name in pairs]
        cam1_files = [rear[name] for name in pairs]
        num_frames = min(len(cam0_files), len(cam1_files))

    operator_views = []
    gpu_views = [] if use_vulkan and get_vulkan_bin().is_file() and not is_equirect else None
    gpu_view_times = []
    K_VIEWS = 3
    top_scores = np.zeros((n_pts if gpu_views is None else 0, K_VIEWS), dtype=np.float32)
    top_colors = np.zeros((n_pts if gpu_views is None else 0, K_VIEWS, 3), dtype=np.uint8)

    zbuf_w, zbuf_h = 960, 960

    t0 = time.time()

    print("\n" + "=" * 80)
    print(" DIRECT RIGID COLORIZATION (TOP-3 MULTI-VIEW CONSENSUS)")
    print("=" * 80)

    events = []
    for k in range(num_frames):
        t_vid = frame_time(dataset_dir, "cam0/" + cam0_files[k].name, fps)
        if is_equirect:
            events.append(
                (t_vid, 0.0, "cam0", cam0_files[k], params0, R_LC0, t_LC0, "EQUIRECTANGULAR", None)
            )
        else:
            events.extend((
                (t_vid, 0.0, "cam0", cam0_files[k], params0, R_LC0, t_LC0, "THIN_PRISM_FISHEYE", None),
                (t_vid, 0.0, "cam1", cam1_files[k], params1, R_LC1, t_LC1, "THIN_PRISM_FISHEYE", None),
            ))

    auxiliary_cameras = (third_camera if isinstance(third_camera, (list, tuple))
                         else [third_camera] if third_camera else [])
    for camera in auxiliary_cameras:
        if not getattr(camera, 'enabled', True):
            continue
        report = getattr(camera, 'calibration_report', {}) or {}
        intrinsic_status = report.get('intrinsics', {}).get('status')
        extrinsic_status = report.get('extrinsics', {}).get('status')
        if (extrinsic_status == 'calibrated'
                and intrinsic_status in ('sfm_calibrated', 'calibrated', 'verified')):
            model = camera.camera_model.upper()
            params = _auxiliary_colorization_camera_params(camera)
            transform = np.asarray(camera.T_lidar_to_cam2_rigid_4x4, dtype=np.float64)
            camera_dir = dataset_dir / 'images' / camera.camera_name
            added = 0
            for image_path in sorted(camera_dir.glob('*.jpg')) if camera_dir.is_dir() else ():
                try:
                    capture_time = frame_time(
                        dataset_dir, f'{camera.camera_name}/{image_path.name}', camera.fps or fps)
                except (KeyError, OSError, ValueError) as exc:
                    print(f"[!] {camera.camera_name} frame has no capture time ({image_path.name}): {exc}")
                    continue
                events.append((capture_time, float(camera.time_offset_s), camera.camera_name,
                               image_path, params, transform[:3, :3], transform[:3, 3], model, None))
                added += 1
            print(f"[*] Direct colorization calibrated views: {camera.camera_name} "
                  f"({added} frames, {model})")
            continue

        from raven_app.auxiliary_pose_support import load_camera_pose_support
        support = load_camera_pose_support(
            dataset_dir, camera.camera_name, camera_model=camera.camera_model,
            intrinsics=camera.intrinsics,
            trajectory_path=slam_trj)
        if support is None:
            reason = (report.get('extrinsics', {}).get('reason')
                      or report.get('intrinsics', {}).get('reason')
                      or 'No fresh, accepted per-image SfM pose support is available')
            print(f"[!] Direct colorization skipping {camera.camera_name}: {reason}")
            continue
        support_camera = type('AuxiliaryPoseSupportCamera', (), {})()
        support_camera.camera_name = camera.camera_name
        support_camera.camera_model = support['camera_model']
        support_camera.intrinsics = support['intrinsics']
        model = support_camera.camera_model.upper()
        params = _auxiliary_colorization_camera_params(support_camera)
        added = 0
        for pose in support['poses']:
            events.append((float(pose['video_time']), 0.0, camera.camera_name,
                           pose['image_path'], params, None, None, model,
                           (pose['R_cw'], pose['C'])))
            added += 1
        print(f"[*] Direct colorization registered sample-SfM views: {camera.camera_name} "
              f"({added} exact poses, {model}; rigid clock/baseline remain uncalibrated)")

    events.sort(key=lambda event: (event[0], event[2], event[3].name))
    if include_images is not None:
        from raven_app.camera_selector import normalize_image_name
        allowed_set = {normalize_image_name(n) for n in include_images}
        before_count = len(events)
        events = [ev for ev in events if normalize_image_name(f"{ev[2]}/{ev[3].name}") in allowed_set]
        if not events:
            raise ValueError("Image coverage selection left 0 views for direct colorization")
        print(f"[*] Image coverage selection: using {len(events)} of {before_count} view(s) for direct colorization")
    for event_index, (video_time, camera_offset, cam_name, img_path, params,
                      R_LC, t_LC, model, pose_override) in enumerate(events):
        view_time = None
        if pose_override is not None:
            R_cw, p_cam = pose_override
        else:
            t_query = t_slam_start + (video_time - dt_sync - camera_offset)
            if not (t_slam_start <= t_query <= t_slam_end):
                continue
            view_time = t_query
            idx = np.clip(np.searchsorted(t_slam, t_query), 1, len(t_slam) - 1)
            w = (t_query - t_slam[idx - 1]) / (t_slam[idx] - t_slam[idx - 1])
            p_L = (1.0 - w) * pos_slam[idx - 1] + w * pos_slam[idx]
            R_L = slerp(t_query).as_matrix()
            p_cam = p_L + R_L @ t_LC
            R_cw = (R_L @ R_LC).T
        if aligned is not None:
            photo = img_path.relative_to(dataset_dir / 'images').as_posix()
            img_path = images_dir / photo
            (R_cw, p_cam), params = _aligned_view(aligned, photo, (R_cw, p_cam), params)
        if (operator_radius or remove_dynamic) and masks_dir is not None:
            operator_views.append((img_path, R_cw, p_cam, params))
        if gpu_views is not None:
            gpu_views.append((img_path, R_cw, p_cam, params))
            gpu_view_times.append(view_time)
            continue

        window = (window_slice(point_times, view_time, time_window)
                  if point_times is not None and view_time is not None else slice(0, n_pts))
        if window.stop <= window.start:
            continue
        pts_view = pts_lidar[window]

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        height, width = img_bgr.shape[:2]
        P_cam = (R_cw @ (pts_view - p_cam).T).T
        if model == "EQUIRECTANGULAR":
            camera_radius = 0.5 * np.hypot(width, height)
            distances = np.linalg.norm(P_cam, axis=1)
            idx_valid = np.flatnonzero(distances > 0.15)
            if not len(idx_valid):
                continue
            P_v = P_cam[idx_valid]
            distances = distances[idx_valid]
            u, v, _ = project_equirectangular(P_v, width, height)
            r_px = np.ones_like(u)
        else:
            camera_radius = (0.5 * np.hypot(width, height)
                             if (params[11] < -997.0 or (masks_dir is not None and width != height))
                             else 1620.0 * min(width, height) / 3840.0)
            idx_valid = np.flatnonzero(P_cam[:, 2] > 0.15)
            if not len(idx_valid):
                continue
            P_v = P_cam[idx_valid]
            distances = np.linalg.norm(P_v, axis=1)
            u, v, _ = project_thin_prism(P_v, params)
            r_px = np.hypot(u - params[2], v - params[3])
        valid = ((r_px < camera_radius) & (u >= 0) & (u < width - 1)
                 & (v >= 0) & (v < height - 1))
        if not np.any(valid):
            continue
        u, v, distances = u[valid], v[valid], distances[valid]
        r_px, point_indices = r_px[valid], idx_valid[valid] + window.start
        scale_x, scale_y = width / zbuf_w, height / zbuf_h
        ug = np.clip(np.floor(u / scale_x).astype(np.int32), 0, zbuf_w - 1)
        vg = np.clip(np.floor(v / scale_y).astype(np.int32), 0, zbuf_h - 1)
        visible = visible_depths(distances, vg * zbuf_w + ug, zbuf_w, zbuf_h)
        if masks_dir is not None:
            keep_mask = load_keep_mask(img_path, images_dir, view_masks)
            if keep_mask.shape != img_bgr.shape[:2]:
                raise ValueError(f'Person mask dimensions do not match {img_path}')
            visible &= keep_samples(keep_mask, u, v)
        if not np.any(visible):
            continue
        u_vis, v_vis = u[visible], v[visible]
        scores = (1.0 - 0.5 * (r_px[visible] / camera_radius) ** 2) / np.maximum(distances[visible], 0.5) ** 1.5
        idx_vis = point_indices[visible]
        can_insert = scores > np.min(top_scores[idx_vis], axis=1)
        if not np.any(can_insert):
            continue
        idx_insert = idx_vis[can_insert]
        colors_insert = sample_bilinear(
            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), u_vis[can_insert], v_vis[can_insert])
        if photo_views is not None:
            photo_key = img_path.relative_to(images_dir).as_posix()
            colors_insert = apply_rgb(
                colors_insert, u_vis[can_insert], v_vis[can_insert], params,
                photo_views.get(photo_key))
        score_insert = scores[can_insert]
        worst_slot = np.argmin(top_scores[idx_insert], axis=1)
        top_scores[idx_insert, worst_slot] = score_insert
        top_colors[idx_insert, worst_slot] = colors_insert

        if gpu_views is None and (event_index + 1) % 50 == 0:
            coverage = np.count_nonzero(np.any(top_scores > 0, axis=1)) / n_pts * 100
            print(f"    [{event_index + 1:3d}/{len(events)}] Accumulated camera views | Coverage: {coverage:.1f}%")

    print("[*] Solving statistical consensus and removing projection outliers...")
    if gpu_views is not None:
        colors = colorize_views(pts_lidar, gpu_views, dataset_dir, masks_dir=view_masks, images_dir=images_dir,
                                point_times=point_times, view_times=gpu_view_times,
                                time_window=time_window if point_times is not None else 0.0,
                                **({'photometric': photo_views} if photo_views is not None else {}))
        if colors is None:
            return colorize_via_direct_rigid(dataset_dir, calib_json_path, fps=fps, dt_override=dt_sync, use_vulkan=False,
                                             masks_dir=masks_dir, operator_radius=operator_radius,
                                             photometric=photometric, photometric_params=photometric_params,
                                             third_camera=third_camera, time_window=time_window,
                                             remove_dynamic=remove_dynamic, aligned=aligned,
                                             include_images=include_images)
    else:
        colors = np.full((n_pts, 3), 180, dtype=np.uint8)
        n_obs = np.count_nonzero(top_scores > 0, axis=1)

        mask_1 = (n_obs == 1)
        if np.any(mask_1):
            idx_1 = np.where(mask_1)[0]
            best_slot = np.argmax(top_scores[idx_1], axis=1)
            colors[idx_1] = top_colors[idx_1, best_slot]

        mask_2 = (n_obs == 2)
        if np.any(mask_2):
            idx_2 = np.where(mask_2)[0]
            s2 = top_scores[idx_2]
            c2 = top_colors[idx_2].astype(np.float32)
            weights = s2 / np.sum(s2, axis=1, keepdims=True)
            avg2 = np.sum(c2 * weights[:, :, None], axis=1)
            # Two contradictory views cannot establish a consensus. Keep an
            # observed color rather than manufacturing a translucent blend.
            slots = np.argsort(-s2, axis=1)[:, :2]
            observed = np.take_along_axis(c2, slots[:, :, None], axis=1)
            disagree = np.linalg.norm(observed[:, 0] - observed[:, 1], axis=1) >= 45.0
            avg2[disagree] = observed[disagree, 0]
            colors[idx_2] = np.clip(np.round(avg2), 0, 255).astype(np.uint8)

        mask_3 = (n_obs == 3)
        if np.any(mask_3):
            idx_3 = np.where(mask_3)[0]
            c3 = top_colors[idx_3].astype(np.float32)
            s3 = top_scores[idx_3]
            med3 = np.median(c3, axis=1, keepdims=True)
            diff_from_med = np.linalg.norm(c3 - med3, axis=2)
            inliers = diff_from_med < 45.0
            weights = s3 * inliers.astype(np.float32)
            sum_w = np.sum(weights, axis=1, keepdims=True)
            fallback = (sum_w[:, 0] == 0)
            weights[fallback] = 0.0
            best = np.argmax(s3[fallback], axis=1)
            weights[np.where(fallback)[0], best] = 1.0
            sum_w[fallback] = 1.0
            norm_w = weights / sum_w
            final_c3 = np.sum(c3 * norm_w[:, :, None], axis=1)
            colors[idx_3] = np.clip(np.round(final_c3), 0, 255).astype(np.uint8)

    deliv_dir = dataset_dir / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_ply = deliv_dir / f"lidar_colored_direct_rigid_{ts}.ply"
    out_pcd = deliv_dir / f"lidar_colored_direct_rigid_{ts}.pcd"
    pts_lidar, colors = _remove_people(pts_lidar, colors, carved_points, operator_views, images_dir, view_masks,
                                       operator_radius, remove_dynamic, project_thin_prism)
    write_ply(out_ply, pts_lidar, colors)
    write_pcd(out_pcd, pts_lidar, colors)

    print(f"[+] Deliverables saved to: {deliv_dir}")
    print(f"    - {out_ply.name}")
    print(f"    - {out_pcd.name}")
    print(f"[+] Direct rigid method completed in {time.time() - t0:.1f}s!")
    return out_ply, out_pcd


# ==============================================================================
# MAIN CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified LiDAR-camera calibration and colorization pipeline for 360-degree data.")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset directory.")
    parser.add_argument("--method", type=str, choices=["all", "sfm", "direct", "trajectory", "reconstruction"], default="all",
                        help="Method to run: 'sfm', 'direct', or 'all'.")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate (FPS, default 2.0).")
    parser.add_argument("--run-spirula", action="store_true", help="Force spirula.exe execution before colorization.")
    parser.add_argument("--recalibrate-from-sfm", action="store_true", help="Recalculate rig parameters from SfM.")
    parser.add_argument("--dt", type=float, default=None, help="Manual time offset Δt in seconds.")
    parser.add_argument("--calib", type=str, default=None, help="Optional calibration JSON path.")

    args = parser.parse_args()
    if args.method == "trajectory":
        args.method = "direct"
    elif args.method == "reconstruction":
        args.method = "sfm"
    dataset_dir = Path(args.dataset)

    print("=" * 80)
    print(" MASTER LIDAR-360 CAMERA COLORIZATION PIPELINE")
    print(f" Dataset: {dataset_dir}")
    print(f" Method:  {args.method.upper()}")
    print(f" FPS:     {args.fps:.1f}")
    print("=" * 80)

    if args.recalibrate_from_sfm:
        recalibrate_from_sfm(dataset_dir, fps=args.fps)

    if args.method in ["sfm", "all"]:
        if args.run_spirula:
            run_spirula_sfm_auto(dataset_dir)
        colorize_via_spirula_sfm(dataset_dir, fps=args.fps)

    if args.method in ["direct", "all"]:
        calib_path = Path(args.calib) if args.calib else None
        colorize_via_direct_rigid(dataset_dir, calib_path, fps=args.fps, dt_override=args.dt)

    print("\n" + "=" * 80)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print(f" Colorized files saved in: {dataset_dir}")
    print(f" Deliverables consolidated in: {dataset_dir / 'deliverables'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
