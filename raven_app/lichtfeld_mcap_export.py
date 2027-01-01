"""Export Raven LiDAR (.bag) + synchronized 360 fisheye frames into Tersus MVP-S1 MCAP format
for LichtFeld Studio's native GPU LiDAR-Inertial-Visual SLAM.

Produces the folder layout expected by ``lfs::slam::loadTersusMvpS1Capture``:
- ``data/data_raw.mcap`` (ROS 1 encoding, zstd-compressed chunks + summary & indices)
- ``info/calibration.json`` (``OPENCV_FISHEYE`` intrinsics + ``transform_from_lidar``)
- ``info/device_info.json``
- ``mcap_export_report.json``
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import struct
import uuid
import zlib

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.linalg import expm, logm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
import zstandard as zstd

from raven_app.bag_io import point_array, stamp
from raven_app.camera_models import CameraModel


_MCAP_MAGIC = b'\x89MCAP0\r\n'
_OP_HEADER = 0x01
_OP_FOOTER = 0x02
_OP_SCHEMA = 0x03
_OP_CHANNEL = 0x04
_OP_MESSAGE = 0x05
_OP_CHUNK = 0x06
_OP_MESSAGE_INDEX = 0x07
_OP_CHUNK_INDEX = 0x08
_OP_STATISTICS = 0x0B
_OP_DATA_END = 0x0F

_SCHEMA_IMU = 'sensor_msgs/Imu'
_SCHEMA_LIVOX = 'livox_ros_driver2/CustomMsg'
_SCHEMA_COMPRESSED_IMAGE = 'sensor_msgs/CompressedImage'

_LIVOX_OUT_DTYPE = np.dtype([
    ('offset_time', '<u4'),
    ('x', '<f4'),
    ('y', '<f4'),
    ('z', '<f4'),
    ('reflectivity', 'u1'),
    ('tag', 'u1'),
    ('line', 'u1'),
], align=False)

_COV_ZERO_72 = b'\x00' * 72


def _mcap_str(text: str) -> bytes:
    raw = text.encode('utf-8')
    return struct.pack('<I', len(raw)) + raw


def _mcap_record(opcode: int, body: bytes) -> bytes:
    return struct.pack('<BQ', opcode, len(body)) + body


def _mcap_map_u16_u64(mapping: dict[int, int]) -> bytes:
    inner = b''.join(struct.pack('<HQ', k, v) for k, v in sorted(mapping.items()))
    return struct.pack('<I', len(inner)) + inner


def encode_ros1_imu(
    seq: int,
    stamp_ns: int,
    gyro_xyz: tuple[float, float, float],
    accel_xyz: tuple[float, float, float],
    frame_id: str = 'imu_link',
) -> bytes:
    """Serialize a ``sensor_msgs/Imu`` ROS 1 binary payload."""
    sec = int(stamp_ns // 1_000_000_000)
    nsec = int(stamp_ns % 1_000_000_000)
    header = struct.pack('<III', seq & 0xFFFFFFFF, sec, nsec) + _mcap_str(frame_id)
    orient = struct.pack('<4d', 0.0, 0.0, 0.0, 1.0)
    gyro = struct.pack('<3d', float(gyro_xyz[0]), float(gyro_xyz[1]), float(gyro_xyz[2]))
    accel = struct.pack('<3d', float(accel_xyz[0]), float(accel_xyz[1]), float(accel_xyz[2]))
    return header + orient + _COV_ZERO_72 + gyro + _COV_ZERO_72 + accel + _COV_ZERO_72


def encode_ros1_compressed_image(
    seq: int,
    stamp_ns: int,
    jpeg_bytes: bytes,
    frame_id: str = 'cam',
    fmt: str = 'jpeg',
) -> bytes:
    """Serialize a ``sensor_msgs/CompressedImage`` ROS 1 binary payload."""
    sec = int(stamp_ns // 1_000_000_000)
    nsec = int(stamp_ns % 1_000_000_000)
    header = struct.pack('<III', seq & 0xFFFFFFFF, sec, nsec) + _mcap_str(frame_id)
    return header + _mcap_str(fmt) + struct.pack('<I', len(jpeg_bytes)) + jpeg_bytes


def encode_ros1_livox_custom_msg(
    seq: int,
    stamp_ns: int,
    xyz: np.ndarray,
    offset_ns: np.ndarray,
    reflectivity: np.ndarray | None = None,
    line: np.ndarray | None = None,
    lidar_id: int = 1,
    frame_id: str = 'livox_frame',
) -> bytes:
    """Serialize a ``livox_ros_driver2/CustomMsg`` ROS 1 binary payload."""
    pts = np.asarray(xyz, dtype='<f4').reshape(-1, 3)
    n = len(pts)
    off = np.asarray(offset_ns, dtype='<u4').reshape(-1)
    if len(off) != n:
        raise ValueError('xyz and offset_ns length mismatch')

    arr = np.empty(n, dtype=_LIVOX_OUT_DTYPE)
    arr['offset_time'] = off
    arr['x'] = pts[:, 0]
    arr['y'] = pts[:, 1]
    arr['z'] = pts[:, 2]
    arr['reflectivity'] = (
        np.asarray(reflectivity, dtype=np.uint8).reshape(-1) if reflectivity is not None else 128
    )
    arr['tag'] = 0  # critical: LFS IESKF skips points where (tag & 0x3C) != 0
    arr['line'] = np.asarray(line, dtype=np.uint8).reshape(-1) if line is not None else 0

    sec = int(stamp_ns // 1_000_000_000)
    nsec = int(stamp_ns % 1_000_000_000)
    head = (
        struct.pack('<III', seq & 0xFFFFFFFF, sec, nsec)
        + _mcap_str(frame_id)
        + struct.pack('<QIB3sI', int(stamp_ns), n, lidar_id & 0xFF, b'\x00\x00\x00', n)
    )
    return head + arr.tobytes()


class McapWriter:
    """Minimal chunked zstd MCAP v0 writer compatible with LichtFeld Studio's McapRandomReader."""

    def __init__(self, path: Path, *, chunk_target_bytes: int = 8 * 1024 * 1024, zstd_level: int = 3) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open('wb')
        self._chunk_target = int(chunk_target_bytes)
        self._compressor = zstd.ZstdCompressor(level=int(zstd_level))

        self._schemas: dict[int, tuple[str, str, bytes]] = {}
        self._channels: dict[int, tuple[int, str, str, dict[str, str]]] = {}
        self._next_schema_id = 1
        self._next_channel_id = 1

        self._chunk_buf = bytearray()
        self._chunk_msg_offsets: dict[int, list[tuple[int, int]]] = {}
        self._chunk_start_ns: int | None = None
        self._chunk_end_ns = 0
        self._chunk_indices: list[tuple[int, int, int, int, dict[int, int], int, int, int]] = []

        self._channel_counts: dict[int, int] = {}
        self._total_messages = 0
        self._global_start_ns: int | None = None
        self._global_end_ns = 0
        self._closed = False

        self._fp.write(_MCAP_MAGIC)
        header_body = _mcap_str('ros1') + _mcap_str('LidarCamera360')
        self._fp.write(_mcap_record(_OP_HEADER, header_body))

    def register_schema(self, name: str, encoding: str = 'ros1msg', data: bytes = b'') -> int:
        sid = self._next_schema_id
        self._next_schema_id += 1
        self._schemas[sid] = (name, encoding, data)
        self._chunk_buf.extend(self._schema_record(sid))
        return sid

    def register_channel(
        self,
        schema_id: int,
        topic: str,
        message_encoding: str = 'ros1',
        metadata: dict[str, str] | None = None,
    ) -> int:
        cid = self._next_channel_id
        self._next_channel_id += 1
        meta = dict(metadata or {})
        self._channels[cid] = (schema_id, topic, message_encoding, meta)
        self._channel_counts[cid] = 0
        self._chunk_buf.extend(self._channel_record(cid))
        return cid

    def _schema_record(self, sid: int) -> bytes:
        name, encoding, data = self._schemas[sid]
        body = (
            struct.pack('<H', sid)
            + _mcap_str(name)
            + _mcap_str(encoding)
            + struct.pack('<I', len(data))
            + data
        )
        return _mcap_record(_OP_SCHEMA, body)

    def _channel_record(self, cid: int) -> bytes:
        schema_id, topic, message_encoding, meta = self._channels[cid]
        meta_bytes = b''.join(_mcap_str(k) + _mcap_str(v) for k, v in meta.items())
        body = (
            struct.pack('<HH', cid, schema_id)
            + _mcap_str(topic)
            + _mcap_str(message_encoding)
            + struct.pack('<I', len(meta_bytes))
            + meta_bytes
        )
        return _mcap_record(_OP_CHANNEL, body)

    def add_message(self, channel_id: int, sequence: int, log_time_ns: int, payload: bytes,
                    publish_time_ns: int | None = None) -> None:
        if self._closed:
            raise RuntimeError('McapWriter is closed')
        pub_ns = int(log_time_ns if publish_time_ns is None else publish_time_ns)
        msg_offset = len(self._chunk_buf)
        body = struct.pack('<HIQQ', channel_id, sequence & 0xFFFFFFFF, int(log_time_ns), pub_ns) + payload
        self._chunk_buf.extend(_mcap_record(_OP_MESSAGE, body))
        self._chunk_msg_offsets.setdefault(channel_id, []).append((int(log_time_ns), msg_offset))

        if self._chunk_start_ns is None or log_time_ns < self._chunk_start_ns:
            self._chunk_start_ns = int(log_time_ns)
        if log_time_ns > self._chunk_end_ns:
            self._chunk_end_ns = int(log_time_ns)
        if self._global_start_ns is None or log_time_ns < self._global_start_ns:
            self._global_start_ns = int(log_time_ns)
        if log_time_ns > self._global_end_ns:
            self._global_end_ns = int(log_time_ns)

        self._channel_counts[channel_id] = self._channel_counts.get(channel_id, 0) + 1
        self._total_messages += 1

        if len(self._chunk_buf) >= self._chunk_target:
            self._flush_chunk()

    def _flush_chunk(self) -> None:
        if not self._chunk_buf:
            return
        raw_bytes = bytes(self._chunk_buf)
        uncompressed_size = len(raw_bytes)
        uncompressed_crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
        compressed = self._compressor.compress(raw_bytes)

        c_start_ns = int(self._chunk_start_ns or 0)
        c_end_ns = int(self._chunk_end_ns)
        chunk_body = (
            struct.pack('<QQQI', c_start_ns, c_end_ns, uncompressed_size, uncompressed_crc)
            + _mcap_str('zstd')
            + struct.pack('<Q', len(compressed))
            + compressed
        )
        chunk_start_offset = self._fp.tell()
        chunk_rec = _mcap_record(_OP_CHUNK, chunk_body)
        self._fp.write(chunk_rec)
        chunk_length = len(chunk_rec)

        msg_idx_start = self._fp.tell()
        msg_idx_offsets: dict[int, int] = {}
        for cid, entries in sorted(self._chunk_msg_offsets.items()):
            msg_idx_offsets[cid] = self._fp.tell()
            pairs = b''.join(struct.pack('<QQ', t_ns, off) for t_ns, off in entries)
            idx_body = struct.pack('<HI', cid, len(pairs)) + pairs
            self._fp.write(_mcap_record(_OP_MESSAGE_INDEX, idx_body))
        msg_idx_length = self._fp.tell() - msg_idx_start

        self._chunk_indices.append((
            c_start_ns,
            c_end_ns,
            chunk_start_offset,
            chunk_length,
            msg_idx_offsets,
            msg_idx_length,
            len(compressed),
            uncompressed_size,
        ))

        self._chunk_buf.clear()
        self._chunk_msg_offsets.clear()
        self._chunk_start_ns = None
        self._chunk_end_ns = 0

    def close(self) -> None:
        if self._closed:
            return
        self._flush_chunk()
        self._fp.write(_mcap_record(_OP_DATA_END, struct.pack('<I', 0)))

        summary_start = self._fp.tell()
        for sid in sorted(self._schemas):
            self._fp.write(self._schema_record(sid))
        for cid in sorted(self._channels):
            self._fp.write(self._channel_record(cid))

        g_start = int(self._global_start_ns or 0)
        g_end = int(self._global_end_ns)
        stats_body = (
            struct.pack(
                '<QHIIIIQQ',
                self._total_messages,
                len(self._schemas),
                len(self._channels),
                0,
                0,
                len(self._chunk_indices),
                g_start,
                g_end,
            )
            + _mcap_map_u16_u64(self._channel_counts)
        )
        self._fp.write(_mcap_record(_OP_STATISTICS, stats_body))

        for (c_start, c_end, c_off, c_len, m_offs, m_len, comp_sz, uncomp_sz) in self._chunk_indices:
            ci_body = (
                struct.pack('<QQQQ', c_start, c_end, c_off, c_len)
                + _mcap_map_u16_u64(m_offs)
                + struct.pack('<Q', m_len)
                + _mcap_str('zstd')
                + struct.pack('<QQ', comp_sz, uncomp_sz)
            )
            self._fp.write(_mcap_record(_OP_CHUNK_INDEX, ci_body))

        footer_body = struct.pack('<QQI', summary_start, 0, 0)
        self._fp.write(_mcap_record(_OP_FOOTER, footer_body))
        self._fp.write(_MCAP_MAGIC)
        self._fp.flush()
        self._fp.close()
        self._closed = True

    def __enter__(self) -> 'McapWriter':
        return self

    def __exit__(self, *args) -> None:
        self.close()


def fit_opencv_fisheye_from_intrinsics(
    intrinsics: dict,
    *,
    circle_radius_frac: float = 0.455,
) -> tuple[dict, float]:
    """Convert ``THIN_PRISM_FISHEYE`` / ``OPENCV_FISHEYE`` intrinsics to Tersus ``OPENCV_FISHEYE`` format.

    When converting from richer distortion models (e.g. ``THIN_PRISM_FISHEYE``), jointly fits
    ``(fx, fy, cx, cy, k1, k2, k3, k4)`` inside the active ``circle_radius_frac`` fisheye circle so
    asymmetries/decentering are absorbed as well as radial distortion permits.

    Returns ``(camera_calibration_fields, rms_fit_error_px)``.
    """
    model_name = str(intrinsics.get('camera_model') or intrinsics.get('model') or 'THIN_PRISM_FISHEYE').upper()
    width = int(intrinsics['width'])
    height = int(intrinsics['height'])
    fx = float(intrinsics['fx'])
    fy = float(intrinsics['fy'])
    cx = float(intrinsics['cx'])
    cy = float(intrinsics['cy'])

    if model_name == 'OPENCV_FISHEYE':
        k1 = float(intrinsics.get('k1', 0.0))
        k2 = float(intrinsics.get('k2', 0.0))
        k3 = float(intrinsics.get('k3', 0.0))
        k4 = float(intrinsics.get('k4', 0.0))
        rms_px = 0.0
    else:
        src_cam = CameraModel.from_intrinsics(model_name, intrinsics, width=width, height=height)
        thetas = np.linspace(0.02, 1.55, 64)
        phis = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        tt, pp = np.meshgrid(thetas, phis, indexing='ij')
        tt = tt.ravel()
        pp = pp.ravel()
        dirs = np.column_stack([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)])
        u_gt, v_gt, valid, _ = src_cam.project(dirs)
        r_px = np.hypot(u_gt - cx, v_gt - cy)
        keep = valid & (r_px <= float(circle_radius_frac) * float(min(width, height)))
        if int(np.count_nonzero(keep)) < 64:
            keep = valid
        tt, pp, u_gt, v_gt = tt[keep], pp[keep], u_gt[keep], v_gt[keep]

        # Initial guess from linear least squares on radial polynomial (fixed fx, fy, cx, cy).
        cph = np.cos(pp)
        sph = np.sin(pp)
        xn = (u_gt - cx) / fx
        yn = (v_gt - cy) / fy
        theta_d = xn * cph + yn * sph
        target = theta_d / tt - 1.0
        t2 = tt * tt
        A = np.column_stack([t2, t2 * t2, t2 * t2 * t2, t2 * t2 * t2 * t2])
        coeffs, *_ = np.linalg.lstsq(A, target, rcond=None)
        k1_0, k2_0, k3_0, k4_0 = (float(c) for c in coeffs)

        def _residual(p: np.ndarray) -> np.ndarray:
            p_fx, p_fy, p_cx, p_cy, p_k1, p_k2, p_k3, p_k4 = p
            td = tt * (1.0 + t2 * (p_k1 + t2 * (p_k2 + t2 * (p_k3 + t2 * p_k4))))
            du = p_fx * td * cph + p_cx - u_gt
            dv = p_fy * td * sph + p_cy - v_gt
            return np.concatenate([du, dv])

        p0 = np.array([fx, fy, cx, cy, k1_0, k2_0, k3_0, k4_0], dtype=np.float64)
        sol = least_squares(_residual, p0, method='lm')
        fx, fy, cx, cy, k1, k2, k3, k4 = (float(v) for v in sol.x)

        res_2n = sol.fun.reshape(2, -1)
        rms_px = float(np.sqrt(np.mean(res_2n[0] ** 2 + res_2n[1] ** 2)))

    out = {
        'width': width,
        'height': height,
        'intrinsic': {'fl_x': fx, 'fl_y': fy, 'cx': cx, 'cy': cy},
        'distortion': {
            'model': 'OPENCV_FISHEYE',
            'params': {'k1': k1, 'k2': k2, 'k3': k3, 'k4': k4},
        },
    }
    return out, rms_px


def _invert_lidar_to_cam(T_lidar_to_cam_body: list | np.ndarray) -> tuple[list[list[float]], list[float]]:
    """Invert ``p_lidar = R_LC @ p_cam + t_LC`` into ``p_cam = R_CL @ p_lidar + t_CL``."""
    T = np.asarray(T_lidar_to_cam_body, dtype=np.float64)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError(f'Expected finite 4x4 rigid transform, got shape {T.shape}')
    R_lc = T[:3, :3]
    t_lc = T[:3, 3]
    R_cl = R_lc.T
    t_cl = -(R_cl @ t_lc)
    return R_cl.tolist(), t_cl.tolist()


def detect_upside_down_lenses(
    cal_json: dict,
    mean_imu_accel: np.ndarray | None,
    *,
    threshold: float = 0.5,
) -> list[bool]:
    """Detect which cameras have world UP pointing downward (+Y_cam) from mean IMU acceleration."""
    cams = cal_json.get('cameras') or []
    if mean_imu_accel is None:
        return [False] * len(cams)
    acc = np.asarray(mean_imu_accel, dtype=np.float64).reshape(-1)
    if acc.size != 3 or not np.all(np.isfinite(acc)):
        return [False] * len(cams)
    norm = float(np.linalg.norm(acc))
    if norm < 1.0:
        return [False] * len(cams)
    g_up = acc / norm

    R_il = np.eye(3, dtype=np.float64)
    imu_list = cal_json.get('imu') or []
    if imu_list and isinstance(imu_list[0], dict):
        xform = imu_list[0].get('lidar_to_imu_transform') or {}
        if 'rotation' in xform:
            R_il = np.asarray(xform['rotation'], dtype=np.float64).reshape(3, 3)

    flags: list[bool] = []
    for cam in cams:
        xf = cam.get('transform_from_lidar') or {}
        R_cl = np.asarray(xf.get('rotation', np.eye(3)), dtype=np.float64).reshape(3, 3)
        R_cam_imu = R_cl @ R_il.T
        up_in_cam = R_cam_imu @ g_up
        flags.append(bool(up_in_cam[1] > float(threshold)))
    return flags


def apply_rotate_180_to_camera_calib(cam: dict) -> dict:
    """Transform Tersus camera intrinsics and extrinsics to match ``cv2.ROTATE_180`` images.

    In OpenCV/COLMAP/LichtFeld pixel-center coordinates (``u = x + 0.5``), rotating an image of
    size ``(W, H)`` by 180 degrees transforms pixel centers as ``u' = W - u, v' = H - v``,
    principal point as ``cx' = W - cx, cy' = H - cy``, and camera coordinates by
    ``S = diag(-1, -1, +1)`` (proper ``SO(3)`` rotation with ``det(S) = +1``).
    """
    out = copy.deepcopy(cam)
    w = float(out['width'])
    h = float(out['height'])
    intr = out['intrinsic']
    intr['cx'] = w - float(intr['cx'])
    intr['cy'] = h - float(intr['cy'])

    S = np.diag([-1.0, -1.0, 1.0])
    xf = out['transform_from_lidar']
    R_cl = np.asarray(xf['rotation'], dtype=np.float64).reshape(3, 3)
    t_cl = np.asarray(xf['position'], dtype=np.float64).reshape(3)
    xf['rotation'] = (S @ R_cl).tolist()
    xf['position'] = (S @ t_cl).tolist()
    return out


def _resolve_rotate_180_flags(
    rotate_180: str | bool,
    cal_json: dict,
    mean_imu_accel: np.ndarray | None,
) -> list[bool]:
    n_cams = len(cal_json.get('cameras') or [])
    if isinstance(rotate_180, bool):
        return [rotate_180] * n_cams
    mode = str(rotate_180).strip().lower()
    if mode in ('always', 'true', '1', 'yes'):
        return [True] * n_cams
    if mode in ('never', 'false', '0', 'no'):
        return [False] * n_cams
    if mode == 'auto':
        return detect_upside_down_lenses(cal_json, mean_imu_accel)
    raise ValueError(f'Unsupported rotate_180 mode: {rotate_180!r}')


def _detect_camera_pair_from_frames(frames_json: Path | None) -> tuple[str, str]:
    """Detect whether ``frames.json`` holds ``(cam0, cam1)`` or built-in ``(cam2, cam3)``."""
    if frames_json is not None and frames_json.is_file():
        try:
            ts_map = json.loads(frames_json.read_text(encoding='utf-8')).get('timestamps') or {}
            keys = [str(k).replace('\\', '/') for k in ts_map]
            if any(k.startswith('cam0/') for k in keys) and any(k.startswith('cam1/') for k in keys):
                return ('cam0', 'cam1')
            if any(k.startswith('cam2/') for k in keys) and any(k.startswith('cam3/') for k in keys):
                return ('cam2', 'cam3')
        except (OSError, ValueError):
            pass
    return ('cam0', 'cam1')


def _extract_aux_stereo_pair(calib: dict, aux_calib: dict | None = None) -> tuple[dict, dict] | None:
    """Find a built-in fisheye stereo pair (e.g. Raven Max ``cam2``/``cam3``) in calibration dicts."""
    candidates: list[dict] = []
    if isinstance(aux_calib, dict) and isinstance(aux_calib.get('cameras'), list):
        candidates.extend(c for c in aux_calib['cameras'] if isinstance(c, dict))
    if isinstance(calib.get('cameras'), list):
        candidates.extend(c for c in calib['cameras'] if isinstance(c, dict))
    if isinstance(calib.get('auxiliary_cameras'), list):
        candidates.extend(c for c in calib['auxiliary_cameras'] if isinstance(c, dict))
    for body in calib.get('bodies') or ():
        if isinstance(body, dict) and body.get('body_id') != 'main':
            for cam in body.get('cameras') or ():
                if isinstance(cam, dict):
                    candidates.append(cam)

    by_name: dict[str, dict] = {}
    for entry in candidates:
        name = str(entry.get('camera_name') or entry.get('name') or '').strip()
        if name and name not in by_name and entry.get('enabled', True):
            by_name[name] = entry

    for left_name, right_name in (('cam2', 'cam3'),):
        if left_name in by_name and right_name in by_name:
            return by_name[left_name], by_name[right_name]
    return None


def _aux_entry_to_tersus_cam(entry: dict, cam_name: str, tersus_name: str) -> tuple[dict, float]:
    intr = dict(entry.get('intrinsics') or {})
    if 'width' not in intr and entry.get('width'):
        intr['width'] = entry['width']
    if 'height' not in intr and entry.get('height'):
        intr['height'] = entry['height']
    if 'camera_model' not in intr and 'model' not in intr:
        intr['camera_model'] = entry.get('camera_model') or entry.get('model') or 'OPENCV_FISHEYE'
    fit, rms = fit_opencv_fisheye_from_intrinsics(intr)
    T = (
        entry.get(f'T_lidar_to_{cam_name}_rigid_4x4')
        or entry.get('T_lidar_to_cam2_rigid_4x4')
        or entry.get('T_lidar_to_cam')
    )
    if T is None:
        raise ValueError(f'Missing rigid transform for {cam_name} in calibration JSON')
    R_cl, t_cl = _invert_lidar_to_cam(T)
    fit['name'] = tersus_name
    fit['transform_from_lidar'] = {'rotation': R_cl, 'position': t_cl}
    return fit, rms


def build_tersus_calibration_json(
    calib: dict,
    *,
    R_imu_lidar: np.ndarray | None = None,
    t_imu_lidar: np.ndarray | None = None,
    aux_calib: dict | None = None,
) -> tuple[dict, dict[str, float]]:
    """Build Tersus-compatible ``info/calibration.json`` from a LidarCamera360 rig calibration dict."""
    R_il = np.eye(3, dtype=np.float64) if R_imu_lidar is None else np.asarray(R_imu_lidar, dtype=np.float64).reshape(3, 3)
    t_il = np.zeros(3, dtype=np.float64) if t_imu_lidar is None else np.asarray(t_imu_lidar, dtype=np.float64).reshape(3)

    c0_intr = calib.get('cam0_front_intrinsics') or calib.get('cam0')
    c1_intr = calib.get('cam1_rear_intrinsics') or calib.get('cam1')
    if c0_intr and c1_intr:
        c0_fit, rms0 = fit_opencv_fisheye_from_intrinsics(c0_intr)
        c1_fit, rms1 = fit_opencv_fisheye_from_intrinsics(c1_intr)

        R0_cl, t0_cl = _invert_lidar_to_cam(calib['T_lidar_to_cam0_rigid_4x4'])
        R1_cl, t1_cl = _invert_lidar_to_cam(calib['T_lidar_to_cam1_rigid_4x4'])

        c0_fit['name'] = 'left'
        c0_fit['transform_from_lidar'] = {'rotation': R0_cl, 'position': t0_cl}
        c1_fit['name'] = 'right'
        c1_fit['transform_from_lidar'] = {'rotation': R1_cl, 'position': t1_cl}
    else:
        pair = _extract_aux_stereo_pair(calib, aux_calib=aux_calib)
        if pair is None:
            raise ValueError('Calibration JSON must contain cam0_front_intrinsics and cam1_rear_intrinsics (or built-in cam2/cam3 fisheye pair)')
        left_entry, right_entry = pair
        left_id = str(left_entry.get('camera_name') or left_entry.get('name') or 'cam2')
        right_id = str(right_entry.get('camera_name') or right_entry.get('name') or 'cam3')
        c0_fit, rms0 = _aux_entry_to_tersus_cam(left_entry, left_id, 'left')
        c1_fit, rms1 = _aux_entry_to_tersus_cam(right_entry, right_id, 'right')

    cal_json = {
        'calibration_time': str(calib.get('updated_utc') or calib.get('calibration_time') or ''),
        'imu': [
            {
                'is_calibrated': True,
                'lidar_to_imu_transform': {
                    'rotation': R_il.tolist(),
                    'position': t_il.tolist(),
                },
            }
        ],
        'cameras': [c0_fit, c1_fit],
    }
    return cal_json, {'left_fit_rms_px': rms0, 'right_fit_rms_px': rms1}


def _read_workflow_config_paths(project_dir: Path) -> tuple[Path | None, Path | None]:
    """Read the latest existing ``(bag_path, insv_path)`` recorded in ``workflow_config.json``."""
    wf_path = project_dir / 'workflow_config.json'
    if not wf_path.is_file():
        return None, None
    try:
        wf = json.loads(wf_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, None
    bag_out: Path | None = None
    insv_out: Path | None = None
    for run in reversed(wf.get('runs') or []):
        if not isinstance(run, dict):
            continue
        paths = run.get('paths') or {}
        if bag_out is None:
            bag_raw = (paths.get('bag') or {}).get('path')
            if bag_raw:
                cand = Path(bag_raw)
                if cand.is_file():
                    bag_out = cand.resolve()
        if insv_out is None:
            insv_raw = (paths.get('insv') or {}).get('path')
            if insv_raw:
                cand = Path(insv_raw)
                if cand.is_file():
                    insv_out = cand.resolve()
        if bag_out is not None and insv_out is not None:
            break
    return bag_out, insv_out


def _discover_bag_file(project_dir: Path, manifest: dict, wf_bag: Path | None) -> Path | None:
    """Resolve the source ``.bag`` for a project workspace or Studio output folder."""
    bags = sorted(project_dir.glob('LIDAR_*.bag')) or sorted(project_dir.glob('*.bag'))
    if bags:
        return bags[0].resolve()

    cap_bag = (manifest.get('capture') or {}).get('bag')
    if cap_bag:
        cand = Path(cap_bag)
        if not cand.is_absolute():
            cand = project_dir / cand
        if cand.is_file():
            return cand.resolve()

    if wf_bag is not None and wf_bag.is_file():
        return wf_bag.resolve()

    parent = project_dir.parent
    if parent.is_dir():
        parent_bags = sorted(parent.glob('*.bag'))
        if len(parent_bags) == 1:
            stem = parent_bags[0].stem
            if project_dir.name.startswith(stem) or stem in project_dir.name:
                return parent_bags[0].resolve()
    return None


def _discover_calib_file(project_dir: Path) -> Path | None:
    for cand_name in (
        'rig_calibration_photometric.json',
        'rig_calibration.json',
        'rig_profile_adapted.json',
        'third_camera_calibrated.json',
        'cameras/third_camera_calibrated.json',
        'rig_profile/raven_max.json',
        'rig_profile/raven_one_rs.json',
        'rig_profile/raven_x4.json',
    ):
        cand = project_dir / cand_name
        if cand.is_file():
            return cand.resolve()
    if (project_dir / 'rig_profile').is_dir():
        cands = sorted((project_dir / 'rig_profile').glob('*.json'))
        if cands:
            return cands[0].resolve()
    return None


def _discover_insv_pair(
    project_dir: Path,
    insv_path: Path | None,
    secondary_insv_path: Path | None,
    manifest: dict | None = None,
    wf_insv: Path | None = None,
) -> tuple[Path | None, Path | None]:
    from raven_app.video import normalize_dual_insv_pair

    if insv_path is not None:
        return normalize_dual_insv_pair(Path(insv_path).resolve(), Path(secondary_insv_path).resolve() if secondary_insv_path else None)

    cap_insv = ((manifest or {}).get('capture') or {}).get('insv')
    if cap_insv:
        cand = Path(cap_insv)
        if not cand.is_absolute():
            cand = project_dir / cand
        if cand.is_file():
            return normalize_dual_insv_pair(cand.resolve())

    if wf_insv is not None and wf_insv.is_file():
        return normalize_dual_insv_pair(wf_insv.resolve())

    cands_00 = sorted(project_dir.glob('*_00_*.insv'))
    if cands_00:
        return normalize_dual_insv_pair(cands_00[0])
    all_insv = sorted(project_dir.glob('*.insv'))
    if all_insv:
        return normalize_dual_insv_pair(all_insv[0])
    return None, None


def inspect_lichtfeld_mcap_sources(
    project_or_bag: Path | str,
    bag_path: Path | str | None = None,
) -> dict:
    """Fast, side-effect-free inspection of LichtFeld MCAP readiness for GUI/CLI."""
    src = Path(project_or_bag).resolve()
    if src.is_file() and src.suffix.lower() != '.bag':
        import zipfile
        try:
            with zipfile.ZipFile(src, 'r') as zf:
                names = set(zf.namelist())
                manifest = {}
                if 'project.json' in names:
                    manifest = json.loads(zf.read('project.json').decode('utf-8'))
                bag_found: str | None = str(Path(bag_path).resolve()) if bag_path else None
                if bag_found is None:
                    cap_bag = (manifest.get('capture') or {}).get('bag')
                    if cap_bag and Path(cap_bag).is_file():
                        bag_found = str(Path(cap_bag).resolve())
                calib_found = any(
                    n.endswith(('rig_calibration_photometric.json', 'rig_calibration.json',
                                'rig_profile_adapted.json', 'third_camera_calibrated.json'))
                    or (n.startswith('rig_profile/') and n.endswith('.json'))
                    for n in names
                )
                cap_insv = (manifest.get('capture') or {}).get('insv')
                has_insv = bool(cap_insv and Path(cap_insv).is_file())
                has_frames = 'images/frames.json' in names or 'photo_alignment/images/frames.json' in names
                ready = bool(bag_found and calib_found and (has_frames or has_insv))
                reason = '' if ready else (
                    'Select the original LiDAR .bag file' if not bag_found
                    else 'Missing rig calibration' if not calib_found
                    else 'Missing frames.json or INSV video'
                )
                return {
                    'ready': ready,
                    'bag_path': bag_found,
                    'calib_path': 'rig_calibration.json' if calib_found else None,
                    'has_frames_or_insv': bool(has_frames or has_insv),
                    'reason': reason,
                }
        except Exception as exc:
            return {'ready': False, 'bag_path': None, 'calib_path': None, 'has_frames_or_insv': False, 'reason': str(exc)}

    project_dir = src.parent if src.is_file() else src
    manifest: dict = {}
    proj_file = project_dir / 'project.json'
    if proj_file.is_file():
        try:
            manifest = json.loads(proj_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest = {}

    wf_bag, wf_insv = _read_workflow_config_paths(project_dir)
    if bag_path is not None:
        resolved_bag: Path | None = Path(bag_path).resolve() if Path(bag_path).is_file() else None
    elif src.is_file() and src.suffix.lower() == '.bag':
        resolved_bag = src
    else:
        resolved_bag = _discover_bag_file(project_dir, manifest, wf_bag)

    resolved_calib = _discover_calib_file(project_dir)
    has_frames = (project_dir / 'images' / 'frames.json').is_file() or (
        project_dir / 'photo_alignment' / 'images' / 'frames.json'
    ).is_file()
    insv_primary, _ = _discover_insv_pair(project_dir, None, None, manifest=manifest, wf_insv=wf_insv)
    has_frames_or_insv = bool(has_frames or (insv_primary is not None and insv_primary.is_file()))
    ready = bool(resolved_bag is not None and resolved_calib is not None and has_frames_or_insv)
    reason = '' if ready else (
        'No LiDAR .bag file auto-detected (select .bag below)' if resolved_bag is None
        else 'No calibration JSON found in project' if resolved_calib is None
        else 'No frames.json or .insv video found in project'
    )
    return {
        'ready': ready,
        'bag_path': str(resolved_bag) if resolved_bag is not None else None,
        'calib_path': str(resolved_calib) if resolved_calib is not None else None,
        'has_frames_or_insv': has_frames_or_insv,
        'reason': reason,
    }


def _discover_mcap_inputs(
    project_or_bag: Path,
    *,
    bag_path: Path | None,
    calib_path: Path | None,
    images_dir: Path | None,
    frames_json: Path | None,
    masks_dir: Path | None,
    insv_path: Path | None = None,
    secondary_insv_path: Path | None = None,
    fps: float | None = None,
    sharp_window: int = 5,
    jpeg_quality: int = 98,
    dt_sync: float | None,
    t_ref_s: float | None,
    log=print,
) -> dict:
    src = Path(project_or_bag).resolve()
    project_dir = src.parent if src.is_file() else src
    manifest: dict = {}
    proj_file = project_dir / 'project.json'
    if proj_file.is_file():
        try:
            manifest = json.loads(proj_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest = {}

    wf_bag, wf_insv = _read_workflow_config_paths(project_dir)

    if bag_path is None:
        if src.is_file() and src.suffix.lower() == '.bag':
            bag_path = src
        else:
            bag_path = _discover_bag_file(project_dir, manifest, wf_bag)
            if bag_path is None:
                raise FileNotFoundError(f'No .bag file found in {project_dir}')
    bag_path = Path(bag_path).resolve()

    if calib_path is None:
        calib_path = _discover_calib_file(project_dir)
    if calib_path is None or not Path(calib_path).is_file():
        raise FileNotFoundError(f'No calibration JSON found in {project_dir}')
    calib_path = Path(calib_path).resolve()

    default_images_dir = (project_dir / 'images').resolve()
    if not (default_images_dir / 'frames.json').is_file() and (project_dir / 'photo_alignment' / 'images' / 'frames.json').is_file():
        default_images_dir = (project_dir / 'photo_alignment' / 'images').resolve()
    default_frames_json = default_images_dir / 'frames.json'
    if images_dir is None:
        images_dir = default_images_dir
    images_dir = Path(images_dir).resolve()
    if frames_json is None:
        frames_json = images_dir / 'frames.json'
    frames_json = Path(frames_json).resolve()

    source_insv: Path | None = None
    extraction_fps: float | None = float(fps) if fps is not None else None
    used_custom_insv = False

    if fps is not None or insv_path is not None or not frames_json.is_file():
        primary_insv, secondary_insv = _discover_insv_pair(
            project_dir, insv_path, secondary_insv_path, manifest=manifest, wf_insv=wf_insv
        )
        if primary_insv is not None and primary_insv.is_file():
            from raven_app.video import extract_video_frames

            eff_fps = float(fps) if fps is not None else 2.0
            if eff_fps <= 0.0:
                raise ValueError(f'fps must be positive, got {eff_fps}')
            cache_root = project_dir / f'.mcap_frames_{eff_fps:g}fps'
            log(f'[*] Extracting dual-fisheye frames at {eff_fps:g} fps from {primary_insv.name}...')
            ok = extract_video_frames(
                primary_insv,
                cache_root,
                fps=eff_fps,
                sharp_window=int(sharp_window),
                jpeg_quality=int(jpeg_quality),
                secondary_insv_path=secondary_insv,
            )
            if not ok:
                raise RuntimeError(f'Failed extracting frames from INSV: {primary_insv}')
            images_dir = (cache_root / 'images').resolve()
            frames_json = (images_dir / 'frames.json').resolve()
            source_insv = primary_insv.resolve()
            extraction_fps = eff_fps
            used_custom_insv = True
        elif not frames_json.is_file():
            raise FileNotFoundError(f'frames.json not found and no .insv found in {project_dir}: {frames_json}')

    if not frames_json.is_file():
        raise FileNotFoundError(f'frames.json not found: {frames_json}')

    if dt_sync is None:
        if 'dt_sync_seconds' in manifest:
            dt_sync = float(manifest['dt_sync_seconds'])
        else:
            try:
                cal_meta = json.loads(calib_path.read_text(encoding='utf-8'))
                if 'dt_sync_seconds' in cal_meta:
                    dt_sync = float(cal_meta['dt_sync_seconds'])
            except (OSError, ValueError):
                pass
        if dt_sync is None and (project_dir / 'colmap_to_lidar_alignment.json').is_file():
            align = json.loads((project_dir / 'colmap_to_lidar_alignment.json').read_text(encoding='utf-8'))
            if 'dt_sync_seconds' in align:
                dt_sync = float(align['dt_sync_seconds'])
        if dt_sync is None:
            dt_sync = 0.0

    if t_ref_s is None:
        traj_rel = (manifest.get('assets') or {}).get('trajectory')
        traj_candidates = []
        if traj_rel:
            traj_candidates.append(project_dir / traj_rel)
        traj_candidates.extend(sorted(project_dir.glob('slam_*/result/*.txt')))
        for tp in traj_candidates:
            if tp.is_file():
                with tp.open('r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        s = line.strip()
                        if not s or s.startswith('#'):
                            continue
                        t_ref_s = float(s.split()[0])
                        break
                if t_ref_s is not None:
                    break

    resolved_masks_dir: Path | None = None
    if masks_dir is not None:
        cand_masks = Path(masks_dir).resolve()
        if cand_masks.is_dir():
            resolved_masks_dir = cand_masks
    else:
        for rel in ('masks', 'colmap_3dgs/masks'):
            cand_masks = project_dir / rel
            if any((cand_masks / c).is_dir() for c in ('cam0', 'cam1', 'cam2', 'cam3')):
                resolved_masks_dir = cand_masks.resolve()
                break

    return {
        'project_dir': project_dir,
        'bag_path': bag_path,
        'calib_path': calib_path,
        'images_dir': images_dir,
        'frames_json': frames_json,
        'default_frames_json': default_frames_json if default_frames_json.is_file() else None,
        'used_custom_insv': used_custom_insv,
        'source_insv': source_insv,
        'extraction_fps': extraction_fps,
        'masks_dir': resolved_masks_dir,
        'dt_sync': float(dt_sync),
        't_ref_s': t_ref_s,
    }


def _build_timestamp_mask_lookup(
    default_frames_json: Path | None,
    masks_dir: Path | None,
    *,
    camera_pair: tuple[str, str] = ('cam0', 'cam1'),
) -> dict[int, tuple[np.ndarray, list[Path | None]]]:
    """Index existing masks by lens and sorted timestamp for timestamp-based matching."""
    if default_frames_json is None or not default_frames_json.is_file() or masks_dir is None:
        return {}
    meta = json.loads(default_frames_json.read_text(encoding='utf-8'))
    ts_map = meta.get('timestamps') or {}
    per_lens: dict[int, list[tuple[float, Path | None]]] = {0: [], 1: []}
    images_root = default_frames_json.parent
    c0_prefix = f'{camera_pair[0]}/'
    c1_prefix = f'{camera_pair[1]}/'
    for rel_name, video_t in ts_map.items():
        norm = str(rel_name).replace('\\', '/')
        if norm.startswith(c0_prefix):
            lens = 0
        elif norm.startswith(c1_prefix):
            lens = 1
        else:
            continue
        m_path = _find_mask_for_image(masks_dir, lens, images_root / norm, camera_name=camera_pair[lens])
        per_lens[lens].append((float(video_t), m_path))
    out: dict[int, tuple[np.ndarray, list[Path | None]]] = {}
    for lens, items in per_lens.items():
        if not items:
            continue
        items.sort(key=lambda it: it[0])
        out[lens] = (np.asarray([it[0] for it in items], dtype=np.float64), [it[1] for it in items])
    return out


def _match_mask_by_timestamp(
    lookup: dict[int, tuple[np.ndarray, list[Path | None]]],
    lens_idx: int,
    video_t: float,
    *,
    max_dt_s: float = 0.05,
) -> Path | None:
    entry = lookup.get(lens_idx)
    if not entry:
        return None
    ts_arr, paths = entry
    pos = int(np.searchsorted(ts_arr, float(video_t)))
    best_path: Path | None = None
    best_dt = float(max_dt_s)
    for idx in (pos - 1, pos):
        if 0 <= idx < len(ts_arr):
            dt = abs(float(ts_arr[idx]) - float(video_t))
            if dt <= best_dt and paths[idx] is not None:
                best_dt = dt
                best_path = paths[idx]
    return best_path


def _find_mask_for_image(
    masks_dir: Path | None,
    lens_idx: int,
    jpg_path: Path,
    *,
    camera_name: str | None = None,
) -> Path | None:
    if masks_dir is None:
        return None
    cam_dir = masks_dir / (camera_name or f'cam{lens_idx}')
    if not cam_dir.is_dir():
        return None
    for cand in (
        cam_dir / f'{jpg_path.name}.png',
        cam_dir / f'{jpg_path.stem}.png',
        cam_dir / jpg_path.name,
    ):
        if cand.is_file():
            return cand
    return None


def _encode_camera_jpeg(jpg_path: Path, rotate_180: bool, jpeg_quality: int) -> bytes:
    raw = jpg_path.read_bytes()
    if not rotate_180:
        return raw
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Failed decoding JPEG image for 180-deg rotation: {jpg_path}')
    rot = cv2.rotate(img, cv2.ROTATE_180)
    ok, enc = cv2.imencode('.jpg', rot, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError(f'Failed encoding rotated JPEG image: {jpg_path}')
    return enc.tobytes()


def _export_single_mask_png(src_mask: Path, dst_mask: Path, rotate_180: bool) -> None:
    img = cv2.imread(str(src_mask), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f'Failed reading mask PNG: {src_mask}')
    binary = np.where(img > 127, np.uint8(255), np.uint8(0))
    if rotate_180:
        binary = cv2.rotate(binary, cv2.ROTATE_180)
    dst_mask.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode('.png', binary)
    if not ok:
        raise RuntimeError(f'Failed encoding mask PNG: {dst_mask}')
    dst_mask.write_bytes(enc.tobytes())


def _build_run_lfs_slam_script() -> str:
    return """\"\"\"Run LichtFeld Studio native LiDAR-Inertial-Visual SLAM with pre-exported per-frame masks.

Intended to run inside LichtFeld Studio's embedded Python runtime:
    LichtFeld-Studio.exe --headless --python-script="<this_file>"
\"\"\"
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

import lichtfeld as lf


def _tensor_hw_mask(prev):
    if prev is None:
        return None
    if len(prev.shape) == 2:
        return prev
    try:
        return prev[:, :, 0]
    except Exception:
        return prev.slice(2, 0, 1).squeeze(2)


def main() -> None:
    mcap_root = Path(__file__).resolve().parent
    out_dir = Path(os.environ.get('LFS_SLAM_OUT_DIR', str(mcap_root / 'slam_colmap'))).resolve()

    spec = lf.capture.CaptureMaskSpec()
    spec.enable_lens_circle = True
    spec.lens_circle_radius_fraction = 0.455
    spec.enable_rim_occluder = True

    manifest_path = mcap_root / 'masks' / 'manifest.json'
    loaded_counts = [0, 0]
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        print(f'[masks] Loading capture masks from {manifest_path} (counts={manifest.get("counts")})')
        for lens in (0, 1):
            lens_dir = mcap_root / 'masks' / f'lens{lens}'
            if not lens_dir.is_dir():
                continue
            pngs = sorted(lens_dir.glob('*.png'))
            if not pngs:
                continue
            msrc = lf.capture.open(str(lens_dir))
            fc = int(msrc.frame_count(0))
            for k in range(fc):
                fpath = Path(msrc.image_frame_path(0, k))
                m = re.search(r'(\\d+)$', fpath.stem)
                frame_idx = int(m.group(1)) if m else k
                spec.set_frame_mask_path(lens, frame_idx, str(fpath.resolve()))
                prev = msrc.read_preview(0, k, max_dim=364)
                valid_2d = _tensor_hw_mask(prev)
                if valid_2d is not None:
                    spec.set_frame_mask(lens, frame_idx, valid_2d)
                loaded_counts[lens] += 1
        print(f'[masks] Attached per-frame masks to CaptureMaskSpec: {loaded_counts}')
    else:
        print('[masks] No masks/manifest.json found; using built-in lens_circle + rim_occluder only')

    session = lf.slam.Session()
    session.start(str(mcap_root), save_camera_images=True, capture_masks=spec)

    last_status = None
    while True:
        snap = session.snapshot()
        phase = snap.get('phase') or snap.get('state') or ''
        msg = snap.get('message') or ''
        status = (phase, msg)
        if status != last_status:
            print(f'[slam] {phase}: {msg}', flush=True)
            last_status = status
        if not snap.get('running', False):
            err = snap.get('error')
            if err or str(snap.get('state', '')).lower() == 'error':
                raise RuntimeError(f'LichtFeld SLAM failed: {err or msg}')
            break
        time.sleep(0.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    exported = session.export_colmap(str(out_dir))
    try:
        session.stop()
    except Exception:
        pass
    print(f'[slam] Exported COLMAP dataset to: {exported} (masks attached: {loaded_counts})')


if __name__ == '__main__':
    main()
"""


def _collect_synced_camera_frames(
    images_dir: Path,
    frames_json: Path,
    t_ref_s: float,
    dt_sync: float,
    *,
    max_pairs: int = 0,
    camera_pair: tuple[str, str] | None = None,
) -> list[tuple[int, int, str, Path, float]]:
    """Build ``[(stamp_ns, lens_idx, topic_rel, jpg_path, video_t), ...]`` in chronological order."""
    if camera_pair is None:
        camera_pair = _detect_camera_pair_from_frames(frames_json)
    c0_prefix = f'{camera_pair[0]}/'
    c1_prefix = f'{camera_pair[1]}/'
    meta = json.loads(frames_json.read_text(encoding='utf-8'))
    ts_map = meta.get('timestamps') or {}
    pairs: dict[str, dict[int, tuple[float, Path]]] = {}
    for rel_name, video_t in ts_map.items():
        norm = str(rel_name).replace('\\', '/')
        if norm.startswith(c0_prefix):
            lens = 0
            key = norm[len(c0_prefix):]
        elif norm.startswith(c1_prefix):
            lens = 1
            key = norm[len(c1_prefix):]
        else:
            continue
        p = images_dir / norm
        if p.is_file():
            pairs.setdefault(key, {})[lens] = (float(video_t), p)

    ordered_keys = sorted(
        k for k, v in pairs.items() if 0 in v and 1 in v
    )
    if max_pairs > 0:
        ordered_keys = ordered_keys[:max_pairs]

    events: list[tuple[int, int, str, Path, float]] = []
    for key in ordered_keys:
        t0, p0 = pairs[key][0]
        t1, p1 = pairs[key][1]
        t_pair = 0.5 * (t0 + t1)
        t_lidar_ns = int(round((float(t_ref_s) + (t_pair - float(dt_sync))) * 1e9))
        if t_lidar_ns <= 0:
            continue
        events.append((t_lidar_ns, 0, 'cam_left', p0, t0))
        events.append((t_lidar_ns, 1, 'cam_right', p1, t1))
    events.sort(key=lambda item: (item[0], item[1]))
    return events


def export_lichtfeld_mcap(
    project_or_bag: Path | str,
    out_dir: Path | str | None = None,
    *,
    bag_path: Path | str | None = None,
    calib_path: Path | str | None = None,
    images_dir: Path | str | None = None,
    frames_json: Path | str | None = None,
    masks_dir: Path | str | None = None,
    insv_path: Path | str | None = None,
    secondary_insv_path: Path | str | None = None,
    fps: float | None = None,
    sharp_window: int = 5,
    include_masks: bool = True,
    rotate_180: str | bool = 'auto',
    jpeg_quality: int = 98,
    imu_leadin_on_moving_start: bool = True,
    dt_sync: float | None = None,
    t_ref_s: float | None = None,
    lidar_topic: str | None = None,
    imu_topic: str | None = None,
    max_pairs: int = 0,
    log=print,
) -> Path:
    """Package Raven ``.bag`` + 360 frames + masks + calibration into Tersus MVP-S1 MCAP format for LFS SLAM."""
    cfg = _discover_mcap_inputs(
        Path(project_or_bag),
        bag_path=Path(bag_path) if bag_path else None,
        calib_path=Path(calib_path) if calib_path else None,
        images_dir=Path(images_dir) if images_dir else None,
        frames_json=Path(frames_json) if frames_json else None,
        masks_dir=Path(masks_dir) if masks_dir else None,
        insv_path=Path(insv_path) if insv_path else None,
        secondary_insv_path=Path(secondary_insv_path) if secondary_insv_path else None,
        fps=fps,
        sharp_window=int(sharp_window),
        jpeg_quality=int(jpeg_quality),
        dt_sync=dt_sync,
        t_ref_s=t_ref_s,
        log=log,
    )
    bag_file: Path = cfg['bag_path']
    cal_file: Path = cfg['calib_path']
    img_dir: Path = cfg['images_dir']
    frm_json: Path = cfg['frames_json']
    resolved_masks_dir: Path | None = cfg['masks_dir']
    eff_dt_sync: float = cfg['dt_sync']

    calib = json.loads(cal_file.read_text(encoding='utf-8'))
    aux_calib = None
    for aux_rel in ('third_camera_calibrated.json', 'cameras/third_camera_calibrated.json'):
        aux_cand = cfg['project_dir'] / aux_rel
        if aux_cand.is_file():
            try:
                aux_calib = json.loads(aux_cand.read_text(encoding='utf-8'))
                break
            except (OSError, ValueError):
                pass
    cal_json, fit_stats = build_tersus_calibration_json(calib, aux_calib=aux_calib)
    camera_pair = _detect_camera_pair_from_frames(frm_json)
    topics_cfg = calib.get('topics') or {}
    want_lidar = lidar_topic or topics_cfg.get('lidar') or '/vanjee_722z'
    want_imu = imu_topic or topics_cfg.get('imu') or '/vanjee_imu_packets'

    # Read bag timestamps & messages into chronological order.
    bag_events: list[tuple[int, int, bytes]] = []  # (stamp_ns, kind 0=imu 1=lidar, payload)
    first_lidar_ns: int | None = None
    first_imu_ns: int | None = None
    first_imu_samples: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]] = []
    imu_count = 0
    imu_accel_sum = np.zeros(3, dtype=np.float64)
    lidar_count = 0

    log(f'[*] Reading ROS1 bag: {bag_file.name} (lidar={want_lidar}, imu={want_imu})...')
    with AnyReader([bag_file]) as reader:
        conns = list(reader.connections)
        imu_conns = [c for c in conns if c.topic == want_imu or 'Imu' in c.msgtype]
        lidar_conns = [c for c in conns if c.topic == want_lidar or 'PointCloud2' in c.msgtype or 'CustomMsg' in c.msgtype]
        if not imu_conns or not lidar_conns:
            raise ValueError(f'{bag_file} is missing IMU or LiDAR topics')
        imu_conn = imu_conns[0]
        lidar_conn = lidar_conns[0]

        imu_seq = 0
        lidar_seq = 0
        for conn, _, raw in reader.messages(connections=[imu_conn, lidar_conn]):
            msg = reader.deserialize(raw, conn.msgtype)
            ts_ns = int(round(stamp(msg) * 1e9))
            if ts_ns <= 0:
                continue
            if conn.topic == imu_conn.topic:
                av = msg.angular_velocity
                la = msg.linear_acceleration
                gyro_xyz = (float(av.x), float(av.y), float(av.z))
                accel_xyz = (float(la.x), float(la.y), float(la.z))
                imu_accel_sum += accel_xyz
                if len(first_imu_samples) < 200:
                    first_imu_samples.append((ts_ns, gyro_xyz, accel_xyz))
                if first_imu_ns is None or ts_ns < first_imu_ns:
                    first_imu_ns = ts_ns
                payload = encode_ros1_imu(
                    imu_seq, ts_ns,
                    gyro_xyz,
                    accel_xyz,
                )
                bag_events.append((ts_ns, 0, payload))
                imu_seq += 1
                imu_count += 1
            else:
                if 'CustomMsg' in conn.msgtype:
                    pts = getattr(msg, 'points', [])
                    n = len(pts)
                    if n == 0:
                        continue
                    xyz = np.empty((n, 3), dtype='<f4')
                    off = np.empty(n, dtype='<u4')
                    refl = np.empty(n, dtype=np.uint8)
                    line = np.empty(n, dtype=np.uint8)
                    for idx, p in enumerate(pts):
                        xyz[idx] = (p.x, p.y, p.z)
                        off[idx] = int(getattr(p, 'offset_time', 0))
                        refl[idx] = int(getattr(p, 'reflectivity', 0)) & 0xFF
                        line[idx] = int(getattr(p, 'line', 0)) & 0xFF
                    payload = encode_ros1_livox_custom_msg(lidar_seq, ts_ns, xyz, off, refl, line)
                else:
                    a = point_array(msg)
                    if len(a) == 0:
                        continue
                    xyz = np.column_stack([a['x'], a['y'], a['z']]).astype('<f4')
                    names = a.dtype.names or ()
                    if 'timestamp' in names:
                        t_rel = a['timestamp'].astype(np.float64)
                        if len(t_rel) and float(t_rel.max()) > 10.0:
                            t_rel = t_rel - float(t_rel[0])
                        off = np.clip(np.rint(t_rel * 1e9), 0, 1_000_000_000).astype('<u4')
                    else:
                        off = np.zeros(len(a), dtype='<u4')
                    refl = np.clip(np.rint(a['intensity']), 0, 255).astype(np.uint8) if 'intensity' in names else None
                    line = np.clip(a['ring'].astype(np.int32) - 1, 0, 255).astype(np.uint8) if 'ring' in names else None
                    payload = encode_ros1_livox_custom_msg(lidar_seq, ts_ns, xyz, off, refl, line)
                if first_lidar_ns is None or ts_ns < first_lidar_ns:
                    first_lidar_ns = ts_ns
                bag_events.append((ts_ns, 1, payload))
                lidar_seq += 1
                lidar_count += 1

    if first_lidar_ns is None:
        raise ValueError(f'{bag_file} yielded zero valid LiDAR scans')

    leadin_count = 0
    if imu_leadin_on_moving_start and len(first_imu_samples) >= 80 and first_imu_ns is not None:
        g_arr = np.asarray([s[1] for s in first_imu_samples[:100]], dtype=np.float64)
        gyro_std = float(np.sqrt(np.mean(np.sum((g_arr - g_arr.mean(axis=0)) ** 2, axis=1))))
        if gyro_std >= 0.10:
            acc_init = np.mean([s[2] for s in first_imu_samples[:200]], axis=0)
            t_lead_end = min(first_imu_ns, first_lidar_ns) - 5_000_000
            lead_events: list[tuple[int, int, bytes]] = []
            acc_tuple = (float(acc_init[0]), float(acc_init[1]), float(acc_init[2]))
            for k in range(100):
                t_k = t_lead_end - (99 - k) * 5_000_000
                if t_k <= 0:
                    continue
                lead_events.append((t_k, 0, encode_ros1_imu(k, t_k, (0.0, 0.0, 0.0), acc_tuple)))
            if lead_events:
                bag_events = lead_events + bag_events
                leadin_count = len(lead_events)
                imu_count += leadin_count
                log(
                    f'[*] Moving-start capture detected (gyro_std={gyro_std:.3f} rad/s); '
                    f'prepended {leadin_count} static gravity-init IMU samples (0.5s) so LFS SLAM initializes at t=0.'
                )

    mean_imu_accel = (imu_accel_sum / float(imu_count)) if imu_count > 0 else None
    rot_flags = _resolve_rotate_180_flags(rotate_180, cal_json, mean_imu_accel)
    for l_idx, do_rot in enumerate(rot_flags):
        if do_rot:
            cal_json['cameras'][l_idx] = apply_rotate_180_to_camera_calib(cal_json['cameras'][l_idx])
    if any(rot_flags):
        log(f'[*] Auto-oriented upside-down cameras by 180 deg: lenses={rot_flags}')

    eff_t_ref = cfg['t_ref_s'] if cfg['t_ref_s'] is not None else (first_lidar_ns * 1e-9)
    cam_events = _collect_synced_camera_frames(
        img_dir, frm_json, eff_t_ref, eff_dt_sync, max_pairs=max_pairs, camera_pair=camera_pair
    )
    if not cam_events:
        raise ValueError(f'No synchronized {camera_pair[0]}/{camera_pair[1]} image pairs found in {frm_json}')

    # Assign exact 0-based per-lens sequence indices matching LFS source_frame_counters[lens].
    cam_seq_counters = [0, 0]
    cam_jobs: list[tuple[int, int, int, Path, float]] = []  # (ts_ns, kind 2|3, frame_seq, jpg_path, video_t)
    for ts_ns, lens_idx, _, jpg_path, video_t in cam_events:
        frame_seq = cam_seq_counters[lens_idx]
        cam_seq_counters[lens_idx] += 1
        cam_jobs.append((ts_ns, 2 + lens_idx, frame_seq, jpg_path, video_t))

    # Merge IMU, LiDAR, left, right in strict timestamp order.
    all_events: list[tuple[int, int, bytes | tuple[int, Path]]] = []
    all_events.extend(bag_events)
    for ts_ns, kind, frame_seq, jpg_path, _ in cam_jobs:
        all_events.append((ts_ns, kind, (frame_seq, jpg_path)))
    all_events.sort(key=lambda e: (e[0], e[1]))

    target = Path(out_dir).resolve() if out_dir is not None else (cfg['project_dir'] / 'lichtfeld_mcap')
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f'.{target.name}_stage_{uuid.uuid4().hex[:8]}'
    stage.mkdir(parents=True, exist_ok=True)

    try:
        (stage / 'data').mkdir(parents=True, exist_ok=True)
        (stage / 'info').mkdir(parents=True, exist_ok=True)

        # Prepare rotated JPEG payloads in parallel when needed so MCAP writing remains fast.
        cam_encoded: dict[tuple[int, int], bytes] = {}
        if cam_jobs:
            workers = min(8, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    (kind - 2, frame_seq): pool.submit(
                        _encode_camera_jpeg,
                        jpg_path,
                        rot_flags[kind - 2],
                        int(jpeg_quality),
                    )
                    for _, kind, frame_seq, jpg_path, _ in cam_jobs
                }
                for key, fut in futs.items():
                    cam_encoded[key] = fut.result()

        # Export per-frame masks alongside data_raw.mcap, aligned by (lens, frame_seq).
        masks_exported = [0, 0]
        mask_manifest_lenses: dict[str, dict[str, str]] = {'0': {}, '1': {}}
        if include_masks and resolved_masks_dir is not None:
            same_frames_json = (
                not cfg['used_custom_insv']
                and (cfg['default_frames_json'] is None or frm_json == cfg['default_frames_json'])
            )
            ts_mask_lookup = {} if same_frames_json else _build_timestamp_mask_lookup(
                cfg['default_frames_json'], resolved_masks_dir, camera_pair=camera_pair
            )
            log(f'[*] Exporting per-frame masks from {resolved_masks_dir}...')
            mask_tasks: list[tuple[int, int, Path, Path]] = []
            for _, kind, frame_seq, jpg_path, video_t in cam_jobs:
                lens_idx = kind - 2
                if same_frames_json:
                    src_mask = _find_mask_for_image(resolved_masks_dir, lens_idx, jpg_path, camera_name=camera_pair[lens_idx])
                else:
                    src_mask = _match_mask_by_timestamp(ts_mask_lookup, lens_idx, video_t, max_dt_s=0.05)
                if src_mask is not None:
                    rel_mask = f'masks/lens{lens_idx}/frame_{frame_seq:06d}.png'
                    mask_tasks.append((lens_idx, frame_seq, src_mask, stage / rel_mask))
                    mask_manifest_lenses[str(lens_idx)][str(frame_seq)] = rel_mask
            if not same_frames_json:
                log(
                    f'[*] Matched {len(mask_tasks)} / {len(cam_jobs)} custom-FPS frames to existing masks '
                    f'by timestamp (<= 0.05s); regenerate masks or paint in LFS Step 3 for full coverage.'
                )
            if mask_tasks:
                workers = min(8, os.cpu_count() or 4)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [
                        (lens_idx, pool.submit(_export_single_mask_png, src_m, dst_m, rot_flags[lens_idx]))
                        for lens_idx, _, src_m, dst_m in mask_tasks
                    ]
                    for lens_idx, fut in futs:
                        fut.result()
                        masks_exported[lens_idx] += 1
                (stage / 'masks' / 'manifest.json').write_text(
                    json.dumps(
                        {
                            'format': 'lichtfeld_capture_masks_v1',
                            'source_masks_dir': str(resolved_masks_dir),
                            'rotated_180': rot_flags,
                            'counts': masks_exported,
                            'lenses': mask_manifest_lenses,
                        },
                        indent=2,
                    ),
                    encoding='utf-8',
                )

        mcap_path = stage / 'data' / 'data_raw.mcap'
        log(f'[*] Writing MCAP ({imu_count} IMU, {lidar_count} LiDAR, {len(cam_events)//2} stereo pairs)...')
        with McapWriter(mcap_path) as writer:
            s_imu = writer.register_schema(_SCHEMA_IMU)
            s_lid = writer.register_schema(_SCHEMA_LIVOX)
            s_img = writer.register_schema(_SCHEMA_COMPRESSED_IMAGE)

            ch_imu = writer.register_channel(s_imu, '/livox/imu')
            ch_lid = writer.register_channel(s_lid, '/livox/lidar')
            ch_left = writer.register_channel(s_img, '/camera/left/jpeg')
            ch_right = writer.register_channel(s_img, '/camera/right/jpeg')

            seqs = [0, 0, 0, 0]
            channels = [ch_imu, ch_lid, ch_left, ch_right]
            for ts_ns, kind, payload_or_cam in all_events:
                if kind <= 1:
                    payload = payload_or_cam  # type: ignore[assignment]
                else:
                    frame_seq, _ = payload_or_cam  # type: ignore[misc]
                    frame_id = 'cam_left' if kind == 2 else 'cam_right'
                    jpg_bytes = cam_encoded[(kind - 2, frame_seq)]
                    payload = encode_ros1_compressed_image(seqs[kind], ts_ns, jpg_bytes, frame_id=frame_id)
                writer.add_message(channels[kind], seqs[kind], ts_ns, payload)
                seqs[kind] += 1

        (stage / 'info' / 'calibration.json').write_text(
            json.dumps(cal_json, indent=2), encoding='utf-8'
        )
        (stage / 'info' / 'device_info.json').write_text(
            json.dumps({
                'model': 'Raven-LidarCamera360',
                'SN': 'RAVEN-360',
                'versions': {'firmware': 'LidarCamera360-MCAP-1.0'},
            }, indent=2),
            encoding='utf-8',
        )
        slam_script_path = stage / 'run_lfs_slam.py'
        slam_script_path.write_text(_build_run_lfs_slam_script(), encoding='utf-8')

        report = {
            'source_bag': str(bag_file),
            'source_calibration': str(cal_file),
            'source_frames': str(frm_json),
            'source_insv': str(cfg['source_insv']) if cfg['source_insv'] else None,
            'extraction_fps': cfg['extraction_fps'],
            'jpeg_quality': int(jpeg_quality),
            'masks_dir_source': str(resolved_masks_dir) if resolved_masks_dir else None,
            'masks_exported': masks_exported,
            'rotated_180': rot_flags,
            'dt_sync_seconds': eff_dt_sync,
            't_ref_seconds': eff_t_ref,
            'imu_samples': imu_count,
            'imu_moving_start_leadin_samples': leadin_count,
            'lidar_scans': lidar_count,
            'camera_pair': list(camera_pair),
            'camera_pairs': len(cam_events) // 2,
            'fisheye_fit_rms_px': fit_stats,
            'run_lfs_slam_script': str(target / 'run_lfs_slam.py'),
            'recommended_command': f'LichtFeld-Studio.exe --headless -d "{target}" -o "{target / "slam_colmap"}"',
            'recommended_masked_slam_command': f'LichtFeld-Studio.exe --headless --python-script="{target / "run_lfs_slam.py"}"',
        }
        (stage / 'mcap_export_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    log(
        f'[+] LichtFeld MCAP export ready in {target} '
        f'(rotated_180={rot_flags}, masks={masks_exported}, '
        f'fit RMS left={fit_stats["left_fit_rms_px"]:.2f}px, right={fit_stats["right_fit_rms_px"]:.2f}px)'
    )
    return target


def _orthonormalize_so3(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _read_colmap_images_bin_rig_poses(images_bin: Path) -> dict[int, dict[int, np.ndarray]]:
    """Parse COLMAP ``images.bin`` into ``{pair_id: {lens_idx: T_wc_4x4}}`` for rig filenames."""
    import re

    data = Path(images_bin).read_bytes()
    n = struct.unpack_from('<Q', data, 0)[0]
    off = 8
    poses: dict[int, dict[int, np.ndarray]] = {}
    for _ in range(n):
        off += 4  # image_id
        qw, qx, qy, qz = struct.unpack_from('<4d', data, off)
        off += 32
        tx, ty, tz = struct.unpack_from('<3d', data, off)
        off += 24
        off += 4  # camera_id
        end = data.index(b'\x00', off)
        name = data[off:end].decode('utf-8')
        off = end + 1
        npts = struct.unpack_from('<Q', data, off)[0]
        off += 8 + int(npts) * 24

        m = re.search(r'(\d+)_lens(\d+)', name)
        if not m:
            continue
        pair_id = int(m.group(1))
        lens = int(m.group(2)) - 1
        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_cw = np.array([tx, ty, tz], dtype=np.float64)
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_cw.T
        T_wc[:3, 3] = -(R_cw.T @ t_cw)
        poses.setdefault(pair_id, {})[lens] = T_wc
    return poses


def _read_tum_trajectory(traj_path: Path) -> tuple[np.ndarray, np.ndarray, Rotation]:
    rows: list[list[float]] = []
    with Path(traj_path).open('r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            if len(parts) >= 8:
                rows.append([float(x) for x in parts[:8]])
    if len(rows) < 2:
        raise ValueError(f'Trajectory file has too few poses: {traj_path}')
    arr = np.asarray(rows, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    _, uniq = np.unique(arr[:, 0], return_index=True)
    arr = arr[uniq]
    return arr[:, 0], arr[:, 1:4], Rotation.from_quat(arr[:, 4:8])


def _se3_apply(T0: np.ndarray, dx: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(dx[:3]).as_matrix()
    T[:3, 3] = T0[:3, 3] + dx[3:6]
    return T


def _cam_entry_to_T_lc(cam: dict) -> np.ndarray:
    xf = cam['transform_from_lidar']
    R_cl = np.asarray(xf['rotation'], dtype=np.float64).reshape(3, 3)
    t_cl = np.asarray(xf['position'], dtype=np.float64).reshape(3)
    T_lc = np.eye(4, dtype=np.float64)
    T_lc[:3, :3] = R_cl.T
    T_lc[:3, 3] = -(R_cl.T @ t_cl)
    return T_lc


def update_calibration_from_lfs_slam(
    slam_colmap_dir: Path | str,
    mcap_dir: Path | str,
    *,
    source_calib: Path | str | None = None,
    output_calib: Path | str | None = None,
    trajectory_path: Path | str | None = None,
    in_place: bool = False,
    log=print,
) -> tuple[Path, dict]:
    """Recover refined rigid extrinsics from LichtFeld Studio SLAM output and write updated calibration JSON."""
    slam_dir = Path(slam_colmap_dir).resolve()
    mcap_root = Path(mcap_dir).resolve()

    images_bin = slam_dir / 'sparse' / '0' / 'images.bin'
    if not images_bin.is_file():
        alt = slam_dir / 'images.bin'
        if alt.is_file():
            images_bin = alt
        else:
            raise FileNotFoundError(f'images.bin not found in {slam_dir}')

    cal_json_path = mcap_root / 'info' / 'calibration.json'
    if not cal_json_path.is_file():
        raise FileNotFoundError(f'MCAP calibration.json not found: {cal_json_path}')
    cal_json = json.loads(cal_json_path.read_text(encoding='utf-8'))

    rep_path = mcap_root / 'mcap_export_report.json'
    rep = json.loads(rep_path.read_text(encoding='utf-8')) if rep_path.is_file() else {}
    rotated_180 = list(rep.get('rotated_180') or [False, False])
    while len(rotated_180) < 2:
        rotated_180.append(False)

    src_cal_path = Path(source_calib).resolve() if source_calib is not None else (
        Path(rep['source_calibration']).resolve() if rep.get('source_calibration') else None
    )
    if src_cal_path is None or not src_cal_path.is_file():
        raise FileNotFoundError('Could not resolve source calibration JSON; pass --calib explicitly')
    src_cal = json.loads(src_cal_path.read_text(encoding='utf-8'))

    poses = _read_colmap_images_bin_rig_poses(images_bin)
    T_c0_c1_list = [np.linalg.inv(d[0]) @ d[1] for d in poses.values() if 0 in d and 1 in d]
    if not T_c0_c1_list:
        raise ValueError(f'No dual-lens rig pairs found in {images_bin}')

    t01_all = np.array([T[:3, 3] for T in T_c0_c1_list], dtype=np.float64)
    t01_std_mm = float(np.linalg.norm(np.std(t01_all, axis=0)) * 1000.0)
    R01_mean = _orthonormalize_so3(np.mean([T[:3, :3] for T in T_c0_c1_list], axis=0))
    T_c0_c1 = np.eye(4, dtype=np.float64)
    T_c0_c1[:3, :3] = R01_mean
    T_c0_c1[:3, 3] = np.median(t01_all, axis=0)

    T_lc0_init = _cam_entry_to_T_lc(cal_json['cameras'][0])
    T_lc1_init = _cam_entry_to_T_lc(cal_json['cameras'][1])

    T_c0_c1_init = np.linalg.inv(T_lc0_init) @ T_lc1_init
    stereo_dR_deg = float(Rotation.from_matrix(R01_mean @ T_c0_c1_init[:3, :3].T).magnitude() * 180.0 / np.pi)
    stereo_dt_mm = float(np.linalg.norm(T_c0_c1[:3, 3] - T_c0_c1_init[:3, 3]) * 1000.0)

    # Locate LiDAR trajectory & frame timestamps for Hand-Eye + exact stereo refinement.
    project_dir = src_cal_path.parent
    traj_file: Path | None = Path(trajectory_path).resolve() if trajectory_path else None
    if traj_file is None:
        cands = sorted(project_dir.glob('slam_*/result/*.txt'))
        if cands:
            traj_file = cands[-1]
    frm_path = Path(rep['source_frames']) if rep.get('source_frames') else (project_dir / 'images' / 'frames.json')

    handeye_pairs = 0
    method = 'symmetric_exact_stereo'
    if (
        traj_file is not None
        and traj_file.is_file()
        and frm_path.is_file()
        and rep.get('t_ref_seconds') is not None
    ):
        t_traj, p_traj, r_traj = _read_tum_trajectory(traj_file)
        slerp = Slerp(t_traj, r_traj)
        ts_map = json.loads(frm_path.read_text(encoding='utf-8')).get('timestamps') or {}
        pair_cfg = tuple(rep.get('camera_pair') or ())
        camera_pair = pair_cfg if len(pair_cfg) == 2 else _detect_camera_pair_from_frames(frm_path)
        c0_p, c1_p = f'{camera_pair[0]}/', f'{camera_pair[1]}/'
        keys = sorted(k[len(c0_p):] for k in ts_map if k.startswith(c0_p) and f'{c1_p}{k[len(c0_p):]}' in ts_map)
        t_ref = float(rep['t_ref_seconds'])
        dt_sync = float(rep.get('dt_sync_seconds', 0.0))
        pair_ts = {
            i: t_ref + (0.5 * (float(ts_map[f'{c0_p}{k}']) + float(ts_map[f'{c1_p}{k}'])) - dt_sync)
            for i, k in enumerate(keys)
        }

        def _interp_lidar(t_s: float) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = slerp([t_s])[0].as_matrix()
            T[:3, 3] = [np.interp(t_s, t_traj, p_traj[:, j]) for j in range(3)]
            return T

        pids = sorted(
            pid for pid in poses
            if 0 in poses[pid] and pid in pair_ts and t_traj[0] <= pair_ts[pid] <= t_traj[-1]
        )
        A_list: list[np.ndarray] = []
        B_list: list[np.ndarray] = []
        for idx in range(len(pids)):
            for gap in (1, 2, 4):
                if idx + gap >= len(pids):
                    continue
                pa, pb = pids[idx], pids[idx + gap]
                Ta = _interp_lidar(pair_ts[pa])
                Tb = _interp_lidar(pair_ts[pb])
                A = np.linalg.inv(Ta) @ Tb
                B = np.linalg.inv(poses[pa][0]) @ poses[pb][0]
                if float(Rotation.from_matrix(A[:3, :3]).magnitude() * 180.0 / np.pi) >= 3.0:
                    A_list.append(A)
                    B_list.append(B)

        if len(A_list) >= 15:
            handeye_pairs = len(A_list)

            def _he_residuals(dx: np.ndarray) -> np.ndarray:
                X0 = _se3_apply(T_lc0_init, dx)
                X1 = X0 @ T_c0_c1
                res: list[np.ndarray] = []
                for A_m, B_m in zip(A_list, B_list):
                    E = np.linalg.inv(X0 @ B_m) @ (A_m @ X0)
                    res.append(Rotation.from_matrix(E[:3, :3]).as_rotvec() / 0.003)
                    res.append(E[:3, 3] / 0.015)
                for X_cur, X_ref in ((X0, T_lc0_init), (X1, T_lc1_init)):
                    res.append(Rotation.from_matrix(X_ref[:3, :3].T @ X_cur[:3, :3]).as_rotvec() / 0.02)
                    res.append((X_cur[:3, 3] - X_ref[:3, 3]) / 0.03)
                return np.concatenate(res)

            sol = least_squares(_he_residuals, np.zeros(6, dtype=np.float64), loss='soft_l1', f_scale=1.5)
            X0 = _se3_apply(T_lc0_init, sol.x)
            X1 = X0 @ T_c0_c1
            method = 'hand_eye_plus_exact_stereo'

    if method == 'symmetric_exact_stereo':
        D_err = np.linalg.inv(T_lc0_init) @ T_lc1_init @ np.linalg.inv(T_c0_c1)
        H = np.real(expm(0.5 * logm(D_err)))
        H[:3, :3] = _orthonormalize_so3(H[:3, :3])
        H[3, :] = (0.0, 0.0, 0.0, 1.0)
        X0 = T_lc0_init @ H
        X1 = X0 @ T_c0_c1

    # Un-rotate from 180-deg MCAP camera frame back to native LidarCamera360 camera frame.
    S4 = np.diag([-1.0, -1.0, 1.0, 1.0])
    T0_out = X0 @ S4 if rotated_180[0] else X0.copy()
    T1_out = X1 @ S4 if rotated_180[1] else X1.copy()
    for T_m in (T0_out, T1_out):
        T_m[:3, :3] = _orthonormalize_so3(T_m[:3, :3])
        T_m[3, :] = (0.0, 0.0, 0.0, 1.0)

    def _delta_stats(X_new: np.ndarray, X_old: np.ndarray) -> tuple[float, float]:
        dr = float(Rotation.from_matrix(X_old[:3, :3].T @ X_new[:3, :3]).magnitude() * 180.0 / np.pi)
        dt = float(np.linalg.norm(X_new[:3, 3] - X_old[:3, 3]) * 1000.0)
        return dr, dt

    l_deg, l_mm = _delta_stats(X0, T_lc0_init)
    r_deg, r_mm = _delta_stats(X1, T_lc1_init)

    summary = {
        'method': method,
        'stereo_pairs': len(T_c0_c1_list),
        'stereo_baseline_std_mm': t01_std_mm,
        'handeye_motion_pairs': handeye_pairs,
        'stereo_delta_rot_deg': stereo_dR_deg,
        'stereo_delta_trans_mm': stereo_dt_mm,
        'left_delta_rot_deg': l_deg,
        'left_delta_trans_mm': l_mm,
        'right_delta_rot_deg': r_deg,
        'right_delta_trans_mm': r_mm,
        'source_slam_dir': str(slam_dir),
        'source_calibration': str(src_cal_path),
        'updated_utc': datetime.now(timezone.utc).isoformat(),
    }

    out_cal = copy.deepcopy(src_cal)
    out_cal['T_lidar_to_cam0_rigid_4x4'] = T0_out.tolist()
    out_cal['T_lidar_to_cam1_rigid_4x4'] = T1_out.tolist()
    out_cal['lichtfeld_slam_refinement'] = summary

    if in_place:
        bak = src_cal_path.with_name(f'{src_cal_path.stem}.pre_lfs_slam.bak.json')
        if not bak.exists():
            shutil.copy2(src_cal_path, bak)
        dst_path = src_cal_path
    else:
        dst_path = Path(output_calib).resolve() if output_calib is not None else (
            src_cal_path.parent / 'rig_calibration_lfs_refined.json'
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps(out_cal, indent=2), encoding='utf-8')
    log(
        f'[+] Saved LFS-refined rig calibration to {dst_path} '
        f'(method={method}, L=({l_mm:.1f}mm, {l_deg:.3f}deg), R=({r_mm:.1f}mm, {r_deg:.3f}deg))'
    )
    return dst_path, summary
