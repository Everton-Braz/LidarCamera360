"""Unified end-to-end workflow engine for RavenCalibrator.

Orchestrates:
1. Video frame & gyro telemetry extraction from Insta360 .insv
2. FAST-LIVO2 LiDAR-inertial odometry and mapping (.bag -> .pcd + trajectory)
3. Sub-millisecond temporal cross-correlation (IMU Gyro Δt)
4. Calibrated LiDAR-camera point cloud colorization
5. Deliverables generation (.PLY, .PCD, and COLMAP dataset ready for 3DGS training).
"""

import json
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np
import yaml
from raven_app.subprocess_utils import hidden_window_options
from scipy.spatial.transform import Rotation as Rot

from raven_app import __version__
from raven_app.cli import engine, resources
from raven_app.bag_io import export_bags
from raven_app.gravity_level import LEVEL_FILE, level_interrupted, level_slam_output
from raven_app.slam_source import active_slam_dir
from raven_app.time_gating import DEFAULT_TIME_WINDOW_S
from raven_app.video import compute_laplacian_sharpness, extract_insv_frames_pyav, find_partner_insv, normalize_dual_insv_pair, frame_time

#: FAST-LIVO2 settings for Raven timelapse captures (LIO). `classic` holds the settings of the 27/09/2026 build that
#: produced the CASA 374 Home3 trajectory the Revit model was built on. With the current engine those settings are
#: NOT better on that capture (1.05 % of points 3+ cm off planar patches vs 0.39 % for `timelapse`, 0.23 % for the
#: 27/09 output): the old build's quality came with the old engine too. To reuse such an output, see --slam-dir.
TIMELAPSE_SLAM_PROFILES = {
    'timelapse': {'name': 'raven_timelapse_stable_v1', 'filter_size_surf_m': 0.06, 'voxel_size_m': 0.20},
    'classic': {'name': 'raven_classic_20260927', 'filter_size_surf_m': 0.10, 'voxel_size_m': 0.60, 'max_layer': 2},
}

#: A recording that starts while the operator walks (a trimmed clip, a chunk) gives FAST-LIVO2 no still period, and the
#: 0.15 m map voxel of raven.yaml cannot bootstrap its map from moving scans: the filter runs off at its velocity cap.
#: A 0.5 m map voxel (the eagle.yaml value) starts from motion, and on a full recording it is as crisp as 0.15 m.
COARSE_MAP_VOXEL_M = 0.5
#: Mean |gyro| and std of |acc| over the first 3 s. Still starts measured 0.01–0.07 for both; walking starts 0.25–0.61.
MOVING_START_GYRO_RAD_S = 0.15
MOVING_START_ACC_STD_M_S2 = 0.15
#: A diverged LIO filter stays pinned at its velocity cap (67 % of steps on a broken run); a walking operator never is.
SLAM_RUNAWAY_CAP_SHARE = 0.20
SLAM_MAP_RETRY_MARKER = 'map_retry.json'


def starts_in_motion(motion: Optional[Dict[str, float]]) -> bool:
    """Whether the IMU activity at the start of a bag (bag_io.imu_motion_at_start) is a walking operator."""
    return bool(motion) and (motion['gyro_mean_rad_s'] > MOVING_START_GYRO_RAD_S
                             or motion['acc_std_m_s2'] > MOVING_START_ACC_STD_M_S2)


def slam_velocity_cap_share(trajectory_path, max_velocity: Optional[float]) -> Optional[float]:
    """Share of trajectory steps at 95 % or more of FAST-LIVO2's velocity cap (t x y z ... rows), or None."""
    if not max_velocity or max_velocity <= 0:
        return None
    try:
        rows = np.loadtxt(trajectory_path, ndmin=2)
    except (OSError, ValueError):
        return None
    if rows.shape[0] < 20 or rows.shape[1] < 4:
        return None
    dt = np.diff(rows[:, 0])
    ok = dt > 1e-6
    speed = np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1)[ok] / dt[ok]
    return float(np.mean(speed >= 0.95 * max_velocity)) if speed.size else None


def _yaml_number(text: str, key: str) -> Optional[float]:
    match = re.search(rf'(?m)^\s*{key}:\s*([\d.]+)', text)
    return float(match.group(1)) if match else None

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass



def process_gps_metadata(insv_path, output_dir, formats=('geojson', 'gpx', 'csv')):
    """Export GPS metadata independently of reconstruction, without placing geometry."""
    from raven_app.insv_gps import export_gps
    selected = set(formats)
    if not selected or not selected <= {'csv', 'gpx', 'geojson'}:
        raise ValueError('Select one or more GPS formats: csv, gpx, geojson')
    try:
        report = export_gps(insv_path, output_dir, formats=selected)
        report['status'] = 'complete' if report['valid_records'] else 'no_valid_gps'
    except ValueError as exc:
        # Unsupported/missing telemetry should not cancel SLAM and colorization.
        # File/permission failures still propagate instead of reporting success.
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        report = {'status': 'unavailable', 'source_insv': str(Path(insv_path).resolve()),
                  'reason': str(exc), 'unique_fixes': 0, 'valid_records': 0,
                  'georeferencing_status': 'gps_metadata_unavailable',
                  'selected_formats': sorted(selected), 'output_files': {}}
    report['geometry_transformed'] = False
    (Path(output_dir) / 'gps_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return report


def _gps_plan_signature(bag_path, gps_file, insv_path):
    from raven_app.scanner_gps import gps_source_signature
    files = resolve_gps_files(bag_path, gps_file)
    insv = [insv_path] if insv_path and Path(insv_path).is_file() else []
    return gps_source_signature([*files, *insv])


def resolve_gps_files(bag_path, gps_file=None):
    """Scanner GPS inputs: the explicit file(s), else GPS_*.bag / RTK_*.bin next to the LiDAR bag.

    An explicit file that is the capture's own GPS recording brings its sibling along: the scanner
    writes both, and either one may be empty.
    """
    from raven_app.scanner_gps import find_adjacent_gps_files
    adjacent = find_adjacent_gps_files(bag_path) if bag_path else []
    if not gps_file:
        return adjacent
    files = gps_file if isinstance(gps_file, (list, tuple)) else [gps_file]
    files = [Path(f) for f in files if f and Path(f).is_file()]
    if {f.resolve() for f in files} & {f.resolve() for f in adjacent}:
        chosen = {f.resolve() for f in files}
        files += [f for f in adjacent if f.resolve() not in chosen]
    return files


def run_gps_georeference(*, insv_path, gps_files, bag_path, deliverables_dir, gps_formats, geo_formats,
                         candidate_clouds, trajectory_path, dt_sync, log=print):
    """Export the GPS track and georeference the clouds from the best available source.

    Priority: scanner fixes with RTK quality 4/5, then the INSV GPS, then other scanner fixes.  No
    usable GPS (an empty GPS bag, a receiver that never had a fix) is a reported result, not an error.
    Returns {'source': 'scanner_rtk'|'insv'|'scanner'|None, 'gps_report': ..., 'georeference': ...}.
    """
    from raven_app import scanner_gps as sg
    from raven_app.automatic_georeference import automatic_georeference
    from raven_app.true_north import load_timed_trajectory
    gps_dir = Path(deliverables_dir) / 'gps'
    gps_files = [Path(f) for f in gps_files or []]
    insv_path = insv_path if insv_path and Path(insv_path).is_file() else None
    reports = []
    for path in gps_files:
        report = sg.read_scanner_gps(path, bag_path)
        log(f"[GPS] {path.name}: {len(report['fixes'])} fixes"
            + (f" (best quality {report['best_quality']}{', RTK' if report['rtk'] else ''})" if report['fixes']
               else f" - {report['reason']}"))
        reports.append(report)
    best = max(reports, key=lambda r: (r['rtk'], sg.quality_rank(r['best_quality']), len(r['fixes'])), default=None)
    scanner_info = sg.scanner_gps_info(best) if best else None
    insv_info = None
    if insv_path:
        try:
            from raven_app.georeference import calculate_insv_gps
            insv_info = calculate_insv_gps(insv_path)
        except (ValueError, OSError):
            insv_info = None
    source, info = sg.choose_gps_source(scanner_info, insv_info)
    signature = sg.gps_source_signature([*gps_files, *([insv_path] if insv_path else [])])
    if source == 'insv' or (source is None and insv_path):
        gps_report = process_gps_metadata(insv_path, gps_dir, gps_formats)
    elif best is not None:
        gps_report = sg.export_scanner_gps(best, gps_dir, gps_formats)
    else:
        gps_report = {'status': 'no_valid_gps', 'reason': 'no GPS source (no INSV, GPS bag or RTK file)',
                      'unique_fixes': 0, 'georeferencing_status': 'no_valid_gps'}
        gps_dir.mkdir(parents=True, exist_ok=True)
    gps_report['gps_source'] = {'chosen': source, 'signature': signature,
                                'files': [str(f) for f in gps_files], 'insv': str(insv_path or '')}
    (gps_dir / 'gps_report.json').write_text(
        json.dumps(gps_report, indent=2, ensure_ascii=False, allow_nan=False, default=str) + '\n', encoding='utf-8')
    log(f"[GPS] source: {source or 'none'}"
        + (f"; {gps_report.get('unique_fixes', 0)} unique fixes" if source else ''))
    timing = {'dt_sync': dt_sync, 'capture_origin_s': None}
    if source in ('scanner', 'scanner_rtk'):
        trajectory = load_timed_trajectory(trajectory_path)
        if trajectory is not None:
            timing = sg.scanner_gps_timing(info, float(trajectory[0, 0]))
        else:
            timing = {'dt_sync': None, 'capture_origin_s': None}
    georeference = None
    if info is None:
        info = {'records': []}
    try:
        georeference = automatic_georeference(
            insv_path, deliverables_dir, candidate_clouds=candidate_clouds, formats=geo_formats,
            trajectory_path=trajectory_path, gps_info=info, dt_sync=timing['dt_sync'],
            capture_origin_s=timing['capture_origin_s'])
    except ImportError as exc:
        log(f"[!] Automatic georeferencing skipped: dependency missing ({exc}). Install with 'pip install -r requirements.txt'.")
    except Exception as exc:
        log(f"[!] Automatic georeferencing notice: {exc}")
    return {'source': source, 'gps_report': gps_report, 'georeference': georeference}


def extract_insv_frames(insv_path: Path, output_dir: Path, fps: float = 2.0, secondary_insv_path: Optional[Path] = None) -> bool:
    return extract_insv_frames_pyav(insv_path, output_dir, fps=fps, secondary_insv_path=secondary_insv_path)


def _workflow_path_snapshot(path):
    if path is None:
        return None
    source = Path(path)
    result = {'path': str(source.resolve())}
    try:
        stat = source.stat()
        result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except OSError:
        pass
    return result


def _persist_workflow_run(output_dir, record):
    """Append/update the structured settings snapshot for the current workflow run."""
    path = Path(output_dir) / 'workflow_config.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    runs = data.get('runs', []) if data.get('schema_version') == 1 else []
    runs = [item for item in runs if item.get('run_id') != record['run_id']]
    record['updated_at_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    runs.append(record)

    def _sanitize(val):
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        if isinstance(val, dict):
            return {k: _sanitize(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_sanitize(v) for v in val]
        return val

    data = {'schema_version': 1, 'runs': _sanitize(runs[-20:])}
    temporary = path.with_name(f'.{path.name}.{record["run_id"]}.tmp')
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8')
    os.replace(temporary, path)


def _workflow_image_extraction_snapshot(output_dir, third_cameras):
    manifest_path = Path(output_dir) / 'images' / 'frames.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    is_equirect = manifest.get('video_mode') == 'equirectangular'
    signatures = {'cam0': manifest.get('signature')} if is_equirect else {'cam0': manifest.get('signature'), 'cam1': manifest.get('signature')}
    insv_signatures = manifest.get('auxiliary_insv_signatures', {})
    if not isinstance(insv_signatures, dict):
        insv_signatures = {}
    for camera in third_cameras:
        is_insv = (str(getattr(camera, 'source_type', '')).lower() == 'insv'
                   or Path(str(getattr(camera, 'source_path', ''))).suffix.lower() == '.insv')
        signatures[camera.camera_name] = (
            insv_signatures.get(camera.camera_name, manifest.get(f'signature_{camera.camera_name}'))
            if is_insv else manifest.get(f'signature_{camera.camera_name}'))
    frame_counts = {}
    for name in manifest.get('timestamps', {}):
        camera_name = str(name).replace('\\', '/').split('/', 1)[0]
        frame_counts[camera_name] = frame_counts.get(camera_name, 0) + 1
    return {
        'manifest': 'images/frames.json',
        'camera_signatures': signatures,
        'frame_counts': frame_counts,
    }


def _workflow_settings_snapshot(bag_path, insv_path, output_dir, *, fps, method,
                                third_cameras, image_bag_path=None, gps_files=(), **settings):
    camera_settings = [
        {'camera_name': name, 'source_type': 'insv',
         'source': _workflow_path_snapshot(insv_path), 'fps': float(fps)}
        for name in ('cam0', 'cam1')
    ] if insv_path else []
    for camera in third_cameras:
        config = camera.to_dict()
        config['source_snapshot'] = _workflow_path_snapshot(camera.source_path)
        config['fps'] = float(camera.fps)
        camera_settings.append(config)
    return {
        'paths': {
            'bag': _workflow_path_snapshot(bag_path),
            'image_bag': _workflow_path_snapshot(image_bag_path),
            'gps_file': _workflow_path_snapshot(gps_files[0]) if gps_files else None,
            'insv': _workflow_path_snapshot(insv_path),
            'output': str(Path(output_dir).resolve()),
        },
        'settings': {
            **settings,
            'method': method,
            'fps_by_camera': {camera['camera_name']: camera['fps']
                              for camera in camera_settings},
        },
        'cameras': camera_settings,
    }


def extract_insv_gyro(insv_path: Path):
    """Extract gyroscope angular velocities and timestamps from INSV binary trailer."""
    path = Path(insv_path)
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        if size < 78:
            raise ValueError("INSV file is too short for a trailer")
        stream.seek(size - 72)
        header = stream.read(72)
        if header[-32:] != b"8db42d694ccc418790edff439fe026bf":
            raise ValueError("Invalid INSV magic footer")

        length = struct.unpack_from("<I", header, 32)[0]
        if not 78 <= length <= size:
            raise ValueError("Invalid INSV trailer length")
        start, end = size - length, size - 72

        stream.seek(end - 6)
        fmt, kind, count = struct.unpack("<BBI", stream.read(6))
        entries = {}
        if kind == 0 and fmt == 0:
            if count % 10 or count > length - 78:
                raise ValueError("Malformed INSV trailer directory")
            stream.seek(end - 6 - count)
            directory = stream.read(count)
            for k, f, c, offset in struct.iter_unpack("<BBII", directory):
                if k and c:
                    entries[k] = (f, c, offset)
        else:
            curr_end = end
            while curr_end > start:
                if curr_end - start < 6:
                    break
                stream.seek(curr_end - 6)
                f, k, c = struct.unpack("<BBI", stream.read(6))
                begin = curr_end - 6 - c
                if begin < start:
                    break
                if k and c and k not in entries:
                    entries[k] = (f, c, begin - start)
                curr_end = begin

        if 3 not in entries or 4 not in entries:
            raise ValueError("INSV lacks gyro or exposure telemetry track")

        _, g_size, g_off = entries[3]
        stream.seek(start + g_off)
        gyro_bytes = stream.read(g_size)

        _, e_size, e_off = entries[4]
        stream.seek(start + e_off)
        exp_bytes = stream.read(e_size)

    cam_imu_raw = np.frombuffer(gyro_bytes, dtype=[
        ('t', '<u8'),
        ('ax', '<u2'), ('ay', '<u2'), ('az', '<u2'),
        ('gx', '<u2'), ('gy', '<u2'), ('gz', '<u2')
    ])
    cam_exp_raw = np.frombuffer(exp_bytes, dtype=[('t', '<u8'), ('exp', '<f8')])

    t_exp0_us = cam_exp_raw['t'][0]
    t_cam_s = (cam_imu_raw['t'].astype(np.float64) - t_exp0_us) / 1e6

    cam_gx = cam_imu_raw['gx'].astype(np.float64) - 32768.0
    cam_gy = cam_imu_raw['gy'].astype(np.float64) - 32768.0
    cam_gz = cam_imu_raw['gz'].astype(np.float64) - 32768.0
    cam_gyro_norm = np.sqrt(cam_gx**2 + cam_gy**2 + cam_gz**2)

    return t_cam_s, cam_gyro_norm


def gyro_telemetry_source(video_path: Path) -> Path:
    """The file holding the camera gyro for ``video_path``.

    An equirectangular MP4 exported by Insta360 Studio has no gyro trailer, but the
    original INSV with the same name sits next to it and shares its time base when
    the export is untrimmed (same duration).  Anything else is returned unchanged.
    """
    video_path = Path(video_path)
    if video_path.suffix.lower() == '.insv':
        return video_path

    def duration(path):
        import av
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.duration:
                return float(stream.duration * stream.time_base)
            return float(container.duration / 1e6) if container.duration else None

    try:
        target = duration(video_path)
    except Exception:
        return video_path
    for candidate in sorted(video_path.parent.glob(video_path.stem + '*.insv')):
        try:
            other = duration(candidate)
        except Exception:
            continue
        if target is not None and other is not None and abs(target - other) <= 0.5:
            print(f"[*] Gyro telemetry from {candidate.name} (same recording and duration as {video_path.name})")
            return candidate
    return video_path


def auto_sync_imu_gyro(bag_path: Path, insv_path: Path,
                       imu_topic: str = None) -> Optional[float]:
    """Estimate the clip offset inside the complete LiDAR recording.

    Weak or ambiguous matches return ``None``. A guessed fallback offset can
    make a valid SfM reconstruction look like a bad rig calibration.
    """
    print("[*] Performing programmatic IMU gyro cross-correlation for time sync...")
    try:
        from rosbags.highlevel import AnyReader
        from raven_app.bag_io import detect_bag_topics
        t_cam_s, cam_gyro_norm = extract_insv_gyro(insv_path)

        if not imu_topic:
            detected = detect_bag_topics([bag_path])
            imu_topic = detected['imu_topic']

        lidar_t = []
        lidar_wx, lidar_wy, lidar_wz = [], [], []
        with AnyReader([bag_path]) as reader:
            conn_topics = {c.topic for c in reader.connections}
            if imu_topic not in conn_topics:
                detected = detect_bag_topics([bag_path])
                imu_topic = detected['imu_topic']

            imu_connections = [c for c in reader.connections if c.topic == imu_topic]
            if not imu_connections:
                raise ValueError(f"No IMU connection found for topic {imu_topic}")
            for conn, _, raw in reader.messages(connections=imu_connections):
                msg = reader.deserialize(raw, conn.msgtype)
                t_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                lidar_t.append(t_sec)
                lidar_wx.append(msg.angular_velocity.x)
                lidar_wy.append(msg.angular_velocity.y)
                lidar_wz.append(msg.angular_velocity.z)

        if not lidar_t:
            print("[!] No LiDAR IMU packets found; temporal offset remains unknown.")
            return None

        from raven_app.time_sync import estimate_gyro_time_sync
        lidar_t = np.asarray(lidar_t, dtype=np.float64)
        lidar_gyro_norm = np.sqrt(np.asarray(lidar_wx)**2 + np.asarray(lidar_wy)**2
                                  + np.asarray(lidar_wz)**2)
        estimate = estimate_gyro_time_sync(
            t_cam_s, cam_gyro_norm, lidar_t, lidar_gyro_norm)
        if not estimate.accepted:
            print("[!] IMU time sync rejected: "
                  f"{estimate.reason}; best correlation={estimate.score!s}, "
                  f"overlap={estimate.overlap_seconds:.1f}s, "
                  f"peak margin={estimate.ambiguity_margin!s}. "
                  "Searching camera poses against the full LiDAR trajectory.")
            return None

        print("[+] Programmatic IMU Gyro Cross-Correlation resolved: "
              f"Δt = {estimate.dt_seconds:.4f}s "
              f"(correlation={estimate.score:.3f}, "
              f"overlap={estimate.overlap_seconds:.1f}s)")
        return float(estimate.dt_seconds)
    except Exception as e:
        print(f"[!] IMU time sync unavailable ({e}); temporal offset remains unknown.")
        return None


def load_lidar_seed_points(dataset_dir: Path, max_points: Optional[int] = None,
                           seed_percent: float = 100.0,
                           preferred_method: Optional[str] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load colorized or raw LiDAR points to use as dense geometric 3DGS seed.

    Defaults to full sensor density unless a percentage or point cap is selected.
    """
    from raven_app.seed_export import sample_seed_points, validate_seed_percent
    seed_percent = validate_seed_percent(seed_percent)
    ply_candidates = sorted((dataset_dir / "deliverables").glob("lidar_colored_*.ply"))
    if not ply_candidates:
        ply_candidates = sorted(dataset_dir.glob("*.ply"))
    method = str(preferred_method or '').strip().lower()
    if method in ('direct', 'sfm'):
        preferred_tokens = ('direct', 'rigid') if method == 'direct' else ('sfm', 'consensus')
        preferred = [path for path in ply_candidates
                     if any(token in path.stem.lower() for token in preferred_tokens)]
        fallback = [path for path in ply_candidates if path not in preferred]
        ply_candidates = fallback + preferred

    xyz = None
    rgb = None

    for ply_path in reversed(ply_candidates):
        if ply_path.name.startswith("points3D"):
            continue
        try:
            with open(ply_path, "rb") as f:
                n_points = 0
                has_rgb = False
                while True:
                    line = f.readline().decode("ascii", errors="ignore").strip()
                    if line.startswith("element vertex"):
                        n_points = int(line.split()[-1])
                    if "property uchar red" in line or "property uint8 red" in line or "property uchar r" in line:
                        has_rgb = True
                    if line == "end_header":
                        break
                if n_points > 0:
                    if has_rgb:
                        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
                        data = np.fromfile(f, dtype=dt, count=n_points)
                        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
                        rgb = np.column_stack([data["r"], data["g"], data["b"]]).astype(np.uint8)
                    else:
                        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
                        data = np.fromfile(f, dtype=dt, count=n_points)
                        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
                        rgb = np.full((n_points, 3), 180, dtype=np.uint8)
                    if len(xyz) > 0:
                        print(f"  [+] Loaded {len(xyz):,} metric LiDAR points from {ply_path.name} as 3DGS seed")
                        break
        except Exception as e:
            print(f"  [!] Note reading {ply_path.name}: {e}")

    if xyz is None:
        pcd_candidates = sorted((dataset_dir / "deliverables").glob("*.pcd"))
        pcd_candidates += [
            active_slam_dir(dataset_dir) / "pcd" / "all_raw_points.pcd",
            dataset_dir / "all_raw_points.pcd",
        ]
        for pcd_path in pcd_candidates:
            if pcd_path.is_file():
                try:
                    from scripts.pipeline_auto_calibrator_and_colorizer import load_pcd
                    xyz = load_pcd(pcd_path)
                    rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)
                    print(f"  [+] Loaded {len(xyz):,} raw LiDAR points from {pcd_path.name} as 3DGS seed")
                    break
                except Exception as e:
                    pass

    if xyz is None or len(xyz) == 0:
        return None, None

    source_count = len(xyz)
    xyz, rgb = sample_seed_points(xyz, rgb, seed_percent, max_points)
    print(f"  [+] 3DGS seed export: {len(xyz):,} / {source_count:,} points "
          f"(requested {seed_percent:g}%; evenly spaced source indices)")

    return xyz, rgb


def write_colmap_points3d(dst_dir: Path, xyz: np.ndarray, rgb: np.ndarray, errors: np.ndarray = None):
    """Write points3D.ply, points3D.bin, and points3D.txt in COLMAP format using fast vectorized buffers."""
    n = len(xyz)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if errors is None:
        errors = np.full(n, 0.1, dtype=np.float64)

    # 1. Write binary PLY (points3D.ply)
    ply_path = dst_dir / "points3D.ply"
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
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(n, dtype=dt)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["r"] = rgb[:, 0]
    arr["g"] = rgb[:, 1]
    arr["b"] = rgb[:, 2]
    with open(ply_path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())

    # 2. Write binary COLMAP (points3D.bin) via fast vectorized structured array
    bin_path = dst_dir / "points3D.bin"
    bin_dt = np.dtype([
        ("id", "<u8"),
        ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ("error", "<f8"),
        ("track_len", "<u8")
    ], align=False)
    bin_arr = np.empty(n, dtype=bin_dt)
    bin_arr["id"] = np.arange(1, n + 1, dtype=np.uint64)
    bin_arr["x"] = xyz[:, 0]
    bin_arr["y"] = xyz[:, 1]
    bin_arr["z"] = xyz[:, 2]
    bin_arr["r"] = rgb[:, 0]
    bin_arr["g"] = rgb[:, 1]
    bin_arr["b"] = rgb[:, 2]
    bin_arr["error"] = errors
    bin_arr["track_len"] = 0
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(bin_arr.tobytes())

    # 3. Write text COLMAP (points3D.txt) in buffered chunks
    txt_path = dst_dir / "points3D.txt"
    chunk_size = 250000
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_xyz = xyz[start:end]
            chunk_rgb = rgb[start:end]
            chunk_err = errors[start:end]
            lines = [
                f"{start + i + 1} {chunk_xyz[i, 0]:.6f} {chunk_xyz[i, 1]:.6f} {chunk_xyz[i, 2]:.6f} "
                f"{chunk_rgb[i, 0]} {chunk_rgb[i, 1]} {chunk_rgb[i, 2]} {chunk_err[i]:.4f}\n"
                for i in range(len(chunk_xyz))
            ]
            f.writelines(lines)

    # Link points3D.ply to root of colmap_3dgs if dst_dir is sparse/0 for root loaders without duplicating disk space
    if dst_dir.parent.name == "sparse" and dst_dir.name == "0":
        try:
            root_ply = dst_dir.parent.parent / "points3D.ply"
            if root_ply.exists():
                root_ply.unlink()
            try:
                os.link(ply_path, root_ply)
            except Exception:
                try:
                    root_ply.symlink_to(ply_path)
                except Exception:
                    shutil.copy2(ply_path, root_ply)
        except Exception:
            pass


def fuse_colmap_points3d(sparse_dir: Path, lidar_xyz: np.ndarray, lidar_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Fuse reconstruction SfM points (preserving 2D camera tracks) and dense LiDAR points into a single model."""
    pts_bin = sparse_dir / "points3D.bin"
    pts_ply = sparse_dir / "points3D.ply"
    pts_txt = sparse_dir / "points3D.txt"

    n_lidar = len(lidar_xyz)
    if not pts_bin.is_file():
        write_colmap_points3d(sparse_dir, lidar_xyz, lidar_rgb)
        return 0, n_lidar, n_lidar

    # 1. Preserve pure SfM reconstruction points as points3D_sfm_sparse.*
    sfm_sparse_bin = sparse_dir / "points3D_sfm_sparse.bin"
    sfm_sparse_ply = sparse_dir / "points3D_sfm_sparse.ply"
    sfm_sparse_txt = sparse_dir / "points3D_sfm_sparse.txt"
    if not sfm_sparse_bin.is_file():
        try:
            shutil.copy2(pts_bin, sfm_sparse_bin)
            if pts_ply.is_file():
                shutil.copy2(pts_ply, sfm_sparse_ply)
            if pts_txt.is_file():
                shutil.copy2(pts_txt, sfm_sparse_txt)
        except Exception:
            pass

    # 2. Read SfM points binary data & tracks
    with open(sfm_sparse_bin, "rb") as f:
        n_sfm = struct.unpack("<Q", f.read(8))[0]
        sfm_bin_bytes = f.read()

    # Read SfM coordinates & colors from PLY (sub-millisecond)
    sfm_xyz = np.empty((0, 3), dtype=np.float64)
    sfm_rgb = np.empty((0, 3), dtype=np.uint8)
    if sfm_sparse_ply.is_file():
        try:
            with open(sfm_sparse_ply, "rb") as f:
                while True:
                    line = f.readline().decode("latin1", errors="ignore").strip()
                    if line == "end_header":
                        break
                dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
                sfm_data = np.fromfile(f, dtype=dt, count=n_sfm)
                sfm_xyz = np.column_stack([sfm_data["x"], sfm_data["y"], sfm_data["z"]]).astype(np.float64)
                sfm_rgb = np.column_stack([sfm_data["r"], sfm_data["g"], sfm_data["b"]]).astype(np.uint8)
        except Exception as e:
            print(f"  [!] Note reading sfm ply: {e}")

    n_total = n_sfm + n_lidar
    print(f"  [*] Fusing {n_sfm:,} SfM reconstruction points with {n_lidar:,} metric LiDAR points -> Total: {n_total:,} points")

    # 3. Write fused points3D.bin
    with open(pts_bin, "wb") as f:
        f.write(struct.pack("<Q", n_total))
        f.write(sfm_bin_bytes)

        # Append LiDAR points with track_len=0
        bin_dt = np.dtype([
            ("id", "<u8"),
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ("error", "<f8"),
            ("track_len", "<u8")
        ], align=False)
        lidar_arr = np.empty(n_lidar, dtype=bin_dt)
        lidar_arr["id"] = np.arange(n_sfm + 1, n_total + 1, dtype=np.uint64)
        lidar_arr["x"] = lidar_xyz[:, 0]
        lidar_arr["y"] = lidar_xyz[:, 1]
        lidar_arr["z"] = lidar_xyz[:, 2]
        lidar_arr["r"] = lidar_rgb[:, 0]
        lidar_arr["g"] = lidar_rgb[:, 1]
        lidar_arr["b"] = lidar_rgb[:, 2]
        lidar_arr["error"] = 0.1
        lidar_arr["track_len"] = 0
        f.write(lidar_arr.tobytes())

    # 4. Write fused points3D.ply
    fused_xyz = np.vstack([sfm_xyz, lidar_xyz]) if len(sfm_xyz) > 0 else lidar_xyz
    fused_rgb = np.vstack([sfm_rgb, lidar_rgb]) if len(sfm_rgb) > 0 else lidar_rgb
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(fused_xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(len(fused_xyz), dtype=dt)
    arr["x"] = fused_xyz[:, 0]
    arr["y"] = fused_xyz[:, 1]
    arr["z"] = fused_xyz[:, 2]
    arr["r"] = fused_rgb[:, 0]
    arr["g"] = fused_rgb[:, 1]
    arr["b"] = fused_rgb[:, 2]
    with open(pts_ply, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())

    # Link root points3D.ply
    if sparse_dir.parent.name == "sparse" and sparse_dir.name == "0":
        try:
            root_ply = sparse_dir.parent.parent / "points3D.ply"
            if root_ply.exists():
                root_ply.unlink()
            try:
                os.link(pts_ply, root_ply)
            except Exception:
                try:
                    root_ply.symlink_to(pts_ply)
                except Exception:
                    shutil.copy2(pts_ply, root_ply)
        except Exception:
            pass

    # 5. Write fused points3D.txt
    chunk_size = 250000
    with open(pts_txt, "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        if sfm_sparse_txt.is_file():
            with open(sfm_sparse_txt, "r", encoding="utf-8", errors="ignore") as f_sfm:
                for line in f_sfm:
                    if not line.startswith("#") and line.strip():
                        f.write(line)
        err_val = 0.1
        for start in range(0, n_lidar, chunk_size):
            end = min(start + chunk_size, n_lidar)
            c_xyz = lidar_xyz[start:end]
            c_rgb = lidar_rgb[start:end]
            lines = [
                f"{n_sfm + start + i + 1} {c_xyz[i, 0]:.6f} {c_xyz[i, 1]:.6f} {c_xyz[i, 2]:.6f} "
                f"{c_rgb[i, 0]} {c_rgb[i, 1]} {c_rgb[i, 2]} {err_val:.4f}\n"
                for i in range(len(c_xyz))
            ]
            f.writelines(lines)

    return n_sfm, n_lidar, n_total


def _copy_person_masks(dataset_dir: Path, masks_dir: Path, out_dir: Path, image_files) -> int:
    """Validate and export keep masks alongside the COLMAP image tree."""
    source_root = Path(masks_dir).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Person mask directory does not exist: {source_root}")
    source_manifest = source_root / "manifest.json"
    manifest_data = None
    if source_manifest.is_file():
        manifest_data = json.loads(source_manifest.read_text(encoding="utf-8"))
        polarity = manifest_data.get("polarity")
        if polarity is not None and polarity not in ("white_keep_black_person", "white_keep_black_foreground"):
            raise ValueError(f"Unsupported person mask polarity in {source_manifest}: {polarity}")

    images_root = (Path(dataset_dir) / "images").resolve()
    mask_out = Path(out_dir) / "masks"
    expected = set()
    validated = []
    for image_path in image_files:
        relative = Path(image_path).resolve().relative_to(images_root)
        relative_mask = Path(relative.as_posix() + ".png")
        mask_path = source_root / relative_mask
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing person mask for {relative.as_posix()}: {mask_path}")
        image = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or mask.shape != image.shape[:2]:
            raise ValueError(f"Person mask dimensions are invalid for {relative.as_posix()}")
        if not np.isin(mask, (0, 255)).all():
            raise ValueError(f"Person mask must use binary white-keep/black-exclude values: {mask_path}")
        expected.add(relative_mask.as_posix())
        validated.append((mask_path, relative_mask))

    if not validated:
        raise ValueError("No camera images were available for person mask export")
    mask_out.mkdir(parents=True, exist_ok=True)
    if source_root != mask_out.resolve():
        for old_mask in mask_out.rglob("*.jpg.png"):
            if old_mask.relative_to(mask_out).as_posix() not in expected:
                old_mask.unlink()
        for source_mask, relative_mask in validated:
            target = mask_out / relative_mask
            target.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(source_mask, target)

    if source_manifest.is_file():
        if source_root != mask_out.resolve():
            shutil.copy2(source_manifest, mask_out / "manifest.json")
    else:
        exported_manifest = {
            "schema": 1,
            "polarity": "white_keep_black_person",
            "naming": "image_relative_name_plus_png",
            "image_count": len(validated),
            "sources": {
                relative.with_suffix("").as_posix(): [
                    (Path(dataset_dir) / "images" / relative.with_suffix("")).stat().st_size,
                    (Path(dataset_dir) / "images" / relative.with_suffix("")).stat().st_mtime_ns,
                ]
                for _, relative in validated
            },
        }
        (mask_out / "manifest.json").write_text(
            json.dumps(exported_manifest, indent=2), encoding="utf-8"
        )
    print(f"  [+] Exported {len(validated)} validated person masks to: {mask_out}")
    return len(validated)


def _select_bounded_sfm_frames(timed_frames, frame_limit, source_fps=1.0, center_seconds=None):
    """Keep a temporally continuous clip for video-mode sequential matching."""
    if len(timed_frames) <= frame_limit:
        return timed_frames
    source_fps = float(source_fps)
    sample_fps = min(1.0, source_fps) if np.isfinite(source_fps) and source_fps > 0 else 1.0
    first_time = float(timed_frames[0][0])
    last_time = float(timed_frames[-1][0])
    duration = max(0.0, last_time - first_time)
    selected_count = min(frame_limit, max(1, int(np.floor(duration * sample_fps + 1e-9)) + 1))
    if selected_count >= len(timed_frames):
        return timed_frames

    window_duration = selected_count / sample_fps
    start_time = first_time + max(0.0, duration - window_duration) / 2.0
    if center_seconds is not None:
        start_time = max(first_time, min(float(center_seconds) - window_duration / 2, last_time - window_duration))
    end_time = start_time + window_duration
    window = [item for item in timed_frames
              if start_time - 1e-6 <= float(item[0]) <= end_time + 1e-6]
    if len(window) <= selected_count:
        return window
    window_times = np.asarray([item[0] for item in window])
    targets = window_times[0] + np.arange(selected_count) / sample_fps
    right = np.clip(np.searchsorted(window_times, targets), 0, len(window) - 1)
    left = np.maximum(0, right - 1)
    indices = np.unique(np.where(abs(window_times[left] - targets) <= abs(window_times[right] - targets), left, right))
    return [window[index] for index in indices]


def _preserve_sample_sfm_attempt(dataset_dir, sample_root, sample_images, metadata=None):
    """Keep every bounded-SfM attempt, including partial models rejected before alignment."""
    attempt_id = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    attempt_root = Path(dataset_dir) / 'calibration' / 'sample_sfm_attempt' / attempt_id
    sparse_source = Path(sample_root) / 'sparse'
    copied_sparse = []
    if sparse_source.is_dir():
        for source in sparse_source.rglob('*'):
            if not source.is_file():
                continue
            relative = source.relative_to(sparse_source)
            target = attempt_root / 'sparse' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied_sparse.append(relative.as_posix())

    manifest_source = Path(sample_images) / 'frames.json'
    if manifest_source.is_file():
        manifest_target = attempt_root / 'images' / 'frames.json'
        manifest_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_source, manifest_target)
    attempt_root.mkdir(parents=True, exist_ok=True)
    preserved = {
        'attempt_id': attempt_id,
        'sparse_files': copied_sparse,
        'sample_manifest': 'images/frames.json' if manifest_source.is_file() else None,
    }
    if isinstance(metadata, dict):
        preserved.update(metadata)
    (attempt_root / 'attempt.json').write_text(
        json.dumps(preserved, indent=2), encoding='utf-8')
    print(f'[*] Preserved bounded SfM attempt at: {attempt_root}')
    return attempt_root


def _validate_sample_sfm_component_coverage(sparse_dir, selected_files, attempt_root):
    """Require useful per-camera coverage in COLMAP's connected sparse/0 component."""
    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images

    images_path = Path(sparse_dir) / 'images.bin'
    if not images_path.is_file():
        raise RuntimeError('Sample SfM did not produce sparse/0/images.bin')
    registered = {}
    for image in load_colmap_images(images_path):
        normalized = image['name'].replace('\\', '/')
        camera_name = normalized.split('/', 1)[0]
        registered[camera_name] = registered.get(camera_name, 0) + 1

    coverage = {}
    failures = []
    for camera_name, selected in selected_files.items():
        selected_count = len(selected)
        registered_count = registered.get(camera_name, 0)
        primary = camera_name in ('cam0', 'cam1')
        required_ratio = 0.60 if primary else 0.35
        required_count = max(20, int(np.ceil(selected_count * required_ratio)))
        coverage[camera_name] = {
            'registered_frames': registered_count,
            'selected_frames': selected_count,
            'required_frames': required_count,
            'required_fraction': required_ratio,
            'registered_fraction': (registered_count / selected_count) if selected_count else 0.0,
            'role': 'primary' if primary else 'auxiliary',
        }
        if selected_count < 20 or registered_count < required_count:
            failures.append(
                f'{camera_name} registered {registered_count}/{selected_count}; '
                f'requires at least {required_count} ({required_ratio:.0%}) in the connected component')

    metadata_path = Path(attempt_root) / 'attempt.json'
    try:
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        metadata = {}
    metadata['component_coverage'] = coverage
    metadata['coverage_status'] = 'rejected' if failures else 'candidate'
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    if failures:
        raise RuntimeError('Bounded sample sparse/0 lacks per-camera coverage: ' + '; '.join(failures))
    print('[+] Sample sparse/0 camera coverage: ' + ', '.join(
        f'{name} {item["registered_frames"]}/{item["selected_frames"]}'
        for name, item in coverage.items()))
    return coverage


def _calibrate_aux_cameras_from_sample_sfm(dataset_dir, cameras, fps, dt_sync, reference_profile=None):
    """Calibrate the per-session rig from bounded SfM, then recover with all frames."""
    from scripts import pipeline_auto_calibrator_and_colorizer as pipeline
    from raven_app.third_camera import align_third_camera_to_rig, ThirdCameraConfig

    dataset_dir = Path(dataset_dir)
    images_root = dataset_dir / 'images'
    manifest_path = images_root / 'frames.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    all_times = manifest.get('timestamps', {})
    is_equirect = manifest.get('video_mode') == 'equirectangular' or not (images_root / 'cam1').is_dir()
    has_cam1 = not is_equirect and (images_root / 'cam1').is_dir() and any(name.startswith('cam1/') for name in all_times)
    primary_camera_names = ['cam0', 'cam1'] if has_cam1 else ['cam0']
    camera_names = primary_camera_names + [camera.camera_name for camera in cameras]
    per_camera_limit = max(20, min(40, 320 // max(1, len(camera_names))))
    camera_fps = {name: float(fps) for name in primary_camera_names}
    camera_fps.update({camera.camera_name: float(camera.fps) for camera in cameras})
    primary_times = [float(t) for name, t in all_times.items() if name.startswith('cam0/')]
    if has_cam1:
        primary_times.extend(float(t) for name, t in all_times.items() if name.startswith('cam1/'))
    primary_start_seconds = min(primary_times) if primary_times else None
    primary_end_seconds = max(primary_times) if primary_times else None
    def filename_start(path):
        match = re.search(r'VID_(\d{8})_(\d{6})', Path(path).name, re.IGNORECASE)
        if not match:
            return None
        try:
            return datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S')
        except ValueError:
            return None
    extraction = manifest.get('extraction', {})
    primary_source = manifest.get('signature', {}).get('source', '') or extraction.get('source_path', '')
    if not primary_source:
        # Persisted manifests can store the source inside the extraction signature.
        signature = manifest.get('extraction_signature', {})
        primary_source = signature.get('source_path', '') if isinstance(signature, dict) else ''
    primary_start = filename_start(primary_source)
    timed_by_camera = {}
    for camera_name in camera_names:
        camera_dir = images_root / camera_name
        files = sorted(camera_dir.glob('*.jpg')) if camera_dir.is_dir() else []
        timed = []
        for path in files:
            relative = f'{camera_name}/{path.name}'
            timestamp = all_times.get(relative)
            if timestamp is None:
                try:
                    timestamp = frame_time(dataset_dir, relative, fps)
                except (KeyError, ValueError):
                    continue
            timed.append((float(timestamp), path, relative))
        timed.sort(key=lambda item: item[0])
        timed_by_camera[camera_name] = timed

    missing = [name for name in camera_names if len(timed_by_camera.get(name, ())) < 20]
    if missing:
        details = ', '.join(
            f'{name} has {len(timed_by_camera.get(name, ()))} timestamped frames'
            for name in missing)
        raise RuntimeError(
            f'Required sample SfM cannot include every camera: {details}; at least 20 are required per camera')

    trajectory_path = pipeline.get_slam_trajectory_path(dataset_dir)
    if not trajectory_path or not Path(trajectory_path).is_file():
        raise FileNotFoundError('FAST-LIVO2 trajectory is missing for sample camera calibration')

    auxiliary_by_name = {camera.camera_name: camera for camera in cameras}
    retry_time_hints = {}
    failures = []
    attempts = []
    last_failed_reports = {}
    best_attempt = None
    pose_support_attempts = []
    fractions = (0.50, 0.25, 0.75, None)

    def primary_center(fraction):
        if primary_start_seconds is not None and primary_end_seconds is not None:
            return primary_start_seconds + fraction * (primary_end_seconds - primary_start_seconds)
        primary = timed_by_camera.get('cam0') or timed_by_camera.get('cam1') or []
        return float(primary[0][0]) + fraction * (float(primary[-1][0]) - float(primary[0][0]))

    for attempt_index, fraction in enumerate(fractions, start=1):
        full_frame_recovery = fraction is None
        sample_method = ('full_frame_sfm_pose_recovery' if full_frame_recovery
                         else 'bounded_temporal_window')
        selected_files = {}
        selected_timestamps = {}
        windows = {}
        for camera_name in camera_names:
            timed = timed_by_camera[camera_name]
            if full_frame_recovery:
                center = None
                selected = list(timed)
            else:
                center = primary_center(fraction)
            if not full_frame_recovery and camera_name not in ('cam0', 'cam1'):
                camera = auxiliary_by_name[camera_name]
                if camera_name in retry_time_hints:
                    center += retry_time_hints[camera_name]
                else:
                    time_report = (camera.calibration_report or {}).get('time_offset', {}) or {}
                    if time_report.get('status') in ('configured', 'calibrated', 'verified'):
                        center += float(camera.time_offset_s)
                    else:
                        auxiliary_start = filename_start(camera.source_path)
                        if primary_start and auxiliary_start:
                            center -= (auxiliary_start - primary_start).total_seconds()
                        else:
                            center = float(timed[0][0]) + fraction * (float(timed[-1][0]) - float(timed[0][0]))
            if not full_frame_recovery:
                selected = _select_bounded_sfm_frames(
                    timed, per_camera_limit, source_fps=camera_fps[camera_name],
                    center_seconds=center)
            selected_files[camera_name] = selected
            if selected:
                selected_times = [float(item[0]) for item in selected]
                gaps = np.diff(selected_times)
                windows[camera_name] = {
                    'available_frames': len(timed), 'selected_frames': len(selected),
                    'source_fps': camera_fps[camera_name],
                    'center_seconds': float(center) if center is not None else None,
                    'start_seconds': selected_times[0], 'end_seconds': selected_times[-1],
                    'median_gap_seconds': float(np.median(gaps)) if len(gaps) else 0.0,
                    'mode': 'all_available_timestamped_frames' if full_frame_recovery else 'bounded_window',
                }
            for timestamp, _source, relative in selected:
                selected_timestamps[relative] = timestamp

        metadata = {
            'attempt_index': attempt_index,
            'window_fraction': fraction,
            'method': sample_method,
            'sample_windows': windows,
            'time_offset_hints_used_seconds': dict(retry_time_hints),
            'status': 'running',
        }
        attempt_error = None
        attempt_root = None
        calibrated = []
        candidate_root = None
        tempdir = None
        try:
            from contextlib import nullcontext
            tempdir = tempfile.TemporaryDirectory(prefix='raven-aux-sfm-', dir=str(dataset_dir))
            with nullcontext(tempdir.name) as tmp:
                sample_root = Path(tmp)
                candidate_root = sample_root
                sample_images = sample_root / 'images'
                for camera_name, selected in selected_files.items():
                    target_dir = sample_images / camera_name
                    target_dir.mkdir(parents=True)
                    for _timestamp, source, _relative in selected:
                        target = target_dir / source.name
                        try:
                            os.link(source, target)
                        except OSError:
                            shutil.copy2(source, target)
                sample_manifest = dict(manifest)
                sample_manifest['timestamps'] = selected_timestamps
                sample_manifest['sampled_sfm'] = not full_frame_recovery
                sample_manifest['full_frame_sfm_pose_recovery'] = full_frame_recovery
                sample_manifest['sample_windows'] = windows
                (sample_images / 'frames.json').write_text(
                    json.dumps(sample_manifest, indent=2), encoding='utf-8')
                short = [name for name, selected in selected_files.items() if len(selected) < 20]
                if short:
                    counts = ', '.join(f'{name} {len(selected_files[name])}/20' for name in short)
                    raise RuntimeError(f'This window cannot include every camera: {counts}')

                # Every attempt starts from the caller's original config.
                attempt_cameras = [ThirdCameraConfig.from_dict(camera.to_dict()) for camera in cameras]
                for camera in attempt_cameras:
                    if camera.camera_name in retry_time_hints:
                        report = dict(camera.calibration_report or {})
                        time_report = dict(report.get('time_offset', {}) or {})
                        time_report['sample_window_hint_seconds'] = retry_time_hints[camera.camera_name]
                        report['time_offset'] = time_report
                        camera.calibration_report = report
                if full_frame_recovery:
                    print('[*] Bounded calibration windows failed; starting full-frame SfM pose recovery. '
                          'This performs extra feature extraction and matching over every available '
                          f'timestamped frame ({sum(map(len, selected_files.values()))} frames).')
                else:
                    print('[*] Running bounded sample SfM for per-session camera calibration '
                          f'({sum(map(len, selected_files.values()))} frames, window {fraction:.0%}).')
                candidate = pipeline.run_spirula_sfm_auto(
                    sample_root, quality='medium', auxiliary_cameras=attempt_cameras,
                    allow_partial_calibration=True)
                if not candidate:
                    raise RuntimeError(
                        'Spirula did not produce a full-frame recovery candidate'
                        if full_frame_recovery else
                        'Spirula did not produce a bounded calibration candidate')
                try:
                    coverage = _validate_sample_sfm_component_coverage(
                        sample_root / 'sparse' / '0', selected_files, sample_root)
                except RuntimeError as exc:
                    if full_frame_recovery:
                        message = str(exc).replace(
                            'Bounded sample sparse/0', 'Full-frame recovery sparse/0')
                        raise RuntimeError(message) from exc
                    raise
                metadata.update(coverage_status='accepted', component_coverage=coverage)
                alignment = pipeline.align_colmap_to_lidar(
                    sample_root, fps=fps, dt_hint=dt_sync,
                    trajectory_path=trajectory_path, use_icp=False)
                if alignment.get('quality_status') not in (None, 'accepted'):
                    raise RuntimeError(
                        f"Sample SfM alignment rejected: {alignment.get('quality_status')} "
                        f"{alignment.get('quality_reason', '')}".strip())
                try:
                    scale = float(alignment['scale'])
                    rotation = np.asarray(alignment['R'], dtype=np.float64)
                    translation = np.asarray(alignment['t'], dtype=np.float64)
                    sync = float(alignment['dt_sync_seconds'])
                    rmse = float(alignment['trajectory_rmse_cm'])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(f'Sample SfM alignment is incomplete: {exc}') from exc
                if (not np.isfinite(scale) or scale <= 0 or not np.isfinite(sync)
                        or not np.isfinite(rmse) or rmse < 0
                        or rotation.shape != (3, 3) or translation.shape != (3,)
                        or not np.all(np.isfinite(rotation))
                        or not np.all(np.isfinite(translation))
                        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                        or np.linalg.det(rotation) <= 0):
                    raise RuntimeError('Sample SfM alignment failed finite Sim(3) validation')
                support_alignment_accepted = alignment.get('quality_status') == 'accepted'
                if support_alignment_accepted and alignment.get('frame_time_source') == 'insv_timelapse':
                    from raven_app.timelapse_calibration import VERSION as TIMELAPSE_VERSION
                    support_alignment_accepted = (
                        alignment.get('timelapse_calibration_version') == TIMELAPSE_VERSION)
                if support_alignment_accepted:
                    sample_time_source = sample_manifest.get('time_source')
                    support_alignment_accepted = (
                        not sample_time_source
                        or alignment.get('frame_time_source') == sample_time_source)
                metadata.update(
                    alignment_status='accepted',
                    alignment_rmse_cm=alignment.get('trajectory_rmse_cm'),
                    alignment_method=alignment.get('alignment_method'))
                rig = pipeline.recalibrate_from_sfm(
                    sample_root, fps=fps, alignment=alignment, write_outputs=False,
                    trajectory_path=trajectory_path, reference_profile=reference_profile)
                if rig is None:
                    # The sample's main rig failed the plausibility gates; auxiliary
                    # cameras are aligned through the Sim(3), so keep the hardware
                    # profile as the main rig instead of abandoning the attempt.
                    from raven_app.rig_gates import load_reference
                    profile_rig = load_reference(reference_profile)
                    if profile_rig is None:
                        raise RuntimeError('Sample SfM main rig was rejected and no hardware profile is available')
                    rig = dict(profile_rig, calibration_source='hardware_profile',
                               dt_sync_seconds=float(alignment['dt_sync_seconds']),
                               sample_sfm_main_rig='rejected by the plausibility gates; hardware profile kept')

                camera_failures = []
                for camera in attempt_cameras:
                    try:
                        result = align_third_camera_to_rig(
                            sample_root, camera, fps=fps, alignment_data=alignment,
                            trajectory_path=trajectory_path)
                    except Exception as exc:
                        result = camera
                        report = dict(result.calibration_report or {})
                        report['calibration_attempt'] = {'status': 'failed', 'reason': str(exc)}
                        report['extrinsics'] = {
                            'status': 'uncalibrated', 'source': 'sample SfM attempt',
                            'camera_name': result.camera_name, 'reason': str(exc)}
                    else:
                        report = dict(result.calibration_report or {})
                    report['camera_name'] = result.camera_name
                    ready = _aux_camera_calibration_ready(result)
                    extrinsics = report.get('extrinsics', {}) or {}
                    sample_report = {
                        'status': 'complete' if ready else 'rejected',
                        'method': sample_method,
                        'attempt_index': attempt_index,
                        'window_fraction': fraction,
                        'frames_per_camera': {name: len(items) for name, items in selected_files.items()},
                        'alignment_rmse_cm': alignment.get('trajectory_rmse_cm'),
                        'alignment_method': alignment.get('alignment_method', 'timelapse_pose_consensus'),
                    }
                    if not ready:
                        sample_report['reason'] = (
                            extrinsics.get('reason') or
                            (report.get('time_offset', {}) or {}).get('reason') or
                            'intrinsics, time offset, or metric extrinsics failed the calibration gates')
                        camera_failures.append(f'{result.camera_name}: {sample_report["reason"]}')
                    report['sample_sfm'] = sample_report
                    result.calibration_report = report
                    calibrated.append(result)
                    hint = (report.get('time_offset', {}) or {}).get('best_candidate_seconds')
                    if hint is not None:
                        try:
                            hint = float(hint)
                            if np.isfinite(hint):
                                retry_time_hints[result.camera_name] = hint
                        except (TypeError, ValueError):
                            pass

                if best_attempt is None or rmse < best_attempt['alignment_rmse_cm']:
                    best_attempt = {
                        'alignment_rmse_cm': rmse,
                        'alignment': dict(alignment),
                        'rig': dict(rig),
                        'cameras': [ThirdCameraConfig.from_dict(camera.to_dict())
                                    for camera in calibrated],
                        'window_fraction': fraction,
                        'method': sample_method,
                        'frames_per_camera': {name: len(items)
                                              for name, items in selected_files.items()},
                        'attempt_index': attempt_index,
                    }

                # Keep exact registered poses only when the sample-to-SLAM
                # transform passed an explicit, current alignment acceptance.
                # These per-image poses do not claim a fixed camera baseline or
                # phone clock offset.
                if support_alignment_accepted and auxiliary_by_name:
                    selected_names = {
                        name: {relative for _time, _path, relative in selected_files[name]}
                        for name in auxiliary_by_name
                    }
                    allowed_models = {
                        'PINHOLE', 'OPENCV', 'OPENCV_FISHEYE', 'THIN_PRISM_FISHEYE'}
                    attempt_support = {}
                    for result in calibrated:
                        report = result.calibration_report or {}
                        candidate = report.get('sample_sfm_pose_support') or {}
                        camera_name = result.camera_name
                        model = str(candidate.get('camera_model', '')).strip().upper()
                        intrinsics = candidate.get('intrinsics')
                        if (candidate.get('status') != 'candidate'
                                or model not in allowed_models
                                or model != str(result.camera_model).strip().upper()
                                or not isinstance(intrinsics, dict)):
                            continue
                        try:
                            checked_intrinsics = {
                                str(key): float(value) for key, value in intrinsics.items()}
                            if (not all(np.isfinite(value) for value in checked_intrinsics.values())
                                    or any(checked_intrinsics.get(key, 0.0) <= 0
                                           for key in ('width', 'height', 'fx', 'fy'))):
                                continue
                        except (TypeError, ValueError):
                            continue
                        normalized = []
                        for pose in candidate.get('poses', []):
                            if not isinstance(pose, dict):
                                continue
                            name = str(pose.get('name', '')).replace('\\', '/')
                            if (name not in selected_names.get(camera_name, set())
                                    or not (dataset_dir / 'images' / name).is_file()):
                                continue
                            try:
                                center = np.asarray(pose['C'], dtype=np.float64)
                                rotation_cw = np.asarray(pose['R_cw'], dtype=np.float64)
                                video_time = float(pose['video_time'])
                            except (KeyError, TypeError, ValueError):
                                continue
                            if (center.shape != (3,) or rotation_cw.shape != (3, 3)
                                    or not np.all(np.isfinite(center))
                                    or not np.all(np.isfinite(rotation_cw))
                                    or not np.isfinite(video_time)
                                    or not np.allclose(rotation_cw.T @ rotation_cw,
                                                       np.eye(3), atol=1e-3)
                                    or np.linalg.det(rotation_cw) <= 0):
                                continue
                            normalized.append({
                                'name': name, 'video_time': video_time,
                                'C': center.tolist(), 'R_cw': rotation_cw.tolist(),
                                'alignment_rmse_cm': rmse,
                                'sample_window_fraction': fraction,
                            })
                        if len(normalized) < 6:
                            continue
                        attempt_support[camera_name] = {
                            'poses': normalized,
                            'camera_model': model,
                            'intrinsics': checked_intrinsics,
                            'config': ThirdCameraConfig.from_dict(result.to_dict()),
                        }
                    support_missing = sorted(set(auxiliary_by_name) - set(attempt_support))
                    metadata['registered_pose_support'] = {
                        'status': 'candidate' if not support_missing else 'incomplete',
                        'registered_views_by_camera': {
                            name: len(item['poses']) for name, item in attempt_support.items()},
                        'missing_cameras': support_missing,
                        'alignment_rmse_cm': rmse,
                    }
                    if not support_missing:
                        accepted_coverage = sum(
                            int((coverage.get(name) or {}).get('registered_frames', 0))
                            for name in camera_names)
                        pose_support_attempts.append({
                            'attempt_index': attempt_index,
                            'method': sample_method,
                            'window_fraction': fraction,
                            'coverage_total': accepted_coverage,
                            'coverage': dict(coverage),
                            'alignment_rmse_cm': rmse,
                            'alignment': dict(alignment),
                            'camera_support': attempt_support,
                        })
                last_failed_reports = {
                    camera.camera_name: dict(camera.calibration_report or {})
                    for camera in calibrated
                }
                if camera_failures:
                    metadata['auxiliary_calibration'] = {
                        camera.camera_name: camera.calibration_report.get('sample_sfm', {})
                        for camera in calibrated}
                    raise RuntimeError('; '.join(camera_failures))

                # Publish the final primary rig and sample evidence only after
                # every enabled auxiliary camera passed its calibration gates.
                evidence = dataset_dir / 'calibration' / 'sample_sfm'
                (evidence / 'sparse' / '0').mkdir(parents=True, exist_ok=True)
                (evidence / 'images').mkdir(parents=True, exist_ok=True)
                for name in ('cameras.bin', 'images.bin', 'points3D.bin'):
                    shutil.copy2(sample_root / 'sparse' / '0' / name,
                                 evidence / 'sparse' / '0' / name)
                shutil.copy2(sample_images / 'frames.json', evidence / 'images' / 'frames.json')
                (evidence / 'colmap_to_lidar_alignment.json').write_text(
                    json.dumps(alignment, indent=2), encoding='utf-8')
                rig.setdefault('calibration_source', 'sample_sfm')
                rig['sample_sfm_evidence'] = 'calibration/sample_sfm'
                rig['sample_sfm_method'] = sample_method
                rig['sample_sfm_window_fraction'] = fraction
                rig['sample_sfm_frames_per_camera'] = {
                    name: len(items) for name, items in selected_files.items()}
                metadata.update(
                    status='passed', coverage_status='accepted',
                    alignment_status='accepted', component_coverage=coverage,
                    alignment_rmse_cm=alignment.get('trajectory_rmse_cm'),
                    auxiliary_calibration={
                        camera.camera_name: camera.calibration_report.get('sample_sfm', {})
                        for camera in calibrated})
                for name in ('rig_calibration.json', 'calibracao_rigida_auto.json'):
                    (dataset_dir / name).write_text(json.dumps(rig, indent=2), encoding='utf-8')
        except Exception as exc:
            attempt_error = exc
            metadata['status'] = 'failed'
            metadata['failure'] = str(exc)
            if calibrated:
                metadata.setdefault('auxiliary_calibration', {
                    camera.camera_name: camera.calibration_report.get('sample_sfm', {})
                    for camera in calibrated})
        finally:
            try:
                if candidate_root is not None:
                    attempt_root = _preserve_sample_sfm_attempt(
                        dataset_dir, candidate_root, candidate_root / 'images', metadata)
                    attempts.append(attempt_root)
            finally:
                if tempdir is not None:
                    tempdir.cleanup()

        if attempt_error is not None:
            label = ('full-frame recovery' if full_frame_recovery
                     else f'bounded window {fraction:.0%}')
            failures.append(f'{label}: {attempt_error}')
            print(f'[!] Sample SfM {label} failed: {attempt_error}')
            continue

        rig['sample_sfm_attempt'] = str(attempt_root.relative_to(dataset_dir)) if attempt_root else None
        for name in ('rig_calibration.json', 'calibracao_rigida_auto.json'):
            (dataset_dir / name).write_text(json.dumps(rig, indent=2), encoding='utf-8')
        if full_frame_recovery:
            print(f"[+] Primary and all auxiliary cameras calibrated from full-frame SfM: "
                  f"dt={rig['dt_sync_seconds']:.4f}s.")
        else:
            print(f"[+] Primary and all auxiliary cameras calibrated from sample SfM: "
                  f"dt={rig['dt_sync_seconds']:.4f}s; window {fraction:.0%}.")
        return calibrated

    if best_attempt is not None:
        best_cameras = {camera.camera_name: camera for camera in best_attempt['cameras']}
        # Keep poses from one COLMAP reconstruction only. Combining images from
        # independent bounded models can silently mix camera intrinsics or
        # incompatible local reconstructions even when each alignment passed.
        best_support = min(
            pose_support_attempts,
            key=lambda item: (-int(item['coverage_total']),
                              float(item['alignment_rmse_cm']),
                              int(item['attempt_index'])),
            default=None)
        resolved_cameras = []
        support_records = {}
        unresolved = []
        for original in cameras:
            candidate = best_cameras.get(original.camera_name)
            if candidate is not None and _aux_camera_calibration_ready(candidate):
                resolved_cameras.append(candidate)
                continue

            collected = ((best_support or {}).get('camera_support', {})
                         .get(original.camera_name))
            support_config = collected.get('config') if collected else None
            poses = list(collected.get('poses', [])) if collected else []
            if support_config is None or len(poses) < 6:
                unresolved.append(original.camera_name)
                continue
            alignment = (best_support or {}).get('alignment') or {}
            existing_report = dict(support_config.calibration_report or {})
            rigid_reason = (
                (existing_report.get('extrinsics', {}) or {}).get('reason')
                or (existing_report.get('time_offset', {}) or {}).get('reason')
                or 'A rigid time offset or camera-to-LiDAR transform did not pass calibration gates')
            existing_report.pop('sample_sfm_pose_support', None)
            existing_report['camera_name'] = original.camera_name
            existing_report['sample_sfm'] = {
                **(existing_report.get('sample_sfm', {}) or {}),
                'status': 'per_image_sfm_pose_support',
                'method': (best_support or {}).get(
                    'method', 'full_frame_sfm_pose_recovery'),
                'pose_source': 'registered_sample_sfm_poses_aligned_to_lidar',
                'reason': rigid_reason,
                'registered_views': len(poses),
                'accepted_registered_coverage': (best_support or {}).get('coverage', {}),
                'alignment_rmse_cm': (best_support or {}).get('alignment_rmse_cm'),
                'alignment_quality_status': alignment.get('quality_status'),
                'attempt_index': (best_support or {}).get('attempt_index'),
                'window_fraction': (best_support or {}).get('window_fraction'),
                'pose_support_path': 'calibration/auxiliary_pose_support.json',
                'attempts': [str(path.relative_to(dataset_dir)) for path in attempts],
            }
            support_config.calibration_report = existing_report
            support_records[original.camera_name] = {
                'status': 'accepted',
                'source': 'registered_sample_sfm_poses_aligned_to_lidar',
                'method': (best_support or {}).get(
                    'method', 'full_frame_sfm_pose_recovery'),
                'camera_name': original.camera_name,
                'camera_model': collected['camera_model'],
                'intrinsics': collected['intrinsics'],
                'alignment_quality_status': alignment.get('quality_status'),
                'alignment_frame_time_source': alignment.get('frame_time_source'),
                'alignment_calibration_version': alignment.get('calibration_version'),
                'alignment_rmse_cm': (best_support or {}).get('alignment_rmse_cm'),
                'sample_window_fraction': (best_support or {}).get('window_fraction'),
                'accepted_registered_coverage': (best_support or {}).get('coverage', {}),
                'attempt_index': (best_support or {}).get('attempt_index'),
                'minimum_poses': 6,
                'poses': sorted(poses, key=lambda pose: (pose['video_time'], pose['name'])),
            }
            resolved_cameras.append(support_config)

        if not unresolved:
            if support_records:
                from raven_app.auxiliary_pose_support import write_auxiliary_pose_support
                support_path = write_auxiliary_pose_support(
                    dataset_dir, support_records, trajectory_path=trajectory_path)
                print('[+] Auxiliary camera per-image SfM poses accepted for exact registered views: '
                      + ', '.join(
                          f'{name} ({len(record["poses"])} images)'
                          for name, record in support_records.items()))
                print(f'    Pose support: {support_path}')
            rig = dict(best_attempt['rig'])
            rig.setdefault('calibration_source', 'sample_sfm')
            rig['sample_sfm_alignment_rmse_cm'] = best_attempt['alignment_rmse_cm']
            rig['sample_sfm_window_fraction'] = best_attempt['window_fraction']
            rig['sample_sfm_method'] = best_attempt.get('method', 'bounded_temporal_window')
            rig['sample_sfm_frames_per_camera'] = best_attempt.get('frames_per_camera', {})
            if best_support is not None:
                rig['auxiliary_pose_support_method'] = best_support['method']
                rig['auxiliary_pose_support_attempt_index'] = best_support['attempt_index']
                rig['auxiliary_pose_support_registered_coverage'] = best_support['coverage']
            rig['auxiliary_pose_support_path'] = (
                'calibration/auxiliary_pose_support.json' if support_records else None)
            rig['sample_sfm_attempts'] = [str(path.relative_to(dataset_dir)) for path in attempts]
            for name in ('rig_calibration.json', 'calibracao_rigida_auto.json'):
                (dataset_dir / name).write_text(json.dumps(rig, indent=2), encoding='utf-8')
            return resolved_cameras

    for camera in cameras:
        report = dict(last_failed_reports.get(camera.camera_name, camera.calibration_report or {}))
        report['camera_name'] = camera.camera_name
        report['sample_sfm'] = {
            'status': 'failed',
            'method': 'full_frame_sfm_pose_recovery',
            'methods_attempted': ['bounded_temporal_window', 'full_frame_sfm_pose_recovery'],
            'reason': 'Bounded calibration and full-frame SfM recovery failed: '
                      + '; '.join(failures),
            'attempts': [str(path.relative_to(dataset_dir)) for path in attempts],
            'last_attempt': dict(last_failed_reports.get(camera.camera_name, {})),
        }
        camera.calibration_report = report
    details = []
    for camera in cameras:
        report = camera.calibration_report or {}
        reason = ((report.get('extrinsics', {}) or {}).get('reason')
                  or (report.get('time_offset', {}) or {}).get('reason'))
        details.append(f'{camera.camera_name}: {reason or "calibration quality gates failed"}')
    attempts_text = ', '.join(str(path) for path in attempts)
    raise RuntimeError(
        'Required per-session sample SfM calibration failed for enabled cameras: '
        + '; '.join(details) + '; ' + '; '.join(failures) + f'. Attempts: {attempts_text}')


def _aux_camera_calibration_ready(camera):
    """Only use auxiliary views with calibrated intrinsics, time offset, and metric extrinsics."""
    report = getattr(camera, 'calibration_report', {}) or {}
    time_report = report.get('time_offset', {}) or {}
    time_status = time_report.get('status')
    return (
        report.get('intrinsics', {}).get('status') in ('sfm_calibrated', 'calibrated', 'verified')
        and time_status in ('calibrated', 'verified', 'configured')
        and time_report.get('applied', True) is not False
        and report.get('extrinsics', {}).get('status') == 'calibrated'
    )


def _aux_camera_pose_support_ready(
    dataset_dir, camera, *, require_sfm_source_signature=False
):
    """Return true only for fresh per-image poses from an accepted SfM alignment."""
    from raven_app.auxiliary_pose_support import load_camera_pose_support
    return load_camera_pose_support(
        Path(dataset_dir), getattr(camera, 'camera_name', ''),
        camera_model=getattr(camera, 'camera_model', None),
        intrinsics=getattr(camera, 'intrinsics', None),
        require_sfm_source_signature=require_sfm_source_signature) is not None


def _full_sfm_aux_pose_support_record(dataset_dir, camera):
    """Build support only from registered images in the current accepted full-SfM model."""
    report = getattr(camera, 'calibration_report', {}) or {}
    candidate = report.get('sample_sfm_pose_support') or {}
    if candidate.get('status') != 'candidate':
        return None, 'current SfM calibration did not provide registered per-image poses'
    quality_status = candidate.get('alignment_quality_status')
    if quality_status not in (None, 'accepted'):
        return None, f'COLMAP-to-LiDAR alignment was rejected: {quality_status}'

    from raven_app.auxiliary_pose_support import sfm_pose_source_signature
    from scripts.pipeline_auto_calibrator_and_colorizer import CALIBRATION_VERSION, load_colmap_images

    root = Path(dataset_dir)
    alignment_path = root / 'colmap_to_lidar_alignment.json'
    sparse_dir = root / 'sparse' / '0'
    try:
        alignment = json.loads(alignment_path.read_text(encoding='utf-8'))
        alignment_quality = alignment.get('quality_status')
        if (alignment.get('calibration_version') != CALIBRATION_VERSION
                or alignment_quality not in (None, 'accepted')
                or candidate.get('alignment_calibration_version') != CALIBRATION_VERSION):
            return None, 'the current COLMAP-to-LiDAR alignment is stale or not accepted'
        if (quality_status or 'accepted') != (alignment_quality or 'accepted'):
            return None, 'the registered poses do not match the current alignment quality state'
        manifest = json.loads((root / 'images' / 'frames.json').read_text(encoding='utf-8'))
        time_source = manifest.get('time_source', 'video_pts')
        alignment_time_source = alignment.get('frame_time_source', time_source)
        if (candidate.get('alignment_frame_time_source') != alignment_time_source
                or time_source != alignment_time_source):
            return None, 'the aligned poses use a different frame-time source'
        if time_source == 'insv_timelapse':
            from raven_app.timelapse_calibration import VERSION as TIMELAPSE_VERSION
            if (alignment.get('timelapse_calibration_version') != TIMELAPSE_VERSION
                    or candidate.get('alignment_timelapse_calibration_version') != TIMELAPSE_VERSION):
                return None, 'the timelapse alignment calibration is stale'
        saved_model_signature = candidate.get('sfm_pose_source_signature')
        if (not isinstance(saved_model_signature, dict)
                or saved_model_signature != sfm_pose_source_signature(root)):
            return None, 'the COLMAP model or alignment changed after its poses were generated'
        if not (sparse_dir / 'images.bin').is_file() or not (sparse_dir / 'cameras.bin').is_file():
            return None, 'the current COLMAP camera/image model is incomplete'
        registered = {
            str(image.get('name', '')).replace('\\', '/')
            for image in load_colmap_images(sparse_dir / 'images.bin')
        }
        timestamps = manifest.get('timestamps', {})
        model = str(candidate.get('camera_model', '')).strip().upper()
        if model != str(getattr(camera, 'camera_model', '')).strip().upper():
            return None, 'SfM poses do not use the selected auxiliary optical model'
        intrinsics = candidate.get('intrinsics')
        if not isinstance(intrinsics, dict):
            return None, 'SfM did not provide auxiliary camera intrinsics'
        checked_intrinsics = {str(key): float(value) for key, value in intrinsics.items()}
        if (not all(np.isfinite(value) for value in checked_intrinsics.values())
                or any(checked_intrinsics.get(key, 0.0) <= 0
                       for key in ('width', 'height', 'fx', 'fy'))):
            return None, 'SfM auxiliary camera intrinsics are invalid'
        if (str((report.get('intrinsics') or {}).get('status', ''))
                not in ('sfm_calibrated', 'calibrated', 'verified')):
            return None, 'SfM auxiliary camera intrinsics did not pass calibration'
        poses = []
        for pose in candidate.get('poses', []):
            if not isinstance(pose, dict):
                continue
            name = str(pose.get('name', '')).replace('\\', '/')
            if not name.startswith(f'{camera.camera_name}/') or name not in registered:
                continue
            try:
                video_time = float(pose['video_time'])
                manifest_time = float(timestamps[name])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(video_time) or abs(video_time - manifest_time) > 1e-6:
                continue
            poses.append({**pose, 'video_time': video_time})
        if len(poses) < 6:
            return None, f'only {len(poses)} current registered auxiliary poses are valid; six are required'
        return {
            'status': 'accepted',
            'source': 'registered_full_sfm_poses_aligned_to_lidar',
            'camera_name': camera.camera_name,
            'camera_model': model,
            'intrinsics': checked_intrinsics,
            'alignment_quality_status': 'accepted',
            'alignment_calibration_version': CALIBRATION_VERSION,
            'alignment_timelapse_calibration_version': alignment.get(
                'timelapse_calibration_version'),
            'alignment_frame_time_source': alignment_time_source,
            'alignment_rmse_cm': candidate.get('alignment_rmse_cm'),
            'minimum_poses': 6,
            'poses': poses,
            'sfm_pose_source_signature': saved_model_signature,
        }, None
    except (OSError, ValueError, TypeError, KeyError, ImportError, struct.error) as exc:
        return None, f'could not validate current registered SfM poses: {exc}'


_COLMAP_TEXT_MODEL_IDS = {
    'SIMPLE_PINHOLE': 0, 'PINHOLE': 1, 'SIMPLE_RADIAL': 2, 'RADIAL': 3,
    'OPENCV': 4, 'OPENCV_FISHEYE': 5, 'FULL_OPENCV': 6, 'FOV': 7,
    'SIMPLE_RADIAL_FISHEYE': 8, 'RADIAL_FISHEYE': 9, 'THIN_PRISM_FISHEYE': 10,
    'EQUIRECTANGULAR': 17,
}


def _sync_colmap_text_binary(sparse_dir: Path) -> None:
    """Regenerate COLMAP binary camera/image files from their text counterparts."""
    from raven_app.third_camera import (
        _COLMAP_CAMERA_MODEL_NAMES,
        _COLMAP_CAMERA_PARAM_COUNTS,
    )

    sparse_dir = Path(sparse_dir)
    camera_txt = sparse_dir / 'cameras.txt'
    image_txt = sparse_dir / 'images.txt'
    if camera_txt.is_file():
        cameras = []
        for line in camera_txt.read_text(encoding='utf-8').splitlines():
            row = line.strip()
            if not row or row.startswith('#'):
                continue
            parts = row.split()
            if len(parts) < 4:
                raise ValueError(f'Invalid COLMAP camera row: {row}')
            camera_id, model_name, width, height = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
            model_id = _COLMAP_TEXT_MODEL_IDS.get(model_name)
            if model_id is None:
                raise ValueError(f'Unsupported COLMAP camera model: {model_name}')
            params = [float(value) for value in parts[4:]]
            expected_params = _COLMAP_CAMERA_PARAM_COUNTS.get(model_id, 0)
            if len(params) != expected_params:
                raise ValueError(
                    f'{model_name} camera {camera_id} has {len(params)} parameters; '
                    f'expected {expected_params}'
                )
            cameras.append((camera_id, model_id, width, height, params))
        with (sparse_dir / 'cameras.bin').open('wb') as stream:
            stream.write(struct.pack('<Q', len(cameras)))
            for camera_id, model_id, width, height, params in cameras:
                stream.write(struct.pack('<iiQQ', camera_id, model_id, width, height))
                stream.write(struct.pack(f'<{len(params)}d', *params))

    if image_txt.is_file():
        rows = [line.rstrip('\r\n') for line in image_txt.read_text(encoding='utf-8').splitlines()]
        images = []
        index = 0
        while index < len(rows):
            row = rows[index].strip()
            if not row or row.startswith('#'):
                index += 1
                continue
            header = row.split(maxsplit=9)
            if len(header) != 10:
                raise ValueError(f'Invalid COLMAP image row: {rows[index]}')
            if index + 1 >= len(rows):
                raise ValueError(f'COLMAP images.txt is missing a POINTS2D row for {header[9]}')
            image_id = int(header[0])
            qvec = tuple(float(value) for value in header[1:5])
            tvec = tuple(float(value) for value in header[5:8])
            camera_id = int(header[8])
            name = header[9]
            tokens = rows[index + 1].split()
            if len(tokens) % 3:
                raise ValueError(f'Invalid COLMAP POINTS2D row for {name}')
            points2d = []
            for point_offset in range(0, len(tokens), 3):
                x, y = float(tokens[point_offset]), float(tokens[point_offset + 1])
                point_id = int(tokens[point_offset + 2])
                if point_id < -1:
                    raise ValueError(f'Invalid POINT3D_ID {point_id} for {name}')
                points2d.append((x, y, (1 << 64) - 1 if point_id == -1 else point_id))
            images.append((image_id, qvec, tvec, camera_id, name, points2d))
            index += 2
        camera_ids = {camera[0] for camera in cameras} if camera_txt.is_file() else set()
        if any(image[3] not in camera_ids for image in images):
            raise ValueError('COLMAP image references a camera id absent from cameras.txt')
        with (sparse_dir / 'images.bin').open('wb') as stream:
            stream.write(struct.pack('<Q', len(images)))
            for image_id, qvec, tvec, camera_id, name, points2d in images:
                stream.write(struct.pack('<I', image_id))
                stream.write(struct.pack('<4d', *qvec))
                stream.write(struct.pack('<3d', *tvec))
                stream.write(struct.pack('<I', camera_id))
                stream.write(name.encode('utf-8') + b'\x00')
                stream.write(struct.pack('<Q', len(points2d)))
                for x, y, point_id in points2d:
                    stream.write(struct.pack('<2dQ', x, y, point_id))


def _validate_rigid_transform(value, label):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f'{label} must be a finite 4x4 rigid transform')
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or np.linalg.det(rotation) <= 0
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise ValueError(f'{label} does not contain a proper rigid rotation')
    return matrix


def _colmap_model_parameters(intrinsics, lens_model, camera_id):
    model = str(intrinsics.get('camera_model') or intrinsics.get('lens_model') or lens_model or 'OPENCV_FISHEYE').upper()
    width, height = int(intrinsics.get('width', 3840)), int(intrinsics.get('height', 3840))
    if model == 'EQUIRECTANGULAR':
        return model, width, height, [float(width), float(height)]
    fx, fy, cx, cy = (float(intrinsics[key]) for key in ('fx', 'fy', 'cx', 'cy'))
    values = {
        'SIMPLE_PINHOLE': [fx, cx, cy],
        'PINHOLE': [fx, fy, cx, cy],
        'SIMPLE_RADIAL': [fx, cx, cy, float(intrinsics.get('k1', 0.0))],
        'RADIAL': [fx, cx, cy, float(intrinsics.get('k1', 0.0)), float(intrinsics.get('k2', 0.0))],
        'OPENCV': [fx, fy, cx, cy, *[float(intrinsics.get(key, 0.0)) for key in ('k1', 'k2', 'p1', 'p2')]],
        'OPENCV_FISHEYE': [fx, fy, cx, cy, *[float(intrinsics.get(key, 0.0)) for key in ('k1', 'k2', 'k3', 'k4')]],
        'FULL_OPENCV': [fx, fy, cx, cy, *[float(intrinsics.get(key, 0.0)) for key in ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')]],
        'FOV': [fx, fy, cx, cy, float(intrinsics.get('omega', 0.0))],
        'SIMPLE_RADIAL_FISHEYE': [fx, cx, cy, float(intrinsics.get('k1', 0.0))],
        'RADIAL_FISHEYE': [fx, cx, cy, float(intrinsics.get('k1', 0.0)), float(intrinsics.get('k2', 0.0))],
        'THIN_PRISM_FISHEYE': [fx, fy, cx, cy, *[float(intrinsics.get(key, 0.0)) for key in
            ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1')]],
    }
    if model not in values:
        raise ValueError(f'Unsupported calibrated COLMAP camera model for camera {camera_id}: {model}')
    if not np.all(np.isfinite(values[model])):
        raise ValueError(f'Camera {camera_id} intrinsics contain non-finite values')
    return model, width, height, values[model]


def _valid_pose_window(dataset_dir, name, fps, dt_sync, slam_duration, offset=0.0):
    try:
        video_time = frame_time(dataset_dir, name, fps)
    except (KeyError, OSError, ValueError):
        return False
    query = video_time - float(dt_sync) - float(offset)
    return bool(np.isfinite(query) and 0.0 <= query <= slam_duration)


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        try:
            target.symlink_to(source)
        except OSError:
            shutil.copy2(source, target)


def _auxiliary_camera_model_matches(camera, sparse_dir):
    from raven_app.third_camera import _COLMAP_CAMERA_MODEL_NAMES, _read_colmap_cameras
    selected = str(getattr(camera, 'camera_model', 'PINHOLE')).upper()
    expected = {
        'PINHOLE': 'PINHOLE', 'OPENCV': 'OPENCV',
        'OPENCV_FISHEYE': 'OPENCV_FISHEYE',
        'THIN_PRISM_FISHEYE': 'THIN_PRISM_FISHEYE',
    }.get(selected)
    if expected is None:
        return False
    images_bin = Path(sparse_dir) / 'images.bin'
    cameras_bin = Path(sparse_dir) / 'cameras.bin'
    if not images_bin.is_file() or not cameras_bin.is_file():
        return False
    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images
    prefix = f"{getattr(camera, 'camera_name', 'cam2')}/"
    records = [item for item in load_colmap_images(images_bin) if item['name'].replace('\\', '/').startswith(prefix)]
    if not records:
        return True
    cameras = _read_colmap_cameras(cameras_bin)
    names = _COLMAP_CAMERA_MODEL_NAMES
    return all(names.get(cameras[item['cam_id']]['model_id']) == expected for item in records)


def _clear_colmap_image_observations(sparse_dir):
    """Keep camera poses while clearing feature links after replacing SfM points by LiDAR seed points."""
    path = Path(sparse_dir) / 'images.txt'
    if not path.is_file():
        return
    rows = path.read_text(encoding='utf-8').splitlines()
    output = []
    index = 0
    while index < len(rows):
        line = rows[index]
        output.append(line)
        if line.strip() and not line.lstrip().startswith('#'):
            if index + 1 >= len(rows):
                raise ValueError('COLMAP images.txt is missing a POINTS2D row')
            points = rows[index + 1].split()
            if len(points) % 3:
                raise ValueError(f'Invalid COLMAP POINTS2D row after: {line}')
            output.append(' '.join(f'{points[i]} {points[i+1]} -1' for i in range(0, len(points), 3)))
            index += 2
        else:
            index += 1
    path.write_text('\n'.join(output) + '\n', encoding='utf-8')


UPRIGHT_FILE = 'upright_rotation.json'
# Parameter indices of (cx, cy) and of the odd distortion terms (tangential, thin prism), whose sign
# flips when the image turns 180 degrees; radial terms are even and stay.
_ROTATE_180_PARAMS = {
    'SIMPLE_PINHOLE': ((1, 2), ()), 'SIMPLE_RADIAL': ((1, 2), ()), 'RADIAL': ((1, 2), ()),
    'SIMPLE_RADIAL_FISHEYE': ((1, 2), ()), 'RADIAL_FISHEYE': ((1, 2), ()),
    'PINHOLE': ((2, 3), ()), 'OPENCV_FISHEYE': ((2, 3), ()), 'FOV': ((2, 3), ()),
    'OPENCV': ((2, 3), (6, 7)), 'FULL_OPENCV': ((2, 3), (6, 7)),
    'THIN_PRISM_FISHEYE': ((2, 3), (6, 7, 10, 11)),
}


def _colmap_image_rows(sparse_dir):
    """images.txt as (rows, [(index of the header row, header fields)])."""
    rows = (Path(sparse_dir) / 'images.txt').read_text(encoding='utf-8').splitlines()
    headers, index = [], 0
    while index < len(rows):
        if rows[index].strip() and not rows[index].lstrip().startswith('#'):
            headers.append((index, rows[index].split(maxsplit=9)))
            index += 2
        else:
            index += 1
    return rows, headers


def upside_down_cameras(sparse_dir, threshold=-0.5):
    """COLMAP camera ids whose image up (-y) points down in the world (+z up), by median over images.

    Lenses mounted upside down (the ONE RS, turned 180 degrees about its optical axis against the X4)
    give upside-down frames; a 3DGS viewer and a person checking the dataset both expect them upright.
    """
    _, headers = _colmap_image_rows(sparse_dir)
    ups = {}
    for _, fields in headers:
        qw, qx, qy, qz = (float(v) for v in fields[1:5])
        rotation_cw = Rot.from_quat([qx, qy, qz, qw]).as_matrix()
        ups.setdefault(int(fields[8]), []).append(-rotation_cw[1, 2])
    return sorted(camera_id for camera_id, values in ups.items() if np.median(values) < threshold)


def rotate_colmap_cameras_180(sparse_dir, camera_ids):
    """Turn the model of these cameras 180 degrees about the optical axis, in place (its own inverse).

    Intrinsics: c -> size - c (COLMAP's pixel-corner origin) and the odd distortion terms change sign.
    Poses: camera axes x, y flip, so R_cw -> diag(-1,-1,1) R_cw and t -> diag(-1,-1,1) t.
    Observations: (x, y) -> (W - x, H - y). World points are untouched. Binaries are regenerated.
    """
    sparse_dir = Path(sparse_dir)
    camera_ids = {int(c) for c in camera_ids}
    if not camera_ids:
        return
    sizes, lines = {}, []
    for line in (sparse_dir / 'cameras.txt').read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if line.strip() and not line.lstrip().startswith('#') and int(parts[0]) in camera_ids:
            model, width, height = parts[1], float(parts[2]), float(parts[3])
            if model not in _ROTATE_180_PARAMS:
                raise ValueError(f'Cannot turn a {model} camera upright')
            params = [float(v) for v in parts[4:]]
            (ix, iy), odd = _ROTATE_180_PARAMS[model]
            params[ix], params[iy] = width - params[ix], height - params[iy]
            for i in odd:
                params[i] = -params[i]
            sizes[int(parts[0])] = (width, height)
            line = ' '.join(parts[:4] + [format(v, '.17g') for v in params])
        lines.append(line)
    (sparse_dir / 'cameras.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    flip = np.diag([-1.0, -1.0, 1.0])
    rows, headers = _colmap_image_rows(sparse_dir)
    for index, fields in headers:
        camera_id = int(fields[8])
        if camera_id not in sizes:
            continue
        qw, qx, qy, qz = (float(v) for v in fields[1:5])
        rotation = flip @ Rot.from_quat([qx, qy, qz, qw]).as_matrix()
        translation = flip @ np.array([float(v) for v in fields[5:8]])
        q = Rot.from_matrix(rotation).as_quat()
        rows[index] = ' '.join([fields[0], *(format(v, '.17g') for v in (q[3], q[0], q[1], q[2])),
                                *(format(v, '.17g') for v in translation), fields[8], fields[9]])
        width, height = sizes[camera_id]
        tokens = rows[index + 1].split() if index + 1 < len(rows) else []
        for k in range(0, len(tokens) - 2, 3):
            tokens[k] = format(width - float(tokens[k]), '.17g')
            tokens[k + 1] = format(height - float(tokens[k + 1]), '.17g')
        if index + 1 < len(rows):
            rows[index + 1] = ' '.join(tokens)
    (sparse_dir / 'images.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    _sync_colmap_text_binary(sparse_dir)


def _rotate_file_180(path, quality=97):
    """Rewrite an image turned 180 degrees as a new file (the old one may be a hard link to the dataset)."""
    path = Path(path)
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in ('.jpg', '.jpeg') else []
    ok, data = cv2.imencode(path.suffix, cv2.rotate(image, cv2.ROTATE_180), params)
    if not ok:
        raise ValueError(f'Cannot write {path}')
    path.unlink()
    data.tofile(str(path))


def make_colmap_export_upright(colmap_dir):
    """Turn upside-down lenses of a 3DGS export upright: images, masks, intrinsics and poses together.

    Records what was turned in upright_rotation.json, so tools that compare the export with the raw
    frames (the pose adjustment against the SfM tracks) can turn it back first. Returns camera names.
    """
    from concurrent.futures import ThreadPoolExecutor
    colmap_dir = Path(colmap_dir)
    sparse_dir = colmap_dir / 'sparse' / '0'
    if (colmap_dir / UPRIGHT_FILE).is_file() or not (sparse_dir / 'images.txt').is_file():
        return []
    camera_ids = upside_down_cameras(sparse_dir)
    if not camera_ids:
        return []
    _, headers = _colmap_image_rows(sparse_dir)
    names = [fields[9] for _, fields in headers if int(fields[8]) in camera_ids]
    files = [colmap_dir / 'images' / name for name in names]
    files += [mask for name in names if (mask := colmap_dir / 'masks' / f'{name}.png').is_file()]
    rotate_colmap_cameras_180(sparse_dir, camera_ids)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        list(pool.map(_rotate_file_180, [f for f in files if f.is_file()]))
    lenses = sorted({name.replace('\\', '/').split('/', 1)[0] for name in names})
    (colmap_dir / UPRIGHT_FILE).write_text(json.dumps({
        'schema': 1, 'rotation_deg': 180, 'camera_ids': camera_ids, 'cameras': lenses,
        'note': 'Images, masks, intrinsics and poses of these cameras are turned 180 degrees '
                'from the raw frames; the dataset images/ keep the raw orientation.',
    }, indent=2) + '\n', encoding='utf-8')
    print(f"  [+] Turned {', '.join(lenses)} upright (mounted upside down): "
          f"{len(names)} images and their masks, intrinsics and poses")
    return lenses


def _upright_camera_ids(colmap_dir):
    path = Path(colmap_dir) / UPRIGHT_FILE
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding='utf-8')).get('camera_ids', [])


def read_export_report(colmap_dir) -> Dict[str, Any]:
    """The report of a 3DGS export; empty when it has none."""
    try:
        return dict(json.loads((Path(colmap_dir) / 'colmap_export_report.json').read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        return {}


def refine_colmap_3dgs_poses(colmap_dir: Path, tracks_dir: Path, update_export_report: bool = False,
                             **settings) -> Dict[str, Any]:
    """Bundle-adjust the direct rig poses of a 3DGS export against SfM feature tracks.

    The LiDAR pose prior keeps the metric frame; images.txt/.bin are rewritten only when
    the adjustment is accepted, and the direct poses are kept in images_direct.txt.
    """
    from raven_app.pose_ba import refine_poses, write_report
    colmap_dir = Path(colmap_dir)
    if read_export_report(colmap_dir).get('pose_source') == 'aligned':
        return {'status': 'skipped', 'reason': 'the photo alignment of this export already adjusted its poses'}
    sparse_dir = colmap_dir / 'sparse' / '0'
    upright = _upright_camera_ids(colmap_dir)
    # The SfM tracks are in raw frame pixels, and images_direct.txt holds raw poses.
    rotate_colmap_cameras_180(sparse_dir, upright)
    backup = colmap_dir / 'images_direct.txt'
    if backup.is_file():
        # A rerun starts again from the direct poses, never from an earlier adjustment.
        direct = {line.split()[9]: line for line in backup.read_text(encoding='utf-8').splitlines()
                  if len(line.split()) == 10 and not line.startswith('#')}
        lines = (sparse_dir / 'images.txt').read_text(encoding='utf-8').splitlines()
        lines = [direct.get(line.split()[9], line) if len(line.split()) == 10 and not line.startswith('#')
                 else line for line in lines]
        (sparse_dir / 'images.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f"  [*] Bundle-adjusting direct poses against the SfM tracks in {tracks_dir}...")
    try:
        report = refine_poses(sparse_dir, tracks_dir, backup_path=colmap_dir / 'images_direct.txt',
                              **settings)
    except Exception as error:
        report = {'status': 'failed', 'reason': str(error)}
        print(f"  [!] Pose adjustment failed, keeping the direct poses: {error}")
    if report['status'] == 'skipped':
        print(f"  [*] Pose adjustment skipped: {report.get('reason')}")
    write_report(colmap_dir / 'pose_ba_report.json', report)
    rotate_colmap_cameras_180(sparse_dir, upright)
    if report['status'] == 'accepted' or upright:
        _sync_colmap_text_binary(sparse_dir)
        for name in ('images.txt', 'images.bin'):
            # setup_sparse_compatibility's sparse/ copies, when the filesystem refused a hard link
            mirror = sparse_dir.parent / name
            if mirror.is_file() and not os.path.samefile(mirror, sparse_dir / name):
                shutil.copy2(sparse_dir / name, mirror)
    export_report = colmap_dir / 'colmap_export_report.json'
    if update_export_report and export_report.is_file():
        data = json.loads(export_report.read_text(encoding='utf-8'))
        if report['status'] == 'accepted':
            data['pose_source'] = 'ba'
        data['pose_adjustment'] = {key: report.get(key) for key in
                                   ('status', 'reason', 'before', 'after', 'pose_shift_cm',
                                    'pose_rotation_deg') if key in report}
        export_report.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def _import_slam_dir(source: Path, output_dir: Path):
    """Bring an existing SLAM output (pcd/all_raw_points.pcd + result/*.txt) into the dataset as
    slam_imported_<key>, by hard links where the volume allows (no 1 GB copy). Returns (dir, pcd, trajectory)."""
    source = Path(source).resolve()
    pcd = source / 'pcd' / 'all_raw_points.pcd'
    trajectories = sorted((source / 'result').glob('*.txt'))
    if not pcd.is_file() or not trajectories:
        raise FileNotFoundError(f'{source} is not a SLAM output: pcd/all_raw_points.pcd and result/*.txt are required')
    stat = pcd.stat()
    key = hashlib.sha256(f'{source}|{stat.st_size}|{stat.st_mtime_ns}'.encode()).hexdigest()[:12]
    target = Path(output_dir) / f'slam_imported_{key}'
    for path in source.rglob('*'):
        if path.is_file():
            dest = target / path.relative_to(source)
            if dest.is_file() and dest.stat().st_size == path.stat().st_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, dest)
            except OSError:
                shutil.copy2(path, dest)
    (target / 'imported_from.json').write_text(json.dumps({'source': str(source)}, indent=2), encoding='utf-8')
    return target, target / 'pcd' / 'all_raw_points.pcd', target / 'result' / trajectories[0].name


def _replace_dir(source, target, attempts=8, first_delay_s=0.5):
    """os.replace for a directory, retried: Windows refuses to rename a folder while any file inside is
    open, and antivirus or the indexer opens freshly written files for a few seconds (a 30 M point seed)."""
    delay = first_delay_s
    for attempt in range(attempts):
        try:
            return os.replace(source, target)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 8.0)


def export_colmap_3dgs(dataset_dir: Path, calib_path: Path, fps: float = 2.0, dt_sync: float = 0.0,
                       max_points: Optional[int] = None, masks_dir: Optional[Path] = None,
                       third_camera: Optional[Any] = None, seed_percent: float = 100.0,
                       pose_source: str = 'auto', export_path: Optional[Path] = None, aligned=None,
                       include_images: Optional[Any] = None, selection_report: Optional[dict] = None) -> Path:
    """Build a clean COLMAP export, preserving any prior export as a recoverable backup.

    `aligned` (photo_alignment.AlignedPhotos) replaces the photos, poses and lenses of a 'ba' export.
    """
    dataset_dir = Path(dataset_dir)
    target_dir = Path(export_path) if export_path is not None else dataset_dir / 'colmap_3dgs'
    if export_path is not None and target_dir.exists():
        raise FileExistsError(f'COLMAP export directory already exists: {target_dir}')
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f'.{target_dir.name}.stage-', dir=str(target_dir.parent)))
    try:
        _build_colmap_3dgs_dataset(
            dataset_dir, calib_path, fps, dt_sync, max_points, masks_dir, third_camera,
            seed_percent, pose_source, stage_dir, aligned, include_images, selection_report,
        )
        backup_dir = None
        if target_dir.exists():
            stamp = time.strftime('%Y%m%d_%H%M%S')
            backup_dir = target_dir.with_name(f'{target_dir.name}.previous-{stamp}')
            suffix = 1
            while backup_dir.exists():
                backup_dir = target_dir.with_name(f'{target_dir.name}.previous-{stamp}-{suffix}')
                suffix += 1
            _replace_dir(target_dir, backup_dir)
        try:
            _replace_dir(stage_dir, target_dir)
            # Preserve previously built OpenMVS dense outputs if present and remove the transient backup
            if backup_dir is not None and (backup_dir / 'dense_openmvs').is_dir() and not (target_dir / 'dense_openmvs').exists():
                try:
                    os.replace(backup_dir / 'dense_openmvs', target_dir / 'dense_openmvs')
                except OSError:
                    shutil.copytree(backup_dir / 'dense_openmvs', target_dir / 'dense_openmvs', dirs_exist_ok=True)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                os.replace(backup_dir, target_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        _postprocess_3dgs_dataset(target_dir, dataset_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    print(f"[+] COLMAP 3DGS dataset generation complete: {target_dir}")
    return target_dir


def timelapse_alignment_dt(dataset_dir, alignment=None):
    """Return the clock offset calibrated for timelapse frames, or None.

    Timelapse frame timestamps run on the camera capture clock, not the video
    clock the gyro offset is measured on, so their offset to the SLAM clock is
    solved by the timelapse calibration. It applies only when the alignment is
    accepted, current, and the frames manifest is still a timelapse one.
    """
    dataset_dir = Path(dataset_dir)
    try:
        if alignment is None:
            alignment = json.loads((dataset_dir / 'colmap_to_lidar_alignment.json').read_text(encoding='utf-8'))
        manifest = json.loads((dataset_dir / 'images' / 'frames.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    from raven_app.timelapse_calibration import VERSION as TIMELAPSE_VERSION
    if (manifest.get('time_source') != 'insv_timelapse'
            or alignment.get('frame_time_source') != 'insv_timelapse'
            or alignment.get('quality_status') != 'accepted'
            or alignment.get('valid') is False
            or alignment.get('timelapse_calibration_version') != TIMELAPSE_VERSION):
        return None
    try:
        dt = float(alignment['dt_sync_seconds'])
    except (KeyError, TypeError, ValueError):
        return None
    return dt if np.isfinite(dt) else None


def _build_colmap_3dgs_dataset(dataset_dir, calib_path, fps, dt_sync, max_points,
                              masks_dir, third_camera, seed_percent, pose_source, out_dir, aligned=None,
                              include_images=None, selection_report=None):
    """Generate a complete COLMAP dataset configured for 3D Gaussian Splatting (3DGS) training.

    Transforms camera poses into the LiDAR metric coordinate frame and seeds the model with
    the true metric LiDAR point cloud (points3D.ply, points3D.bin, points3D.txt).
    Defaults to 100% of the metric LiDAR cloud; seed_percent budgets the exported seed.
    If SfM tie-points exist from reconstruction, they are preserved separately in points3D_sfm_sparse.*.
    """
    from raven_app.seed_export import validate_seed_percent
    seed_percent = validate_seed_percent(seed_percent)
    dataset_dir = Path(dataset_dir)
    out_dir = Path(out_dir)
    pose_source = str(pose_source).strip().lower()
    if pose_source not in ('auto', 'direct', 'sfm', 'ba'):
        raise ValueError("pose_source must be 'auto', 'direct', 'sfm', or 'ba'")
    images_out = out_dir / "images"
    sparse_out = out_dir / "sparse" / "0"
    images_out.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)
    print(f"\n[*] Generating COLMAP Dataset for 3DGS Training under: {out_dir}")

    third_cameras = (third_camera if isinstance(third_camera, (list, tuple))
                     else [third_camera] if third_camera else [])
    camera_cfg_by_name = {
        str(getattr(camera, 'camera_name', 'cam2')): camera for camera in third_cameras
        if getattr(camera, 'enabled', True)
    }

    sfm_sparse = dataset_dir / "sparse" / "0"
    if not (sfm_sparse / "points3D.bin").is_file():
        alt = dataset_dir / "spirula_out" / "workspace" / "sparse" / "0"
        if (alt / "points3D.bin").is_file():
            sfm_sparse = alt
    align_json = dataset_dir / "colmap_to_lidar_alignment.json"
    align_valid = False
    if align_json.is_file():
        try:
            al_check = json.loads(align_json.read_text(encoding='utf-8'))
            if al_check.get("quality_status") in (None, "accepted") and al_check.get("valid") is not False:
                align_valid = True
        except Exception:
            pass
    has_sfm = (sfm_sparse / 'points3D.bin').is_file() and align_valid
    if pose_source == 'auto':
        pose_source = 'sfm' if has_sfm else 'direct'
    if pose_source == 'sfm':
        if not has_sfm:
            print("[QUALITY GATE] SfM alignment is missing or rejected. Falling back to direct trajectory for 3DGS.")
            pose_source = 'direct'
        else:
            alignment = json.loads(align_json.read_text(encoding='utf-8'))
            if alignment.get('quality_status') == 'rejected' or alignment.get('valid') is False:
                print("[QUALITY GATE] SfM alignment is REJECTED. Falling back to direct trajectory for 3DGS.")
                pose_source = 'direct'

    from scripts.pipeline_auto_calibrator_and_colorizer import get_slam_trajectory_path
    trj_path = get_slam_trajectory_path(dataset_dir)
    if not trj_path.is_file():
        raise FileNotFoundError(f'SLAM trajectory not found: {trj_path}')
    trajectory = np.loadtxt(trj_path, ndmin=2)
    if (trajectory.ndim != 2 or trajectory.shape[1] < 8 or len(trajectory) < 2
            or not np.all(np.isfinite(trajectory[:, :8]))
            or np.any(np.diff(trajectory[:, 0]) <= 0)):
        raise ValueError(f'Malformed SLAM trajectory: {trj_path}')
    t_slam = trajectory[:, 0]
    pos_slam = trajectory[:, 1:4]
    rot_slam = Rot.from_quat(trajectory[:, 4:8])
    from scipy.spatial.transform import Slerp
    slerp = Slerp(t_slam, rot_slam)
    slam_duration = float(t_slam[-1] - t_slam[0])

    direct_calib = None
    alignment = None
    pose_adjustment = None
    sync_for_export = float(dt_sync)
    source_image_records = []
    allowed_names = set()
    selected_images = []
    auxiliary_decisions = {}
    auxiliary_pose_records = {}
    if pose_source in ('direct', 'ba'):
        timelapse_dt = timelapse_alignment_dt(dataset_dir)
        if timelapse_dt is not None and abs(timelapse_dt - sync_for_export) > 1e-6:
            print(f"[*] Timelapse frames: using the calibrated capture-clock offset "
                  f"Δt = {timelapse_dt:.4f}s (requested {sync_for_export:.4f}s)")
            sync_for_export = timelapse_dt
    if pose_source == 'sfm':
        alignment = json.loads(align_json.read_text(encoding='utf-8'))
        if alignment.get('quality_status') not in (None, 'accepted'):
            raise ValueError(f"SfM alignment is not accepted: {alignment.get('quality_status')}")
        sync_for_export = float(alignment.get('dt_sync_seconds', dt_sync))
        scale = float(alignment.get('scale', 0.0))
        rotation = np.asarray(alignment.get('R'), dtype=np.float64)
        translation = np.asarray(alignment.get('t'), dtype=np.float64)
        if (not np.isfinite(sync_for_export) or not np.isfinite(scale) or scale <= 0
                or rotation.shape != (3, 3) or translation.shape != (3,)
                or not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                or np.linalg.det(rotation) <= 0):
            raise ValueError('SfM alignment contains invalid scale, rotation, translation, or time offset')
        if alignment.get('frame_time_source') == 'insv_timelapse':
            from raven_app.timelapse_calibration import VERSION as TIMELAPSE_VERSION
            if (alignment.get('quality_status') != 'accepted'
                    or alignment.get('timelapse_calibration_version') != TIMELAPSE_VERSION):
                raise ValueError('Timelapse SfM alignment is stale or not accepted')
        from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images
        image_bin = sfm_sparse / 'images.bin'
        if not image_bin.is_file() or not (sfm_sparse / 'cameras.bin').is_file():
            raise FileNotFoundError(f'SfM camera/image model is incomplete: {sfm_sparse}')
        source_image_records = load_colmap_images(image_bin)
        accepted_value = alignment.get('accepted_image_names')
        accepted_names = ({str(name).replace('\\', '/') for name in accepted_value}
                          if isinstance(accepted_value, list) else None)
        rejected_names = {str(name).replace('\\', '/')
                          for name in alignment.get('rejected_image_names', [])}
        for record in source_image_records:
            name = str(record['name']).replace('\\', '/')
            camera_name = name.split('/', 1)[0]
            if camera_name in ('cam0', 'cam1'):
                if ((accepted_names is not None and name not in accepted_names)
                        or (accepted_names is None and name in rejected_names)):
                    continue
                offset = 0.0
            else:
                camera = camera_cfg_by_name.get(camera_name)
                if camera is None:
                    auxiliary_decisions[camera_name] = 'excluded: camera is not enabled'
                    continue
                if not _auxiliary_camera_model_matches(camera, sfm_sparse):
                    auxiliary_decisions[camera_name] = 'excluded: sparse model differs from selected optical model'
                    continue
                if _aux_camera_calibration_ready(camera):
                    auxiliary_decisions[camera_name] = 'accepted: calibrated sparse poses'
                    offset = float(getattr(camera, 'time_offset_s', 0.0))
                    if not _valid_pose_window(
                            dataset_dir, name, fps, sync_for_export, slam_duration, offset):
                        continue
                elif alignment.get('quality_status') == 'accepted':
                    # A registered SfM pose is already in the aligned world frame;
                    # it does not need a fabricated per-camera clock offset.
                    auxiliary_decisions[camera_name] = 'accepted: registered aligned SfM pose'
                    offset = None
                else:
                    auxiliary_decisions[camera_name] = 'excluded: no accepted alignment or rigid calibration'
                    continue
            if camera_name in ('cam0', 'cam1') and not _valid_pose_window(
                    dataset_dir, name, fps, sync_for_export, slam_duration, 0.0):
                continue
            image_path = dataset_dir / 'images' / Path(name)
            if not image_path.is_file():
                continue
            allowed_names.add(name)
            selected_images.append((name, image_path))
        has_primary_images = any(im['name'].startswith(('cam0/', 'cam1/')) for im in source_image_records)
        if has_primary_images:
            if not any(name.startswith(('cam0/', 'cam1/')) for name in allowed_names):
                raise ValueError('No accepted cam0/cam1 SfM poses remain inside the SLAM time window')
        else:
            if not allowed_names:
                raise ValueError('No accepted auxiliary SfM poses remain inside the SLAM time window')
        print(f"  [*] SfM pose filter: {len(allowed_names)} accepted/in-window images; "
              f"{len(source_image_records) - len(allowed_names)} rejected, out-of-window, uncalibrated, or missing")
    else:
        direct_calib = json.loads(Path(calib_path).read_text(encoding='utf-8'))
        manifest_path = dataset_dir / 'images' / 'frames.json'
        is_equirect = False
        if manifest_path.is_file():
            try:
                is_equirect = json.loads(manifest_path.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
            except Exception:
                pass
        if not is_equirect and direct_calib.get('lens_model') == 'EQUIRECTANGULAR':
            is_equirect = True
        primary_calib_keys = (
            ((1, 'cam0_front_intrinsics'),)
            if is_equirect and 'cam1_rear_intrinsics' not in direct_calib
            else ((1, 'cam0_front_intrinsics'), (2, 'cam1_rear_intrinsics'))
        )
        for camera_id, camera_key in primary_calib_keys:
            intr = direct_calib.get(camera_key, direct_calib.get(f'cam{camera_id - 1}', {}))
            _colmap_model_parameters(intr, direct_calib.get('lens_model'), camera_id)
            _validate_rigid_transform(
                direct_calib[f'T_lidar_to_cam{camera_id - 1}_rigid_4x4'],
                f'LiDAR-to-cam{camera_id - 1} calibration',
            )
        primary_camera_names = ('cam0',) if is_equirect else ('cam0', 'cam1')
        for camera_name in primary_camera_names:
            source_dir = dataset_dir / 'images' / camera_name
            for image_path in sorted(source_dir.glob('*.jpg')) if source_dir.is_dir() else []:
                name = f'{camera_name}/{image_path.name}'
                if _valid_pose_window(dataset_dir, name, fps, sync_for_export, slam_duration):
                    allowed_names.add(name)
                    selected_images.append((name, image_path))
        for camera_name, camera in camera_cfg_by_name.items():
            if not _aux_camera_calibration_ready(camera):
                from raven_app.auxiliary_pose_support import load_camera_pose_support
                support = load_camera_pose_support(
                    dataset_dir, camera_name,
                    camera_model=getattr(camera, 'camera_model', None),
                    intrinsics=getattr(camera, 'intrinsics', None),
                    trajectory_path=trj_path)
                if support is None:
                    auxiliary_decisions[camera_name] = 'excluded: no rigid calibration or fresh registered SfM poses'
                    print(f'  [!] Skipping {camera_name}: no rigid calibration or fresh registered SfM poses')
                    continue
                try:
                    _colmap_model_parameters(
                        support['intrinsics'], support['camera_model'], 3)
                except (KeyError, TypeError, ValueError) as exc:
                    auxiliary_decisions[camera_name] = f'excluded: invalid SfM optical model ({exc})'
                    print(f'  [!] Skipping {camera_name}: invalid SfM optical model ({exc})')
                    continue
                auxiliary_pose_records[camera_name] = support
                auxiliary_decisions[camera_name] = (
                    f'accepted: {len(support["poses"])} registered sample SfM poses')
                for pose in support['poses']:
                    name = pose['name']
                    image_path = Path(pose['image_path'])
                    if name not in allowed_names and image_path.is_file():
                        allowed_names.add(name)
                        selected_images.append((name, image_path))
                print(f'  [+] Including {len(support["poses"])} exact registered SfM poses for {camera_name}')
                continue
            try:
                _validate_rigid_transform(
                    getattr(camera, 'T_lidar_to_cam2_rigid_4x4', None),
                    f'LiDAR-to-{camera_name} calibration',
                )
                _colmap_model_parameters(
                    getattr(camera, 'intrinsics', {}) or {},
                    getattr(camera, 'camera_model', 'PINHOLE'), 3,
                )
                if str(getattr(camera, 'camera_model', 'PINHOLE')).upper() not in (
                        'PINHOLE', 'OPENCV', 'OPENCV_FISHEYE', 'THIN_PRISM_FISHEYE'):
                    raise ValueError(f'Unsupported selected COLMAP model for {camera_name}')
            except ValueError as exc:
                auxiliary_decisions[camera_name] = f'excluded: {exc}'
                print(f'  [!] Skipping {camera_name}: {exc}')
                continue
            auxiliary_decisions[camera_name] = 'accepted: SLAM synthesis'
            source_dir = dataset_dir / 'images' / camera_name
            for image_path in sorted(source_dir.glob('*.jpg')) if source_dir.is_dir() else []:
                name = f'{camera_name}/{image_path.name}'
                if _valid_pose_window(dataset_dir, name, fps, sync_for_export, slam_duration,
                                      float(getattr(camera, 'time_offset_s', 0.0))):
                    allowed_names.add(name)
                    selected_images.append((name, image_path))
        has_primary = any((dataset_dir / 'images' / c).is_dir() for c in primary_camera_names)
        if has_primary:
            if not any(name.startswith(('cam0/', 'cam1/')) for name in allowed_names):
                raise ValueError('No cam0/cam1 images overlap the SLAM trajectory time window')
        else:
            if not allowed_names:
                raise ValueError('No auxiliary images overlap the SLAM trajectory time window')

    # Motion-blurred rig frames teach a splat model blur; their sharper neighbours cover the same view.
    from raven_app.frame_quality import blurred_frames
    blurred = blurred_frames(dataset_dir, names=[n for n, _ in selected_images if n.startswith(('cam0/', 'cam1/'))])
    if blurred:
        selected_images = [(n, p) for n, p in selected_images if n not in blurred]
        allowed_names -= blurred
        print(f"  [*] Left out {len(blurred)} motion-blurred image(s) (sharpness < half of their neighbours')")

    include_set = None
    if include_images is not None:
        from raven_app.camera_selector import normalize_image_name
        include_set = {normalize_image_name(n) for n in include_images}
        before_count = len(selected_images)
        selected_images = [(n, p) for n, p in selected_images if normalize_image_name(n) in include_set]
        allowed_names = {n for n, _ in selected_images}
        if not selected_images:
            raise ValueError("Image coverage selection left 0 images for COLMAP/3DGS export")
        print(f"  [*] Image coverage selection: exporting {len(selected_images)} of {before_count} image(s) to COLMAP/3DGS")

    if aligned is not None:
        if pose_source != 'ba':
            aligned = None
        elif (any(n not in aligned.poses for n, _ in selected_images if n.startswith(('cam0/', 'cam1/')))
                or any(not (aligned.images_dir / n).is_file() for n, _ in selected_images)
                or (masks_dir is not None and aligned.masks_dir is None)):
            print('  [!] Photo alignment not used: it does not cover every photo of the export')
            aligned = None
    if aligned is not None:
        selected_images = [(n, aligned.images_dir / n) for n, _ in selected_images]

    camera_files = []
    for name, source in selected_images:
        target = images_out / Path(name)
        _link_or_copy(source, target)
        camera_files.append(source)
    if masks_dir is not None:
        _copy_person_masks(dataset_dir if aligned is None else aligned.images_dir.parent,
                           masks_dir if aligned is None else aligned.masks_dir, out_dir, camera_files)

    poses_ready = False
    if pose_source == 'sfm':
        print("  [*] Transforming Spirula SfM cameras and images into true LiDAR METRIC frame via Sim(3)...")
        from scripts.pipeline_auto_calibrator_and_colorizer import transform_colmap_to_metric
        transform_colmap_to_metric(
            sfm_sparse, sparse_out, alignment['scale'],
            np.asarray(alignment['R'], dtype=np.float64),
            np.asarray(alignment['t'], dtype=np.float64),
            include_images=allowed_names,
        )
        poses_ready = True

    if not poses_ready:
        print("  [*] Using requested direct pose source: SLAM trajectory + calibrated rig")
        calib = direct_calib or (json.loads(Path(calib_path).read_text(encoding='utf-8')) if calib_path and Path(calib_path).is_file() else {})
        manifest_path = dataset_dir / 'images' / 'frames.json'
        is_equirect = False
        if manifest_path.is_file():
            try:
                is_equirect = json.loads(manifest_path.read_text(encoding='utf-8')).get('video_mode') == 'equirectangular'
            except Exception:
                pass
        if not is_equirect and calib.get('lens_model') == 'EQUIRECTANGULAR':
            is_equirect = True

        c0 = calib.get("cam0_front_intrinsics", calib.get("cam0", {}))
        T_LC0 = _validate_rigid_transform(calib["T_lidar_to_cam0_rigid_4x4"], 'LiDAR-to-cam0 calibration')
        R_LC0, t_LC0 = T_LC0[:3, :3], T_LC0[:3, 3]

        if is_equirect and "cam1_rear_intrinsics" not in calib and "T_lidar_to_cam1_rigid_4x4" not in calib:
            primary_cams_to_write = ((1, c0),)
            primary_rig_poses = ((1, 'cam0', R_LC0, t_LC0),)
        else:
            c1 = calib.get("cam1_rear_intrinsics", calib.get("cam1", {}))
            T_LC1 = _validate_rigid_transform(calib.get("T_lidar_to_cam1_rigid_4x4", calib["T_lidar_to_cam0_rigid_4x4"]), 'LiDAR-to-cam1 calibration')
            R_LC1, t_LC1 = T_LC1[:3, :3], T_LC1[:3, 3]
            primary_cams_to_write = ((1, c0), (2, c1))
            primary_rig_poses = ((1, 'cam0', R_LC0, t_LC0), (2, 'cam1', R_LC1, t_LC1))

        cameras_txt = sparse_out / "cameras.txt"
        with open(cameras_txt, "w", encoding="utf-8") as f:
            f.write("# Camera list with one line of data per camera:\n")
            f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            for camera_id, intrinsics in primary_cams_to_write:
                if aligned is not None and f'cam{camera_id - 1}' in aligned.cameras:
                    model, width, height, params = aligned.cameras[f'cam{camera_id - 1}']
                else:
                    model, width, height, params = _colmap_model_parameters(
                        intrinsics, calib.get('lens_model'), camera_id)
                f.write(f"{camera_id} {model} {width} {height} "
                        f"{' '.join(format(value, '.17g') for value in params)}\n")
        print("  [+] Written cameras.txt")
        images_txt = sparse_out / "images.txt"
        with open(images_txt, "w", encoding="utf-8") as f:
            f.write("# Image list with two lines of data per image:\n")
            f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
            image_id = 1
            for camera_id, camera_name, rotation_lc, translation_lc in primary_rig_poses:
                for name, image_path in selected_images:
                    if not name.startswith(f'{camera_name}/'):
                        continue
                    video_time = frame_time(dataset_dir, name, fps)
                    t_query = t_slam[0] + (video_time - sync_for_export)
                    if not (t_slam[0] <= t_query <= t_slam[-1]):
                        continue
                    index = int(np.clip(np.searchsorted(t_slam, t_query), 1, len(t_slam) - 1))
                    weight = (t_query - t_slam[index - 1]) / (t_slam[index] - t_slam[index - 1])
                    p_lidar = (1.0 - weight) * pos_slam[index - 1] + weight * pos_slam[index]
                    R_lidar = slerp(t_query).as_matrix()
                    p_cam = p_lidar + R_lidar @ translation_lc
                    R_world_cam = R_lidar @ rotation_lc
                    R_cw = R_world_cam.T
                    if aligned is not None:
                        R_cw, p_cam = aligned.poses[name]
                    t_cw = -R_cw @ p_cam
                    q_cw = Rot.from_matrix(R_cw).as_quat()
                    f.write(
                        f"{image_id} {q_cw[3]:.17g} {q_cw[0]:.17g} {q_cw[1]:.17g} {q_cw[2]:.17g} "
                        f"{t_cw[0]:.17g} {t_cw[1]:.17g} {t_cw[2]:.17g} {camera_id} {name}\n\n"
                    )
                    image_id += 1
        print(f"  [+] Written {'direct' if aligned is None else 'aligned'} images.txt with {image_id - 1} camera poses")
        if pose_source == 'ba' and aligned is None:
            pose_adjustment = refine_colmap_3dgs_poses(out_dir, sfm_sparse)

    # Seed 3DGS point cloud exclusively with true metric LiDAR points (full raw points)
    lidar_xyz, lidar_rgb = load_lidar_seed_points(
        dataset_dir, max_points=max_points, seed_percent=seed_percent,
        preferred_method='direct' if pose_source == 'ba' else pose_source)
    if lidar_xyz is not None and len(lidar_xyz) > 0:
        # If previous SfM points existed from reconstruction, preserve them as points3D_sfm_sparse
        if (sparse_out / "points3D.bin").is_file() and not (sparse_out / "points3D_sfm_sparse.bin").is_file():
            try:
                shutil.copy2(sparse_out / "points3D.bin", sparse_out / "points3D_sfm_sparse.bin")
                if (sparse_out / "points3D.ply").is_file():
                    shutil.copy2(sparse_out / "points3D.ply", sparse_out / "points3D_sfm_sparse.ply")
                if (sparse_out / "points3D.txt").is_file():
                    shutil.copy2(sparse_out / "points3D.txt", sparse_out / "points3D_sfm_sparse.txt")
            except Exception:
                pass

        method_tag = "Reconstruction-Based" if poses_ready else "Trajectory-Based"
        print(f"  [*] [{method_tag} 3DGS] Writing {seed_percent:g}% metric LiDAR seed "
              f"({len(lidar_xyz):,} points) to points3D.ply, points3D.bin, points3D.txt...")
        write_colmap_points3d(sparse_out, lidar_xyz, lidar_rgb)
        _clear_colmap_image_observations(sparse_out)
        print(f"  [+] LiDAR 3DGS seed successfully written to: {sparse_out / 'points3D.ply'}")
    else:
        print("  [*] Using existing sparse points3D as 3DGS seed (no LiDAR cloud available).")

    if pose_source in ('direct', 'ba') and third_cameras:
        from raven_app.third_camera import synthesize_third_camera_poses, inject_third_camera_into_colmap
        for camera_index, camera in enumerate(third_cameras, start=3):
            if not _aux_camera_calibration_ready(camera):
                support = auxiliary_pose_records.get(camera.camera_name)
                if support is None:
                    print(f"  [!] Skipping {camera.camera_name}: no rigid or registered SfM poses")
                    continue
                poses = []
                for item in support['poses']:
                    rotation_cw = np.asarray(item['R_cw'], dtype=np.float64)
                    center = np.asarray(item['C'], dtype=np.float64)
                    translation_cw = -rotation_cw @ center
                    quaternion = Rot.from_matrix(rotation_cw).as_quat()
                    poses.append({
                        'name': item['name'], 'R_cw': rotation_cw,
                        't_cw': translation_cw, 'q_cw': quaternion,
                        'C': center, 'camera_id': camera_index,
                    })
                if include_set is not None:
                    from raven_app.camera_selector import normalize_image_name
                    poses = [p for p in poses if normalize_image_name(p['name']) in include_set]
                if poses:
                    inject_third_camera_into_colmap(
                        sparse_out, camera, poses, camera_id=camera_index)
                    print(f"  [+] Injected {len(poses)} registered sample SfM poses "
                          f"({camera.camera_name}) into 3DGS COLMAP dataset")
                continue
            try:
                poses = synthesize_third_camera_poses(
                    dataset_dir, camera, fps=fps, dt_sync=sync_for_export)
                if include_set is not None:
                    from raven_app.camera_selector import normalize_image_name
                    poses = [p for p in poses if normalize_image_name(p['name']) in include_set]
                if poses:
                    inject_third_camera_into_colmap(
                        sparse_out, camera, poses, camera_id=camera_index)
                    print(f"  [+] Injected {len(poses)} poses ({camera.camera_name}) into 3DGS COLMAP dataset")
            except Exception as e:
                print(f"  [!] Warning: Failed to inject {camera.camera_name} poses: {e}")

    aux_alignment_report = None
    if third_cameras and lidar_xyz is not None and len(lidar_xyz) > 1000 and (sfm_sparse / 'images.bin').is_file():
        try:
            from raven_app.openmvs_dense import read_colmap_text
            from raven_app.photo_refine import refine_auxiliary_cameras
            cams_cur, imgs_cur = read_colmap_text(sparse_out)
            new_imgs, aux_alignment_report = refine_auxiliary_cameras(
                cams_cur, imgs_cur, run_dir=dataset_dir, lidar_xyz=lidar_xyz)
            if aux_alignment_report.get('status') == 'accepted':
                by_name = {n: (cid, R, C) for n, cid, R, C in new_imgs}
                existing_rows = [l.rstrip('\r\n') for l in (sparse_out / 'images.txt').read_text(encoding='utf-8').splitlines()]
                out_lines = []
                idx_line = 0
                while idx_line < len(existing_rows):
                    row = existing_rows[idx_line]
                    stripped = row.strip()
                    if not stripped or stripped.startswith('#'):
                        out_lines.append(row)
                        idx_line += 1
                        continue
                    parts = stripped.split(maxsplit=9)
                    if len(parts) == 10 and parts[9] in by_name:
                        cid, R_cw, C_w = by_name[parts[9]]
                        t_cw = -R_cw @ C_w
                        q_cw = Rot.from_matrix(R_cw).as_quat()
                        out_lines.append(
                            f"{parts[0]} {q_cw[3]:.17g} {q_cw[0]:.17g} {q_cw[1]:.17g} {q_cw[2]:.17g} "
                            f"{t_cw[0]:.17g} {t_cw[1]:.17g} {t_cw[2]:.17g} {cid} {parts[9]}"
                        )
                    else:
                        out_lines.append(row)
                    if idx_line + 1 < len(existing_rows):
                        out_lines.append(existing_rows[idx_line + 1])
                        idx_line += 2
                    else:
                        out_lines.append('')
                        idx_line += 1
                (sparse_out / 'images.txt').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
        except Exception as exc:
            aux_alignment_report = {'status': 'failed', 'reason': str(exc)}
            print(f"  [!] Auxiliary camera alignment warning: {exc}")

    pruned_cams = _prune_unreferenced_colmap_cameras(sparse_out)
    if pruned_cams:
        print(f"  [*] Dropped {pruned_cams} unreferenced camera(s) from cameras.txt")
    _sync_colmap_text_binary(sparse_out)
    upright_lenses = make_colmap_export_upright(out_dir)
    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images
    exported_images = load_colmap_images(sparse_out / 'images.bin')
    counts_by_camera = {}
    for image in exported_images:
        camera_name = image['name'].replace('\\', '/').split('/', 1)[0]
        counts_by_camera[camera_name] = counts_by_camera.get(camera_name, 0) + 1
    effective_pose_source = pose_source if aligned is None else 'aligned'
    if (effective_pose_source == 'ba' and pose_adjustment is not None
            and pose_adjustment.get('status') != 'accepted'):
        effective_pose_source = 'direct'
    report = {
        'pose_source': effective_pose_source,
        'dt_sync_seconds': sync_for_export,
        'slam_duration_seconds': slam_duration,
        'exported_images_by_camera': counts_by_camera,
        'excluded_sfm_images': (len(source_image_records) - len(allowed_names)
                                if pose_source == 'sfm' else 0),
        'auxiliary_cameras': auxiliary_decisions,
        'lidar_seed_percent': seed_percent,
        'upright_rotated_cameras': upright_lenses,
    }
    if aux_alignment_report is not None:
        report['auxiliary_alignment'] = aux_alignment_report
    if aligned is not None:
        report['photo_alignment'] = aligned.report
    if pose_adjustment is not None:
        report['pose_adjustment'] = {key: pose_adjustment.get(key) for key in
                                     ('status', 'reason', 'before', 'after', 'pose_shift_cm',
                                      'pose_rotation_deg')
                                     if key in pose_adjustment}
    if selection_report is not None:
        report['camera_selection'] = selection_report
    (out_dir / 'colmap_export_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _prune_unreferenced_colmap_cameras(sparse_dir: Path) -> int:
    """Drop camera lines from ``cameras.txt`` that no image in ``images.txt`` references."""
    cameras_txt = sparse_dir / 'cameras.txt'
    images_txt = sparse_dir / 'images.txt'
    if not cameras_txt.is_file() or not images_txt.is_file():
        return 0
    used_ids = set()
    for line in images_txt.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        parts = stripped.split(maxsplit=9)
        if len(parts) == 10 and parts[8].isdigit():
            used_ids.add(parts[8])
    if not used_ids:
        return 0
    kept = []
    removed = 0
    for line in cameras_txt.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            kept.append(line)
            continue
        parts = stripped.split(maxsplit=2)
        if parts and parts[0] in used_ids:
            kept.append(line)
        else:
            removed += 1
    if removed:
        cameras_txt.write_text('\n'.join(kept) + '\n', encoding='utf-8')
    return removed


def setup_sparse_compatibility(out_dir: Path):
    """Ensure both colmap_3dgs and colmap_3dgs/sparse work seamlessly in Spirula Studio without duplicating files."""
    sparse_dir = out_dir / "sparse"
    sparse_0 = sparse_dir / "0"
    if sparse_0.is_dir():
        for fname in ("cameras.bin", "cameras.txt", "images.bin", "images.txt", "points3D.bin", "points3D.txt", "points3D.ply"):
            src = sparse_0 / fname
            dst = sparse_dir / fname
            if src.is_file() and not dst.exists():
                try:
                    os.link(src, dst)
                except Exception:
                    try:
                        dst.symlink_to(src)
                    except Exception:
                        pass


def _postprocess_3dgs_dataset(out_dir: Path, dataset_dir: Path):
    """Adds point cloud seed, compatibility links, and instructions to the 3DGS dataset."""

    readme_txt = out_dir / "README_3DGS_DATASET.txt"
    try:
        readme_txt.write_text(
            "================================================================================\n"
            "3D GAUSSIAN SPLATTING (3DGS) DATASET GUIDE\n"
            "================================================================================\n\n"
            "This dataset has been transformed into true metric LiDAR scale and is configured\n"
            "for training 3D Gaussian Splatting models.\n\n"
            "HOW TO LOAD IN SPIRULA STUDIO:\n"
            "1. Open Spirula Studio.\n"
            "2. Click 'Open Dataset' (or 'Change...') and select THIS folder:\n"
            f"   {out_dir}\n"
            "   (Important: Select this folder, NOT the 'sparse' subfolder).\n"
            "3. Choose preset 'General purpose (3dgs)' or '360-camera'.\n"
            "4. Click Train.\n\n"
            "COMPATIBILITY:\n"
            "- Spirula Studio: Native COLMAP dataset.\n"
            "- Nerfstudio / PostShot / LichtFeld Studio: Supported via standard COLMAP models.\n"
            "\nOPTIONAL PERSON MASKS:\n"
            "- When present, masks are under masks/ with the same camera-relative image name plus .png (for example, cam0/frame.jpg.png).\n"
            "- White (255) means keep; black (0) means exclude the person.\n"
            "- Configure your trainer to read these masks explicitly; trainers do not all load them automatically.\n"
            "================================================================================\n",
            encoding="utf-8"
        )
    except Exception:
        pass

    setup_sparse_compatibility(out_dir)


RIG_REFINE_MODES = ('photometric', 'dt', 'none')
DEFAULT_RIG_REFINE = 'photometric'
PHOTOMETRIC_RIG_FILE = 'rig_calibration_photometric.json'


def _bag_camera_factory_calibration(bag_path, image_bag, calib_json, topic):
    """Factory calibration of the scanner's own camera (calib.json next to the bags).

    calib.json and FAST-LIVO2's camera_raven.yaml describe the front camera in its
    portrait orientation (3000x4000, cx 1542, cy 2110) while the bag stores landscape
    4000x3000 frames.  On BSJADE the SfM camera sits -90.5 deg about the optical axis
    from the factory mount and fits cx/cy 1902/1536 (factory, rotated: 1890/1542), so
    the frames are rotated 90 deg counter-clockwise (270 clockwise) before use.
    Returns None when no factory calibration is found.

    The camera's side ('front', 'left' or 'right') comes from the topic name (/camera_left/...);
    a topic without a side is the front camera.  The Raven Max's two built-in cameras are 'left'
    and 'right' in calib.json and are stored the same way (landscape frames, portrait
    calibration).  A side's calibration is never used for another side.
    """
    import yaml
    from raven_app.bag_io import camera_side_from_topic, first_image_size
    from raven_app.cli import resources
    side = camera_side_from_topic(topic) or 'front'
    candidates = [Path(calib_json)] if calib_json else []
    candidates += [Path(bag_path).parent / 'calibration' / 'calib.json', Path(bag_path).parent / 'calib.json']
    data = None
    for candidate in candidates:
        try:
            loaded = json.loads(candidate.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if side in (loaded.get('camera_info') or {}) and side in (loaded.get('out_put') or {}):
            data, source = loaded, candidate
            break
    if data is None:
        return None
    K = data['camera_info'][side]['K']
    coeff = list(data['camera_info'][side].get('coeff') or []) + [0.0] * 4
    model = {}
    for path in (Path(__file__).parent.parent / 'FAST-LIVO2' / 'config' / 'camera_raven.yaml',
                 resources() / 'FAST-LIVO2' / 'config' / 'camera_raven.yaml'):
        if path.is_file():
            model = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
            break
    width, height = int(model.get('cam_width', 3000)), int(model.get('cam_height', 4000))
    frame = first_image_size(image_bag, topic)
    if frame is None or frame == (width, height):
        rotation = 0
    elif frame == (height, width):
        rotation = 270
    else:
        raise ValueError(f'Bag frames are {frame[0]}x{frame[1]} but the factory calibration '
                         f'describes {width}x{height} images')
    # transform_matrix maps LiDAR points into the camera (FAST-LIVO2's Rcl/Pcl), while
    # T_lidar_to_cam*_rigid_4x4 is the camera's pose in the LiDAR frame, so it is
    # inverted.  The vendor rotation is close to 180 deg and nearly symmetric, so the
    # uninverted matrix is only 1.2 deg / 7 cm off and still looks almost aligned.
    T_cam_from_lidar = _validate_rigid_transform(data['out_put'][side]['transform_matrix'],
                                                 f'factory LiDAR-to-camera calibration ({side})')
    status = {'status': 'calibrated', 'source': 'factory_calibration', 'path': str(source), 'side': side}
    return {
        'intrinsics': {'width': float(width), 'height': float(height),
                       'fx': float(K[0]), 'fy': float(K[4]), 'cx': float(K[2]), 'cy': float(K[5]),
                       'k1': float(coeff[0]), 'k2': float(coeff[1]), 'k3': float(coeff[2]), 'k4': float(coeff[3]),
                       'p1': 0.0, 'p2': 0.0},
        'T_lidar_to_cam': [[float(v) for v in row] for row in np.linalg.inv(T_cam_from_lidar)],
        'image_rotation_deg': rotation,
        'side': side,
        'calibration_report': {
            'intrinsics': dict(status), 'extrinsics': dict(status),
            # Bag frames share the LiDAR clock; the offset is set exactly once the SLAM
            # trajectory exists (_apply_bag_camera_clocks).
            'time_offset': {'status': 'unknown', 'source': 'bag_clock', 'applied': False},
            'sample_sfm': {'status': 'skipped', 'reason': 'factory calibration'},
        },
    }


def _apply_bag_camera_clocks(output_dir, cameras, trajectory_path, dt_sync):
    """Set each bag camera's clock offset from its bag timestamps; return the offsets found.

    Frame times count from the bag start and the trajectory from its first pose, so the
    exact offset in the SLAM reference is t_slam[0] - origin; the camera's own offset is
    what remains after the main clock ``dt_sync``.
    """
    from raven_app.bag_io import bag_time_origin
    clocks = {}
    for camera in cameras:
        if getattr(camera, 'source_type', None) != 'bag':
            continue
        t0 = float(np.loadtxt(trajectory_path, ndmin=2, max_rows=1)[0, 0])
        clock = t0 - bag_time_origin(output_dir, camera.camera_name)
        clocks[camera.camera_name] = clock
        camera.time_offset_s = clock - float(dt_sync)
        report = dict(camera.calibration_report or {})
        report['time_offset'] = {'status': 'configured', 'source': 'bag_clock', 'applied': True,
                                 'seconds': camera.time_offset_s, 'slam_reference_seconds': clock}
        camera.calibration_report = report
    return clocks


def _aux_cameras_from_profile(cameras, profile, is_eagle=False):
    """Auxiliary cameras the selected rig profile already calibrates need no sample SfM."""
    from raven_app.profile_manager import resolve_profile
    from raven_app.rig_profile import apply_profile_to_aux_cameras, load_profile
    try:
        path = resolve_profile(profile, is_eagle=is_eagle)
        rig = load_profile(path) if path else None
    except (ValueError, OSError) as exc:
        print(f"[!] Rig profile auxiliary cameras unavailable: {exc}")
        return list(cameras)
    return apply_profile_to_aux_cameras(cameras, rig)


def _refinable_aux_camera(camera):
    """Auxiliary cameras with calibrated intrinsics and a rigid mount can be refined."""
    status = (camera.calibration_report or {}).get('intrinsics', {}).get('status')
    return getattr(camera, 'enabled', True) and status in ('sfm_calibrated', 'calibrated', 'verified')


def _init_matching_frames(output_dir, init_calibration, calib, mismatch_of):
    """The refinement start: ``init_calibration`` unless its intrinsics are for another
    frame size (profile solved at another recording mode); then the resolved per-dataset
    calibration when that one matches the frames."""
    def mismatch(path):
        try:
            return mismatch_of(json.loads(Path(path).read_text(encoding='utf-8')), output_dir)
        except (OSError, ValueError, TypeError):
            return 'unreadable'
    reason = mismatch(init_calibration) if init_calibration else ''
    if not reason:
        return init_calibration
    if calib and Path(calib) != Path(init_calibration) and not mismatch(calib):
        print(f"[!] {Path(init_calibration).name}: {reason}; refining from {Path(calib).name} instead")
        return Path(calib)
    return init_calibration


def _refine_rig_for_colorization(output_dir, calib, dt_sync, run_record, *, mode, init_calibration,
                                 fix_dt, masks_dir, reference_profile, aux_cameras=()):
    """Run the photometric rig/clock refinement; return (calibration, dt, auxiliary cameras).

    The refinement starts from the explicit calibration or the hardware profile (never
    from an earlier per-dataset result) and is written to its own file, so a rejected
    attempt never replaces a usable calibration.  Auxiliary cameras come back updated
    (marked calibrated only when their own held-out check passed); unsupported
    cameras are skipped.
    """
    from raven_app.photometric_rig import calibration_frame_mismatch, refine_rig
    from raven_app.third_camera import ThirdCameraConfig
    aux_cameras = [camera for camera in aux_cameras if _refinable_aux_camera(camera)]
    init_calibration = _init_matching_frames(output_dir, init_calibration, calib, calibration_frame_mismatch)
    print(f"\n[*] Rig refinement ({mode}) from {Path(init_calibration).name}, Δt = {dt_sync:.4f}s"
          + (" (fixed)" if fix_dt else "")
          + (f", auxiliary: {', '.join(c.camera_name for c in aux_cameras)}" if aux_cameras else ""))
    if fix_dt and mode == 'dt' and not aux_cameras:
        run_record['rig_refinement'] = {'status': 'skipped', 'reason': 'manual time offset is final'}
        print("[*] Rig refinement skipped: the manual time offset is final and only dt was requested.")
        return calib, dt_sync, []
    try:
        result = refine_rig(output_dir, init_calibration, dt_sync, masks_dir=masks_dir, mode=mode,
                            fix_dt=fix_dt, reference_profile=reference_profile, aux_cameras=aux_cameras,
                            output=Path(output_dir) / PHOTOMETRIC_RIG_FILE)
    except (ValueError, FileNotFoundError) as exc:
        run_record['rig_refinement'] = {'status': 'skipped', 'reason': str(exc)}
        print(f"[*] Rig refinement skipped: {exc}")
        return calib, dt_sync, []
    report = result.get('photometric_report', {})
    updated = [ThirdCameraConfig.from_dict(data) for data in result.get('auxiliary_cameras', [])]
    run_record['rig_refinement'] = {
        'status': result.get('quality_status'), 'mode': mode, 'reason': result.get('rejection_reason'),
        'dt_sync_seconds': result.get('dt_sync_seconds'), 'holdout': report.get('holdout'),
        'seconds': report.get('seconds'),
        'auxiliary': {camera.camera_name: (camera.calibration_report or {}).get('photometric_refinement')
                      for camera in updated},
    }
    if result.get('quality_status') != 'accepted':
        print(f"[*] Keeping {Path(calib).name} and Δt = {dt_sync:.4f}s")
        return calib, dt_sync, updated
    refined_dt = dt_sync if fix_dt else float(result['dt_sync_seconds'])
    run_record['resolved_dt_sync_seconds'] = refined_dt
    return Path(output_dir) / PHOTOMETRIC_RIG_FILE, refined_dt, updated


def calibration_gate_failures(calib_path: Optional[Path], max_lever_arm_cm: float = 40.0,
                              reference_profile: Optional[Path] = None) -> List[str]:
    """Reasons a calibration file must not be used (empty list = usable)."""
    if not calib_path or not Path(calib_path).is_file():
        return ['file not found']
    try:
        data = json.loads(Path(calib_path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return [f'unreadable ({exc})']
    if data.get('quality_status') == 'rejected' or data.get('valid') is False:
        return [f"marked rejected ({data.get('rejection_reason') or data.get('quality_status')})"]
    from raven_app.rig_gates import load_reference, rig_gate_failures
    return rig_gate_failures(data, load_reference(reference_profile),
                             {'max_lever_arm_cm': max_lever_arm_cm})


def validate_calibration_file(calib_path: Optional[Path], max_lever_arm_cm: float = 40.0,
                              reference_profile: Optional[Path] = None) -> bool:
    """Check that a calibration exists, is not rejected and is physically plausible.

    With ``reference_profile`` the rig must also stay close to that hardware profile
    (lens baseline, angle between lenses, per-lens rotation and position).
    """
    return not calibration_gate_failures(calib_path, max_lever_arm_cm, reference_profile)


def adapt_calibration_to_frames(calib_path: Optional[Path], output_dir: Path) -> Optional[Path]:
    """Ensure ``calib_path`` matches the extracted frame resolution in ``output_dir/images``.

    When a hardware profile (e.g. 3840x3840) is used as fallback for a capture recorded at a
    different resolution (e.g. 2880x2880), writes ``output_dir/rig_profile_adapted.json`` using
    exact SfM-fitted fisheye intrinsics from ``sparse/0/cameras.bin`` when available (at the
    frame size), or proportional scaling of ``fx, fy, cx, cy, width, height`` otherwise.
    Never modifies the source profile JSON.
    """
    if not calib_path or not Path(calib_path).is_file():
        return calib_path
    output_dir = Path(output_dir)
    if not (output_dir / 'images').is_dir():
        return Path(calib_path)
    import copy
    from raven_app.photometric_rig import _image_size, calibration_frame_mismatch
    src_path = Path(calib_path)
    try:
        data = json.loads(src_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return src_path
    adapted_out = output_dir / 'rig_profile_adapted.json'
    if (src_path.resolve() == adapted_out.resolve()
            and data.get('intrinsics_source') == 'scaled'
            and (output_dir / 'sparse' / '0' / 'cameras.bin').is_file()
            and data.get('adapted_from') and Path(data['adapted_from']).is_file()):
        src_path = Path(data['adapted_from'])
        try:
            data = json.loads(src_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return adapted_out
    if not calibration_frame_mismatch(data, output_dir):
        return src_path

    adapted = copy.deepcopy(data)
    keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'sx1', 'sy1')
    sources_used: List[str] = []
    adapted_sizes: List[str] = []

    sfm_cams: Dict[int, Dict[str, Any]] = {}
    sfm_imgs: List[Dict[str, Any]] = []
    cameras_bin = output_dir / 'sparse' / '0' / 'cameras.bin'
    images_bin = output_dir / 'sparse' / '0' / 'images.bin'
    if cameras_bin.is_file() and images_bin.is_file():
        try:
            from scripts.pipeline_auto_calibrator_and_colorizer import (
                load_colmap_cameras,
                load_colmap_images,
            )
            sfm_cams = load_colmap_cameras(cameras_bin)
            sfm_imgs = load_colmap_images(images_bin)
        except Exception:
            sfm_cams, sfm_imgs = {}, []

    def _mirror_body_camera(cam_name: str, w: int, h: int, intr_dict: Dict[str, Any]) -> None:
        for body in adapted.get('bodies') or ():
            if not isinstance(body, dict):
                continue
            for cam_entry in body.get('cameras') or ():
                if isinstance(cam_entry, dict) and cam_entry.get('name') == cam_name:
                    cam_entry['width'] = int(w)
                    cam_entry['height'] = int(h)
                    cam_entry['intrinsics'] = {k: float(intr_dict[k]) for k in keys if k in intr_dict}

    for prefix, field, cam_name in (('cam0/', 'cam0_front_intrinsics', 'cam0'),
                                    ('cam1/', 'cam1_rear_intrinsics', 'cam1')):
        intr = adapted.get(field)
        if not isinstance(intr, dict) or str(intr.get('camera_model', '')).upper() == 'EQUIRECTANGULAR':
            continue
        fw, fh = _image_size(output_dir, cam_name)
        if not fw or not fh:
            continue
        cur_w = int(float(intr.get('width') or 0))
        cur_h = int(float(intr.get('height') or 0))
        if (cur_w, cur_h) == (fw, fh):
            continue

        matched_sfm = None
        if sfm_cams and sfm_imgs:
            cids = {im['cam_id'] for im in sfm_imgs if str(im.get('name', '')).replace('\\', '/').startswith(prefix)}
            if len(cids) == 1:
                cand = sfm_cams.get(next(iter(cids)))
                if (cand and int(cand['width']) == fw and int(cand['height']) == fh
                        and cand.get('model_id') == 10 and len(cand.get('params', ())) >= 12):
                    matched_sfm = cand

        if matched_sfm is not None:
            new_intr = {k: float(v) for k, v in zip(keys, matched_sfm['params'][:12])}
            new_intr['width'] = int(fw)
            new_intr['height'] = int(fh)
            new_intr['camera_model'] = str(intr.get('camera_model') or 'THIN_PRISM_FISHEYE')
            adapted[field] = new_intr
            _mirror_body_camera(cam_name, fw, fh, new_intr)
            if 'sfm' not in sources_used:
                sources_used.append('sfm')
            adapted_sizes.append(f'{cam_name}:{fw}x{fh}')
        elif cur_w > 0 and cur_h > 0:
            sx, sy = fw / float(cur_w), fh / float(cur_h)
            new_intr = dict(intr)
            new_intr['fx'] = float(intr.get('fx', 0.0)) * sx
            new_intr['cx'] = float(intr.get('cx', 0.0)) * sx
            new_intr['fy'] = float(intr.get('fy', 0.0)) * sy
            new_intr['cy'] = float(intr.get('cy', 0.0)) * sy
            new_intr['width'] = int(fw)
            new_intr['height'] = int(fh)
            adapted[field] = new_intr
            _mirror_body_camera(cam_name, fw, fh, new_intr)
            if 'scaled' not in sources_used:
                sources_used.append('scaled')
            adapted_sizes.append(f'{cam_name}:{fw}x{fh}')

    adapted['adapted_from'] = str(src_path)
    adapted['intrinsics_source'] = '+'.join(sources_used) if sources_used else 'unchanged'
    adapted_out.write_text(json.dumps(adapted, indent=2), encoding='utf-8')
    print(f"[*] Adapted calibration {src_path.name} to {', '.join(adapted_sizes)} frames ({adapted['intrinsics_source']})")
    return adapted_out


def resolve_calibration_file(output_dir: Path, is_eagle: bool = False, calib_json: Optional[Path] = None,
                             profile: Optional[str] = None) -> Path:
    """Resolve the calibration to use: explicit file > plausible per-dataset calibration > hardware profile.

    Per-dataset calibrations are checked against the selected hardware profile, so a
    stale implausible ``rig_calibration.json`` (e.g. from an SfM solve) is never used.
    """
    from raven_app.profile_manager import resolve_profile
    reference = resolve_profile(profile, is_eagle=is_eagle)
    if calib_json and Path(calib_json).is_file():
        reasons = calibration_gate_failures(calib_json, reference_profile=reference)
        if not reasons:
            return adapt_calibration_to_frames(Path(calib_json), output_dir)
        print(f"[!] Ignoring calibration {Path(calib_json).name}: {'; '.join(reasons)}")
    for name in (PHOTOMETRIC_RIG_FILE, "rig_calibration.json", "calibracao_rigida_auto.json"):
        p = output_dir / name
        if p.is_file():
            reasons = calibration_gate_failures(p, reference_profile=reference)
            if not reasons:
                from raven_app.photometric_rig import calibration_frame_mismatch
                try:
                    mismatch = calibration_frame_mismatch(json.loads(p.read_text(encoding='utf-8')), output_dir)
                except (OSError, ValueError):
                    mismatch = 'unreadable'
                reasons = [mismatch] if mismatch else []
            if not reasons:
                return adapt_calibration_to_frames(p, output_dir)
            print(f"[!] Ignoring {name}: {'; '.join(reasons)}")
    fallback: Path
    if reference is not None and reference.is_file():
        fallback = reference
    elif is_eagle and (resources() / "configs/rig_profile_eagle.json").is_file():
        fallback = resources() / "configs/rig_profile_eagle.json"
    elif (resources() / "configs/profiles/raven_x4_montagem_1.json").is_file():
        fallback = resources() / "configs/profiles/raven_x4_montagem_1.json"
    elif (resources() / "configs/rig_profile.json").is_file():
        fallback = resources() / "configs/rig_profile.json"
    else:
        fallback = resources() / "calibracao_rigida_raven_insta360.json"
    return adapt_calibration_to_frames(fallback, output_dir)


def prepare_fastlivo_config(
    base_config: Path,
    output_dir: Path,
    *,
    project_dir: Optional[Path] = None,
    calib_file: Optional[Path] = None,
    camera_config: Optional[Path] = None,
) -> Path:
    """Inject factory calib.json (Lidar_to_Imu extrinsics, camera transform & intrinsics) into FAST-LIVO2 YAML config."""
    import yaml
    base_config = Path(base_config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    if base_config.is_file():
        with open(base_config, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}

    target_calib = None
    if calib_file and Path(calib_file).is_file():
        target_calib = Path(calib_file)
    elif project_dir:
        p = Path(project_dir)
        cands = [p / "calibration" / "calib.json", p / "calib.json"]
        found = [c for c in cands if c.is_file()]
        if not found:
            found = list(p.glob("**/calib.json"))
        if found:
            target_calib = found[0]
    if not target_calib:
        cands = [output_dir / "calibration" / "calib.json", output_dir / "calib.json"]
        found = [c for c in cands if c.is_file()]
        if found:
            target_calib = found[0]

    if target_calib and target_calib.is_file():
        try:
            calib = json.loads(target_calib.read_text(encoding="utf-8"))
        except Exception:
            calib = {}

        # 1. LiDAR to IMU extrinsics
        if "Lidar_to_Imu" in calib:
            rot = calib["Lidar_to_Imu"].get("Rotation")
            trans = calib["Lidar_to_Imu"].get("Translation")
            if rot is not None:
                if isinstance(rot[0], list):
                    rot = [x for row in rot for x in row]
                loaded.setdefault("mapping", {})["extrinsic_R"] = rot
                loaded.setdefault("extrin_calib", {})["extrinsic_R"] = rot
            if trans is not None:
                loaded.setdefault("mapping", {})["extrinsic_T"] = trans
                loaded.setdefault("extrin_calib", {})["extrinsic_T"] = trans
            loaded.setdefault("mapping", {})["gravity_align_en"] = False
            loaded.setdefault("uav", {})["gravity_align_en"] = False

        # 2. Camera to LiDAR extrinsic transform
        if "out_put" in calib and "front" in calib["out_put"]:
            front = calib["out_put"]["front"]
            if "transform_matrix" in front:
                mat = front["transform_matrix"]
                Rcl = [
                    mat[0][0], mat[0][1], mat[0][2],
                    mat[1][0], mat[1][1], mat[1][2],
                    mat[2][0], mat[2][1], mat[2][2]
                ]
                Pcl = [mat[0][3], mat[1][3], mat[2][3]]
                loaded.setdefault("extrin_calib", {})["Rcl"] = Rcl
                loaded.setdefault("extrin_calib", {})["Pcl"] = Pcl
                loaded.setdefault("mapping", {})["Rcl"] = Rcl
                loaded.setdefault("mapping", {})["Pcl"] = Pcl
        elif "Lidar_to_Cam" in calib:
            l2c = calib["Lidar_to_Cam"]
            rot = l2c.get("Rotation")
            trans = l2c.get("Translation")
            if rot is not None:
                if isinstance(rot[0], list):
                    rot = [x for row in rot for x in row]
                loaded.setdefault("extrin_calib", {})["Rcl"] = rot
                loaded.setdefault("mapping", {})["Rcl"] = rot
            if trans is not None:
                loaded.setdefault("extrin_calib", {})["Pcl"] = trans
                loaded.setdefault("mapping", {})["Pcl"] = trans

        # 3. Front camera intrinsics injection
        if "camera_info" in calib and "front" in calib["camera_info"]:
            cam_info = calib["camera_info"]["front"]
            K = cam_info.get("K")
            coeff = cam_info.get("coeff")
            cam_yaml_out = output_dir / "camera_raven.yaml"
            cam_base = camera_config or Path("FAST-LIVO2/config/camera_raven.yaml")
            if not cam_base.is_file():
                try:
                    from raven_app.cli import resources
                    cam_base = resources() / "FAST-LIVO2/config/camera_raven.yaml"
                except Exception:
                    pass
            cam_dict = {}
            if cam_base.is_file():
                with open(cam_base, "r", encoding="utf-8") as cf:
                    cam_dict = yaml.safe_load(cf) or {}
            else:
                cam_dict = {"cam_model": "EquidistantCamera", "cam_width": 3000, "cam_height": 4000, "scale": 0.25}
            if K and len(K) >= 6:
                cam_dict["cam_fx"] = float(K[0])
                cam_dict["cam_fy"] = float(K[4])
                cam_dict["cam_cx"] = float(K[2])
                cam_dict["cam_cy"] = float(K[5])
            if coeff and len(coeff) >= 4:
                cam_dict["k1"] = float(coeff[0])
                cam_dict["k2"] = float(coeff[1])
                cam_dict["k3"] = float(coeff[2])
                cam_dict["k4"] = float(coeff[3])
            # Normalize and scale down camera model to avoid OpenCV out-of-memory errors in C++ VIO
            s = float(cam_dict.get("scale", 1.0))
            if (s > 0 and s < 1.0) or cam_dict.get("cam_width", 0) > 1200:
                scale_factor = s if (0 < s < 1.0) else 0.25
                cam_dict["cam_width"] = int(round(cam_dict.get("cam_width", 3000) * scale_factor))
                cam_dict["cam_height"] = int(round(cam_dict.get("cam_height", 4000) * scale_factor))
                for param in ("cam_fx", "cam_fy", "cam_cx", "cam_cy"):
                    if param in cam_dict:
                        cam_dict[param] = float(cam_dict[param]) * scale_factor
                cam_dict["scale"] = 1.0
            cam_yaml_out.parent.mkdir(parents=True, exist_ok=True)
            with open(cam_yaml_out, "w", encoding="utf-8") as cf:
                yaml.dump(cam_dict, cf, default_flow_style=False)

    # Bound active voxel map sliding window to prevent out-of-memory on long runs (> 5 min)
    if "local_map" in loaded:
        loaded["local_map"]["map_sliding_en"] = True
        if loaded["local_map"].get("half_map_size", 500) > 150:
            loaded["local_map"]["half_map_size"] = 150
        if loaded["local_map"].get("sliding_thresh", 10) > 5:
            loaded["local_map"]["sliding_thresh"] = 5

    out_target = output_dir / f"{base_config.stem}_prepared.yaml"
    with open(out_target, "w", encoding="utf-8") as f:
        yaml.dump(loaded, f, default_flow_style=False)
    return out_target


def _run_openmvs_deliverables(
    output_dir: Path,
    colmap_dir: Path,
    *,
    dense_quality: str,
    dense_mesh: str | None,
    optimize_glb: bool,
    keep_dense_work: bool,
    rebuild: set[str],
    run_record: dict,
    deliverables_out_dir: Optional[Path] = None,
) -> dict | None:
    """Run or reuse OpenMVS dense cloud, mesh reconstruction/texturing, and GLB Draco optimization."""
    from raven_app.config import get_openmvs_bin
    from raven_app.openmvs_dense import densify_openmvs
    from raven_app.stage_cache import (
        compute_dense_signature,
        compute_mesh_signature,
        is_stage_cached,
        record_stage,
    )
    from raven_app.workflow_progress import (
        emit_step_cached,
        emit_step_done,
        emit_step_failed,
        emit_step_start,
    )

    dense_dir = colmap_dir / 'dense_openmvs'
    dense_fused = dense_dir / 'dense_fused.ply'
    dense_sig = compute_dense_signature(colmap_dir, quality=dense_quality, mode='fused')
    dense_reusable = (
        'dense' not in rebuild
        and 'colmap' not in rebuild
        and is_stage_cached(output_dir, 'dense_openmvs', dense_sig, [dense_fused])
    )
    # Also accept a dense cloud that arrived from an unpacked .lc360 archive with matching quality
    if not dense_reusable and 'dense' not in rebuild and 'colmap' not in rebuild and dense_fused.is_file():
        rep_path = dense_dir / 'report.json'
        if rep_path.is_file():
            try:
                rep_q = str(json.loads(rep_path.read_text(encoding='utf-8')).get('quality') or '').lower()
                if not rep_q or rep_q == str(dense_quality or 'balanced').lower():
                    dense_reusable = True
            except (OSError, ValueError):
                pass
        else:
            dense_reusable = True

    mesh_fmt = str(dense_mesh).lower() if dense_mesh else None
    mesh_target = (
        (dense_dir / 'mesh.ply') if mesh_fmt == 'ply'
        else (dense_dir / f'mesh_textured.{mesh_fmt}') if mesh_fmt
        else None
    )
    if mesh_fmt and mesh_target is not None and not mesh_target.is_file() and deliverables_out_dir is not None:
        ext_mesh = Path(deliverables_out_dir) / 'mesh' / mesh_target.name
        if ext_mesh.is_file():
            mesh_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ext_mesh, mesh_target)
            if not (dense_dir / 'report.json').is_file() and (Path(deliverables_out_dir) / 'dense' / 'report.json').is_file():
                shutil.copy2(Path(deliverables_out_dir) / 'dense' / 'report.json', dense_dir / 'report.json')
    mesh_sig = compute_mesh_signature(
        dense_dir, quality=dense_quality, mesh_fmt=mesh_fmt, optimize_glb=bool(optimize_glb)
    ) if mesh_fmt else ''
    mesh_unopt_sig = compute_mesh_signature(
        dense_dir, quality=dense_quality, mesh_fmt=mesh_fmt, optimize_glb=False
    ) if mesh_fmt else ''

    mesh_reusable = False
    mesh_only_needs_opt = False
    if mesh_fmt and mesh_target is not None and dense_reusable and 'mesh' not in rebuild:
        if is_stage_cached(output_dir, 'mesh_openmvs', mesh_sig, [mesh_target]):
            mesh_reusable = True
        elif mesh_fmt == 'glb' and optimize_glb and is_stage_cached(
            output_dir, 'mesh_openmvs', mesh_unopt_sig, [mesh_target]
        ):
            mesh_only_needs_opt = True
        elif mesh_target.is_file():
            # Unpacked from .lc360 archive
            rep_path = dense_dir / 'report.json'
            already_opt = False
            if rep_path.is_file():
                try:
                    mrep = json.loads(rep_path.read_text(encoding='utf-8')).get('mesh') or {}
                    already_opt = bool(mrep.get('optimized') or mrep.get('glb_optimized'))
                except (OSError, ValueError):
                    pass
            if mesh_fmt == 'glb' and optimize_glb and not already_opt:
                mesh_only_needs_opt = True
            else:
                mesh_reusable = True

    if dense_reusable and (not mesh_fmt or mesh_reusable):
        emit_step_cached('dense_openmvs', f'Dense photogrammetry (OpenMVS · {dense_quality})', 'Reusing cached dense cloud')
        if mesh_fmt:
            emit_step_cached(
                'mesh_openmvs',
                'Surface mesh (.PLY)' if mesh_fmt == 'ply' else f'Textured mesh ({mesh_fmt.upper()})',
                'Reusing cached mesh',
            )
            if mesh_fmt == 'glb' and optimize_glb:
                emit_step_cached('optimize_glb', 'Optimize GLB (Web/Draco)', 'Already optimized')
        print(f"[*] Reusing cached OpenMVS dense outputs in {dense_dir}")
        return {'status': 'reused', 'dense_dir': str(dense_dir), 'quality': dense_quality}

    if dense_reusable and mesh_only_needs_opt and mesh_target is not None:
        emit_step_cached('dense_openmvs', f'Dense photogrammetry (OpenMVS · {dense_quality})', 'Reusing cached dense cloud')
        emit_step_cached('mesh_openmvs', 'Textured mesh (GLB)', 'Reusing cached mesh')
        emit_step_start('optimize_glb', 'Optimize GLB (Web/Draco)')
        try:
            from raven_app.glb_optimize import optimize_glb as _opt_glb
            opt_res = _opt_glb(mesh_target)
            rep_path = dense_dir / 'report.json'
            if rep_path.is_file():
                try:
                    rep_doc = json.loads(rep_path.read_text(encoding='utf-8'))
                    rep_doc.setdefault('mesh', {})['optimized'] = True
                    rep_doc['mesh']['optimization'] = opt_res
                    rep_path.write_text(json.dumps(rep_doc, indent=2), encoding='utf-8')
                except (OSError, ValueError):
                    pass
            record_stage(output_dir, 'mesh_openmvs', mesh_sig, meta={
                'format': 'glb', 'optimized': True, 'path': str(mesh_target),
            })
            emit_step_done('optimize_glb', 'GLB optimized')
            return {'status': 'optimized_existing_mesh', 'optimization': opt_res}
        except Exception as exc:
            emit_step_failed('optimize_glb', str(exc))
            print(f"[!] GLB optimization failed ({exc}); keeping unoptimized GLB.")
            return {'status': 'failed', 'reason': str(exc)}

    if dense_reusable and mesh_fmt and not mesh_reusable and not mesh_only_needs_opt:
        # Day-1 built Dense Cloud, Day-2 requested Mesh -> reuse dense_fused.ply and skip DensifyPointCloud!
        emit_step_cached('dense_openmvs', f'Dense photogrammetry (OpenMVS · {dense_quality})', 'Reusing cached dense cloud')
        mesh_label = 'Surface mesh (.PLY)' if mesh_fmt == 'ply' else f'Textured mesh ({mesh_fmt.upper()})'
        emit_step_start('mesh_openmvs', mesh_label)
        try:
            from raven_app.openmvs_dense import mesh_from_dense_cloud
            report = mesh_from_dense_cloud(
                colmap_dir, get_openmvs_bin(), quality=dense_quality,
                mesh=dense_mesh, optimize_glb=optimize_glb,
                run_dir=output_dir, keep_work=keep_dense_work,
            )
            mesh_ok = mesh_target is not None and mesh_target.is_file()
            if mesh_ok:
                new_mesh_sig = compute_mesh_signature(
                    dense_dir, quality=dense_quality, mesh_fmt=mesh_fmt, optimize_glb=bool(optimize_glb)
                )
                record_stage(output_dir, 'mesh_openmvs', new_mesh_sig, meta={
                    'format': mesh_fmt, 'optimized': bool(mesh_fmt == 'glb' and optimize_glb),
                    'path': str(mesh_target),
                })
                emit_step_done('mesh_openmvs', f'{mesh_target.name} ready')
                if mesh_fmt == 'glb' and optimize_glb:
                    emit_step_done('optimize_glb', 'Draco/WebP optimization complete')
            else:
                mesh_err = str((report.get('mesh') or {}).get('error') or 'mesh not produced')
                emit_step_failed('mesh_openmvs', mesh_err)
            return report
        except Exception as exc:
            emit_step_failed('mesh_openmvs', str(exc))
            print(f"[!] OpenMVS meshing from cached dense cloud failed ({exc}); the other deliverables are unchanged.")
            return {'status': 'failed', 'reason': str(exc)}

    # Run OpenMVS (reuses cached depth maps/work when present)
    emit_step_start('dense_openmvs', f'Dense photogrammetry (OpenMVS · {dense_quality})')
    try:
        report = densify_openmvs(
            colmap_dir, get_openmvs_bin(), quality=dense_quality,
            mesh=dense_mesh, optimize_glb=optimize_glb,
            run_dir=output_dir, keep_work=keep_dense_work,
            export_sky_masks=True, combine_sky_into_masks=False,
            export_depths=False, export_normals=False,
        )
        if dense_fused.is_file():
            record_stage(output_dir, 'dense_openmvs', dense_sig, meta={
                'quality': dense_quality, 'fused_cloud': str(dense_fused),
            })
        emit_step_done('dense_openmvs', f'{dense_quality} dense cloud ready')
        if mesh_fmt:
            mesh_ok = mesh_target is not None and mesh_target.is_file()
            if mesh_ok:
                new_mesh_sig = compute_mesh_signature(
                    dense_dir, quality=dense_quality, mesh_fmt=mesh_fmt, optimize_glb=bool(optimize_glb)
                )
                record_stage(output_dir, 'mesh_openmvs', new_mesh_sig, meta={
                    'format': mesh_fmt, 'optimized': bool(mesh_fmt == 'glb' and optimize_glb),
                    'path': str(mesh_target),
                })
                emit_step_done('mesh_openmvs', f'{mesh_target.name} ready')
                if mesh_fmt == 'glb' and optimize_glb:
                    emit_step_done('optimize_glb', 'Draco/WebP optimization complete')
            else:
                mesh_err = str((report.get('mesh') or {}).get('error') or 'mesh not produced')
                emit_step_failed('mesh_openmvs', mesh_err)
        return report
    except Exception as exc:
        emit_step_failed('dense_openmvs', str(exc))
        print(f"[!] OpenMVS dense photogrammetry failed ({exc}); the other deliverables are unchanged.")
        return {'status': 'failed', 'reason': str(exc)}


def _run_incremental_project_deliverables(
    output_dir: Path,
    *,
    project_file: Optional[Path] = None,
    deliverables_out_dir: Optional[Path] = None,
    insv_path: Optional[Path] = None,
    export_ply: bool = True,
    export_pcd: bool = False,
    export_colmap: bool = True,
    colmap_export_dir: Optional[Path] = None,
    process_gps: bool = False,
    gps_formats=('geojson', 'gpx', 'csv'),
    geo_formats=('laz', 'geojson'),
    densify: str = 'off',
    densify_preset: str = 'balanced',
    dense_quality: str = 'balanced',
    dense_mesh: str | None = None,
    optimize_glb: bool = False,
    keep_dense_work: bool = False,
    rebuild: set[str] = frozenset(),
    scanner: str = '',
    profile: Optional[str] = None,
    gps_file=None,
    bag_path: Optional[Path] = None,
) -> int:
    """Build only missing downstream deliverables directly from an existing `.lc360` project/workspace.

    Reuses all already-completed upstream stages (frames, sync, SLAM, SfM, masks, colorization)
    without needing the original raw `.bag` or `.insv` files on disk.
    """
    from raven_app.project import (
        PROJECT_FILE,
        colmap_from_poses,
        find_colored_cloud,
        find_trajectory,
        write_project,
    )
    from raven_app.stage_cache import inspect_project_artifacts
    from raven_app.workflow_progress import (
        emit_step_cached,
        emit_step_done,
        emit_step_start,
        emit_workflow_plan,
        plan_workflow_stages,
    )

    t_start = time.time()
    output_dir = output_dir.resolve()
    deliverables_dir = output_dir / 'deliverables'
    deliverables_dir.mkdir(parents=True, exist_ok=True)
    artifacts = inspect_project_artifacts(output_dir)

    plan = plan_workflow_stages(
        output_dir, None, insv_path,
        use_masks=artifacts.get('has_masks', False),
        export_ply=export_ply,
        export_pcd=export_pcd,
        export_colmap=export_colmap,
        process_gps=process_gps,
        gps_signature=_gps_plan_signature(bag_path, gps_file, insv_path),
        densify=densify,
        dense_quality=dense_quality,
        dense_mesh=dense_mesh,
        optimize_glb=optimize_glb,
        project_file=project_file,
        rebuild=rebuild,
    )
    emit_workflow_plan(plan)

    print("=" * 80)
    print(" LIDARCAMERA360 INCREMENTAL PROJECT DELIVERABLES")
    if project_file:
        print(f" Project File: {project_file}")
    print(f" Workspace:    {output_dir}")
    print("=" * 80)

    for step in plan:
        if step['id'] in ('frames', 'sync', 'slam', 'sfm', 'masks', 'dynamic_filter', 'colorize'):
            emit_step_cached(step['id'], step['label'], step.get('reason') or 'Reused from project')

    # Fast PCD export from existing colored PLY if requested
    colored_cloud = find_colored_cloud(output_dir)
    if export_pcd and colored_cloud is not None and not artifacts.get('has_colored_pcd'):
        emit_step_start('export_pcd', 'Export colored cloud (.PCD)')
        from raven_app.cloud_export import save_cloud
        from raven_app.cloud_io import load_cloud
        pcd_out = deliverables_dir / f'{colored_cloud.stem}.pcd'
        save_cloud(load_cloud(colored_cloud), pcd_out, formats='pcd', overwrite=True)
        print(f"[+] Exported cached colored cloud to PCD: {pcd_out}")
        emit_step_done('export_pcd', pcd_out.name)

    # Read manifest metadata for dt_sync / insv
    manifest_data = {}
    if (output_dir / PROJECT_FILE).is_file():
        try:
            manifest_data = json.loads((output_dir / PROJECT_FILE).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest_data = {}
    dt_sync = float(manifest_data.get('dt_sync_seconds', 0.0))
    resolved_insv = insv_path if (insv_path and Path(insv_path).is_file()) else None
    if resolved_insv is None:
        cap_insv = (manifest_data.get('capture') or {}).get('insv')
        if cap_insv and Path(cap_insv).is_file():
            resolved_insv = Path(cap_insv)

    gps_files = resolve_gps_files(bag_path, gps_file)
    if process_gps and (resolved_insv is not None or gps_files):
        from raven_app.scanner_gps import gps_source_signature
        gps_signature = gps_source_signature([*gps_files, *([resolved_insv] if resolved_insv else [])])
        if (artifacts.get('has_gps') and artifacts.get('gps_source_signature') in (None, gps_signature)
                and 'georef' not in rebuild):
            emit_step_cached('georef', 'GPS & automatic georeferencing', 'Cached GPS outputs')
            print(f"[*] Reusing cached GPS & georeferencing outputs in {deliverables_dir / 'gps'}")
        else:
            emit_step_start('georef', 'GPS & automatic georeferencing')
            run_gps_georeference(
                insv_path=resolved_insv, gps_files=gps_files, bag_path=bag_path,
                deliverables_dir=deliverables_dir, gps_formats=gps_formats, geo_formats=geo_formats,
                candidate_clouds=[colored_cloud] if colored_cloud is not None else [],
                trajectory_path=find_trajectory(output_dir), dt_sync=dt_sync)
            emit_step_done('georef', 'GPS & georeferencing complete')

    need_colmap = bool(export_colmap) or densify in ('openmvs', 'roma')
    colmap_dir = Path(colmap_export_dir) if colmap_export_dir else (output_dir / 'colmap_3dgs')
    if need_colmap:
        colmap_ready = (
            'colmap' not in rebuild
            and (colmap_dir / 'sparse' / '0' / 'images.txt').is_file()
            and (colmap_dir / 'points3D.ply').is_file()
        )
        if colmap_ready:
            emit_step_cached('colmap_3dgs', '3DGS / COLMAP dataset', 'Reusing cached 3DGS dataset')
            print(f"[*] Reusing existing COLMAP/3DGS dataset in {colmap_dir}")
        else:
            emit_step_start('colmap_3dgs', '3DGS / COLMAP dataset')
            colmap_from_poses(output_dir, colmap_dir)
            emit_step_done('colmap_3dgs', '3DGS dataset ready')

    run_record: dict = {'run_id': str(time.time_ns()), 'mode': 'incremental_project'}
    if densify == 'roma':
        emit_step_start('dense_roma', 'Dense matching (RoMa v2)')
        from raven_app.config import get_spirula_bin
        from raven_app.dense_fusion import densify_colmap_export
        run_record['densification'] = densify_colmap_export(colmap_dir, get_spirula_bin(), preset=densify_preset)
        emit_step_done('dense_roma', 'RoMa v2 densification complete')
    elif densify == 'openmvs':
        ext_dir_hint = None
        if project_file is not None:
            from raven_app.project import load_workspace_state
            from raven_app.project_archive import resolve_deliverables_dir
            ext_dir_hint = resolve_deliverables_dir(
                project_file, deliverables_out_dir, workspace_state=load_workspace_state(output_dir)
            )
        run_record['densification'] = _run_openmvs_deliverables(
            output_dir, colmap_dir,
            dense_quality=dense_quality,
            dense_mesh=dense_mesh,
            optimize_glb=optimize_glb,
            keep_dense_work=keep_dense_work,
            rebuild=rebuild,
            run_record=run_record,
            deliverables_out_dir=ext_dir_hint,
        )

    ext_deliv_dir: Optional[Path] = None
    if project_file is not None:
        from raven_app.project import load_workspace_state
        from raven_app.project_archive import materialize_project_deliverables, resolve_deliverables_dir
        ext_deliv_dir = resolve_deliverables_dir(
            project_file, deliverables_out_dir, workspace_state=load_workspace_state(output_dir)
        )
        emit_step_start('export_deliverables', 'Export final deliverables')
        materialize_project_deliverables(
            output_dir,
            ext_deliv_dir,
            export_ply=export_ply,
            export_pcd=export_pcd,
            export_colmap=export_colmap,
            process_gps=process_gps,
            densify=densify,
            dense_mesh=dense_mesh,
        )
        emit_step_done('export_deliverables', ext_deliv_dir.name)

    emit_step_start('project_save', 'Save .lc360 project' if project_file else 'Update project manifest')
    try:
        write_project(
            output_dir,
            dt_sync=dt_sync,
            scanner=str(scanner or (manifest_data.get('capture') or {}).get('scanner') or ''),
            rig_profile=str(profile or (manifest_data.get('capture') or {}).get('rig_profile') or ''),
            insv=str(resolved_insv or ''),
            app_version=__version__,
            run={
                'run_id': run_record['run_id'],
                'completed_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'deliverables': [p.name for p in sorted(deliverables_dir.iterdir()) if p.is_file()],
            },
        )
    except Exception as exc:
        print(f"[!] Project manifest update notice: {exc}")

    if project_file is not None:
        from raven_app.project_archive import sync_workspace_to_archive
        sync_workspace_to_archive(output_dir, project_file)
    emit_step_done('project_save', str(project_file.name if project_file else 'project.json'))

    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f" [SUCCESS] Unified Workflow Complete in {elapsed:.1f}s!")
    if project_file is not None:
        print(f" Project file saved:  {project_file}")
    if ext_deliv_dir is not None:
        print(f" Deliverables folder: {ext_deliv_dir}")
    print("=" * 80)
    return 0


def execute_unified_workflow(
    bag_path: Optional[Path],
    insv_path: Optional[Path],
    output_dir: Optional[Path],
    *,
    project_file: Optional[Path] = None,
    deliverables_out_dir: Optional[Path] = None,
    secondary_insv_path: Optional[Path] = None,
    lio: bool = True,
    threads: int = 4,
    lidar_topic: str = "/vanjee_722z",
    imu_topic: str = "/vanjee_imu_packets",
    fps: float = 2.0,
    method: str = "sfm",
    calib_json: Optional[Path] = None,
    dt_override: Optional[float] = None,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    trim_end_at: float = 0.0,
    trim_time_base: str = "lidar",
    recalibrate: bool = True,
    run_spirula: bool = False,
    use_vulkan: bool = True,
    export_ply: bool = True,
    export_pcd: bool = False,
    export_colmap: bool = True,
    seed_percent: float = 100.0,
    process_gps: bool = False,
    gps_formats=('geojson', 'gpx', 'csv'),
    geo_formats=('laz', 'geojson'),
    mask_persons: bool = False,
    masks_dir: Path = None,
    mask_model: Path = None,
    mask_backend: str = "vulkan",
    mask_threshold: float = 0.35,
    mask_margin: float = 0.03,
    mask_config: Path = None,
    operator_radius: float = 0.0,
    photometric: str = "off",
    photometric_params: Path = None,
    third_camera: Optional[Any] = None,
    image_bag_path: Optional[Path] = None,
    use_image_bag: bool = False,
    gps_file=None,
    colmap_export_dir: Optional[Path] = None,
    revisit_refinement: bool = False,
    rebuild=(),
    densify: str = 'off',
    densify_preset: str = 'balanced',
    dense_quality: str = 'balanced',
    dense_mesh: str | None = None,
    optimize_glb: bool = False,
    keep_dense_work: bool = False,
    photo_alignment: bool = True,
    slam_profile: str = 'timelapse',
    slam_dir: Optional[Path] = None,
    profile: Optional[str] = None,
    scanner: str = "",
    time_window: float = DEFAULT_TIME_WINDOW_S,
    rig_refine: str = DEFAULT_RIG_REFINE,
    remove_dynamic: bool = False,
    coverage_mode: str = 'off',
    coverage_scope: str = 'all',
    coverage_overlap: float = 65.0,
    coverage_views: int = 3,
    coverage_target: float = 95.0,
    coverage_every_n: int = 2,
    coverage_percent: float = 50.0,
    coverage_max_images: Optional[int] = None,
    coverage_min_distance: Optional[float] = None,
    coverage_selection: Optional[Path] = None,
) -> int:
    """Run end-to-end unified workflow: Extract -> SLAM -> Sync -> SfM/Recalibrate -> Colorize -> Deliverables."""
    from raven_app.camera_selector import COVERAGE_MODES, COVERAGE_SCOPES
    coverage_mode = str(coverage_mode or 'off').strip().lower()
    coverage_scope = str(coverage_scope or 'all').strip().lower()
    if coverage_mode not in COVERAGE_MODES:
        raise ValueError(f"coverage_mode must be one of {COVERAGE_MODES}")
    if coverage_scope not in COVERAGE_SCOPES:
        raise ValueError(f"coverage_scope must be one of {COVERAGE_SCOPES}")
    t_start = time.time()
    has_insv = bool(
        insv_path is not None
        and str(insv_path).strip() not in ("", ".")
        and Path(insv_path).is_file()
    )
    if not has_insv:
        insv_path = None
    # Scanner GPS (GPS_*.bag / RTK_*.bin): an explicit file turns GPS processing on by itself.
    gps_files = resolve_gps_files(bag_path, gps_file)
    if gps_file and gps_files and not process_gps:
        process_gps = True
    has_secondary = bool(
        secondary_insv_path is not None
        and str(secondary_insv_path).strip() not in ("", ".")
        and Path(secondary_insv_path).is_file()
    )
    if not has_secondary:
        secondary_insv_path = None
    from raven_app.seed_export import validate_seed_percent
    seed_percent = validate_seed_percent(seed_percent)
    if operator_radius > 0 and not (mask_persons or masks_dir is not None):
        raise ValueError('Operator removal requires person masks; a trajectory radius alone can erase fixed objects')
    if rig_refine not in RIG_REFINE_MODES:
        raise ValueError(f"rig_refine must be one of {RIG_REFINE_MODES}")
    if method == "trajectory":
        method = "direct"
    elif method == "reconstruction":
        method = "sfm"
    if mask_persons and masks_dir is not None:
        raise ValueError("Choose either generated person masks or --masks-dir reuse, not both")
    if mask_persons:
        from raven_app.person_masks import read_mask_config
        read_mask_config(mask_config)

    # Resolve single-file .lc360 project archive into managed workspace cache when provided
    resolved_project_file: Optional[Path] = None
    if project_file is not None and str(project_file).strip():
        pf = Path(project_file).resolve()
        if pf.suffix.lower() != '.lc360':
            pf = pf.with_suffix('.lc360')
        resolved_project_file = pf
        from raven_app.project_archive import is_lc360_archive, open_lc360_workspace, workspace_dir_for_archive
        if is_lc360_archive(pf):
            unpacked = open_lc360_workspace(pf)
            if output_dir is None:
                output_dir = unpacked
        elif output_dir is None:
            output_dir = workspace_dir_for_archive(pf)
    elif output_dir is not None and Path(output_dir).is_file():
        from raven_app.project_archive import is_lc360_archive, open_lc360_workspace
        if is_lc360_archive(output_dir):
            resolved_project_file = Path(output_dir).resolve()
            output_dir = open_lc360_workspace(resolved_project_file)

    if output_dir is None:
        raise ValueError("Either output_dir or project_file (.lc360) must be specified")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    deliverables_dir = output_dir / "deliverables"
    deliverables_dir.mkdir(parents=True, exist_ok=True)

    rebuild_set = set(rebuild or ())
    has_bag = bool(
        bag_path is not None
        and str(bag_path).strip() not in ("", ".")
        and Path(bag_path).is_file()
    )
    if not has_bag:
        from raven_app.stage_cache import inspect_project_artifacts
        artifacts = inspect_project_artifacts(output_dir)
        upstream_rebuild = rebuild_set & {'slam', 'sfm', 'colorize'}
        if artifacts.get('can_run_incremental_deliverables') and not upstream_rebuild:
            return _run_incremental_project_deliverables(
                output_dir,
                project_file=resolved_project_file,
                deliverables_out_dir=deliverables_out_dir,
                insv_path=insv_path,
                gps_file=gps_file, bag_path=bag_path,
                export_ply=export_ply,
                export_pcd=export_pcd,
                export_colmap=export_colmap,
                colmap_export_dir=colmap_export_dir,
                process_gps=process_gps,
                gps_formats=gps_formats,
                geo_formats=geo_formats,
                densify=densify,
                densify_preset=densify_preset,
                dense_quality=dense_quality,
                dense_mesh=dense_mesh,
                optimize_glb=optimize_glb,
                keep_dense_work=keep_dense_work,
                rebuild=rebuild_set,
                scanner=scanner,
                profile=profile,
            )
        raise ValueError(
            "A valid LiDAR ROS bag (.bag) is required to run upstream stages (SLAM / SfM / colorization)."
        )
    bag_path = Path(bag_path)

    # Pre-flight bag validation: verify bag contains LiDAR point cloud topics
    from raven_app.bag_io import detect_bag_topics, find_adjacent_lidar_bag
    bag_detected = detect_bag_topics([bag_path], default_lidar=lidar_topic, default_imu=imu_topic)
    if not bag_detected.get('has_lidar'):
        cand = find_adjacent_lidar_bag(bag_path)
        hint = f" (Did you mean to select '{cand.name}'?)" if cand else ""
        raise ValueError(
            f"Selected bag '{bag_path.name}' contains no LiDAR point cloud topics (expected '{lidar_topic}').{hint}"
        )

    orig_insv_path = insv_path
    if (trim_start > 0 or trim_end > 0 or trim_end_at > 0) and has_insv:
        from raven_app.dataset_trim import trim_dataset_synchronized
        print(f"[*] Trimming dataset before processing: start at {trim_start}s, "
              f"{'keep until ' + str(trim_end_at) + 's' if trim_end_at > 0 else 'drop last ' + str(trim_end) + 's'}")
        trimmed = trim_dataset_synchronized(
            bag_path, insv_path, output_dir / 'trimmed_input', trim_start_sec=trim_start,
            trim_end_sec=trim_end, end_at_sec=trim_end_at, dt_sync=dt_override,
            secondary_video_path=secondary_insv_path,
            trim_time_base=trim_time_base)
        bag_path, insv_path = Path(trimmed['bag_path']), Path(trimmed['video_path'])
        if trimmed.get('secondary_video_path'):
            secondary_insv_path = Path(trimmed['secondary_video_path'])
        dt_override = trimmed['dt_sync_trimmed']
    else:
        trimmed = None

    third_cfgs = []
    if third_camera:
        from raven_app.third_camera import (
            ThirdCameraConfig,
            load_third_camera_configs,
        )
        if isinstance(third_camera, ThirdCameraConfig):
            third_cfgs = [third_camera]
        elif isinstance(third_camera, (list, tuple)):
            third_cfgs = [item if isinstance(item, ThirdCameraConfig)
                          else ThirdCameraConfig.from_dict(item) for item in third_camera]
        elif isinstance(third_camera, (str, Path)):
            p = Path(third_camera)
            if p.is_file() and p.suffix.lower() == ".json":
                third_cfgs = load_third_camera_configs(p)
            elif p.exists():
                third_cfgs = [ThirdCameraConfig(source_path=str(p), enabled=True)]

    # Inject bag camera(s) if use_image_bag is True
    if use_image_bag:
        target_img_bag = image_bag_path
        if not target_img_bag or not Path(target_img_bag).is_file():
            from raven_app.bag_io import find_adjacent_image_bag
            target_img_bag = find_adjacent_image_bag(bag_path)
        if target_img_bag and Path(target_img_bag).is_file():
            from raven_app.bag_io import discover_bag_image_topics
            from raven_app.third_camera import ThirdCameraConfig
            topics = discover_bag_image_topics(target_img_bag)   # front, left, right, then bag order
            if topics:
                factory_sides = set()
                for idx, tinfo in enumerate(topics):
                    cam_id = f"cam{idx + 2}"
                    # One calibration per side; a topic naming no side is the front camera only
                    # when it is the first one (a single-camera bag).
                    side = tinfo.get('side')
                    factory = None
                    if (side or idx == 0) and (side or 'front') not in factory_sides:
                        factory = _bag_camera_factory_calibration(bag_path, target_img_bag, calib_json,
                                                                  tinfo['topic'])
                        if factory is not None:
                            factory_sides.add(factory['side'])
                    bag_cfg = ThirdCameraConfig(
                        camera_name=cam_id,
                        camera_model='OPENCV_FISHEYE',
                        source_path=str(target_img_bag),
                        source_type='bag',
                        source_stream_index=idx,
                        fps=float(fps) if float(fps) > 0 else 2.0,
                        enabled=True,
                        lidar_bag_path=str(bag_path),
                    )
                    if factory is not None:
                        bag_cfg.intrinsics = factory['intrinsics']
                        bag_cfg.T_lidar_to_cam2_rigid_4x4 = factory['T_lidar_to_cam']
                        bag_cfg.image_rotation_deg = factory['image_rotation_deg']
                        bag_cfg.calibration_report = factory['calibration_report']
                    third_cfgs.append(bag_cfg)
                    print(f"[INFO] Registered bag camera topic '{tinfo['topic']}' as auxiliary {cam_id}"
                          + (f" ({factory['side']} factory calibration, frames rotated {bag_cfg.image_rotation_deg} deg)"
                             if factory is not None else ""))

        elif isinstance(third_camera, dict):
            third_cfgs = load_third_camera_configs(third_camera)
    third_cfgs = [cfg for cfg in third_cfgs if cfg.enabled and cfg.source_path]
    if third_cfgs and trimmed:
        # The bag and the 360 video were cut above; cut each auxiliary video to the same interval.
        from raven_app.dataset_trim import cut_auxiliary_cameras
        third_cfgs = cut_auxiliary_cameras(
            third_cfgs, output_dir / 'trimmed_input', 'trimmed', trimmed['bag_start_sec'],
            trimmed['bag_kept_sec'], trimmed['dt_sync'], trimmed['video_start_sec'],
            primary_video=orig_insv_path)
    if third_cfgs:
        from raven_app.third_camera import expand_auxiliary_camera_configs
        third_cfgs = expand_auxiliary_camera_configs(third_cfgs)
        third_cfgs = _aux_cameras_from_profile(
            third_cfgs, profile, ('livox' in (lidar_topic or '').lower()) or ('eagle' in str(bag_path).lower()))

    if not lio:
        # FAST-LIVO2's visual path needs a front camera on the LiDAR clock; the scanner's own
        # side cameras (Raven Max) or an unsynchronised image bag cannot feed it.
        from raven_app.bag_io import find_adjacent_image_bag, vio_unavailable_reason
        vio_reason = vio_unavailable_reason(
            bag_path, image_bag_path if image_bag_path and Path(image_bag_path).is_file()
            else find_adjacent_image_bag(bag_path))
        if vio_reason:
            print(f"[!] VIO unavailable: {vio_reason}. Falling back to LIO (LiDAR + IMU).")
            lio = True

    run_record = {
        'run_id': str(time.time_ns()),
        'started_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'status': 'started',
        'app_version': __version__,
        **_workflow_settings_snapshot(
            bag_path, insv_path, output_dir, fps=fps, method=method,
            third_cameras=third_cfgs, gps_files=gps_files,
            lio=bool(lio), threads=int(threads), lidar_topic=lidar_topic,
            imu_topic=imu_topic, dt_override_seconds=dt_override,
            recalibrate=bool(recalibrate), run_spirula=bool(run_spirula),
            use_vulkan=bool(use_vulkan),
            deliverables={'ply': bool(export_ply), 'pcd': bool(export_pcd),
                          'colmap_3dgs': bool(export_colmap)},
            seed_percent=float(seed_percent), process_gps=bool(process_gps),
            gps_formats=list(gps_formats), geo_formats=list(geo_formats),
            masks={'generate_person_masks': bool(mask_persons),
                   'directory': _workflow_path_snapshot(masks_dir),
                   'model': _workflow_path_snapshot(mask_model),
                   'backend': mask_backend, 'threshold': float(mask_threshold),
                   'margin': float(mask_margin),
                   'config': _workflow_path_snapshot(mask_config)},
            operator_radius_m=float(operator_radius),
            photometric={'mode': photometric,
                         'parameters': _workflow_path_snapshot(photometric_params)},
            calibration_file=_workflow_path_snapshot(calib_json),
        ),
    }
    _persist_workflow_run(output_dir, run_record)
    print(f"[*] Workflow settings saved to {output_dir / 'workflow_config.json'}")

    print("=" * 80)
    print(" RAVENCALIBRATOR UNIFIED WORKFLOW STUDIO")
    print(f" Bag File:    {bag_path}")
    print(f" Video File:  {insv_path}")
    print(f" Output Dir:  {output_dir}")
    print(f" SLAM Mode:   {'LIO (LiDAR+IMU)' if lio else 'VIO (Visual+LiDAR+IMU)'}")
    print(f" Method:      {method.upper()}")
    print(f" Recalibrate: {'YES (Dynamic SfM-to-LiDAR)' if recalibrate else 'NO (Static)'}")
    print(f" Deliverables: PLY={export_ply}, PCD={export_pcd}, COLMAP/3DGS={export_colmap}")
    print("=" * 80)

    from raven_app.stage_cache import (
        compute_colmap_signature,
        compute_colorize_signature,
        compute_dynamic_filter_signature,
        compute_masks_signature,
        compute_sfm_alignment_signature,
        compute_slam_signature,
        compute_sync_signature,
        dir_image_count,
        get_stage_entry,
        is_stage_cached,
        load_stage_cache,
        record_stage,
    )
    from raven_app.workflow_progress import (
        emit_step_cached,
        emit_step_done,
        emit_step_skipped,
        emit_step_start,
        emit_workflow_plan,
        plan_workflow_stages,
    )

    workflow_plan = plan_workflow_stages(
        output_dir, bag_path, insv_path,
        gps_signature=_gps_plan_signature(bag_path, gps_file, insv_path if has_insv else None),
        use_masks=bool(mask_persons or masks_dir is not None),
        use_vulkan=bool(use_vulkan),
        export_ply=bool(export_ply),
        export_pcd=bool(export_pcd),
        export_colmap=bool(export_colmap),
        process_gps=bool(process_gps),
        method=method,
        recalibrate=bool(recalibrate),
        fps=fps,
        remove_dynamic=bool(remove_dynamic),
        rig_refine=rig_refine,
        mask_backend=mask_backend,
        densify=densify,
        dense_quality=dense_quality,
        dense_mesh=dense_mesh,
        optimize_glb=bool(optimize_glb),
        project_file=resolved_project_file,
        rebuild=rebuild_set,
    )
    emit_workflow_plan(workflow_plan)

    # --------------------------------------------------------------------------
    # STAGE 1: Extract frames from INSV
    # --------------------------------------------------------------------------
    frames_manifest = output_dir / "images" / "frames.json"
    previous_frames = frames_manifest.stat().st_mtime_ns if frames_manifest.is_file() else None
    pre_existing_img_count = dir_image_count(output_dir / "images")
    stage_cache_meta = (load_stage_cache(output_dir).get("meta") or {})
    canonical_aligned_frames = (
        stage_cache_meta.get("canonical_images") == "photo_alignment"
        and frames_manifest.is_file()
        and pre_existing_img_count >= 2
    )
    if canonical_aligned_frames:
        try:
            _fm_ts = json.loads(frames_manifest.read_text(encoding='utf-8')).get('timestamps') or {}
            if not _fm_ts or not all((output_dir / "images" / rel).is_file() for rel in _fm_ts):
                canonical_aligned_frames = False
        except (OSError, ValueError):
            canonical_aligned_frames = False

    if canonical_aligned_frames:
        print(f"\n[*] Reusing {pre_existing_img_count} canonical aligned frames from .lc360 project.")
    else:
        emit_step_start('frames', 'Extract video frames')
        if has_insv and insv_path:
            insv_path, secondary_insv_path = normalize_dual_insv_pair(insv_path, secondary_insv_path)
            if secondary_insv_path:
                print(f"\n[*] Extracting video frames from Dual-File INSV:\n    Primary (cam0): {insv_path}\n    Secondary (cam1): {secondary_insv_path}")
            else:
                print(f"\n[*] Extracting video frames from {insv_path}...")
            if not extract_insv_frames(insv_path, output_dir, fps=fps, secondary_insv_path=secondary_insv_path):
                raise RuntimeError("Failed to extract video frames from INSV")
        else:
            print("\n[*] No primary INSV video specified; extracting bag / auxiliary camera frames...")
    frames_changed = previous_frames is not None and frames_manifest.is_file() and frames_manifest.stat().st_mtime_ns != previous_frames
    is_timelapse = False
    if frames_manifest.is_file():
        try:
            is_timelapse = json.loads(frames_manifest.read_text(encoding='utf-8')).get('time_source') == 'insv_timelapse'
        except Exception:
            is_timelapse = False

    for third_cfg in third_cfgs:
        print(f"\n[*] Extracting auxiliary frames from {third_cfg.camera_name}...")
        from raven_app.third_camera import extract_third_camera_frames
        try:
            extracted_aux, _ = extract_third_camera_frames(third_cfg, output_dir)
            print(f"[+] Successfully extracted {len(extracted_aux)} frames for {third_cfg.camera_name}")
        except Exception as e:
            raise RuntimeError(f"Could not extract auxiliary camera {third_cfg.camera_name}: {e}") from e

    final_img_count = dir_image_count(output_dir / "images")
    if previous_frames is not None and not frames_changed and pre_existing_img_count >= 2:
        emit_step_cached('frames', 'Extract video frames', f'Reusing {final_img_count} extracted frames')
    else:
        emit_step_done('frames', f'{final_img_count} frames ready')

    run_record['status'] = 'frames_ready'
    run_record['image_extraction'] = _workflow_image_extraction_snapshot(output_dir, third_cfgs)
    _persist_workflow_run(output_dir, run_record)

    # Auxiliary orientation/source changes invalidate SfM just like INSV changes.
    frames_changed = previous_frames is not None and frames_manifest.is_file() and frames_manifest.stat().st_mtime_ns != previous_frames

    # --------------------------------------------------------------------------
    # STAGE 2: Time synchronization (IMU Cross-Correlation)
    # --------------------------------------------------------------------------
    sync_sig = compute_sync_signature(bag_path, insv_path, imu_topic=imu_topic, dt_override=dt_override)
    cached_sync = get_stage_entry(output_dir, 'sync')
    if (
        cached_sync is not None
        and cached_sync.get('status') == 'completed'
        and cached_sync.get('signature') == sync_sig
        and 'dt_sync' in (cached_sync.get('meta') or {})
    ):
        smeta = cached_sync['meta']
        dt_sync = float(smeta['dt_sync'])
        dt_locked = bool(smeta.get('dt_locked', False))
        gyro_dt = float(smeta['gyro_dt']) if smeta.get('gyro_dt') is not None else None
        sync_source = str(smeta.get('synchronization_source') or 'cached')
        print(f"\n[*] Temporal Synchronization: reusing cached offset Δt = {dt_sync:.4f}s (source={sync_source})")
        emit_step_cached('sync', 'Synchronize timestamps', f'Reusing Δt = {dt_sync:.4f}s')
    else:
        emit_step_start('sync', 'Synchronize timestamps')
        print("\n[*] Temporal Synchronization...")
        gyro_dt = None
        if dt_override is not None:
            dt_sync = dt_override
            print(f"[*] Using manual time offset Δt = {dt_sync:.4f}s")
        elif not has_insv or not insv_path:
            print("[*] No primary INSV video: bag camera frames share the LiDAR clock; "
                  "Δt is set from their timestamps once the SLAM trajectory exists.")
            dt_sync = 0.0
        else:
            dt_sync = gyro_dt = auto_sync_imu_gyro(bag_path, gyro_telemetry_source(insv_path), imu_topic=imu_topic)
            if dt_sync is None:
                print("[*] Searching for fallback/hint sync in existing calibration or defaulting to 0.0s for initial pose search...")
                dt_sync = 0.0
                # A dataset made by Trim/Chunks carries the offset that is left between its cut files.
                from raven_app.dataset_trim import cut_dataset_sync
                trimmed_dt = cut_dataset_sync(bag_path)
                if trimmed_dt is not None:
                    dt_sync = float(trimmed_dt)
                    print(f"[*] Trimmed dataset: residual offset Δt = {dt_sync:.4f}s from its manifest")
                # Check if reference calibration or existing alignment has a known offset
                for cand_path in (() if trimmed_dt is not None else (output_dir / 'rig_calibration.json', output_dir / 'calibracao_rigida_auto.json',
                                  resources() / 'calibracao_rigida_raven_insta360.json')):
                    if cand_path.is_file():
                        try:
                            c_data = json.loads(cand_path.read_text(encoding='utf-8'))
                            if 'dt_sync_seconds' in c_data and c_data['dt_sync_seconds'] is not None:
                                dt_sync = float(c_data['dt_sync_seconds'])
                                print(f"[*] Using calibration offset hint Δt = {dt_sync:.4f}s from {cand_path.name}")
                                break
                            ref_dt = c_data.get('reference_capture', {}).get('dt_sync_seconds')
                            if ref_dt is not None:
                                dt_sync = float(ref_dt)
                                print(f"[*] Using calibration reference offset hint Δt = {dt_sync:.4f}s from {cand_path.name}")
                                break
                        except Exception:
                            pass
        # A manual or accepted gyro offset is final: SfM may align at it but never moves it.
        dt_locked = dt_override is not None or gyro_dt is not None
        sync_source = ('manual_override' if dt_override is not None else
                       'imu_gyro_correlation' if gyro_dt is not None else
                       'rosbag_time_base' if not has_insv else 'fallback_hint')
        record_stage(output_dir, 'sync', sync_sig, meta={
            'dt_sync': float(dt_sync),
            'gyro_dt': float(gyro_dt) if gyro_dt is not None else None,
            'dt_locked': bool(dt_locked),
            'synchronization_source': sync_source,
        })
        emit_step_done('sync', f'Δt = {dt_sync:.4f}s')
    run_record['resolved_dt_sync_seconds'] = float(dt_sync)
    run_record['dt_locked'] = dt_locked
    run_record['synchronization_source'] = sync_source
    _persist_workflow_run(output_dir, run_record)

    # --------------------------------------------------------------------------
    # STAGE 3: Run Native FAST-LIVO2 SLAM
    # --------------------------------------------------------------------------
    emit_step_start('slam', 'FAST-LIVO2 SLAM')
    print("\n[*] Running FAST-LIVO2 Native SLAM...")
    slam_out = output_dir / "slam_out"
    is_eagle = ('livox' in (lidar_topic or '').lower()) or ('eagle' in str(bag_path).lower()) or (lidar_topic == '/livox/lidar')
    timelapse_raven_profile = bool(is_timelapse and lio and not is_eagle)
    if slam_profile not in TIMELAPSE_SLAM_PROFILES:
        raise ValueError(f"slam_profile must be one of {sorted(TIMELAPSE_SLAM_PROFILES)}")
    expected_profile = TIMELAPSE_SLAM_PROFILES[slam_profile]
    base_config = resources() / ('FAST-LIVO2/config/eagle.yaml' if is_eagle else 'FAST-LIVO2/config/raven.yaml')
    if not base_config.is_file():
        base_config = resources() / 'FAST-LIVO2/config/raven.yaml'
    native_engine = engine()
    slam_inputs = {'bag': str(Path(bag_path).resolve()), 'size': Path(bag_path).stat().st_size,
                   'mtime_ns': Path(bag_path).stat().st_mtime_ns, 'lio': bool(lio),
                   'lidar_topic': lidar_topic, 'imu_topic': imu_topic,
                   # the default profile keeps its historic key, so existing caches stay valid
                   'timelapse_profile': (timelapse_raven_profile if slam_profile == 'timelapse' or not timelapse_raven_profile
                                         else expected_profile['name']),
                   'provenance_version': 1,
                   'config_sha256': hashlib.sha256(base_config.read_bytes()).hexdigest(),
                   'engine_sha256': hashlib.sha256(native_engine.read_bytes()).hexdigest()
                   if lio and native_engine.is_file() else 'not-used'}

    def _slam_cache_dir(inputs):
        # A settings-keyed raw cache preserves old datasets and invalidates SLAM
        # when input, sensor topics, engine or estimator configuration changes.
        return output_dir / f"slam_raw_{hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:20]}"

    def _slam_outputs(directory):
        pcd = directory / "pcd" / "all_raw_points.pcd"
        trj = directory / "result" / "Raven_3DMakerPro_Scan.txt"
        if not trj.is_file() and (directory / "result").is_dir():
            txts = sorted((directory / "result").glob("*.txt"))
            if txts:
                trj = txts[0]
        return pcd, trj

    # The map voxel adapts only for the default Raven LIO profile; timelapse profiles and eagle.yaml set their own.
    base_config_text = base_config.read_text(encoding='utf-8', errors='replace')
    base_map_voxel = _yaml_number(base_config_text, 'voxel_size')
    slam_max_velocity = _yaml_number(base_config_text, 'max_velocity')
    adaptive_map = bool(lio and not is_eagle and not timelapse_raven_profile and slam_dir is None
                        and base_map_voxel is not None and base_map_voxel < COARSE_MAP_VOXEL_M)
    coarse_map_reason = None
    if adaptive_map:
        from raven_app.bag_io import imu_motion_at_start
        start_motion = imu_motion_at_start(bag_path, imu_topic)
        run_record['slam_start_motion'] = start_motion
        if starts_in_motion(start_motion):
            coarse_map_reason = 'moving_start'
            print(f"[*] Recording starts in motion (gyro {start_motion['gyro_mean_rad_s']:.2f} rad/s, acceleration "
                  f"spread {start_motion['acc_std_m_s2']:.2f} m/s²): SLAM uses a {COARSE_MAP_VOXEL_M:g} m map voxel "
                  f"so it can start without a still period.")
        elif (_slam_cache_dir(slam_inputs) / SLAM_MAP_RETRY_MARKER).is_file():
            coarse_map_reason = 'runaway_retry'
            print(f"[*] SLAM diverged on this bag with the {base_map_voxel:g} m map voxel before; "
                  f"using {COARSE_MAP_VOXEL_M:g} m.")
    if coarse_map_reason:
        slam_inputs['coarse_map_voxel_m'] = COARSE_MAP_VOXEL_M

    if lio:
        slam_out = _slam_cache_dir(slam_inputs)
    raw_pcd, raw_trj = _slam_outputs(slam_out)

    profile_marker = slam_out / 'workflow_config.json'
    profile_matches = False
    if timelapse_raven_profile and profile_marker.is_file():
        try:
            profile_matches = json.loads(profile_marker.read_text(encoding='utf-8')) == expected_profile
        except (OSError, ValueError):
            profile_matches = False

    rebuild = set(rebuild or ())
    run_record['rebuild'] = sorted(rebuild)
    if 'slam' in rebuild and raw_pcd.is_file():
        print("[*] --rebuild slam: recomputing the SLAM although a cached result exists.")
    imported_slam = None
    if slam_dir is not None:
        slam_out, raw_pcd, raw_trj = _import_slam_dir(Path(slam_dir), output_dir)
        imported_slam = str(Path(slam_dir).resolve())
        run_record['slam_source'] = {'imported_from': imported_slam, 'directory': slam_out.name}
        print(f"[*] Using the SLAM output imported from {imported_slam} (FAST-LIVO2 not run).")

    def _run_slam_engine(slam_out):
        """Run FAST-LIVO2 into slam_out with the current slam_inputs; returns its (pcd, trajectory) paths."""
        raw_pcd, raw_trj = _slam_outputs(slam_out)
        profile_marker = slam_out / 'workflow_config.json'
        eng = engine()
        if not eng.is_file():
            raise FileNotFoundError(f"Native engine missing at {eng}; run tools/build_windows.ps1")

        # Clean up any partial/interrupted SLAM results that would block fastlivo2
        for partial_dir in (slam_out / "pcd", slam_out / "result", slam_out / "Colmap", slam_out / "image"):
            if partial_dir.is_dir():
                shutil.rmtree(partial_dir, ignore_errors=True)
        (slam_out / LEVEL_FILE).unlink(missing_ok=True)  # describes the output being replaced

        if is_eagle and (resources() / "FAST-LIVO2/config/eagle.yaml").is_file():
            config_path = resources() / "FAST-LIVO2/config/eagle.yaml"
        else:
            config_path = resources() / "FAST-LIVO2/config/raven.yaml"

        # Inject calib.json into FAST-LIVO2 and camera configs
        prepared_cfg = prepare_fastlivo_config(
            config_path, slam_out,
            project_dir=Path(bag_path).parent,
            calib_file=calib_json
        )
        config_path = prepared_cfg

        temporary_config = None
        if timelapse_raven_profile or lio:
            config_text = config_path.read_text(encoding='utf-8')
            if timelapse_raven_profile:
                config_text, n_surf = re.subn(r'filter_size_surf:\s*[\d\.]+',
                                              f"filter_size_surf: {expected_profile['filter_size_surf_m']}", config_text, count=1)
                config_text, n_vox = re.subn(r'voxel_size:\s*[\d\.]+',
                                             f"voxel_size: {expected_profile['voxel_size_m']}", config_text, count=1)
                n_layer = 1
                if 'max_layer' in expected_profile:
                    config_text, n_layer = re.subn(r'max_layer:\s*\d+', f"max_layer: {expected_profile['max_layer']}",
                                                   config_text, count=1)
                if n_surf != 1 or n_vox != 1 or n_layer != 1:
                    raise RuntimeError('Cannot build the timelapse Raven profile: missing filter_size_surf, voxel_size or max_layer')
            if lio:
                config_text, count = re.subn(r'(?m)^pcd_save:\s*$',
                                             'pcd_save:\n  scan_provenance_en: true', config_text, count=1)
                if count != 1:
                    raise RuntimeError('SLAM config lacks the required pcd_save section')
            if slam_inputs.get('coarse_map_voxel_m'):
                config_text, count = re.subn(r'voxel_size:\s*[\d\.]+',
                                             f"voxel_size: {slam_inputs['coarse_map_voxel_m']}", config_text, count=1)
                if count != 1:
                    raise RuntimeError('SLAM config lacks voxel_size')
            temporary_config = output_dir / f'.raven_timelapse_{time.time_ns()}.yaml'
            temporary_config.write_text(config_text, encoding='utf-8')
            config_path = temporary_config
            profile_marker.unlink(missing_ok=True)
            if raw_pcd.is_file() and raw_trj.is_file():
                print('[*] Existing SLAM output has no matching timelapse profile; recomputing it.')
            if timelapse_raven_profile:
                print(f"[*] Timelapse LIO profile '{slam_profile}': surface filter {expected_profile['filter_size_surf_m']} m, "
                      f"map voxel {expected_profile['voxel_size_m']} m"
                      + (f", {expected_profile['max_layer']} map layers." if 'max_layer' in expected_profile else '.'))

        camera_path = slam_out / "camera_raven.yaml"
        if not camera_path.is_file():
            camera_path = resources() / "FAST-LIVO2/config/camera_raven.yaml"

        # Determine bags for SLAM
        from raven_app.bag_io import find_adjacent_image_bag
        resolved_image_bag = image_bag_path or find_adjacent_image_bag(bag_path)
        vio_rotation = 0
        if not lio and resolved_image_bag and Path(resolved_image_bag).is_file():
            print(f"[*] VIO mode: fusing front camera stream from {Path(resolved_image_bag).name}")
            slam_bags = [bag_path, resolved_image_bag]
            # The VIO camera model is the factory (portrait) one: rotate frames to match it.
            bag_cameras = [c for c in third_cfgs if getattr(c, 'source_type', None) == 'bag']
            try:
                vio_rotation = (bag_cameras[0].image_rotation_deg if bag_cameras else
                                (_bag_camera_factory_calibration(bag_path, resolved_image_bag, calib_json,
                                                                 '/camera_front/image_raw')
                                 or {}).get('image_rotation_deg', 0))
            except Exception as e:
                print(f"[!] VIO frame orientation unknown, frames are passed as stored: {e}")
        else:
            slam_bags = [bag_path]

        cmd = [
            str(eng), "--input", "-", "--config", str(config_path),
            "--camera", str(camera_path), "--output", str(slam_out),
            "--threads", str(threads)
        ]
        if lio:
            cmd.append("--lio")

        slam_out.mkdir(parents=True, exist_ok=True)
        import threading
        from raven_app.bag_io import inspect_bags
        from raven_app.slam_engine_output import ENGINE_LOG, forward_engine_output
        scans = sum(c['messages'] for c in inspect_bags([bag_path])['connections'] if c['topic'] == lidar_topic)
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  **hidden_window_options()) as child:
                relay = threading.Thread(target=forward_engine_output, daemon=True,
                                         args=(child.stdout, slam_out / ENGINE_LOG, scans or None))
                relay.start()
                try:
                    export_bags(
                        slam_bags, child.stdin,
                        lidar_topic=lidar_topic,
                        imu_topic=imu_topic,
                        image_topic="/camera_front/image_raw" if not lio else None,
                        lio=lio, image_rotation_deg=vio_rotation
                    )
                except (BrokenPipeError, OSError):
                    pass
                try:
                    child.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                code = child.wait()
                relay.join(timeout=30)
                if code != 0:
                    raise RuntimeError(f"FAST-LIVO2 SLAM execution failed with exit code {code}")
            if timelapse_raven_profile and raw_pcd.is_file() and raw_trj.is_file():
                profile_marker.write_text(
                    json.dumps(expected_profile, indent=2) + '\n', encoding='utf-8')
            (slam_out/'input_config.json').write_text(json.dumps(slam_inputs, indent=2), encoding='utf-8')
        finally:
            if temporary_config is not None:
                temporary_config.unlink(missing_ok=True)
        return _slam_outputs(slam_out)

    if not imported_slam and raw_pcd.is_file() and level_interrupted(slam_out):
        print('[*] The SLAM output was left half-leveled by an interrupted run; recomputing it.')
    slam_sig = compute_slam_signature(
        bag_path,
        lio=bool(lio),
        lidar_topic=lidar_topic,
        imu_topic=imu_topic,
        timelapse_profile=slam_inputs.get('timelapse_profile'),
        revisit_refinement=bool(revisit_refinement),
        coarse_map_voxel_m=slam_inputs.get('coarse_map_voxel_m'),
    )
    slam_reused = False
    slam_cached_from_archive = False
    # Reuse archived SLAM (e.g. slam_cached unpacked from .lc360) when signature matches and not rebuilding
    if not imported_slam and 'slam' not in rebuild and not (raw_pcd.is_file() and raw_trj.is_file()):
        from raven_app.project import active_slam_dir as _find_active_slam
        archived_slam = _find_active_slam(output_dir)
        if archived_slam is not None and archived_slam.is_dir():
            arch_pcd, arch_trj = _slam_outputs(archived_slam)
            if is_stage_cached(output_dir, 'slam', slam_sig, [arch_pcd, arch_trj]):
                slam_out, raw_pcd, raw_trj = archived_slam, arch_pcd, arch_trj
                slam_reused = True
                slam_cached_from_archive = True
                print(f"[*] Reusing cached SLAM from .lc360 project ({slam_out.name}).")
    if not slam_reused:
        if imported_slam or (raw_pcd.is_file() and raw_trj.is_file() and 'slam' not in rebuild and (
                not timelapse_raven_profile or profile_matches) and not level_interrupted(slam_out)):
            slam_reused = True
            if not imported_slam:
                print(f"[*] Existing SLAM trajectory ({raw_trj.name}) and PCD found. Re-using output.")
        else:
            raw_pcd, raw_trj = _run_slam_engine(slam_out)

    if lio and not imported_slam and not slam_cached_from_archive:
        # A diverged filter runs off at the velocity cap and wrecks every later stage (SfM alignment, Δt, colors).
        cap_share = slam_velocity_cap_share(raw_trj, slam_max_velocity) if raw_trj.is_file() else None
        if cap_share is not None and cap_share > SLAM_RUNAWAY_CAP_SHARE and adaptive_map and not coarse_map_reason:
            print(f"[!] SLAM diverged: {cap_share:.0%} of the trajectory moves at the {slam_max_velocity:g} m/s cap. "
                  f"Re-running it with a {COARSE_MAP_VOXEL_M:g} m map voxel...", flush=True)
            (slam_out / SLAM_MAP_RETRY_MARKER).write_text(json.dumps(
                {'velocity_cap_share': cap_share, 'map_voxel_m': base_map_voxel,
                 'retry_map_voxel_m': COARSE_MAP_VOXEL_M}, indent=2) + '\n', encoding='utf-8')
            coarse_map_reason = 'runaway_retry'
            slam_inputs['coarse_map_voxel_m'] = COARSE_MAP_VOXEL_M
            slam_out = _slam_cache_dir(slam_inputs)
            raw_pcd, raw_trj = _slam_outputs(slam_out)
            if not (raw_pcd.is_file() and raw_trj.is_file()) or 'slam' in rebuild or level_interrupted(slam_out):
                raw_pcd, raw_trj = _run_slam_engine(slam_out)
            cap_share = slam_velocity_cap_share(raw_trj, slam_max_velocity) if raw_trj.is_file() else None
        if cap_share is not None and cap_share > SLAM_RUNAWAY_CAP_SHARE:
            print(f"[QUALITY WARNING] SLAM looks diverged: {cap_share:.0%} of the trajectory moves at the "
                  f"{slam_max_velocity:g} m/s velocity cap. The cloud is likely smeared; start the recording "
                  f"standing still for 3 s, or trim it to begin at a still moment.", flush=True)
        run_record['slam_map'] = {
            'map_voxel_m': slam_inputs.get('coarse_map_voxel_m') or (
                expected_profile['voxel_size_m'] if timelapse_raven_profile else base_map_voxel),
            'coarse_map_reason': coarse_map_reason, 'velocity_cap_share': cap_share,
            'max_velocity_m_s': slam_max_velocity, 'directory': slam_out.name}
        if raw_pcd.is_file() and raw_trj.is_file():
            # A start in motion tilts the map by the error of FAST-LIVO2's initial gravity estimate.
            try:
                run_record['gravity_level'] = level_slam_output(slam_out, raw_pcd, raw_trj,
                                                                log=lambda message: print(message, flush=True))
            except Exception as exc:
                print(f'[!] Warning: could not level the SLAM map to gravity ({exc}); keeping it as computed.',
                      flush=True)
                run_record['gravity_level'] = {'status': 'failed', 'reason': str(exc)}
        _persist_workflow_run(output_dir, run_record)

    if slam_cached_from_archive:
        run_record['slam_refinement'] = {'status': 'cached_from_archive', 'reason': 'Reused active SLAM from .lc360 project'}
    elif lio and revisit_refinement and imported_slam and not (slam_out / 'scan_ranges.csv').is_file():
        run_record['slam_refinement'] = {'status': 'skipped_imported',
                                         'reason': 'the imported SLAM output has no scan provenance (scan_ranges.csv)'}
        print('[*] Revisit refinement skipped: the imported SLAM has no scan_ranges.csv; colorization runs ungated.')
    elif lio and revisit_refinement:
        from raven_app.slam_refinement import refine, VERSION
        if not (slam_out / 'scan_ranges.csv').is_file():
            raise RuntimeError('SLAM output lacks exact scan provenance; recompute the raw SLAM in a fresh output directory')
        refinement_dir = output_dir / (f'slam_refined_{VERSION}_'
                                      f'{raw_pcd.stat().st_mtime_ns}_{raw_trj.stat().st_mtime_ns}')
        try:
            refinement = refine(slam_out, refinement_dir, log=lambda message: print(f'[*] {message}', flush=True))
        except Exception as exc:
            print(f'[!] Warning: Global SLAM refinement failed ({exc}); retaining raw SLAM geometry.', flush=True)
            refinement = {'status': 'rejected_geometry', 'failure_reason': str(exc), 'error': True}
        run_record['slam_refinement'] = refinement
        _persist_workflow_run(output_dir, run_record)
        if refinement.get('status') == 'accepted':
            slam_out = refinement_dir
            raw_pcd = Path(refinement['output_pcd'])
            raw_trj = Path(refinement['output_trajectory'])
            print('[+] Global SLAM correction accepted by independent geometry validation.')
        elif refinement.get('status') == 'no_supported_revisits':
            print('[*] No validated revisit correction; retaining raw SLAM geometry.')
        elif not refinement.get('error'):  # an error was reported above
            print('[!] Warning: Global SLAM refinement candidate rejected by geometry check; retaining raw SLAM geometry.')
    elif lio:
        run_record['slam_refinement'] = {'status': 'skipped_by_user',
                                          'reason': 'Fast path selected; global revisit optimization disabled by user'}
        print('[*] Fast path: Global revisit optimization (Loop Closure) skipped by user.')
    else:
        run_record['slam_refinement'] = {'status': 'unsupported_visual_mode',
                                          'reason': 'Exact world-frame scan provenance requires LiDAR + IMU mode'}
        print('[*] Global revisit correction requires LiDAR + IMU mode.')
    active_manifest = output_dir / 'active_slam.json'
    active_data = {'relative_directory': str(slam_out.relative_to(output_dir)),
                   'refinement_status': run_record['slam_refinement']['status']}
    active_temp = output_dir / '.active_slam.tmp'
    active_temp.write_text(json.dumps(active_data, indent=2), encoding='utf-8')
    active_temp.replace(active_manifest)

    # Temporal offset is already directly referenced to SLAM trajectory start
    # (t_lidar_rel_slam = t_bag - t_slam_start) by sync_via_gyro_cross_correlation.
    # Avoid adding slam_delay which causes longitudinal drift.
    if dt_override is None and raw_trj.is_file():
        print(f"[*] Verified temporal offset in SLAM trajectory reference: Δt = {dt_sync:.4f}s")
    bag_clocks = _apply_bag_camera_clocks(output_dir, third_cfgs, raw_trj, dt_sync) if raw_trj.is_file() else {}
    if bag_clocks and not has_insv and dt_override is None:
        # Without a primary video the bag camera clock is the main clock, and it is exact.
        dt_sync = next(iter(bag_clocks.values()))
        _apply_bag_camera_clocks(output_dir, third_cfgs, raw_trj, dt_sync)
        dt_locked = True
        run_record['resolved_dt_sync_seconds'] = float(dt_sync)
        run_record['dt_locked'] = True
        run_record['synchronization_source'] = 'rosbag_time_base'
        _persist_workflow_run(output_dir, run_record)
    for name, clock in bag_clocks.items():
        print(f"[*] {name}: bag timestamps give Δt = {clock:.4f}s in the SLAM trajectory reference")
    if raw_pcd.is_file() and raw_trj.is_file():
        record_stage(output_dir, 'slam', slam_sig, meta={
            'dir': slam_out.name,
            'refined': bool(revisit_refinement),
        })
    if slam_reused:
        emit_step_cached('slam', 'FAST-LIVO2 SLAM', f'Reusing {slam_out.name}')
    else:
        emit_step_done('slam', slam_out.name)

    # --------------------------------------------------------------------------
    # STAGE 4: SfM Alignment & Dynamic Spatial Extrinsics Recalibration
    # --------------------------------------------------------------------------
    sparse_bin = output_dir / "sparse" / "0" / "points3D.bin"
    stage4_sfm = (method in ("sfm", "all") or run_spirula or
                  (frames_changed and sparse_bin.is_file()))
    # Without a 360 video there is no cam0/cam1 rig to recalibrate.
    direct_sample_calibration_required = (
        method == 'direct' and (any(not _aux_camera_calibration_ready(c) for c in third_cfgs)
                                or (recalibrate and has_insv and not sparse_bin.is_file())))
    sample_sfm_required = direct_sample_calibration_required
    stage4_title = ("Multi-View SfM Alignment & Spatial Recalibration"
                    if stage4_sfm else
                    ("Direct trajectory + sample SfM rig calibration (full SfM skipped)"
                     if sample_sfm_required else
                     "Direct Trajectory Preparation (full SfM skipped)"))
    if stage4_sfm or recalibrate or third_cfgs:
        emit_step_start('sfm', stage4_title)
    print(f"\n[*] {stage4_title}...")
    from scripts import pipeline_auto_calibrator_and_colorizer as pipeline
    if third_cfgs:
        from raven_app.third_camera import (
            align_third_camera_to_rig,
            calibrate_third_camera_intrinsics,
            save_third_camera_config,
        )
    from raven_app.profile_manager import resolve_profile
    reference_profile = resolve_profile(profile, is_eagle=is_eagle)
    run_record['rig_profile'] = str(reference_profile) if reference_profile else None
    print(f"[*] Hardware rig profile: {reference_profile.name if reference_profile else 'none'}")
    if mask_persons:
        from raven_app.person_masks import resolve_mask_config
        mask_config = resolve_mask_config(mask_config, profile, is_eagle=is_eagle)
    calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, calib_json=calib_json, profile=profile)

    def _try_reuse_cached_masks() -> Path | None:
        """Reuse masks in `output_dir/masks` via content-based stage_cache (immune to mtime drift on unpack)."""
        if not mask_persons:
            return None
        from raven_app.person_masks import mask_path as _person_mask_path
        m_sig = compute_masks_signature(
            output_dir, backend=mask_backend, threshold=mask_threshold, margin=mask_margin, mask_config=mask_config
        )
        m_dir = output_dir / 'masks'
        if not is_stage_cached(output_dir, 'masks', m_sig, [m_dir / 'manifest.json']):
            return None
        img_root = output_dir / 'images'
        imgs = [p for p in img_root.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        if len(imgs) >= 2 and all(_person_mask_path(p, img_root, m_dir).is_file() for p in imgs):
            return m_dir
        return None

    rebuild_sfm = 'sfm' in rebuild
    if rebuild_sfm and (output_dir / 'sparse').is_dir():
        # Moved, not deleted: a failed rebuild must not fall back to the stale model silently.
        previous = output_dir / f"sparse.previous_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        (output_dir / 'sparse').rename(previous)
        sparse_bin = output_dir / "sparse" / "0" / "points3D.bin"
        print(f"[*] --rebuild sfm: previous SfM model moved to {previous.name}")
    if (method in ("sfm", "all") or run_spirula or rebuild_sfm or (frames_changed and sparse_bin.is_file())) and (
            not sparse_bin.is_file() or frames_changed):
        print("[*] Running Spirula SfM (Vulkan GPU Headless)...")
        sfm_masks = Path(masks_dir).resolve() if masks_dir is not None else None
        if mask_persons:
            reused_pre = _try_reuse_cached_masks()
            if reused_pre is not None:
                sfm_masks = reused_pre
                print(f"[*] Reusing cached person masks before SfM from {reused_pre}")
            else:
                # The operator walks with the rig: matched as a static object, they split and bend the
                # reconstruction. Stage 5 reuses these masks from their manifest.
                print("[*] Generating person masks before SfM so no keypoint lands on the operator...")
                from raven_app.person_masks import generate_person_masks
                sfm_masks = generate_person_masks(
                    output_dir, model_path=mask_model, threshold=mask_threshold, margin=mask_margin,
                    mask_config=mask_config, backend=mask_backend)
                m_sig = compute_masks_signature(
                    output_dir, backend=mask_backend, threshold=mask_threshold, margin=mask_margin, mask_config=mask_config
                )
                record_stage(output_dir, 'masks', m_sig, meta={'count': dir_image_count(sfm_masks, ('.png',))})
        if dt_locked and raw_trj.is_file() and raw_pcd.is_file():
            try:
                from raven_app.sky_masks import prepare_sfm_sky_masks
                sfm_masks = prepare_sfm_sky_masks(
                    output_dir, calib, fps=fps, dt_sync=dt_sync,
                    base_masks_dir=sfm_masks, threads=min(12, max(4, os.cpu_count() or 8)),
                )
            except Exception as exc:
                print(f"[!] Pre-SfM sky masking skipped: {exc}")
        try:
            rebuilt = pipeline.run_spirula_sfm_auto(
                output_dir, auxiliary_cameras=third_cfgs, force_rebuild=frames_changed or rebuild_sfm,
                masks_dir=sfm_masks)
            if frames_changed and not rebuilt:
                raise RuntimeError("SfM rebuild failed after video frames changed")
        except Exception as e:
            if frames_changed:
                raise
            print(f"[!] Spirula SfM run notice: {e}")
        finally:
            # Transient pre-SfM sky+person masks are only needed while Spirula runs
            if (output_dir / 'sfm_masks').is_dir():
                shutil.rmtree(output_dir / 'sfm_masks', ignore_errors=True)

    sparse_bin = output_dir / "sparse" / "0" / "points3D.bin"
    if sparse_bin.is_file() and third_cfgs:
        print("[*] Calibrating auxiliary camera intrinsics from the shared SfM model...")
        intrinsic_cameras = []
        for camera in third_cfgs:
            if ((camera.calibration_report or {}).get('intrinsics') or {}).get('source') == 'factory_calibration':
                intrinsic_cameras.append(camera)
                continue
            try:
                camera = calibrate_third_camera_intrinsics(output_dir, camera)
                print(f"[+] {camera.camera_name}: intrinsics fitted from SfM")
            except Exception as e:
                print(f"[!] {camera.camera_name} intrinsics remain uncalibrated: {e}")
            intrinsic_cameras.append(camera)
        third_cfgs = intrinsic_cameras
        save_third_camera_config(
            third_cfgs, output_dir / "third_camera_calibrated.json")

    sfm_align_sig = compute_sfm_alignment_signature(
        output_dir, fps=fps, dt_sync=dt_sync, dt_locked=dt_locked,
        recalibrate=recalibrate, method=method, profile=profile,
        calib_json=calib_json, third_cfgs=third_cfgs,
    )
    sfm_align_reused = False
    if sparse_bin.is_file() and not (method == 'direct' and third_cfgs):
        req_align_paths = [output_dir / 'colmap_to_lidar_alignment.json']
        if recalibrate and (output_dir / 'rig_calibration.json').is_file():
            req_align_paths.append(output_dir / 'rig_calibration.json')
        if (
            not frames_changed
            and not rebuild_sfm
            and 'slam' not in rebuild
            and is_stage_cached(output_dir, 'sfm', sfm_align_sig, req_align_paths)
        ):
            sfm_meta = (get_stage_entry(output_dir, 'sfm') or {}).get('meta') or {}
            if 'dt_sync' in sfm_meta:
                dt_sync = float(sfm_meta['dt_sync'])
            if recalibrate and (output_dir / 'rig_calibration.json').is_file():
                calib = output_dir / 'rig_calibration.json'
            sfm_align_reused = True
            print("[*] Reusing cached SfM-to-LiDAR alignment and rig calibration.")
        else:
            sfm_alignment_failed = False
            timelapse_fallback_allowed = (
                bool(dt_locked)
                and calib is not None
                and Path(calib).is_file()
                and validate_calibration_file(calib, reference_profile=reference_profile)
            )
            print("[*] Performing Metric Sim(3) Alignment (Spirula COLMAP -> LiDAR Ground Truth)...")
            try:
                align_data = pipeline.align_colmap_to_lidar(
                    output_dir, fps=fps, dt_hint=dt_sync,
                    dt_search_halfwidth=0.0 if dt_locked else 2.0,
                    reference_profile=reference_profile)
                alignment_valid = (
                    align_data.get('quality_status') != 'rejected'
                    and align_data.get('valid') is not False
                )
                timelapse_dt = (timelapse_alignment_dt(output_dir, align_data)
                                if alignment_valid and dt_override is None else None)
                if timelapse_dt is not None:
                    # Timelapse frames carry capture-clock times; the gyro offset belongs to the video clock.
                    print(f"[*] Timelapse frames: using the calibrated capture-clock offset Δt = {timelapse_dt:.4f}s "
                          f"(gyro/IMU Δt = {dt_sync:.4f}s kept for reference)")
                    run_record['imu_dt_sync_seconds'] = float(dt_sync)
                    dt_sync = timelapse_dt
                elif alignment_valid and not dt_locked:
                    dt_sync = float(align_data.get("dt_sync_seconds", dt_sync))
                elif alignment_valid:
                    print(f"[*] Sim(3) alignment solved at the locked time offset Δt = {dt_sync:.4f}s")
                else:
                    print(f"[*] Sim(3) alignment is invalid/rejected; keeping IMU-based time synchronization Δt = {dt_sync:.4f}s")
                rmse_cm = align_data.get('trajectory_rmse_cm')
                if rmse_cm is not None and rmse_cm > 2.0:
                    print(f"[QUALITY WARNING] SfM-to-FAST-LIVO2 trajectory RMSE is {rmse_cm:.2f} cm; "
                          "this is above the requested 1.5–2 cm wall-thickness precision.")
                    print("[QUALITY WARNING] SfM alignment calibrates camera poses; geometric correction is independently validated in the SLAM stage.")
            except Exception as e:
                sfm_alignment_failed = True
                if is_timelapse and not timelapse_fallback_allowed:
                    raise RuntimeError(f'Timelapse alignment failed: {e}') from e
                if is_timelapse and timelapse_fallback_allowed:
                    (output_dir / "colmap_to_lidar_alignment.json").write_text(
                        json.dumps({
                            'quality_status': 'rejected',
                            'valid': False,
                            'frame_time_source': 'insv_timelapse',
                            'rejection_reason': str(e),
                        }, indent=2),
                        encoding='utf-8',
                    )
                    run_record['timelapse_direct_fallback'] = {
                        'stage': 'alignment',
                        'reason': str(e),
                        'dt_sync_seconds': float(dt_sync),
                        'synchronization_source': run_record.get('synchronization_source'),
                        'calibration': str(calib),
                    }
                    _persist_workflow_run(output_dir, run_record)
                    print(
                        f"[!] Timelapse SfM alignment failed ({e}); falling back to direct SLAM trajectory + "
                        f"calibrated rig (Δt = {dt_sync:.4f}s, source={run_record.get('synchronization_source')})."
                    )
                else:
                    print(f"[!] Metric alignment notice: {e}")

            if recalibrate:
                if sfm_alignment_failed:
                    calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, calib_json=calib_json, profile=profile)
                    print(f"[*] Skipping SfM-based rig recalibration after alignment failure; using: {calib}")
                else:
                    print("[*] Auto-Recalibrating spatial mounting extrinsics (T_LC0, T_LC1) from SfM...")
                    try:
                        cal_res = pipeline.recalibrate_from_sfm(output_dir, fps=fps, reference_profile=reference_profile)
                        if cal_res is None or not (output_dir / "rig_calibration.json").is_file():
                            calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, profile=profile)
                            print(f"[*] Recalibration was rejected or unavailable; using: {calib}")
                        else:
                            calib = output_dir / "rig_calibration.json"
                    except Exception as e:
                        if is_timelapse and not timelapse_fallback_allowed:
                            raise RuntimeError(f'Timelapse rig calibration failed: {e}') from e
                        if is_timelapse and timelapse_fallback_allowed:
                            run_record['timelapse_direct_fallback'] = {
                                'stage': 'rig_calibration',
                                'reason': str(e),
                                'dt_sync_seconds': float(dt_sync),
                                'synchronization_source': run_record.get('synchronization_source'),
                                'calibration': str(calib),
                            }
                            _persist_workflow_run(output_dir, run_record)
                            print(
                                f"[!] Timelapse SfM rig calibration failed ({e}); falling back to calibrated rig "
                                f"(Δt = {dt_sync:.4f}s, source={run_record.get('synchronization_source')})."
                            )
                        else:
                            print(f"[!] Extrinsics recalibration notice: {e}")
                        calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, calib_json=calib_json, profile=profile)
            if (output_dir / 'colmap_to_lidar_alignment.json').is_file():
                record_stage(output_dir, 'sfm', sfm_align_sig, meta={
                    'dt_sync': float(dt_sync),
                    'calib': str(calib.name) if calib else '',
                })

    if method == 'direct' and (recalibrate or third_cfgs) and (
            not sparse_bin.is_file() or bool(third_cfgs)) and (has_insv or sample_sfm_required):
        print("[*] Per-session rig calibration requires a bounded SfM sample; "
              "the full SfM reconstruction remains skipped.")
        try:
            third_cfgs = _calibrate_aux_cameras_from_sample_sfm(
                output_dir, third_cfgs, fps, dt_sync, reference_profile=reference_profile)
            calib = output_dir / 'rig_calibration.json'
            reasons = calibration_gate_failures(calib, reference_profile=reference_profile)
            if reasons and not third_cfgs:
                quarantine = output_dir / 'rig_calibration.rejected.json'
                calib.replace(quarantine)
                (output_dir / 'calibracao_rigida_auto.json').unlink(missing_ok=True)
                calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, calib_json=calib_json, profile=profile)
                run_record['sample_sfm_rig'] = {'status': 'rejected', 'reasons': reasons}
                print(f"[!] Sample-SfM rig rejected ({'; '.join(reasons)}); quarantined to {quarantine.name}, using {calib.name}")
            elif reasons:
                print(f"[!] Sample-SfM rig is implausible ({'; '.join(reasons)}); kept because auxiliary cameras were calibrated against it")
            if not dt_locked and calib.name == 'rig_calibration.json':
                dt_sync = float(json.loads(calib.read_text(encoding='utf-8'))['dt_sync_seconds'])
        except Exception as e:
            run_record.update(
                status='failed',
                failure={'stage': 'sample_sfm_rig_calibration', 'reason': str(e)},
            )
            _persist_workflow_run(output_dir, run_record)
            for camera in third_cfgs:
                report = dict(camera.calibration_report or {})
                report['camera_name'] = camera.camera_name
                report['sample_sfm'] = {
                    **(report.get('sample_sfm', {}) or {}),
                    'status': 'failed', 'reason': str(e),
                }
                camera.calibration_report = report
            if third_cfgs:
                from raven_app.third_camera import save_third_camera_config
                save_third_camera_config(third_cfgs, output_dir / 'third_camera_calibrated.json')
            raise RuntimeError(
                f'Required per-session sample SfM camera calibration failed: {e}') from e

    calibrated_cameras = []
    pending_aux_cameras = []
    updated_third_cfgs = []
    full_sfm_pose_support_records = {}
    for third_cfg in third_cfgs:
        report = third_cfg.calibration_report or {}
        sample_status = report.get('sample_sfm', {}).get('status')
        if sample_status in {'complete', 'rejected', 'failed', 'skipped',
                             'per_image_sfm_pose_support'}:
            pose_support_ready = _aux_camera_pose_support_ready(
                output_dir, third_cfg, require_sfm_source_signature=stage4_sfm)
            rigid_ready = _aux_camera_calibration_ready(third_cfg)
            if rigid_ready or (pose_support_ready and not stage4_sfm):
                calibrated_cameras.append(third_cfg)
                updated_third_cfgs.append(third_cfg)
                continue
            if not stage4_sfm:
                reason = (report.get('sample_sfm', {}).get('reason') or
                          report.get('extrinsics', {}).get('reason') or
                          'sample-SfM calibration did not pass quality gates')
                print(f"[!] Skipping {third_cfg.camera_name} in point-cloud colorization: {reason}")
                updated_third_cfgs.append(third_cfg)
                continue
            action = ('refreshing' if pose_support_ready else 'replacing stale')
            print(f"[*] {third_cfg.camera_name} per-image SfM poses are {action} from the "
                  "current aligned model.")
        print(f"\n[*] Calibrating {third_cfg.camera_name} intrinsics and rig extrinsics...")
        try:
            third_cfg = align_third_camera_to_rig(
                output_dir, third_cfg, rig_profile_path=calib, fps=fps)
        except Exception as e:
            print(f"[!] {third_cfg.camera_name} calibration notice: {e}")
            report = dict(third_cfg.calibration_report or {})
            report['camera_name'] = third_cfg.camera_name
            report['calibration_attempt'] = {'status': 'failed', 'reason': str(e)}
            if report.get('extrinsics', {}).get('status') != 'calibrated':
                report['extrinsics'] = {
                    'status': 'uncalibrated',
                    'source': 'calibration attempt',
                    'camera_name': third_cfg.camera_name,
                    'reason': str(e),
                }
            third_cfg.calibration_report = report
        updated_third_cfgs.append(third_cfg)
        if _aux_camera_calibration_ready(third_cfg):
            calibrated_cameras.append(third_cfg)
        elif stage4_sfm:
            support_record, support_reason = _full_sfm_aux_pose_support_record(
                output_dir, third_cfg)
            if support_record is not None:
                full_sfm_pose_support_records[third_cfg.camera_name] = support_record
                print(f"[+] {third_cfg.camera_name}: {len(support_record['poses'])} exact registered "
                      "SfM poses are valid for this accepted LiDAR alignment; "
                      "rigid offset/baseline remain uncalibrated.")
            else:
                print(f"[!] {third_cfg.camera_name} per-image SfM poses not accepted: {support_reason}")
    third_cfgs = updated_third_cfgs
    if full_sfm_pose_support_records:
        try:
            from raven_app.auxiliary_pose_support import write_auxiliary_pose_support

            source_signatures = {
                json.dumps(record['sfm_pose_source_signature'], sort_keys=True)
                for record in full_sfm_pose_support_records.values()
            }
            if len(source_signatures) != 1:
                raise ValueError('Auxiliary cameras were aligned against different COLMAP models')
            sfm_source_signature = next(iter(full_sfm_pose_support_records.values()))[
                'sfm_pose_source_signature']
            support_path = write_auxiliary_pose_support(
                output_dir, full_sfm_pose_support_records,
                sfm_source_signature=sfm_source_signature)
            for camera in third_cfgs:
                record = full_sfm_pose_support_records.get(camera.camera_name)
                if record is None:
                    continue
                report = dict(camera.calibration_report or {})
                reason = ((report.get('extrinsics') or {}).get('reason')
                          or 'a rigid per-camera clock offset and baseline were not established')
                report['sample_sfm'] = {
                    **(report.get('sample_sfm') or {}),
                    'status': 'per_image_sfm_pose_support',
                    'method': 'registered_full_sfm_poses_aligned_to_lidar',
                    'reason': reason,
                    'registered_views': len(record['poses']),
                    'alignment_quality_status': 'accepted',
                    'alignment_rmse_cm': record.get('alignment_rmse_cm'),
                    'pose_support_path': str(support_path.relative_to(output_dir)),
                }
                camera.calibration_report = report
            print(f"[+] Accepted exact registered auxiliary poses from the current full SfM model: "
                  f"{support_path}")
        except (OSError, ValueError, TypeError) as exc:
            print(f"[!] Could not publish full-SfM auxiliary pose support: {exc}")
    if third_cfgs:
        save_third_camera_config(third_cfgs, output_dir / "third_camera_calibrated.json")
        support_required_for_run = stage4_sfm
        calibrated_cameras = [
            camera for camera in third_cfgs
            if (_aux_camera_calibration_ready(camera)
                or _aux_camera_pose_support_ready(
                    output_dir, camera,
                    require_sfm_source_signature=support_required_for_run))
        ]
        failed_cameras = [camera for camera in third_cfgs
                          if camera not in calibrated_cameras]
        if (failed_cameras and method == 'direct' and rig_refine == 'photometric'
                and all(_refinable_aux_camera(camera) for camera in failed_cameras)):
            pending_aux_cameras = failed_cameras
            print("[*] Auxiliary camera calibration deferred to the photometric rig refinement: "
                  + ', '.join(camera.camera_name for camera in failed_cameras))
            failed_cameras = []
        if failed_cameras:
            reasons = []
            for camera in failed_cameras:
                report = camera.calibration_report or {}
                reason = ((report.get('sample_sfm', {}) or {}).get('reason')
                          or (report.get('extrinsics', {}) or {}).get('reason')
                          or (report.get('time_offset', {}) or {}).get('reason')
                          or 'intrinsics, time offset, or metric extrinsics were not calibrated')
                reasons.append(f'{camera.camera_name}: {reason}')
            message = ('Enabled auxiliary cameras must all pass calibration or have fresh '
                       'registered SfM poses before colorization: ' + '; '.join(reasons))
            run_record.update(status='failed', failure={
                'stage': 'auxiliary_camera_calibration', 'reason': message})
            _persist_workflow_run(output_dir, run_record)
            raise RuntimeError(message)

    if stage4_sfm or recalibrate or third_cfgs:
        if sfm_align_reused:
            emit_step_cached('sfm', stage4_title, 'Reusing cached alignment & calibration')
        else:
            emit_step_done('sfm', 'Alignment & calibration ready')

    # --------------------------------------------------------------------------
    # STAGE 5: Person-mask generation & moving-object removal
    # --------------------------------------------------------------------------
    active_masks_dir = masks_dir
    if mask_persons:
        reused_masks = _try_reuse_cached_masks()
        if reused_masks is not None:
            active_masks_dir = reused_masks
            n_cached_masks = dir_image_count(active_masks_dir, ('.png',))
            emit_step_cached('masks', 'Generate person masks', f'Reusing {n_cached_masks} cached masks')
            print(f"[*] Reusing {n_cached_masks} cached person masks from {active_masks_dir}")
        else:
            emit_step_start('masks', 'Generate person masks')
            print("\n[*] Generating RF-DETR person masks before colorization...")
            from raven_app.person_masks import generate_person_masks
            active_masks_dir = generate_person_masks(
                output_dir, model_path=mask_model,
                threshold=mask_threshold, margin=mask_margin,
                mask_config=mask_config, backend=mask_backend
            )
            m_sig = compute_masks_signature(
                output_dir, backend=mask_backend, threshold=mask_threshold, margin=mask_margin, mask_config=mask_config
            )
            record_stage(output_dir, 'masks', m_sig, meta={'count': dir_image_count(active_masks_dir, ('.png',))})
            emit_step_done('masks', str(active_masks_dir.name) if active_masks_dir else 'ready')
    elif active_masks_dir is not None:
        active_masks_dir = Path(active_masks_dir).resolve()
        if not active_masks_dir.is_dir():
            raise FileNotFoundError(f"Person mask directory does not exist: {active_masks_dir}")
        emit_step_cached('masks', 'Generate person masks', f'Reusing {active_masks_dir.name}')
        print(f"[*] Reusing person masks from {active_masks_dir}")
    if active_masks_dir is not None:
        print(f"[*] Person masks: {active_masks_dir}")
    if operator_radius > 0:
        print(f"[*] Operator removal radius: {operator_radius:.3f} m (person-mask agreement with planar-surface protection)")
    if remove_dynamic:
        dyn_sig = compute_dynamic_filter_signature(output_dir)
        dyn_marker = output_dir / 'dynamic_filter' / 'report.json'
        if 'slam' not in rebuild and is_stage_cached(output_dir, 'dynamic_filter', dyn_sig, [dyn_marker]):
            emit_step_cached('dynamic_filter', 'Remove moving objects', 'Reusing filtered SLAM cloud')
            print("[*] Reusing cached moving-object filter result.")
        else:
            emit_step_start('dynamic_filter', 'Remove moving objects')
            # Runs on the SLAM cloud alone, before any colorizer loads it, so every
            # exported cloud (deliverables and the 3DGS seed taken from them) is clean.
            print("[*] Removing moving objects from the SLAM cloud (ray carving)...")
            from raven_app.dynamic_filter import run_dynamic_filter
            try:
                run_dynamic_filter(output_dir)
                if dyn_marker.is_file():
                    record_stage(output_dir, 'dynamic_filter', dyn_sig)
                emit_step_done('dynamic_filter', 'Moving objects removed')
            except (OSError, ValueError) as exc:
                emit_step_skipped('dynamic_filter', str(exc))
                print(f"[!] Moving-object removal skipped: {exc}")
        if active_masks_dir is None:
            print("[!] People standing still need person masks (--mask-persons); only moving objects are removed")

    # --------------------------------------------------------------------------
    # STAGE 6: Point Cloud Colorization (fully cached when inputs unchanged)
    # --------------------------------------------------------------------------
    cloud_state_before = {p: p.stat().st_mtime_ns for p in deliverables_dir.iterdir()
                          if p.is_file() and p.suffix.lower() in {'.las', '.laz', '.ply', '.pcd'}}

    # Quality gate: evaluate SfM alignment and rig calibration
    align_file = output_dir / "colmap_to_lidar_alignment.json"
    alignment_valid = True
    if align_file.is_file():
        try:
            with open(align_file, "r", encoding="utf-8") as f:
                al_data = json.load(f)
            if al_data.get("quality_status") == "rejected" or al_data.get("valid") is False:
                rmse_cm = float(al_data.get("trajectory_rmse_cm", al_data.get("trajectory_rmse_m", 0.0) * 100.0))
                print(f"[QUALITY GATE] SfM alignment is rejected ({al_data.get('rejection_reason') or f'RMSE = {rmse_cm:.1f} cm'}).")
                print("[QUALITY GATE] Colorizing with the direct rigid method and the validated calibration or hardware profile instead of the SfM poses...")
                alignment_valid = False
        except Exception as e:
            print(f"[!] Warning checking alignment gate: {e}")
            alignment_valid = False
    elif method in ("sfm", "all"):
        alignment_valid = False

    selected_image_names = None
    coverage_report = None
    if coverage_mode != 'off':
        from raven_app.camera_selector import (
            SELECTION_FILE,
            load_camera_selection,
            load_dataset_cameras,
            save_camera_selection,
            select_cameras,
        )
        if coverage_mode == 'manual':
            sel_path = Path(coverage_selection) if coverage_selection is not None else (output_dir / SELECTION_FILE)
            loaded_sel = load_camera_selection(sel_path)
            selected_image_names = set(loaded_sel['selected_images'])
            coverage_report = {
                'mode': 'manual',
                'scope': coverage_scope,
                'selection_file': str(sel_path),
                'selected_count': len(selected_image_names),
                'total_count': int(loaded_sel.get('total_count', len(selected_image_names))),
                'metrics': loaded_sel.get('metrics', {}),
            }
            print(f"[*] Image coverage selection (manual): {len(selected_image_names)} image(s) from {sel_path.name}")
        else:
            views, cloud_xyz, _meta = load_dataset_cameras(
                output_dir, fps=fps, dt_sync=dt_sync, calib_path=calib,
                third_cameras=third_cfgs, prefer_sfm=(method in ('sfm', 'all') and alignment_valid),
            )
            if views:
                sel_result = select_cameras(
                    views,
                    mode=coverage_mode,
                    points_xyz=cloud_xyz,
                    overlap_threshold=coverage_overlap,
                    views_per_point=coverage_views,
                    target_coverage_pct=coverage_target,
                    every_n=coverage_every_n,
                    percentage=coverage_percent,
                    max_images=coverage_max_images,
                    min_distance_m=coverage_min_distance,
                    time_window=(time_window if coverage_scope == 'all' and time_window and time_window > 0 else None),
                )
                sel_path = save_camera_selection(output_dir / SELECTION_FILE, sel_result)
                selected_image_names = set(sel_result.selected_names)
                coverage_report = {
                    'mode': coverage_mode,
                    'scope': coverage_scope,
                    'selection_file': str(sel_path),
                    'selected_count': sel_result.selected_count,
                    'total_count': sel_result.total_count,
                    'metrics': sel_result.metrics,
                }
                cov_str = (
                    f" · {sel_result.metrics['surface_coverage_pct']:.1f}% surface coverage"
                    if 'surface_coverage_pct' in sel_result.metrics else ""
                )
                print(
                    f"[*] Image coverage selection ({coverage_mode}, scope={coverage_scope}): "
                    f"{sel_result.selected_count} / {sel_result.total_count} image(s) "
                    f"({100.0 - sel_result.metrics.get('reduction_pct', 0.0):.1f}% kept{cov_str})"
                )
            else:
                print("[!] Image coverage selection skipped: no posed images could be loaded yet")
        if coverage_report is not None:
            run_record['camera_selection'] = coverage_report
            _persist_workflow_run(output_dir, run_record)

    colorize_include_images = selected_image_names if coverage_scope == 'all' else None

    def aligned_photos():
        """The photos of this run, aligned with each other and the scan; None: as they are."""
        if not photo_alignment or method == 'direct' or not (alignment_valid or sparse_bin.is_file()):
            return None
        from raven_app.photo_alignment import align_photos
        result = align_photos(
            output_dir, calib, fps, dt_sync, active_masks_dir,
            include_images=colorize_include_images,
        )
        run_record['photo_alignment'] = {'status': 'not_used'} if result is None else result.report
        _persist_workflow_run(output_dir, run_record)
        return result

    calib = adapt_calibration_to_frames(calib, output_dir)
    from raven_app.project import find_colored_cloud
    existing_colored_cloud = find_colored_cloud(output_dir)
    colorize_sig = compute_colorize_signature(
        output_dir,
        method=method,
        fps=fps,
        dt_sync=dt_sync,
        calib_path=calib,
        use_vulkan=use_vulkan,
        masks_dir=active_masks_dir,
        operator_radius=operator_radius,
        photometric=photometric,
        photometric_params=photometric_params,
        time_window=time_window,
        remove_dynamic=remove_dynamic,
        rig_refine=rig_refine,
        photo_alignment=photo_alignment,
        coverage_mode=coverage_mode,
        coverage_scope=coverage_scope,
        selected_images=colorize_include_images,
        third_cfgs=third_cfgs,
    )
    colorize_reused = (
        'colorize' not in rebuild
        and 'slam' not in rebuild
        and existing_colored_cloud is not None
        and is_stage_cached(output_dir, 'colorize', colorize_sig, [existing_colored_cloud])
    )

    aligned = None
    if colorize_reused:
        print(f"\n[*] Point Cloud Colorization: reusing cached colored cloud ({existing_colored_cloud.name})")
        emit_step_cached('colorize', 'Point-cloud colorization', f'Reusing {existing_colored_cloud.name}')
        # Load cached aligned photos handle (instant, no resampling) if needed for COLMAP export
        if (export_colmap or densify in ('openmvs', 'roma')) and photo_alignment and method != 'direct' and (alignment_valid or sparse_bin.is_file()):
            aligned = aligned_photos()
    else:
        emit_step_start('colorize', 'Point-cloud colorization')
        print("\n[*] Running Point Cloud Colorization...")
        sfm_done = False
        # SfM projection serves the 360 rig; bag cameras without one are colorized by their
        # calibrated rigid mount, which the per-image SfM poses (Sim3-aligned) cannot beat.
        if method in ("sfm", "all") and sparse_bin.is_file() and alignment_valid and has_insv:
            try:
                aligned = aligned_photos()
                pipeline.colorize_via_spirula_sfm(
                    output_dir, fps=fps, use_vulkan=use_vulkan,
                    masks_dir=active_masks_dir, operator_radius=operator_radius,
                    photometric=photometric, photometric_params=photometric_params,
                    time_window=time_window, remove_dynamic=remove_dynamic, aligned=aligned,
                    calib_json_path=calib, include_images=colorize_include_images,
                )
                sfm_done = True
            except Exception as e:
                print(f"[!] SfM colorization notice: {e}")

        if method in ("direct", "all") or (method == "sfm" and not sfm_done):
            if not alignment_valid or not validate_calibration_file(calib, reference_profile=reference_profile):
                calib = resolve_calibration_file(output_dir, is_eagle=is_eagle, calib_json=calib_json, profile=profile)
                print(f"[*] Direct Rigid colorization using resolved calibration: {calib}")
            else:
                calib = adapt_calibration_to_frames(calib, output_dir)
            if rig_refine != 'none':
                rigid_aux = [camera for camera in third_cfgs
                             if camera in pending_aux_cameras or _aux_camera_calibration_ready(camera)]
                refine_init = (
                    Path(calib_json) if calib_json
                    else (
                        Path(calib)
                        if (calib and Path(calib).name == 'rig_calibration.json'
                            and validate_calibration_file(calib, reference_profile=reference_profile))
                        else reference_profile
                    )
                )
                calib, dt_sync, refined_aux = _refine_rig_for_colorization(
                    output_dir, calib, dt_sync, run_record, mode=rig_refine,
                    init_calibration=refine_init,
                    fix_dt=dt_override is not None, masks_dir=active_masks_dir,
                    reference_profile=reference_profile, aux_cameras=rigid_aux)
                if refined_aux:
                    by_name = {camera.camera_name: camera for camera in refined_aux}
                    third_cfgs = [by_name.get(camera.camera_name, camera) for camera in third_cfgs]
                    from raven_app.third_camera import save_third_camera_config
                    save_third_camera_config(third_cfgs, output_dir / "third_camera_calibrated.json")
                    calibrated_cameras = [by_name.get(camera.camera_name, camera) for camera in calibrated_cameras]
                    calibrated_cameras += [by_name[camera.camera_name] for camera in pending_aux_cameras
                                           if camera.camera_name in by_name
                                           and _aux_camera_calibration_ready(by_name[camera.camera_name])]
                _persist_workflow_run(output_dir, run_record)
            unresolved = [camera.camera_name for camera in pending_aux_cameras
                          if camera.camera_name not in {c.camera_name for c in calibrated_cameras}]
            if unresolved:
                message = ('Enabled auxiliary cameras must all pass calibration before colorization; '
                           'the photometric rig refinement did not calibrate: ' + ', '.join(unresolved))
                run_record.update(status='failed', failure={
                    'stage': 'auxiliary_camera_calibration', 'reason': message})
                _persist_workflow_run(output_dir, run_record)
                raise RuntimeError(message)
            aligned = aligned_photos()
            pipeline.colorize_via_direct_rigid(
                output_dir, calib, fps=fps, dt_override=dt_sync, use_vulkan=use_vulkan,
                masks_dir=active_masks_dir, operator_radius=operator_radius,
                photometric=photometric, photometric_params=photometric_params,
                third_camera=calibrated_cameras, time_window=time_window,
                remove_dynamic=remove_dynamic, aligned=aligned,
                include_images=colorize_include_images,
            )
        fresh_cloud = find_colored_cloud(output_dir)
        # Recompute signature if photo_alignment or rig_refine updated files during colorization
        colorize_sig_after = compute_colorize_signature(
            output_dir,
            method=method,
            fps=fps,
            dt_sync=dt_sync,
            calib_path=calib,
            use_vulkan=use_vulkan,
            masks_dir=active_masks_dir,
            operator_radius=operator_radius,
            photometric=photometric,
            photometric_params=photometric_params,
            time_window=time_window,
            remove_dynamic=remove_dynamic,
            rig_refine=rig_refine,
            photo_alignment=photo_alignment,
            coverage_mode=coverage_mode,
            coverage_scope=coverage_scope,
            selected_images=colorize_include_images,
            third_cfgs=third_cfgs,
        )
        if fresh_cloud is not None:
            record_stage(output_dir, 'colorize', colorize_sig_after, meta={'cloud': fresh_cloud.name})
            existing_colored_cloud = fresh_cloud
        emit_step_done('colorize', existing_colored_cloud.name if existing_colored_cloud else 'complete')

    # --------------------------------------------------------------------------
    # STAGE 7: Georeferencing & Deliverables (fully incremental & reusable)
    # --------------------------------------------------------------------------
    if process_gps:
        emit_step_start('georef', 'GPS & automatic georeferencing')
        if (has_insv and insv_path) or gps_files:
            print("\n[GPS] Extracting GPS metadata and selected formats...")
            produced = [p for p in deliverables_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in {'.las', '.laz', '.ply', '.pcd'}
                        and (p not in cloud_state_before or p.stat().st_mtime_ns != cloud_state_before[p])]
            if not produced and existing_colored_cloud is not None:
                produced = [existing_colored_cloud]
            gps_result = run_gps_georeference(
                insv_path=insv_path if has_insv else None, gps_files=gps_files, bag_path=bag_path,
                deliverables_dir=deliverables_dir, gps_formats=gps_formats, geo_formats=geo_formats,
                candidate_clouds=produced, trajectory_path=raw_trj, dt_sync=dt_sync)
            print(f"[GPS] Metadata saved in {deliverables_dir / 'gps'}")
            run_record['gps'] = {'source': gps_result['source'],
                                 'status': gps_result['gps_report'].get('status')}
            emit_step_done('georef', 'GPS & georeferencing complete' if gps_result['source']
                           else 'No valid GPS')
        else:
            print("\n[GPS] Skipping GPS metadata extraction (no INSV video, GPS bag or RTK file found).")
            emit_step_skipped('georef', 'No INSV video, GPS bag or RTK file')

    # Packaging Colored Cloud Deliverables
    print("\n[*] Packaging Deliverables...")
    if not export_ply and not export_pcd:
        print("[*] No cloud format selected; keeping the PLY so the colorized cloud is not lost.")
        export_ply = True
    produced_clouds = [p for p in deliverables_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in {'.ply', '.pcd'}
                       and (p not in cloud_state_before or p.stat().st_mtime_ns != cloud_state_before[p])]
    for f in produced_clouds:
        if (f.suffix.lower() == '.ply' and not export_ply) or (f.suffix.lower() == '.pcd' and not export_pcd):
            try:
                f.unlink()
            except Exception:
                pass
    # If colorization was reused and user newly requested .PCD, convert directly from cached .PLY
    if export_pcd and colorize_reused and existing_colored_cloud is not None:
        has_pcd = any(p.is_file() and p.suffix.lower() == '.pcd' for p in deliverables_dir.iterdir())
        if not has_pcd:
            emit_step_start('export_pcd', 'Export colored cloud (.PCD)')
            from raven_app.cloud_export import save_cloud
            from raven_app.cloud_io import load_cloud
            pcd_out = deliverables_dir / f'{existing_colored_cloud.stem}.pcd'
            save_cloud(load_cloud(existing_colored_cloud), pcd_out, formats='pcd', overwrite=True)
            print(f"[+] Exported cached colored cloud to PCD: {pcd_out}")
            emit_step_done('export_pcd', pcd_out.name)

    # 3DGS / COLMAP dataset (reused when cached; also materialized automatically when Dense/Mesh is requested)
    need_colmap = bool(export_colmap) or densify in ('openmvs', 'roma')
    if need_colmap:
        calib = adapt_calibration_to_frames(calib, output_dir)
        pose_src = 'direct' if (method == 'direct' or (not alignment_valid and aligned is None)) else 'ba'
        colmap_dir = Path(colmap_export_dir) if colmap_export_dir else (output_dir / 'colmap_3dgs')
        colmap_sig = compute_colmap_signature(
            output_dir,
            calib_path=calib,
            fps=fps,
            dt_sync=dt_sync,
            masks_dir=active_masks_dir,
            third_cfgs=third_cfgs,
            seed_percent=seed_percent,
            pose_source=pose_src,
            selected_images=selected_image_names,
            cloud_path=existing_colored_cloud,
        )
        colmap_req = [colmap_dir / 'sparse' / '0' / 'images.txt', colmap_dir / 'sparse' / '0' / 'cameras.txt']
        if existing_colored_cloud is not None and (colmap_dir / 'points3D.ply').exists():
            colmap_req.append(colmap_dir / 'points3D.ply')
        colmap_reusable = (
            colmap_export_dir is None
            and 'colmap' not in rebuild
            and 'colorize' not in rebuild
            and 'slam' not in rebuild
            and is_stage_cached(output_dir, 'colmap_3dgs', colmap_sig, colmap_req)
        )
        if colmap_reusable:
            emit_step_cached('colmap_3dgs', '3DGS / COLMAP dataset', 'Reusing cached 3DGS dataset')
            print(f"[*] Reusing cached COLMAP/3DGS dataset in {colmap_dir}")
        else:
            emit_step_start('colmap_3dgs', '3DGS / COLMAP dataset')
            export_colmap_3dgs(output_dir, calib, fps=fps, dt_sync=dt_sync,
                               masks_dir=active_masks_dir, third_camera=third_cfgs,
                               seed_percent=seed_percent,
                               pose_source=pose_src,
                               export_path=colmap_export_dir, aligned=aligned,
                               include_images=selected_image_names,
                               selection_report=coverage_report)
            if colmap_export_dir is None:
                record_stage(output_dir, 'colmap_3dgs', colmap_sig, meta={'seed_percent': float(seed_percent)})
            emit_step_done('colmap_3dgs', '3DGS dataset ready')

        if densify == 'roma':
            emit_step_start('dense_roma', 'Dense matching (RoMa v2)')
            from raven_app.config import get_spirula_bin
            from raven_app.dense_fusion import densify_colmap_export
            try:
                run_record['densification'] = densify_colmap_export(colmap_dir, get_spirula_bin(), preset=densify_preset)
                emit_step_done('dense_roma', 'RoMa v2 densification complete')
            except Exception as exc:
                run_record['densification'] = {'status': 'failed', 'reason': str(exc)}
                print(f"[!] RoMa v2 densification failed ({exc}); the LiDAR seed is unchanged.")
                emit_step_skipped('dense_roma', str(exc))
            _persist_workflow_run(output_dir, run_record)
        elif densify == 'openmvs':
            ext_dir_hint = None
            if resolved_project_file is not None:
                from raven_app.project import load_workspace_state
                from raven_app.project_archive import resolve_deliverables_dir
                ext_dir_hint = resolve_deliverables_dir(
                    resolved_project_file, deliverables_out_dir, workspace_state=load_workspace_state(output_dir)
                )
            run_record['densification'] = _run_openmvs_deliverables(
                output_dir, colmap_dir,
                dense_quality=dense_quality,
                dense_mesh=dense_mesh,
                optimize_glb=optimize_glb,
                keep_dense_work=keep_dense_work,
                rebuild=rebuild,
                run_record=run_record,
                deliverables_out_dir=ext_dir_hint,
            )
            _persist_workflow_run(output_dir, run_record)

    ext_deliv_dir: Optional[Path] = None
    if resolved_project_file is not None:
        from raven_app.project import load_workspace_state
        from raven_app.project_archive import materialize_project_deliverables, resolve_deliverables_dir
        ext_deliv_dir = resolve_deliverables_dir(
            resolved_project_file, deliverables_out_dir, workspace_state=load_workspace_state(output_dir)
        )
        emit_step_start('export_deliverables', 'Export final deliverables')
        materialize_project_deliverables(
            output_dir,
            ext_deliv_dir,
            export_ply=export_ply,
            export_pcd=export_pcd,
            export_colmap=export_colmap,
            process_gps=process_gps,
            densify=densify,
            dense_mesh=dense_mesh,
        )
        emit_step_done('export_deliverables', ext_deliv_dir.name)

    # Update project manifest and (when working on a single-file .lc360 archive) repack atomically
    emit_step_start('project_save', 'Save .lc360 project' if resolved_project_file else 'Update project manifest')
    try:
        from raven_app.project import write_project
        resolved_scanner = str(scanner or '').strip()
        if resolved_scanner.lower() in ('', 'auto'):
            detected_scanner = str(bag_detected.get('scanner_type') or '').strip()
            resolved_scanner = '' if detected_scanner.lower() in ('', 'generic') else detected_scanner
        write_project(output_dir, dt_sync=float(dt_sync), scanner=resolved_scanner,
                      rig_profile=str(profile or ''), insv=str(insv_path or ''),
                      app_version=__version__, run={
                          'run_id': run_record.get('run_id') or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'),
                          'completed_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                          'deliverables': [p.name for p in sorted(deliverables_dir.iterdir()) if p.is_file()]})
        print(f"[+] Project updated: {output_dir / 'project.json'}")
    except Exception as exc:
        print(f"[!] Project file not written: {exc}")

    if resolved_project_file is not None:
        try:
            from raven_app.project_archive import sync_workspace_to_archive
            sync_workspace_to_archive(output_dir, resolved_project_file)
        except Exception as exc:
            print(f"[!] Could not sync .lc360 project archive: {exc}")
    emit_step_done('project_save', resolved_project_file.name if resolved_project_file else 'project.json')

    print("\n[+] Deliverables currently in folder:")
    for deliv_item in sorted(deliverables_dir.iterdir()):
        if deliv_item.is_file():
            print(f"    - {deliv_item.name} ({deliv_item.stat().st_size / 1e6:.1f} MB)")

    elapsed = time.time() - t_start
    run_record.update(
        status='complete',
        completed_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        elapsed_seconds=round(elapsed, 3),
        resolved_dt_sync_seconds=float(dt_sync),
        calibration_used=_workflow_path_snapshot(calib),
        auxiliary_calibration=[camera.to_dict() for camera in third_cfgs],
    )
    _persist_workflow_run(output_dir, run_record)
    print("\n" + "=" * 80)
    print(f" [SUCCESS] Unified Workflow Complete in {elapsed:.1f}s!")
    if resolved_project_file is not None:
        print(f" Project file saved:  {resolved_project_file}")
    if ext_deliv_dir is not None:
        print(f" Deliverables folder: {ext_deliv_dir}")
    if resolved_project_file is None:
        print(f" Deliverables saved in: {deliverables_dir}")
    print("=" * 80)
    return 0
