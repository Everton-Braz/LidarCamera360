"""3DMakerPro Raven Max: side cameras, clocks, profile, masks and scanner GPS/RTK (synthetic data only).

GPS fixes here are synthetic: the real capture's RTK file never had a fix and its GPS bag is empty.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from raven_app import bag_io, scanner_gps as sg

ROOT = Path(__file__).resolve().parent.parent
T_LEFT = [[-0.3510997975424486, -0.8122506335967414, 0.4658088023935824, 0.0316],
          [0.003940333275149366, -0.4987566088656137, -0.8667331301424642, -0.0712],
          [0.9363297527790795, -0.30247438459242304, 0.1783138825949977, -0.0519], [0, 0, 0, 1]]
T_RIGHT = [[-0.3251973919982676, 0.8190983098239369, -0.4725723384637478, -0.0153],
           [-0.007945846633685805, -0.5020840295293045, -0.8647823372461365, -0.0712],
           [-0.9456127747438691, -0.2774699733938546, 0.16978484651468317, -0.0177], [0, 0, 0, 1]]
T_FRONT = [[-0.9996, 0.0222, -0.0169, -0.0068], [0.0037, -0.4937, -0.8696, -0.0698],
           [-0.0277, -0.8694, 0.4934, -0.0025], [0, 0, 0, 1]]


def _calib(sides):
    info = {'left': ([1132.3, 0, 1418.4, 0, 1133.2, 2052.2, 0, 0, 1], T_LEFT),
            'right': ([1129.9, 0, 1542.8, 0, 1130.4, 1999.0, 0, 0, 1], T_RIGHT),
            'front': ([1123.5, 0, 1542.6, 0, 1124.2, 2110.5, 0, 0, 1], T_FRONT)}
    return {'camera_info': {s: {'K': info[s][0], 'coeff': [-0.04, -0.003, 0.0017, -0.0003]} for s in sides},
            'out_put': {s: {'transform_matrix': info[s][1]} for s in sides}}


def _write_bag(path, topics):
    """topics: {topic: (msgtype, [(record_ns, msg_dict)])} with msg built by the typestore."""
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    Path(path).unlink(missing_ok=True)
    with Writer(path) as writer:
        conns = {t: writer.add_connection(t, mt, typestore=store) for t, (mt, _) in topics.items()}
        rows = sorted((ns, t, msg) for t, (_, items) in topics.items() for ns, msg in items)
        for ns, topic, msg in rows:
            writer.write(conns[topic], ns, store.serialize_ros1(msg, topics[topic][0]))
    return store


def _header(store, stamp_s):
    Header, Time = store.types['std_msgs/msg/Header'], store.types['builtin_interfaces/msg/Time']
    return Header(seq=0, stamp=Time(sec=int(stamp_s), nanosec=int(round((stamp_s % 1) * 1e9))), frame_id='x')


def _imu_bag(path, header_start, record_start, n=400, rate=200.0):
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    Imu, Vec, Quat = (store.types['sensor_msgs/msg/Imu'], store.types['geometry_msgs/msg/Vector3'],
                      store.types['geometry_msgs/msg/Quaternion'])
    items = []
    for i in range(n):
        h = header_start + i / rate
        rec = record_start + i / rate
        items.append((int(rec * 1e9), Imu(header=_header(store, h), orientation=Quat(x=0., y=0., z=0., w=1.),
                                          orientation_covariance=np.zeros(9), angular_velocity=Vec(x=0., y=0., z=0.),
                                          angular_velocity_covariance=np.zeros(9),
                                          linear_acceleration=Vec(x=0., y=0., z=9.8),
                                          linear_acceleration_covariance=np.zeros(9))))
    _write_bag(path, {'/imu': ('sensor_msgs/msg/Imu', items)})


def _jpeg(width=64, height=48):
    import cv2
    ok, buf = cv2.imencode('.jpg', np.full((height, width, 3), 120, np.uint8))
    return np.frombuffer(buf.tobytes(), np.uint8)


def _image_bag(path, topics, header_start, record_start, n=40, rate=4.0):
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    CI = store.types['sensor_msgs/msg/CompressedImage']
    data = _jpeg(64, 48)
    spec = {}
    for topic in topics:
        items = [(int((record_start + i / rate) * 1e9),
                  CI(header=_header(store, header_start + i / rate), format='jpeg', data=data)) for i in range(n)]
        spec[topic] = ('sensor_msgs/msg/CompressedImage', items)
    _write_bag(path, spec)


class SideCalibrationTests(unittest.TestCase):
    def _factory(self, calib, topic, tmp):
        from raven_app.workflow import _bag_camera_factory_calibration
        path = Path(tmp) / 'calib.json'
        path.write_text(json.dumps(calib))
        with mock.patch('raven_app.bag_io.first_image_size', return_value=(4000, 3000)):
            return _bag_camera_factory_calibration(Path(tmp) / 'LIDAR.bag', 'IMAGE.bag', path, topic)

    def test_side_comes_from_the_topic_and_gets_its_own_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            left = self._factory(_calib(['left', 'right']), '/camera_left/image_raw', tmp)
            right = self._factory(_calib(['left', 'right']), '/camera_right/image_raw', tmp)
        self.assertEqual((left['side'], right['side']), ('left', 'right'))
        self.assertAlmostEqual(left['intrinsics']['cx'], 1418.4)
        self.assertAlmostEqual(right['intrinsics']['cx'], 1542.8)
        self.assertEqual((left['image_rotation_deg'], right['image_rotation_deg']), (270, 270))
        np.testing.assert_allclose(np.array(left['T_lidar_to_cam']) @ np.array(T_LEFT), np.eye(4), atol=1e-9)
        self.assertFalse(np.allclose(left['T_lidar_to_cam'], right['T_lidar_to_cam']))

    def test_a_side_is_never_given_another_sides_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self._factory(_calib(['left']), '/camera_right/image_raw', tmp))
            self.assertIsNone(self._factory(_calib(['left', 'right']), '/camera_front/image_raw', tmp))

    def test_front_behaviour_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            for topic in ('/camera_front/image_raw', '/cam'):
                front = self._factory(_calib(['front']), topic, tmp)
                self.assertEqual(front['side'], 'front')
                self.assertAlmostEqual(front['intrinsics']['cy'], 2110.5)

    def test_raven_max_is_recognised_by_its_calib_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            bag = Path(tmp) / 'LIDAR_x.bag'
            self.assertFalse(bag_io.is_raven_max_capture(bag))
            (Path(tmp) / 'calibration').mkdir()
            calib = Path(tmp) / 'calibration' / 'calib.json'
            calib.write_text(json.dumps({'camera_info': {'left': {}, 'right': {}}}))
            self.assertTrue(bag_io.is_raven_max_capture(bag))
            calib.write_text(json.dumps({'camera_info': {'front': {}}}))
            self.assertFalse(bag_io.is_raven_max_capture(bag))

    def test_camera_side_from_topic(self):
        self.assertEqual(bag_io.camera_side_from_topic('/camera_left/image_raw'), 'left')
        self.assertEqual(bag_io.camera_side_from_topic('/camera_right/image/compressed'), 'right')
        self.assertIsNone(bag_io.camera_side_from_topic('/cam'))
        self.assertIsNone(bag_io.camera_side_from_topic('/leftover/image'))


class OrderAndClockTests(unittest.TestCase):
    def test_topics_are_ordered_front_left_right_then_bag_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            bag = Path(tmp) / 'IMAGE_x.bag'
            _image_bag(bag, ['/camera_right/image_raw', '/extra/image', '/camera_left/image_raw',
                             '/camera_front/image_raw'], 1000.0, 1000.0, n=2)
            topics = [t['topic'] for t in bag_io.discover_bag_image_topics(bag)]
        self.assertEqual(topics, ['/camera_front/image_raw', '/camera_left/image_raw',
                                  '/camera_right/image_raw', '/extra/image'])

    def test_clock_conversion_when_the_clocks_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            lidar, image = Path(tmp) / 'LIDAR_x.bag', Path(tmp) / 'IMAGE_x.bag'
            _imu_bag(lidar, header_start=1.7e9, record_start=1.7e9 + 58000000.5)
            _image_bag(image, ['/camera_left/image_raw'], header_start=1.7e9 + 58000000.0 + 0.1,
                       record_start=1.7e9 + 58000000.2)
            bag_io._clock_cache.clear()
            clock = bag_io.bag_clock_conversion(lidar, image)
        self.assertTrue(clock['differs'])
        self.assertAlmostEqual(clock['lidar_offset_s'], 58000000.5, places=3)
        self.assertAlmostEqual(clock['image_offset_s'], 0.1, places=3)   # latency, not a clock
        self.assertAlmostEqual(clock['shift_s'], -58000000.5, places=3)
        self.assertAlmostEqual(clock['lidar_start_s'], 1.7e9, places=2)
        self.assertIn('shifted', clock['message'])

    def test_equal_clocks_change_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            lidar, image = Path(tmp) / 'LIDAR_x.bag', Path(tmp) / 'IMAGE_x.bag'
            _imu_bag(lidar, header_start=1.7e9, record_start=1.7e9 + 0.05)
            _image_bag(image, ['/camera_front/image_raw'], 1.7e9 - 3.0, 1.7e9 - 2.9)
            bag_io._clock_cache.clear()
            clock = bag_io.bag_clock_conversion(lidar, image)
            self.assertFalse(clock['differs'])
            self.assertEqual(clock['shift_s'], 0.0)
            self.assertIsNone(bag_io.vio_unavailable_reason(lidar, image))

    def test_vio_falls_back_without_a_front_camera_or_with_other_clocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            lidar, image = Path(tmp) / 'LIDAR_x.bag', Path(tmp) / 'IMAGE_x.bag'
            _imu_bag(lidar, 1.7e9, 1.7e9 + 58000000.5)
            _image_bag(image, ['/camera_left/image_raw'], 1.7e9 + 58000000.0, 1.7e9 + 58000000.2)
            self.assertIn('no front camera', bag_io.vio_unavailable_reason(lidar, image))
            _image_bag(image, ['/camera_front/image_raw'], 1.7e9 + 58000000.0, 1.7e9 + 58000000.2)
            bag_io._clock_cache.clear()
            self.assertIn('clocks differ', bag_io.vio_unavailable_reason(lidar, image))

    def test_extraction_converts_times_and_drops_frames_outside_the_lidar_range(self):
        from raven_app.third_camera import ThirdCameraConfig
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lidar, image = tmp / 'LIDAR_x.bag', tmp / 'IMAGE_x.bag'
            # LiDAR header clock 1.7e9 .. +2 s; the image bag (host clock) starts 5 s before the LiDAR record
            _imu_bag(lidar, 1.7e9, 1.7e9 + 58000000.0, n=400, rate=200.0)
            _image_bag(image, ['/camera_left/image_raw'], 1.7e9 + 58000000.0 - 5.0, 1.7e9 + 58000000.0 - 5.0,
                       n=40, rate=4.0)   # frames at -5 .. +4.75 s of LiDAR record time
            bag_io._clock_cache.clear()
            cfg = ThirdCameraConfig(camera_name='cam2', source_path=str(image), source_type='bag',
                                    source_stream_index=0, fps=4.0, lidar_bag_path=str(lidar))
            # leftovers of an older extraction (more frames, unusable times) must not survive
            old = tmp / 'ds' / 'images' / 'cam2'
            old.mkdir(parents=True)
            (old / 'frame_000099.jpg').write_bytes(b'old')
            (tmp / 'ds' / 'images' / 'frames.json').write_text(json.dumps(
                {'schema': 1, 'timestamps': {'cam2/frame_000099.jpg': 5.8e7, 'cam0/keep.jpg': 1.0}}))
            paths, stamps = bag_io.extract_bag_auxiliary_frames(cfg, tmp / 'ds')
            self.assertFalse((old / 'frame_000099.jpg').exists())
            kept = json.loads((tmp / 'ds' / 'images' / 'frames.json').read_text())['timestamps']
            self.assertNotIn('cam2/frame_000099.jpg', kept)
            self.assertIn('cam0/keep.jpg', kept)
            times = sorted(stamps.values())
            self.assertTrue(times)
            self.assertGreaterEqual(times[0], -0.5 - 1e-6)
            self.assertLessEqual(times[-1], 2.0 + 0.5 + 1e-6)
            self.assertLess(len(paths), 40)
            manifest = json.loads((tmp / 'ds' / 'images' / 'frames.json').read_text())
            self.assertAlmostEqual(manifest['time_origins']['cam2'], 1.7e9, places=2)
            # a cache hit needs the same topic/clock signature (version bumped)
            self.assertEqual(manifest['signature_cam2']['version'], 3)
            self.assertEqual(manifest['signature_cam2']['topic'], '/camera_left/image_raw')

    def test_extraction_with_unrelated_bags_fails_clearly(self):
        from raven_app.third_camera import ThirdCameraConfig
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lidar, image = tmp / 'LIDAR_x.bag', tmp / 'IMAGE_x.bag'
            _imu_bag(lidar, 1.7e9, 1.7e9 + 58000000.0, n=400)
            _image_bag(image, ['/camera_left/image_raw'], 1.7e9 + 58000000.0 + 600, 1.7e9 + 58000000.0 + 600)
            bag_io._clock_cache.clear()
            cfg = ThirdCameraConfig(camera_name='cam2', source_path=str(image), source_type='bag',
                                    source_stream_index=0, fps=4.0, lidar_bag_path=str(lidar))
            with self.assertRaisesRegex(RuntimeError, 'overlaps the LiDAR bag'):
                bag_io.extract_bag_auxiliary_frames(cfg, tmp / 'ds')


class ProfileAndMaskTests(unittest.TestCase):
    def test_shipped_profile_loads_and_validates(self):
        from raven_app.rig_profile import SCANNER_PRESETS, load_profile, validate_profile
        profile = load_profile(ROOT / 'configs' / 'profiles' / 'raven_max.json')
        self.assertEqual(validate_profile(profile), [])
        self.assertEqual(profile.name, '3DMakerPro Raven Max')
        self.assertEqual([c.name for c in profile.auxiliary[0].cameras], ['cam2', 'cam3'])
        self.assertEqual({c.image_rotation_deg for c in profile.auxiliary[0].cameras}, {270})
        self.assertEqual(SCANNER_PRESETS['raven_max']['lidar_topic'], '/vanjee_722z')
        self.assertEqual(profile.scanner['preset'], 'raven_max')

    def test_profile_cameras_match_the_factory_calibration_derivation(self):
        from raven_app.rig_profile import load_profile
        profile = load_profile(ROOT / 'configs' / 'profiles' / 'raven_max.json')
        cam2, cam3 = profile.camera('cam2'), profile.camera('cam3')
        self.assertAlmostEqual(cam2.intrinsics['cx'], 1418.39, places=1)
        self.assertAlmostEqual(cam3.intrinsics['cx'], 1542.84, places=1)
        self.assertFalse(np.allclose(cam2.T, cam3.T))

    def test_aux_profile_fills_rotation_for_a_camera_without_calibration(self):
        from raven_app.rig_profile import apply_profile_to_aux_cameras, load_profile
        from raven_app.third_camera import ThirdCameraConfig
        profile = load_profile(ROOT / 'configs' / 'profiles' / 'raven_max.json')
        cfgs = [ThirdCameraConfig(camera_name='cam2', source_type='bag'), ThirdCameraConfig(camera_name='cam3', source_type='bag')]
        out = apply_profile_to_aux_cameras(cfgs, profile, log=lambda *_: None)
        self.assertEqual([c.image_rotation_deg for c in out], [270, 270])
        self.assertEqual(out[0].camera_model, 'OPENCV_FISHEYE')

    def test_mask_config_loads_for_both_cameras_and_covers_the_rim_and_corners(self):
        from raven_app.person_masks import normalize_mask_config, static_keep_mask
        data = json.loads((ROOT / 'configs' / 'profiles' / 'raven_max.json').read_text(encoding='utf-8'))
        config = normalize_mask_config(data['mask_settings'])
        for camera in ('cam2', 'cam3'):
            keep = static_keep_mask((4000, 3000), camera, config)
            self.assertEqual(keep[5, 5], 0)               # black corner
            self.assertEqual(keep[3990, 1500], 0)         # below the lens circle / handle
            self.assertEqual(keep[2000, 1500], 255)       # scene centre
            self.assertEqual(keep[1000, 300], 255)        # scene
            self.assertTrue(0.55 < (keep > 0).mean() < 0.80)

    def test_mask_orientation_guard_detects_portrait_landscape_mismatch(self):
        from raven_app.person_masks import image_orientation, mask_orientation_mismatch, normalize_mask_config
        self.assertEqual(image_orientation((4000, 3000)), 'portrait')
        self.assertEqual(image_orientation((3000, 4000)), 'landscape')
        self.assertEqual(image_orientation((1000, 1000)), 'square')
        cfg = normalize_mask_config({'image_aspect_by_camera': {'cam2': 'landscape'}})
        self.assertEqual(cfg['image_aspect_by_camera'], {'cam2': 'landscape'})
        self.assertIsNone(mask_orientation_mismatch(cfg, 'cam2', (3000, 4000)))
        self.assertIsNone(mask_orientation_mismatch(cfg, 'cam3', (4000, 3000)))
        msg = mask_orientation_mismatch(cfg, 'cam2', (4000, 3000))
        self.assertIn('landscape', msg)
        self.assertIn('portrait', msg)
        with self.assertRaises(ValueError):
            normalize_mask_config({'image_aspect_by_camera': {'cam2': 'diagonal'}})

    def test_prune_unreferenced_colmap_cameras_drops_dummy_cam0(self):
        from raven_app.workflow import _prune_unreferenced_colmap_cameras
        with tempfile.TemporaryDirectory() as tmp:
            sparse = Path(tmp)
            (sparse / 'cameras.txt').write_text(
                '# Camera list\n'
                '1 EQUIRECTANGULAR 7680 3840 7680 3840\n'
                '3 OPENCV_FISHEYE 3000 4000 1132 1133 1418 2052 0 0 0 0\n'
                '4 OPENCV_FISHEYE 3000 4000 1129 1130 1542 1999 0 0 0 0\n',
                encoding='utf-8',
            )
            (sparse / 'images.txt').write_text(
                '# Image list\n'
                '1 1 0 0 0 0 0 0 3 cam2/frame_000001.jpg\n\n'
                '2 1 0 0 0 0 0 0 4 cam3/frame_000001.jpg\n\n',
                encoding='utf-8',
            )
            removed = _prune_unreferenced_colmap_cameras(sparse)
            self.assertEqual(removed, 1)
            lines = [l for l in (sparse / 'cameras.txt').read_text(encoding='utf-8').splitlines() if l and not l.startswith('#')]
            self.assertEqual([l.split()[0] for l in lines], ['3', '4'])

    def test_lichtfeld_mcap_builds_calibration_from_raven_max_aux_pair(self):
        from raven_app.lichtfeld_mcap_export import build_tersus_calibration_json, _detect_camera_pair_from_frames
        calib = json.loads((ROOT / 'configs' / 'profiles' / 'raven_max.json').read_text(encoding='utf-8'))
        cal_json, stats = build_tersus_calibration_json(calib)
        self.assertEqual([c['name'] for c in cal_json['cameras']], ['left', 'right'])
        self.assertEqual(cal_json['cameras'][0]['width'], 3000)
        self.assertEqual(cal_json['cameras'][0]['height'], 4000)
        self.assertEqual(cal_json['cameras'][0]['distortion']['model'], 'OPENCV_FISHEYE')
        self.assertEqual(stats, {'left_fit_rms_px': 0.0, 'right_fit_rms_px': 0.0})
        R_lc_left = np.array(calib['auxiliary_cameras'][0]['T_lidar_to_cam2_rigid_4x4'])[:3, :3]
        R_cl_left = np.array(cal_json['cameras'][0]['transform_from_lidar']['rotation'])
        np.testing.assert_allclose(R_cl_left @ R_lc_left, np.eye(3), atol=1e-9)
        R_lc_right = np.array(calib['auxiliary_cameras'][1]['T_lidar_to_cam3_rigid_4x4'])[:3, :3]
        R_cl_right = np.array(cal_json['cameras'][1]['transform_from_lidar']['rotation'])
        np.testing.assert_allclose(R_cl_right @ R_lc_right, np.eye(3), atol=1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            fj = Path(tmp) / 'frames.json'
            fj.write_text(json.dumps({'timestamps': {'cam2/frame_000001.jpg': 0.0, 'cam3/frame_000001.jpg': 0.0}}), encoding='utf-8')
            self.assertEqual(_detect_camera_pair_from_frames(fj), ('cam2', 'cam3'))


def _nmea(body):
    check = 0
    for ch in body:
        check ^= ord(ch)
    return f'${body}*{check:02X}'


GGA_FIX = _nmea('GNGGA,120000.00,2330.0000,S,04640.0000,W,4,18,0.6,760.5,M,-5.0,M,1.0,0001')
RMC_FIX = _nmea('GNRMC,120000.00,A,2330.0000,S,04640.0000,W,1.2,45.0,181226,,,R,V')
GGA_NOFIX = _nmea('GNGGA,,,,,,0,,,,,,,,')
RMC_NOFIX = _nmea('GNRMC,,V,,,,,,,,,,N,V')


class NmeaTests(unittest.TestCase):
    def test_rtk_fixed_ranks_above_float_and_estimated(self):
        from raven_app.scanner_gps import quality_rank
        self.assertEqual(sorted([0, 6, 1, 2, 5, 4], key=quality_rank), [0, 6, 1, 2, 5, 4])

    def test_checksum(self):
        self.assertTrue(sg.nmea_checksum_ok(GGA_FIX))
        self.assertFalse(sg.nmea_checksum_ok(GGA_FIX[:-2] + '00'))
        self.assertFalse(sg.nmea_checksum_ok('$GNGGA,1,2'))

    def test_file_with_rtk_fix_keeps_quality_and_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'RTK_x.bin'
            path.write_text('\r\n'.join([GGA_NOFIX, RMC_NOFIX, GGA_FIX, RMC_FIX]) + '\r\n')
            report = sg.read_scanner_gps(path)
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['counts']['epochs'], 2)
        fix = report['fixes'][0]
        self.assertEqual(fix['fix_quality'], 4)
        self.assertTrue(report['rtk'])
        self.assertAlmostEqual(fix['latitude_deg'], -23.5)
        self.assertAlmostEqual(fix['longitude_deg'], -46.6666667, places=5)
        self.assertAlmostEqual(fix['altitude_m'], 760.5)
        self.assertEqual(fix['timestamp_utc'][:10], '2026-12-18')

    def test_file_without_any_fix_is_a_normal_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'RTK_x.bin'
            path.write_text('\r\n'.join([GGA_NOFIX, RMC_NOFIX] * 5) + '\r\n')
            report = sg.read_scanner_gps(path)
            info = sg.scanner_gps_info(report)
        self.assertEqual(report['status'], 'no_valid_gps')
        self.assertEqual(report['counts']['epochs'], 5)
        self.assertIn('none has a fix', report['reason'])
        self.assertEqual(info['records'], [])

    def test_bad_checksum_is_counted_and_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'RTK_x.bin'
            path.write_text('\n'.join([GGA_FIX[:-2] + '00', RMC_FIX]) + '\n')
            report = sg.read_scanner_gps(path)
        self.assertEqual(report['counts']['bad_checksum'], 1)
        self.assertEqual(report['status'], 'no_valid_gps')

    def test_placement_on_the_lidar_clock_uses_epoch_index_then_median_utc(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lidar = tmp / 'LIDAR_x.bag'
            _imu_bag(lidar, header_start=1000.0, record_start=1000.0 + 5000.0, n=1001, rate=10.0)   # 100 s
            lines = []
            utc0 = 1797595200.0      # 2026-12-18 12:00:00 UTC
            for k in range(101):
                if 20 <= k < 40:     # a stretch with a float/fixed solution, 1 Hz like the file
                    t = utc0 + k
                    hh, mm, ss = int(t % 86400 // 3600), int(t % 3600 // 60), t % 60
                    stamp = f'{hh:02d}{mm:02d}{ss:05.2f}'
                    lines += [_nmea(f'GNGGA,{stamp},2330.0000,S,04640.0000,W,5,12,0.9,760.0,M,-5.0,M,1.0,0001'),
                              _nmea(f'GNRMC,{stamp},A,2330.0000,S,04640.0000,W,1.0,0.0,181226,,,R,V')]
                else:
                    lines += [GGA_NOFIX, RMC_NOFIX]
            (tmp / 'RTK_x.bin').write_text('\r\n'.join(lines) + '\r\n')
            report = sg.read_scanner_gps(tmp / 'RTK_x.bin', lidar)
        timing = report['timing']
        # epoch k (0..100) sits at LiDAR time 1000 + k: UTC - trajectory clock is constant for every fix
        self.assertAlmostEqual(timing['utc_minus_trajectory_clock_s'], utc0 - 1000.0, delta=0.15)
        self.assertEqual(len(report['fixes']), 20)
        self.assertIn('uniform', timing['assumption'])
        info = sg.scanner_gps_info(report)
        times = sg.scanner_gps_timing(info, trajectory_t0=1010.0)
        self.assertEqual(times['dt_sync'], 0.0)
        from raven_app.true_north import _timed_fixes
        placed = _timed_fixes({**info, 'records': info['records']}, times['dt_sync'], times['capture_origin_s'])
        self.assertAlmostEqual(placed[0][0], 1020.0 - 1010.0, delta=0.15)


class ScannerGpsBagTests(unittest.TestCase):
    def _navsat_bag(self, path, fixes):
        from rosbags.typesys import Stores, get_typestore
        store = get_typestore(Stores.ROS1_NOETIC)
        Fix, Status = store.types['sensor_msgs/msg/NavSatFix'], store.types['sensor_msgs/msg/NavSatStatus']
        items = []
        for rec, status, lat, lon in fixes:
            items.append((int(rec * 1e9), Fix(header=_header(store, rec), status=Status(status=status, service=1),
                                              latitude=lat, longitude=lon, altitude=760.0,
                                              position_covariance=np.zeros(9), position_covariance_type=0)))
        _write_bag(path, {'/gps/fix': ('sensor_msgs/msg/NavSatFix', items)})

    def test_empty_bag_is_a_normal_result(self):
        from rosbags.rosbag1 import Writer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'GPS_x.bag'
            with Writer(path):
                pass
            report = sg.read_scanner_gps(path)
        self.assertEqual(report['status'], 'no_valid_gps')
        self.assertIn('empty', report['reason'])

    def test_navsatfix_bag_is_found_by_type_and_placed_with_the_lidar_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lidar = tmp / 'LIDAR_x.bag'
            _imu_bag(lidar, header_start=1.0e6, record_start=1.0e6 + 7000.0, n=400)
            self._navsat_bag(tmp / 'GPS_x.bag', [(1.0e6 + 7000.5 + i, 0 if i else -1, -23.5 + i * 1e-5, -46.6 + i * 1e-5)
                                                  for i in range(6)])
            report = sg.read_scanner_gps(tmp / 'GPS_x.bag', lidar)
            info = sg.scanner_gps_info(report)
            self.assertEqual([p.resolve() for p in sg.find_adjacent_gps_files(lidar)], [(tmp / 'GPS_x.bag').resolve()])
        self.assertEqual(len(report['fixes']), 5)       # the status -1 message is no fix
        self.assertEqual(report['counts']['navsat_without_fix'], 1)
        self.assertEqual(report['best_quality'], 1)
        self.assertFalse(report['rtk'])
        self.assertAlmostEqual(report['timing']['utc_minus_trajectory_clock_s'], 7000.0, places=2)
        self.assertEqual(info['total_fixes'], 5)
        self.assertIn('crs_info', info)
        self.assertEqual(info['source_kind'], 'scanner_bag')


class SourcePriorityTests(unittest.TestCase):
    def test_choosing_the_captures_gps_bag_keeps_its_rtk_file(self):
        from raven_app.workflow import resolve_gps_files
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            for name in ('LIDAR_x.bag', 'GPS_x.bag', 'RTK_x.bin', 'other.nmea'):
                (tmp / name).write_bytes(b'x')
            names = lambda gps=None: [p.name for p in resolve_gps_files(tmp / 'LIDAR_x.bag', gps)]
            self.assertEqual(names(), ['GPS_x.bag', 'RTK_x.bin'])
            self.assertEqual(names(str(tmp / 'GPS_x.bag')), ['GPS_x.bag', 'RTK_x.bin'])
            self.assertEqual(names(str(tmp / 'other.nmea')), ['other.nmea'])

    @staticmethod
    def _info(quality, n=3):
        fixes = [{'timestamp_epoch': 1e9 + i, 'timestamp_utc': '2026-12-18T12:00:00Z', 'latitude_deg': -23.5 + i * 1e-5,
                  'longitude_deg': -46.6 + i * 1e-5, 'altitude_m': 700.0, 'fix_quality': quality} for i in range(n)]
        from raven_app.georeference import build_gps_info
        info = build_gps_info(fixes, source_name='x')
        info.update(rtk=quality in (4, 5), source_gps='x', source_kind='scanner_nmea')
        return info

    def test_priority_rtk_then_insv_then_plain_scanner(self):
        rtk, plain, insv = self._info(4), self._info(1), {'records': [{'a': 1}]}
        self.assertEqual(sg.choose_gps_source(rtk, insv)[0], 'scanner_rtk')
        self.assertEqual(sg.choose_gps_source(plain, insv)[0], 'insv')
        self.assertEqual(sg.choose_gps_source(plain, None)[0], 'scanner')
        self.assertEqual(sg.choose_gps_source({'records': []}, {'records': []}), (None, None))

    def test_signature_changes_with_the_source_so_an_empty_result_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a.bin', Path(tmp) / 'b.bin'
            a.write_text('x')
            b.write_text('yy')
            self.assertNotEqual(sg.gps_source_signature([a]), sg.gps_source_signature([b]))
            self.assertNotEqual(sg.gps_source_signature([a]), sg.gps_source_signature([a, b]))

    def test_plan_marks_gps_cached_only_for_the_same_source(self):
        from raven_app.workflow_progress import plan_workflow_stages
        with mock.patch('raven_app.workflow_progress.inspect_project_artifacts', create=True), \
                mock.patch('raven_app.stage_cache.inspect_project_artifacts',
                           return_value={'has_gps': True, 'gps_source_signature': 'old'}):
            same = plan_workflow_stages(Path('.'), None, None, process_gps=True, gps_signature='old')
            other = plan_workflow_stages(Path('.'), None, None, process_gps=True, gps_signature='new')
        georef = lambda plan: next(s for s in plan if s['id'] == 'georef')
        self.assertEqual(georef(same)['status'], 'cached')
        self.assertEqual(georef(other)['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
