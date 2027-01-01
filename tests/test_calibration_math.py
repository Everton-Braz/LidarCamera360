import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from scripts import pipeline_auto_calibrator_and_colorizer as pipeline


class CalibrationMathTests(unittest.TestCase):
    def test_known_sim3(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
        r = Rot.from_euler("z", 27, degrees=True).as_matrix()
        y = 2.5 * (r @ x.T).T + np.array([4., -2., .5])
        scale, got_r, translation, rmse = pipeline.solve_umeyama_sim3(x, y)
        self.assertAlmostEqual(scale, 2.5, places=10)
        np.testing.assert_allclose(got_r, r, atol=1e-10)
        np.testing.assert_allclose(translation, [4., -2., .5], atol=1e-10)
        self.assertLess(rmse, 1e-10)

    def test_visibility_rejects_foreground_neighbor(self):
        distances = np.array([5.0, 5.2, 5.2], dtype=float)
        # The second point is in the adjacent cell; the third is farther but
        # in the same cell. The 3x3 conservative raster must keep only 5.0.
        flat = np.array([10 * 100 + 10, 10 * 100 + 11, 10 * 100 + 10])
        visible = pipeline.visible_depths(distances, flat, 100, 100)
        np.testing.assert_array_equal(visible, [True, False, False])

    def test_recalibrate_uses_first_trajectory_pose_at_first_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sparse" / "0").mkdir(parents=True)
            (root / "deliverables").mkdir()
            (root / "colmap_to_lidar_alignment.json").write_text(
                json.dumps({"calibration_version": pipeline.CALIBRATION_VERSION, "scale": 1.0, "R": np.eye(3).tolist(), "t": [0, 0, 0], "dt_sync_seconds": 0.0})
            )
            identity = Rot.identity()
            images = [
                {"name": "cam0/frame_000001.jpg", "C": np.array([10.15, 0., 0.]), "R_cw": np.eye(3), "cam_id": 1},
                {"name": "cam1/frame_000001.jpg", "C": np.array([9.85, 0., 0.]), "R_cw": np.eye(3), "cam_id": 2},
            ]
            cameras = {
                1: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 100), "width": 3840, "height": 3840},
                2: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 200), "width": 3840, "height": 3840},
            }
            with patch.object(pipeline, "load_trajectory", return_value=(np.array([0., 1.]), np.array([[10., 0., 0.], [20., 0., 0.]]), Rot.from_euler("xyz", [[0, 0, 0], [0, 0, 0]], degrees=True))), \
                 patch.object(pipeline, "load_colmap_images", return_value=images), \
                 patch.object(pipeline, "load_colmap_cameras", return_value=cameras), \
                 patch.object(pipeline, "frame_time", return_value=0.0), \
                 patch("raven_app.profile_manager.resolve_profile", return_value=None):
                # Synthetic rig unrelated to any hardware profile: only the absolute
                # lever-arm gate applies (profile gates are covered in test_rig_gates).
                pipeline.recalibrate_from_sfm(root, fps=2.0)
            result = json.loads((root / "rig_calibration.json").read_text())
            np.testing.assert_allclose([result["T_lidar_to_cam0_rigid_4x4"][i][3] for i in range(3)], [0.15, 0., 0.], atol=1e-12)
            np.testing.assert_allclose([result["T_lidar_to_cam1_rigid_4x4"][i][3] for i in range(3)], [-0.15, 0., 0.], atol=1e-12)
            self.assertEqual(result["cam0_front_intrinsics"]["fx"], 100.0)
            self.assertEqual(result["cam1_rear_intrinsics"]["fx"], 200.0)
            self.assertEqual(result["cam0_front_intrinsics"]["sx1"], 110.0)

    def test_timelapse_recalibration_keeps_the_lever_arm_on_a_straight_walk(self):
        # Constant heading along +X: a window-local Sim(3) of camera centres onto body positions would
        # absorb R_body @ arm as a translation and return a ~0 lever arm (CASA 374 Home3 regression).
        arm0, arm1 = np.array([0.017, 0.150, 0.107]), np.array([-0.011, 0.150, 0.107])
        r0 = Rot.from_euler("xyz", [-90, -32, -90], degrees=True)                # body <- camera, as the X4 rig
        r1 = Rot.from_euler("z", 180, degrees=True) * r0                            # rear lens: 180 degrees apart
        n = 60
        times = np.arange(n, dtype=float)
        positions = np.column_stack([0.5 * times, np.zeros(n), np.full(n, 1.5)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sparse" / "0").mkdir(parents=True)
            (root / "deliverables").mkdir()
            (root / "colmap_to_lidar_alignment.json").write_text(json.dumps({
                "calibration_version": pipeline.CALIBRATION_VERSION, "timelapse_calibration_version": 3,
                "frame_time_source": "insv_timelapse", "initial_camera_lever_body_m": arm0.tolist(),
                "scale": 1.0, "R": np.eye(3).tolist(), "t": [0, 0, 0], "dt_sync_seconds": 0.0,
                "quality_status": "accepted", "trajectory_rmse_cm": 1.0}))
            images = []
            for i, p in enumerate(positions[1:-1], start=1):
                images.append({"name": f"cam0/frame_{i:06d}.jpg", "C": p + arm0, "R_cw": r0.inv().as_matrix(), "cam_id": 1})
                images.append({"name": f"cam1/frame_{i:06d}.jpg", "C": p + arm1, "R_cw": r1.inv().as_matrix(), "cam_id": 2})
            cameras = {
                1: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 100), "width": 3840, "height": 3840},
                2: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 200), "width": 3840, "height": 3840},
            }
            with patch.object(pipeline, "load_trajectory", return_value=(times, positions, Rot.identity(n))), \
                 patch.object(pipeline, "load_colmap_images", return_value=images), \
                 patch.object(pipeline, "load_colmap_cameras", return_value=cameras), \
                 patch.object(pipeline, "frame_time", side_effect=lambda _root, name, *_a: float(name[-10:-4])), \
                 patch("raven_app.profile_manager.resolve_profile", return_value=None):
                result = pipeline.recalibrate_from_sfm(root, fps=1.0, write_outputs=False)
            np.testing.assert_allclose([result["T_lidar_to_cam0_rigid_4x4"][i][3] for i in range(3)], arm0, atol=1e-9)
            np.testing.assert_allclose([result["T_lidar_to_cam1_rigid_4x4"][i][3] for i in range(3)], arm1, atol=1e-9)

    def test_depth_visibility_accepts_equal_foreground_samples(self):
        distances = np.array([5.0, 5.02], dtype=float)
        flat = np.array([0, 1])
        visible = pipeline.visible_depths(distances, flat, 2, 1)
        np.testing.assert_array_equal(visible, [True, True])

    def test_current_alignment_uses_versioned_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = {"calibration_version": pipeline.CALIBRATION_VERSION, "scale": 1.0}
            (root / "colmap_to_lidar_alignment.json").write_text(json.dumps(saved))
            with patch.object(pipeline, "align_colmap_to_lidar") as align:
                self.assertEqual(pipeline.current_alignment(root), saved)
                align.assert_not_called()

    def test_current_alignment_upgrades_old_version_with_dt_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "colmap_to_lidar_alignment.json").write_text(
                json.dumps({"calibration_version": 1, "dt_sync_seconds": 1.25})
            )
            upgraded = {"calibration_version": pipeline.CALIBRATION_VERSION, "dt_sync_seconds": 1.25}
            with patch.object(pipeline, "align_colmap_to_lidar", return_value=upgraded) as align:
                self.assertEqual(pipeline.current_alignment(root, fps=2.0), upgraded)
                align.assert_called_once_with(root, 2.0, 1.25)

    def test_direct_colorization_requires_capture_specific_dt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calib = root / "calibration.json"
            intr = {k: 0.0 for k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "sx1", "sy1")}
            intr.update(fx=1.0, fy=1.0)
            calib.write_text(json.dumps({
                "cam0_front_intrinsics": intr, "cam1_rear_intrinsics": intr,
                "T_lidar_to_cam0_rigid_4x4": np.eye(4).tolist(),
                "T_lidar_to_cam1_rigid_4x4": np.eye(4).tolist(),
            }))
            with self.assertRaisesRegex(ValueError, "time synchronization"):
                pipeline.colorize_via_direct_rigid(root, calib_json_path=calib)

    def test_video_recalibration_keeps_lever_arm_and_baseline_on_straight_walk(self):
        arm0, arm1 = np.array([0.017, 0.140, 0.104]), np.array([-0.017, 0.137, 0.104])
        r0 = Rot.from_euler("xyz", [-90, -30, -90], degrees=True)
        r1 = Rot.from_euler("z", 180, degrees=True) * r0
        n = 50
        times = np.arange(n, dtype=float)
        positions = np.column_stack([0.6 * times, np.zeros(n), np.full(n, 1.5)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sparse" / "0").mkdir(parents=True)
            (root / "deliverables").mkdir()
            (root / "colmap_to_lidar_alignment.json").write_text(json.dumps({
                "calibration_version": pipeline.CALIBRATION_VERSION,
                "frame_time_source": "video_pts",
                "lever_aware": True,
                "initial_camera_lever_body_m": arm0.tolist(),
                "raw_trajectory_rmse_cm": 1.2,
                "scale": 1.0, "R": np.eye(3).tolist(), "t": [0, 0, 0], "dt_sync_seconds": -0.5,
                "quality_status": "accepted", "trajectory_rmse_cm": 1.2,
            }))
            images = []
            for i, p in enumerate(positions[1:-1], start=1):
                images.append({"name": f"cam0/frame_{i:06d}.jpg", "C": p + arm0, "R_cw": r0.inv().as_matrix(), "cam_id": 1})
                images.append({"name": f"cam1/frame_{i:06d}.jpg", "C": p + arm1, "R_cw": r1.inv().as_matrix(), "cam_id": 2})
            cameras = {
                1: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 100), "width": 2944, "height": 2880},
                2: {"model_id": 10, "params": tuple(np.arange(12, dtype=float) + 200), "width": 2944, "height": 2880},
            }
            with patch.object(pipeline, "load_trajectory", return_value=(times, positions, Rot.identity(n))), \
                 patch.object(pipeline, "load_colmap_images", return_value=images), \
                 patch.object(pipeline, "load_colmap_cameras", return_value=cameras), \
                 patch.object(pipeline, "frame_time", side_effect=lambda _root, name, *_a: float(name[-10:-4]) - 0.5), \
                 patch("raven_app.profile_manager.resolve_profile", return_value=None):
                result = pipeline.recalibrate_from_sfm(root, fps=1.0, write_outputs=False)
            np.testing.assert_allclose([result["T_lidar_to_cam0_rigid_4x4"][i][3] for i in range(3)], arm0, atol=1e-9)
            np.testing.assert_allclose([result["T_lidar_to_cam1_rigid_4x4"][i][3] for i in range(3)], arm1, atol=1e-9)
            t0 = np.array([result["T_lidar_to_cam0_rigid_4x4"][i][3] for i in range(3)])
            t1 = np.array([result["T_lidar_to_cam1_rigid_4x4"][i][3] for i in range(3)])
            self.assertAlmostEqual(float(np.linalg.norm(t0 - t1) * 100), float(np.linalg.norm(arm0 - arm1) * 100), places=6)

    def test_align_colmap_to_lidar_uses_profile_lever_and_rotation_sync(self):
        arm0 = np.array([0.02, 0.14, 0.10])
        arm1 = np.array([-0.02, 0.14, 0.10])
        T0_prof = np.eye(4); T0_prof[:3, :3] = Rot.from_euler("xyz", [92, 30, 92], degrees=True).as_matrix(); T0_prof[:3, 3] = arm0
        T1_prof = np.eye(4); T1_prof[:3, :3] = Rot.from_euler("xyz", [88, -30, -88], degrees=True).as_matrix(); T1_prof[:3, 3] = arm1

        dt_true = -0.80
        t_slam = np.linspace(100.0, 140.0, 401)
        yaw = 0.25 * np.sin(0.35 * (t_slam - 100.0)) + 0.04 * (t_slam - 100.0)
        rot_slam = Rot.from_euler("z", yaw[:, None])
        pos_slam = np.column_stack([
            0.7 * (t_slam - 100.0) + 0.4 * np.cos(0.3 * (t_slam - 100.0)),
            0.5 * np.sin(0.25 * (t_slam - 100.0)),
            0.1 * np.sin(0.4 * (t_slam - 100.0)),
        ])

        R_sim_true = Rot.from_euler("xyz", [10, -5, 35], degrees=True).as_matrix()
        s_true = 15.0
        t_sim_true = np.array([2.0, -3.0, 1.0])

        from scipy.spatial.transform import Slerp
        slerp = Slerp(t_slam, rot_slam)
        images = []
        ft_map = {}
        for k in range(2, 74):
            t_vid = k * 0.5
            t_q = t_slam[0] + (t_vid - dt_true)
            R_L = slerp(t_q).as_matrix()
            p_L = np.array([np.interp(t_q, t_slam, pos_slam[:, j]) for j in range(3)])
            for prefix, T_lc in (("cam0", T0_prof), ("cam1", T1_prof)):
                name = f"{prefix}/frame_{k:06d}.jpg"
                ft_map[name] = t_vid
                C_lidar = p_L + R_L @ T_lc[:3, 3]
                R_wc_lidar = R_L @ T_lc[:3, :3]
                C_sfm = (R_sim_true.T @ (C_lidar - t_sim_true)) / s_true
                R_cw_sfm = R_wc_lidar.T @ R_sim_true
                images.append({"name": name, "C": C_sfm, "R_cw": R_cw_sfm, "cam_id": 1 if prefix == "cam0" else 2})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sparse" / "0").mkdir(parents=True)
            (root / "images").mkdir()
            (root / "images" / "frames.json").write_text(json.dumps({"time_source": "video_pts"}))
            prof_path = root / "profile.json"
            prof_path.write_text(json.dumps({
                "lens_model": "THIN_PRISM_FISHEYE",
                "T_lidar_to_cam0_rigid_4x4": T0_prof.tolist(),
                "T_lidar_to_cam1_rigid_4x4": T1_prof.tolist(),
            }))
            trj_path = root / "traj.txt"
            trj_path.write_text("stub")
            with patch.object(pipeline, "load_trajectory", return_value=(t_slam, pos_slam, rot_slam)), \
                 patch.object(pipeline, "load_colmap_images", return_value=images), \
                 patch.object(pipeline, "load_colmap_points", return_value=(np.zeros((10, 3)), np.zeros((10, 3)))), \
                 patch.object(pipeline, "frame_time", side_effect=lambda _root, name, *_a: ft_map[name]), \
                 patch.object(pipeline, "_active_slam_signature", return_value={"trajectory": "stub"}):
                result = pipeline.align_colmap_to_lidar(
                    root, fps=2.0, dt_hint=-0.70, trajectory_path=trj_path,
                    use_icp=False, dt_search_halfwidth=0.5, reference_profile=prof_path,
                )
            self.assertEqual(result["quality_status"], "accepted")
            self.assertTrue(result["lever_aware"])
            self.assertAlmostEqual(result["dt_sync_seconds"], dt_true, delta=0.005)
            self.assertLess(result["trajectory_rmse_cm"], 1.0)
            self.assertLess(result["rotation_consistency_med_deg"], 0.5)


if __name__ == "__main__":
    unittest.main()
