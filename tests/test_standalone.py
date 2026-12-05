import io
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
from raven_app.bag_io import cloud_payload, point_array, image_payload
from raven_app.cli import parse
from scripts.pipeline_auto_calibrator_and_colorizer import load_pcd


class BagAdapterTests(unittest.TestCase):
    def cloud(self, endian='<'):
        fields=[NS(name=n,datatype=t,offset=o,count=1) for n,t,o in
                [('x',7,0),('y',7,4),('z',7,8),('intensity',7,12),('timestamp',8,16)]]
        data=struct.pack(endian+'4fd',1,2,3,4,1000.)+b'padding!'+struct.pack(endian+'4fd',4,5,6,7,1000.1)+b'padding!'
        return NS(fields=fields,is_bigendian=endian=='>',data=data,point_step=24,row_step=32,width=1,height=2)

    def test_strided_and_big_endian_points(self):
        for endian in ('<','>'):
            data,count=cloud_payload(self.cloud(endian))
            points=np.frombuffer(data,dtype='<f4').reshape(-1,5)
            self.assertEqual(count,2)
            np.testing.assert_allclose(points,[[1,2,3,4,0],[4,5,6,7,100]],atol=.001)

    def test_missing_timing_rejected(self):
        with self.assertRaisesRegex(ValueError,'lacks'):
            cloud_payload(self.cloud(),time_field='time')

    def test_rgb_image_is_lossless_bgr(self):
        import cv2
        msg=NS(encoding='rgb8',step=6,height=1,width=2,data=bytes([255,0,0,0,0,255]))
        decoded=cv2.imdecode(np.frombuffer(image_payload(msg),np.uint8),cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded,[[[0,0,255],[255,0,0]]])

    def test_headless_never_defaults_to_gui(self):
        with self.assertRaises(SystemExit) as ctx:parse(['--headless'])
        self.assertEqual(ctx.exception.code,2)

    def test_bad_fps_rejected(self):
        for v in ('0','-1','nan','inf'):
            with self.assertRaises(SystemExit):parse(['colorize','--dataset','.','--fps',v])


class PcdTests(unittest.TestCase):
    def test_native_xyzinormal_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cloud.pcd'
            p.write_bytes(b'FIELDS x y z intensity normal_x normal_y normal_z curvature\nSIZE 4 4 4 4 4 4 4 4\nTYPE F F F F F F F F\nCOUNT 1 1 1 1 1 1 1 1\nPOINTS 2\nDATA binary\n'+struct.pack('<16f',1,2,3,4,0,0,0,99,5,6,7,8,0,0,0,100))
            np.testing.assert_array_equal(load_pcd(p),[[1,2,3],[5,6,7]])

    def test_truncated_header_and_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cloud.pcd'
            p.write_bytes(b'POINTS 3\n')
            with self.assertRaisesRegex(ValueError,'Truncated'):load_pcd(p)
            p.write_bytes(b'FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 3\nDATA binary\n')
            with self.assertRaisesRegex(ValueError,'payload'):load_pcd(p)



class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_fluent_main_window_creation(self):
        from raven_app.branding import APP_NAME
        from raven_app.gui import create_main_window
        win = create_main_window()
        self.assertIn(APP_NAME, win.windowTitle())
        views = [
            win.workflow_view, win.slam_view, win.colorize_view,
            win.inspect_view, win.calib_view, win.doctor_view, win.settings_view
        ]
        for v in views:
            win.switchTo(v)
            self.assertTrue(len(v.objectName()) > 0)
        win.inspect_view.apply_to_slam_requested.emit('/test/path.bag', '/custom_lidar', '/custom_imu', '/custom_cam')
        self.assertEqual(win.workflow_view.bag_input.text(), '/test/path.bag')
        self.assertEqual(win.workflow_view.lidar_topic.text(), '/custom_lidar')
        self.assertEqual(win.workflow_view.imu_topic.text(), '/custom_imu')
        win.close()
        win.deleteLater()
        self.app.processEvents()

    def test_workflow_ui_labels_and_defaults(self):
        from raven_app.gui import create_main_window
        win = create_main_window()
        win.resize(1400, 1000)
        win.show()
        wf = win.workflow_view
        self.assertEqual(wf.fps_spin.value(), 2.0)
        # Dynamic workflow steps replace the old hardcoded 7-step progress grid
        self.assertFalse(hasattr(wf, 'step_progress_bars'))
        self.assertGreater(len(wf._dynamic_stages), 0)
        self.assertEqual(len(wf._dynamic_stage_widgets), sum(1 for s in wf._dynamic_stages if s['status'] == 'pending'))
        self.assertTrue(wf.revisit_refinement_chk.isChecked())
        self.assertTrue(wf.remove_dynamic_chk.isChecked())
        self.assertEqual(wf.coverage_mode_combo.currentData(), "auto")
        self.assertEqual(wf.coverage_overlap_spin.value(), 65)
        self.assertEqual(wf.coverage_views_spin.value(), 3)
        self.assertEqual(wf.coverage_scope_combo.currentData(), "all")
        self.assertTrue(wf.mask_persons_chk.isChecked())
        self.assertEqual(wf.mask_backend_combo.currentData(), "tensorrt")
        self.assertTrue(wf.operator_radius_spin.isEnabled())
        self.assertTrue(wf.chk_dense_mesh.isChecked())
        self.assertFalse(wf.chk_dense.isChecked())
        for combo in (wf.mask_backend_combo, win.colorize_view.mask_backend_combo):
            self.assertEqual([combo.itemText(i) for i in range(2)], ['Vulkan', 'TensorRT'])
            combo.setCurrentIndex(0)
            self.assertIn('Vulkan', combo.toolTip())
            combo.setCurrentIndex(1)
            self.assertIn('TensorRT', combo.toolTip())
            self.assertIn('NVIDIA', combo.toolTip())
            self.assertIn('separate', combo.toolTip())
            combo.setCurrentIndex(0)
        self.assertEqual(wf.overall_progress_bar.value(), 0)
        self.assertEqual(wf.recalibrate_chk.text(), "Auto-Recalibrate Spatial Extrinsics from SfM Alignment")
        self.assertEqual(wf.chk_ply.text(), "Export Colored Point Cloud (.PLY)")
        self.assertEqual(wf.chk_pcd.text(), "Export Colored Point Cloud (.PCD)")
        self.assertEqual(wf.chk_colmap.text(), "Metric-Scaled 3DGS COLMAP Dataset")
        self.assertEqual(win.colorize_view.fps_spin.value(), 2.0)
        for view, checkbox in ((wf, wf.mask_persons_chk),
                               (win.colorize_view, win.colorize_view.chk_mask_persons)):
            win.switchTo(view)
            self.app.processEvents()
            self.assertGreaterEqual(checkbox.width(), checkbox.sizeHint().width())
            self.assertGreater(view.btn_export_log.width(), 0)
        win.close()
        win.deleteLater()
        self.app.processEvents()

    def test_workflow_progress_updates_from_stage_and_vulkan_logs(self):
        import os
        import time
        import tempfile
        from unittest import mock
        from raven_app.process_runner import ProcessRunner
        from raven_app.views.unified_workflow_view import UnifiedWorkflowView

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'APPDATA': tmp}):
            view = UnifiedWorkflowView(ProcessRunner())
            try:
                view.remove_dynamic_chk.setChecked(False)
                view._prepare_workflow_progress(tmp, '', '', 'sfm')
                view._workflow_started_at = time.monotonic()
                for stage in range(1, 6):
                    view._update_workflow_progress_from_line(
                        f'[STAGE {stage}/7] {stage}'
                    )
                view._update_workflow_progress_from_line('[+] 3624 combined foreground masks ready: masks')
                self.assertEqual(view._dynamic_stage_widgets['masks']['bar'].value(), 97)
                view._update_workflow_progress_from_line('[STAGE 6/7] Running Point Cloud Colorization...')
                view._update_workflow_progress_from_line('Vulkan frames 50/100')
                self.assertEqual(view._dynamic_stage_widgets['frames']['bar'].value(), 100)
                self.assertEqual(view._dynamic_stage_widgets['masks']['bar'].value(), 100)
                self.assertEqual(view._dynamic_stage_widgets['colorize']['bar'].value(), 50)
                self.assertGreater(view.overall_progress_bar.value(), 0)
            finally:
                view._progress_timer.stop()
                view.deleteLater()
                self.app.processEvents()

    def test_skipped_mask_stage_is_not_added_to_timing_history(self):
        import os
        import time
        import tempfile
        from unittest import mock
        from raven_app.process_runner import ProcessRunner
        from raven_app.views.unified_workflow_view import UnifiedWorkflowView
        from raven_app.workflow_progress import load_stage_history

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'APPDATA': tmp}):
            view = UnifiedWorkflowView(ProcessRunner())
            try:
                view._prepare_workflow_progress(tmp, '', '', 'sfm')
                view._workflow_started_at = time.monotonic()
                view._update_workflow_progress_from_line('[STAGE 5/7] Skipping person-mask generation...')
                view._update_workflow_progress_from_line('[STAGE 6/7] Running Point Cloud Colorization...')
                self.assertEqual(view._dynamic_stage_widgets['masks']['bar'].value(), 100)
                self.assertEqual(load_stage_history(tmp)[4], [])
            finally:
                view._progress_timer.stop()
                view.deleteLater()
                self.app.processEvents()

    def test_colorization_time_is_recorded_after_its_frames_reach_100_percent(self):
        # The bar used to read 100 % from "Vulkan frames N/N", so step 6 was never timed or learned.
        import os
        import time
        import tempfile
        from unittest import mock
        from raven_app.process_runner import ProcessRunner
        from raven_app.views.unified_workflow_view import UnifiedWorkflowView
        from raven_app.workflow_progress import (
            dataset_times_path, load_stage_history, load_stage_ratios, machine_rates_path)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'APPDATA': tmp}):
            view = UnifiedWorkflowView(ProcessRunner())
            try:
                view._prepare_workflow_progress(tmp, '', '', 'sfm')
                view._workflow_started_at = time.monotonic()
                view._update_workflow_progress_from_line('[STAGE 6/7] Running Point Cloud Colorization...')
                view._stage_started_at = time.monotonic() - 40.0
                view._update_workflow_progress_from_line('Vulkan frames 100/100')
                self.assertLess(view._dynamic_stage_widgets['colorize']['bar'].value(), 100)  # saving and filtering still follow
                self.assertIn('Estimated left', view.eta_label.text())
                view._update_workflow_progress_from_line('[STAGE 7/7] Georeferencing and packaging deliverables...')
                self.assertEqual(view._dynamic_stage_widgets['colorize']['bar'].value(), 100)
                self.assertAlmostEqual(load_stage_history(tmp)[5][0], 40.0, delta=2.0)
                self.assertEqual(len(load_stage_ratios(dataset_times_path(tmp))[5]), 1)
                self.assertEqual(len(load_stage_ratios(machine_rates_path())[5]), 1)
                self.assertTrue(str(machine_rates_path()).startswith(tmp))
            finally:
                view._progress_timer.stop()
                view.deleteLater()
                self.app.processEvents()

    def test_mask_settings_extracts_only_selected_video_frames_on_demand(self):
        import time
        import av
        from raven_app.mask_settings_dialog import MaskSettingsDialog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'preview.insv'
            with av.open(str(source), 'w', format='matroska') as output:
                streams = [output.add_stream('ffv1', rate=10) for _ in range(2)]
                for stream in streams:
                    stream.width = stream.height = 64
                    stream.pix_fmt = 'yuv420p'
                image = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
                import cv2
                for index in range(12):
                    frame_image = image if index % 6 == 2 else cv2.GaussianBlur(image, (15, 15), 5)
                    for stream in streams:
                        frame = av.VideoFrame.from_ndarray(frame_image, format='bgr24')
                        for packet in stream.encode(frame):
                            output.mux(packet)
                for stream in streams:
                    for packet in stream.encode():
                        output.mux(packet)

            dataset = root / 'preview-output'
            dialog = MaskSettingsDialog(dataset, parent=None, insv_path=source, fps=1)
            def wait_for_frame(index):
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    path = dialog._video_preview_paths['cam0'].get(index)
                    if path is not None and path.is_file() and dialog._frame_extraction_process is None:
                        return
                    time.sleep(0.01)
                self.fail(f'preview frame {index} was not extracted')

            try:
                self.assertEqual(dialog.frame_slider.maximum(), 1)
                wait_for_frame(0)
                self.assertEqual(set(dialog._video_preview_paths['cam0']), {0})
                self.assertEqual(set(dialog._video_preview_paths['cam1']), {0})
                self.assertFalse((dataset / 'images' / 'frames.json').exists())
                self.assertFalse((dataset / 'images').exists())
                self.assertEqual(dialog._current_source.name, 'frame_000001.jpg')

                dialog.frame_slider.setValue(1)
                wait_for_frame(1)
                self.assertEqual(set(dialog._video_preview_paths['cam0']), {0, 1})
                self.assertEqual(set(dialog._video_preview_paths['cam1']), {0, 1})
                self.assertEqual(dialog._current_source.name, 'frame_000002.jpg')
                self.assertEqual(len(list(dialog._video_preview_root.rglob('*.jpg'))), 4)
            finally:
                dialog.reject()
                dialog.deleteLater()
                self.app.processEvents()


class WorkflowTests(unittest.TestCase):
    def test_workflow_cli_parsing(self):
        args = parse([
            'workflow',
            '--bag', 'test.bag',
            '--insv', 'test.insv',
            '--output', 'test_out',
            '--export-ply',
            '--export-pcd',
            '--export-colmap'
        ])
        self.assertEqual(args.command, 'workflow')
        self.assertTrue(args.export_ply)
        self.assertTrue(args.export_pcd)
        self.assertTrue(args.export_colmap)

    def test_workflow_cli_recalibrate_and_spirula(self):
        args = parse([
            'workflow',
            '--bag', 'test.bag',
            '--insv', 'test.insv',
            '--output', 'test_out',
            '--recalibrate',
            '--run-spirula'
        ])
        self.assertTrue(args.recalibrate)
        self.assertTrue(args.run_spirula)

        args_no = parse([
            'workflow',
            '--bag', 'test.bag',
            '--insv', 'test.insv',
            '--output', 'test_out',
            '--no-recalibrate'
        ])
        self.assertFalse(args_no.recalibrate)

    def test_method_aliases(self):
        for cmd in ('colorize', 'workflow'):
            base_args = [cmd, '--dataset', 'test_ds'] if cmd == 'colorize' else [cmd, '--bag', 'b.bag', '--insv', 'v.insv', '--output', 'out']
            # Test reconstruction maps to sfm
            a1 = parse(base_args + ['--method', 'reconstruction'])
            self.assertEqual(a1.method, 'sfm')
            # Test trajectory maps to direct
            a2 = parse(base_args + ['--method', 'trajectory'])
            self.assertEqual(a2.method, 'direct')
            # Test direct, sfm, all
            a3 = parse(base_args + ['--method', 'sfm'])
            self.assertEqual(a3.method, 'sfm')
            a4 = parse(base_args + ['--method', 'direct'])
            self.assertEqual(a4.method, 'direct')
            a5 = parse(base_args + ['--method', 'all'])
            self.assertEqual(a5.method, 'all')

    def test_transform_colmap_to_metric(self):
        from scipy.spatial.transform import Rotation as Rot
        from scripts.pipeline_auto_calibrator_and_colorizer import transform_colmap_to_metric
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src_sparse"
            dst = Path(tmp) / "dst_sparse"
            src.mkdir(parents=True)

            # 1. Synthetic cameras.bin (OPENCV_FISHEYE model_id=9)
            with open(src / "cameras.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<iiQQ", 1, 9, 3840, 3840))
                f.write(struct.pack("<8d", 1000.0, 1000.0, 1920.0, 1920.0, 0.1, -0.01, 0.001, -0.0001))

            # 2. Synthetic images.bin (1 camera at [0, 0, 5], pointing down -Z in world coords)
            with open(src / "images.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<I", 1))
                f.write(struct.pack("<4d", 1.0, 0.0, 0.0, 0.0))  # qw, qx, qy, qz (R = I)
                f.write(struct.pack("<3d", 0.0, 0.0, -5.0))       # tx, ty, tz -> C = [0, 0, 5]
                f.write(struct.pack("<I", 1))
                f.write(b"cam0/frame_000001.jpg\x00")
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<2d", 1920.0, 1920.0))
                f.write(struct.pack("<Q", 1))

            # 3. Synthetic points3D.bin (1 point at [0, 0, 5])
            with open(src / "points3D.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<3d", 0.0, 0.0, 5.0))
                f.write(struct.pack("<3B", 255, 128, 64))
                f.write(struct.pack("<d", 0.5))
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<2I", 1, 0))

            # Apply Sim(3): scale=2.0, R=RotZ(90 deg), t=[10, 20, 30]
            s_sim = 2.0
            R_sim = Rot.from_euler('z', 90, degrees=True).as_matrix()
            t_sim = np.array([10.0, 20.0, 30.0], dtype=np.float64)

            transform_colmap_to_metric(src, dst, s_sim, R_sim, t_sim)

            # Verify files created
            self.assertTrue((dst / "cameras.txt").is_file())
            self.assertTrue((dst / "cameras.bin").is_file())
            self.assertTrue((dst / "images.txt").is_file())
            self.assertTrue((dst / "images.bin").is_file())
            self.assertTrue((dst / "points3D.txt").is_file())
            self.assertTrue((dst / "points3D.bin").is_file())
            self.assertTrue((dst / "points3D.ply").is_file())

            # Verify image transformation: C' = s * R * C + t
            with open(dst / "images.bin", "rb") as f:
                num_imgs = struct.unpack("<Q", f.read(8))[0]
                self.assertEqual(num_imgs, 1)
                _ = struct.unpack("<I", f.read(4))[0]
                qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
                tx, ty, tz = struct.unpack("<3d", f.read(24))
                R_cw_m = Rot.from_quat([qx, qy, qz, qw]).as_matrix()
                C_metric = -R_cw_m.T @ np.array([tx, ty, tz])
                expected_C = s_sim * (R_sim @ np.array([0.0, 0.0, 5.0])) + t_sim
                np.testing.assert_allclose(C_metric, expected_C, atol=1e-5)

            # Verify point transformation: P' = s * R * P + t, err' = s * err
            with open(dst / "points3D.bin", "rb") as f:
                num_pts = struct.unpack("<Q", f.read(8))[0]
                self.assertEqual(num_pts, 1)
                pid = struct.unpack("<Q", f.read(8))[0]
                xyz = struct.unpack("<3d", f.read(24))
                rgb = struct.unpack("<3B", f.read(3))
                err = struct.unpack("<d", f.read(8))[0]
                expected_P = s_sim * (R_sim @ np.array([0.0, 0.0, 5.0])) + t_sim
                np.testing.assert_allclose(xyz, expected_P, atol=1e-5)
                self.assertEqual(rgb, (255, 128, 64))
                self.assertAlmostEqual(err, 1.0, places=5)

    def test_colmap_3dgs_export_from_spirula(self):
        import json
        from raven_app.workflow import export_colmap_3dgs
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dataset = tmp / "dataset"
            sparse_0 = dataset / "sparse" / "0"
            sparse_0.mkdir(parents=True)

            with open(sparse_0 / "cameras.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<iiQQ", 1, 9, 3840, 3840))
                f.write(struct.pack("<8d", 1000.0, 1000.0, 1920.0, 1920.0, 0.1, -0.01, 0.001, -0.0001))

            with open(sparse_0 / "images.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<I", 1))
                f.write(struct.pack("<4d", 1.0, 0.0, 0.0, 0.0))
                f.write(struct.pack("<3d", 0.0, 0.0, -1.0))
                f.write(struct.pack("<I", 1))
                f.write(b"cam0/frame_000001.jpg\x00")
                f.write(struct.pack("<Q", 0))

            with open(sparse_0 / "points3D.bin", "wb") as f:
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<Q", 1))
                f.write(struct.pack("<3d", 0.0, 0.0, 1.0))
                f.write(struct.pack("<3B", 200, 100, 50))
                f.write(struct.pack("<d", 0.2))
                f.write(struct.pack("<Q", 0))

            # Alignment json
            align_data = {
                "scale": 2.5,
                "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t": [5.0, 10.0, 15.0]
            }
            with open(dataset / "colmap_to_lidar_alignment.json", "w", encoding="utf-8") as f:
                json.dump(align_data, f)

            for cam in ("cam0", "cam1"):
                d = dataset / "images" / cam
                d.mkdir(parents=True)
                (d / "frame_000001.jpg").write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01")

            slam_res = dataset / "slam_out" / "result"
            slam_res.mkdir(parents=True)
            (slam_res / "Eagle_Scan.txt").write_text(
                "0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
                "10.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n",
                encoding="utf-8"
            )

            root = Path(__file__).resolve().parents[1]
            calib = root / "calibracao_rigida_raven_insta360.json"
            out = export_colmap_3dgs(dataset, calib, fps=1.0, dt_sync=0.0)

            self.assertTrue((out / "sparse" / "0" / "cameras.txt").is_file())
            self.assertTrue((out / "sparse" / "0" / "images.txt").is_file())
            self.assertTrue((out / "sparse" / "0" / "points3D.txt").is_file())
            self.assertTrue((out / "points3D.ply").is_file())


class ConfigTests(unittest.TestCase):
    def test_config_load_and_save(self):
        from raven_app.config import load_config, save_config, get_config_path
        with tempfile.TemporaryDirectory() as tmp:
            custom_cfg = Path(tmp) / "settings.json"
            import raven_app.config as cfg_mod
            orig_get = cfg_mod.get_config_path
            cfg_mod.get_config_path = lambda: custom_cfg
            try:
                c = load_config()
                self.assertIn("spirula_path", c)
                c["spirula_path"] = "C:\\test\\spirula.exe"
                self.assertTrue(save_config(c))
                loaded = load_config()
                self.assertEqual(loaded["spirula_path"], "C:\\test\\spirula.exe")
            finally:
                cfg_mod.get_config_path = orig_get

    def test_tool_resolution_and_validation(self):
        from raven_app.config import get_spirula_bin, validate_tool
        sp = get_spirula_bin()
        self.assertTrue(isinstance(sp, Path))
        ok, msg = validate_tool("spirula", "non_existent_binary_xyz123.exe")
        self.assertFalse(ok)


if __name__=='__main__':unittest.main()
