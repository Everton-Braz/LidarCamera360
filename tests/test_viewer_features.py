"""Tests for 3D Viewer features: icons, clipping dialog, independent colors."""
import unittest
import numpy as np
from pathlib import Path
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QIcon
from raven_app.view_icons import create_cube_icon, create_history_icon, PRESETS
from raven_app.clipping_panel import ClippingBoxDialog
from raven_app.cloud_io import CloudData
from raven_app.cloud_view import CloudView
from raven_app.viewer_window import PointCloudViewerWindow

app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])


class ViewerFeaturesTests(unittest.TestCase):
    def test_cubemap_icons(self):
        for preset in PRESETS:
            icon = create_cube_icon(preset, size=24)
            self.assertIsInstance(icon, QIcon)
            self.assertFalse(icon.isNull())
            pix = icon.pixmap(24, 24)
            self.assertFalse(pix.isNull())
            self.assertEqual(pix.width(), 24)
            self.assertEqual(pix.height(), 24)

    def test_clipping_box_dialog(self):
        diag = ClippingBoxDialog()
        self.assertFalse(diag.switch_btn.isChecked())
        diag.switch_btn.setChecked(True)
        self.assertTrue(diag.switch_btn.isChecked())

        # Test set bounds from clouds
        pts = np.array([[-10.0, -20.0, -5.0], [10.0, 20.0, 15.0]], dtype=np.float64)
        colors = np.ones((2, 3), dtype=np.float32)
        cloud = CloudData(path=Path("dummy.pcd"), points=pts, colors=colors, original_count=2)
        diag.set_bounds_from_clouds([cloud])

        c_min, c_max, enabled = diag.get_clipping_bounds()
        self.assertTrue(enabled)
        self.assertLessEqual(c_min[0], -10.0)
        self.assertGreaterEqual(c_max[0], 10.0)

        # Test reset
        diag.reset_bounds()
        c_min2, c_max2, _ = diag.get_clipping_bounds()
        self.assertEqual(c_min2[0], diag._cloud_bounds['x'][0])
        self.assertEqual(c_max2[0], diag._cloud_bounds['x'][1])
        diag.deleteLater()

    def test_cloud_view_settings(self):
        view = CloudView()
        self.assertEqual(view.color_modes, ['rgb', 'rgb'])
        self.assertEqual(view.colormaps, ['turbo', 'viridis'])

        # Individual slot color modes
        view.set_color_mode(0, 'height')
        view.set_color_mode(1, 'intensity')
        self.assertEqual(view.color_modes[0], 'height')
        self.assertEqual(view.color_modes[1], 'intensity')

        # Individual slot colormaps
        view.set_colormap(0, 'turbo')
        view.set_colormap(1, 'viridis')
        self.assertEqual(view.colormaps[0], 'turbo')
        self.assertEqual(view.colormaps[1], 'viridis')

        # Point size
        view.set_point_size(3.5)
        self.assertAlmostEqual(view.point_size, 3.5)

        # Background color
        view.set_background_color('#ffffff')
        self.assertEqual(view.bg_color.name().lower(), '#ffffff')

        # Clipping bounds
        c_min = np.array([-5.0, -5.0, 0.0], dtype=np.float32)
        c_max = np.array([5.0, 5.0, 10.0], dtype=np.float32)
        view.set_clipping_bounds(c_min, c_max, enabled=True)
        self.assertTrue(view.clipping_enabled)
        np.testing.assert_allclose(view.clip_min, c_min)
        np.testing.assert_allclose(view.clip_max, c_max)
        view.deleteLater()

    def test_viewport_clipping_box(self):
        view = CloudView()
        self.assertFalse(view.clipping_box_mode)
        view.set_clipping_box_mode(True)
        self.assertTrue(view.clipping_box_mode)
        self.assertTrue(view.clipping_enabled)

        # Invert toggle
        self.assertFalse(view.clip_invert)
        view.set_clip_invert(True)
        self.assertTrue(view.clip_invert)

        # Load dummy cloud and test reset_clipping_to_clouds and get_clipped_points
        pts = np.array([
            [-10.0, -10.0, 0.0],
            [0.0, 0.0, 5.0],
            [10.0, 10.0, 10.0],
        ], dtype=np.float64)
        colors = np.ones((3, 3), dtype=np.float32)
        cloud = CloudData(path=Path("test.pcd"), points=pts, colors=colors, original_count=3)
        view.set_cloud(0, cloud)

        view.reset_clipping_to_clouds()
        self.assertLessEqual(view.clip_min[0], -10.0)
        self.assertGreaterEqual(view.clip_max[0], 10.0)

        # Set tight clipping bounds around center point [0, 0, 5]
        view.set_clip_invert(False)
        view.set_clipping_bounds(np.array([-1.0, -1.0, 4.0], dtype=np.float32), np.array([1.0, 1.0, 6.0], dtype=np.float32), enabled=True)
        clipped_pts, _, _ = view.get_clipped_points(0)
        self.assertEqual(len(clipped_pts), 1)
        np.testing.assert_allclose(clipped_pts[0], [0.0, 0.0, 5.0])

        # Test inverted clip
        view.set_clip_invert(True)
        inv_pts, _, _ = view.get_clipped_points(0)
        self.assertEqual(len(inv_pts), 2)

        # Test persistent sliced view: hiding box keeps clipping enabled
        view.set_clipping_box_mode(True)
        self.assertTrue(view.clipping_box_mode)
        self.assertTrue(view.clipping_enabled)
        view.set_clipping_box_visible(False)
        self.assertFalse(view.clipping_box_visible)
        self.assertTrue(view.clipping_enabled)

        # Disabling clipping turns off both
        view.set_clipping_enabled(False)
        self.assertFalse(view.clipping_enabled)
        self.assertFalse(view.clipping_box_mode)
        view.deleteLater()

    def test_rotatable_obb_clipping(self):
        view = CloudView()
        pts = np.array([
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
        ], dtype=np.float64)
        colors = np.ones((2, 3), dtype=np.float32)
        cloud = CloudData(path=Path("test_obb.pcd"), points=pts, colors=colors, original_count=2)
        view.set_cloud(0, cloud)

        # Local box: extents [2.0, 8.0, 2.0] at center [0, 0, 0]
        # At yaw = 0, pt [5, 0, 0] is outside (5 > 2), pt [0, 5, 0] is inside (5 <= 8)
        view.set_clip_box(np.array([0.0, 0.0, 0.0]), np.array([2.0, 8.0, 2.0]), yaw_deg=0.0, enabled=True)
        clipped, _, _ = view.get_clipped_points(0)
        self.assertEqual(len(clipped), 1)
        np.testing.assert_allclose(clipped[0], [0.0, 5.0, 0.0])

        # Rotate box by 90 degrees: local X aligns with world Y, local Y aligns with -world X
        # Now pt [5, 0, 0] is along local Y (dist 5 <= 8 -> inside!)
        # and pt [0, 5, 0] is along local X (dist 5 > 2 -> outside!)
        view.set_clip_yaw(90.0)
        clipped, _, _ = view.get_clipped_points(0)
        self.assertEqual(len(clipped), 1)
        np.testing.assert_allclose(clipped[0], [5.0, 0.0, 0.0])

        view.deleteLater()

    def test_viewport_transform_tools(self):
        view = CloudView()
        self.assertIsNone(view.transform_mode)

        # Mode toggles
        view.set_transform_mode('translate')
        self.assertEqual(view.transform_mode, 'translate')

        view.set_transform_mode('rotate')
        self.assertEqual(view.transform_mode, 'rotate')

        view.set_transform_mode(None)
        self.assertIsNone(view.transform_mode)

        # Cloud adjustment preview and full apply
        pts = np.array([
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ], dtype=np.float64)
        cloud = CloudData(path=Path("dummy.ply"), points=pts, colors=np.ones((2, 3), dtype=np.float32), original_count=2)
        view.set_cloud(0, cloud)

        # Apply 90 degree yaw rotation with preview
        view.apply_cloud_adjustment(0, 90.0, (5.0, 0.0, 0.0), is_preview=True)
        yaw, shift = view._adjustments[0]
        self.assertAlmostEqual(yaw, 90.0)
        np.testing.assert_allclose(shift, [5.0, 0.0, 0.0])

        # Full apply
        view.apply_cloud_adjustment(0, 90.0, (5.0, 0.0, 0.0), is_preview=False)
        # Center is (0, 0, 0). Point [1, 0, 0] rotated 90 deg yaw is [0, 1, 0] + shift [5, 0, 0] -> [5, 1, 0]
        np.testing.assert_allclose(view.clouds[0].points[0], [5.0, 1.0, 0.0], atol=1e-5)

        # Reset
        view.reset_cloud_adjustment(0)
        np.testing.assert_allclose(view.clouds[0].points[0], [1.0, 0.0, 0.0], atol=1e-5)
        view.deleteLater()

    def test_history_icons(self):
        for kind in ('undo', 'redo'):
            for dark in (True, False):
                icon = create_history_icon(kind, size=22, dark=dark)
                self.assertIsInstance(icon, QIcon)
                self.assertFalse(icon.isNull())
                pix = icon.pixmap(22, 22)
                self.assertFalse(pix.isNull())
                self.assertEqual(pix.width(), 22)
                self.assertEqual(pix.height(), 22)

    def test_cloud_view_undo_redo_transforms_clipping_and_measurements(self):
        view = CloudView()
        pts = np.array([
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 2.0, 1.0],
        ], dtype=np.float64)
        cloud = CloudData(path=Path("undo_test.ply"), points=pts, colors=np.ones((3, 3), dtype=np.float32), original_count=3)
        view.set_cloud(0, cloud)
        self.assertFalse(view.can_undo())
        self.assertFalse(view.can_redo())

        # 1. Transform apply + reset undo/redo (coalesced spinbox edits become 1 undo step)
        view.apply_cloud_adjustment(0, 15.0, (1.0, 0.0, 0.0), is_preview=False, coalesce_key="spin_0")
        view.apply_cloud_adjustment(0, 45.0, (2.0, -1.0, 0.5), is_preview=False, coalesce_key="spin_0")
        self.assertTrue(view.can_undo())
        self.assertAlmostEqual(view._adjustments[0][0], 45.0)
        view.reset_cloud_adjustment(0)
        self.assertAlmostEqual(view._adjustments[0][0], 0.0)

        # Undo reset -> back to (45.0, [2, -1, 0.5])
        self.assertIsNotNone(view.undo())
        self.assertAlmostEqual(view._adjustments[0][0], 45.0)
        np.testing.assert_allclose(view._adjustments[0][1], [2.0, -1.0, 0.5])
        self.assertTrue(view.can_redo())

        # Undo coalesced transform -> back to identity (0, [0, 0, 0])
        self.assertIsNotNone(view.undo())
        self.assertAlmostEqual(view._adjustments[0][0], 0.0)
        np.testing.assert_allclose(view.clouds[0].points[0], [1.0, 0.0, 0.0], atol=1e-6)
        self.assertFalse(view.can_undo())

        # Redo transform -> restores 45.0 deg again
        self.assertIsNotNone(view.redo())
        self.assertAlmostEqual(view._adjustments[0][0], 45.0)

        # 2. Clipping box undo/redo
        view.set_clip_box(np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0]), yaw_deg=10.0, enabled=True)
        view.set_clip_yaw(35.0)
        view.set_clip_invert(True)
        self.assertTrue(view.clip_invert)
        view.undo()  # undo invert
        self.assertFalse(view.clip_invert)
        view.undo()  # undo yaw 35 -> 10
        self.assertAlmostEqual(view.clip_yaw, 10.0)
        view.redo()
        self.assertAlmostEqual(view.clip_yaw, 35.0)

        # 3. Measurements undo/redo & redo stack clearing on new edit
        view.set_mode('distance')
        view._add_pick({'source': 'undo_test.ply', 'cloud': 'A', 'index': 0, 'xyz': [1.0, 0.0, 0.0]})
        self.assertFalse(view.can_redo())  # new edit clears redo stack
        self.assertEqual(len(view.pending), 1)
        view._add_pick({'source': 'undo_test.ply', 'cloud': 'A', 'index': 1, 'xyz': [-1.0, 0.0, 0.0]})
        self.assertEqual(len(view.measurements), 1)
        view.clear_measurements(record_history=True)
        self.assertEqual(len(view.measurements), 0)
        view.undo()  # restore cleared measurement
        self.assertEqual(len(view.measurements), 1)
        view.undo()  # undo second pick -> back to pending=1
        self.assertEqual(len(view.measurements), 0)
        self.assertEqual(len(view.pending), 1)
        view.redo()  # redo second pick -> finished measurement again
        self.assertEqual(len(view.measurements), 1)
        view.deleteLater()

    def test_viewer_window_undo_redo_buttons_and_edit_panel_sync(self):
        win = PointCloudViewerWindow()
        self.assertFalse(win.viewer_undo_button.isEnabled())
        self.assertFalse(win.viewer_redo_button.isEnabled())

        pts = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        cloud = CloudData(path=Path("win_undo.ply"), points=pts, colors=np.ones((2, 3), dtype=np.float32), original_count=2)
        win.renderer.set_cloud(0, cloud)

        # Edit via edit_panel spinbox / Apply
        win.edit_panel.yaw.setValue(90.0)
        win.edit_panel._apply()
        self.assertTrue(win.viewer_undo_button.isEnabled())
        self.assertFalse(win.viewer_redo_button.isEnabled())
        self.assertAlmostEqual(win.renderer._adjustments[0][0], 90.0)

        # Trigger Undo button on toolbar -> renderer + edit_panel spinbox revert
        win.viewer_undo_button.click()
        self.assertAlmostEqual(win.renderer._adjustments[0][0], 0.0)
        self.assertAlmostEqual(win.edit_panel.yaw.value(), 0.0)
        self.assertFalse(win.viewer_undo_button.isEnabled())
        self.assertTrue(win.viewer_redo_button.isEnabled())

        # Trigger Redo button on toolbar -> renderer + edit_panel spinbox restore
        win.viewer_redo_button.click()
        self.assertAlmostEqual(win.renderer._adjustments[0][0], 90.0)
        self.assertAlmostEqual(win.edit_panel.yaw.value(), 90.0)
        self.assertTrue(win.viewer_undo_button.isEnabled())
        self.assertFalse(win.viewer_redo_button.isEnabled())
        win.close()
        win.deleteLater()


if __name__ == '__main__':
    unittest.main()
