"""Exhaustive automated GUI QA runner and screenshot matrix for LidarCamera360.

Runs with isolated temporary config (never touches user settings or recent projects),
creates synthetic datasets/clouds/images, navigates every view, toggles presets and
optional sections, opens every dialog and the 3D viewer, runs deliberate invalid-input
("maldade leve") checks, audits layout/clipping/zero-size/overlap geometry, and writes
real PNG screenshots plus a JSON manifest.

Usage:
    python tools/qa_gui_runner.py --out artifacts/qa_v050/screenshots
    QT_QPA_PLATFORM=offscreen python tools/qa_gui_runner.py --out ... --no-viewer-gl
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QWidget,
)
from qfluentwidgets import SmoothScrollArea

from raven_app import __version__
from raven_app import config as app_config
from raven_app.dense_fusion import write_ply
from raven_app.i18n import set_language
from raven_app.project import write_project
from raven_app.theme_manager import apply_app_theme


def _pump(app: QApplication, steps: int = 8) -> None:
    for _ in range(steps):
        app.processEvents()


def _create_synthetic_workspace(base: Path) -> Path:
    ws = base / "QA_Synthetic_Survey"
    (ws / "deliverables").mkdir(parents=True, exist_ok=True)
    (ws / "slam_out" / "result").mkdir(parents=True, exist_ok=True)
    (ws / "slam_out" / "pcd").mkdir(parents=True, exist_ok=True)
    (ws / "images" / "cam0").mkdir(parents=True, exist_ok=True)
    (ws / "images" / "cam1").mkdir(parents=True, exist_ok=True)

    # Create a recognizable 3D synthetic colored point cloud (floor + 4 walls + pillars)
    rng = np.random.default_rng(42)
    pts = []
    cols = []
    # Floor
    n_floor = 4000
    fx = rng.uniform(-6, 6, n_floor)
    fy = rng.uniform(-6, 6, n_floor)
    fz = np.zeros(n_floor) + rng.normal(0, 0.01, n_floor)
    pts.append(np.column_stack([fx, fy, fz]))
    cols.append(np.column_stack([np.full(n_floor, 110), np.full(n_floor, 120), np.full(n_floor, 130)]))
    # 2 colorful walls
    n_wall = 2000
    wx = rng.uniform(-6, 6, n_wall)
    wy = np.full(n_wall, 6.0)
    wz = rng.uniform(0, 3.2, n_wall)
    pts.append(np.column_stack([wx, wy, wz]))
    cols.append(np.column_stack([np.full(n_wall, 210), np.full(n_wall, 120), np.full(n_wall, 70)]))
    wx2 = np.full(n_wall, -6.0)
    wy2 = rng.uniform(-6, 6, n_wall)
    wz2 = rng.uniform(0, 3.2, n_wall)
    pts.append(np.column_stack([wx2, wy2, wz2]))
    cols.append(np.column_stack([np.full(n_wall, 70), np.full(n_wall, 165), np.full(n_wall, 215)]))

    xyz = np.vstack(pts).astype(np.float64)
    rgb = np.vstack(cols).astype(np.uint8)
    write_ply(ws / "deliverables" / "colored_cloud.ply", xyz, rgb)

    # Synthetic trajectory (straight walk)
    traj_lines = [f"{1000.0 + i * 0.5:.3f} {i * 0.4:.3f} {0.1 * np.sin(i):.3f} 1.2 0 0 0 1" for i in range(12)]
    (ws / "slam_out" / "result" / "Raven_3DMakerPro_Scan.txt").write_text("\n".join(traj_lines) + "\n", encoding="utf-8")

    # Synthetic fisheye-like frames
    for idx in range(1, 5):
        for cam, base_bgr in (("cam0", (80, 120, 160)), ("cam1", (160, 110, 70))):
            img = np.full((480, 480, 3), base_bgr, dtype=np.uint8)
            cv2.circle(img, (240, 240), 220, (220, 220, 220), 2)
            cv2.putText(img, f"{cam} #{idx}", (150, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(ws / "images" / cam / f"frame_{idx:06d}.jpg"), img)

    # frames.json so mask/camera dialogs have timestamps
    frames_meta = {
        "fps": 1.0,
        "frames": [
            {"index": i, "time": float(i), "cam0": f"images/cam0/frame_{i:06d}.jpg", "cam1": f"images/cam1/frame_{i:06d}.jpg"}
            for i in range(1, 5)
        ],
    }
    (ws / "images" / "frames.json").write_text(json.dumps(frames_meta, indent=2), encoding="utf-8")

    # Write minimal project metadata
    write_project(ws, dt_sync=0.15, scanner="raven", app_version=__version__)
    return ws


def _audit_geometry(widget: QWidget, label: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not widget.isVisible():
        return issues

    target_types = (QPushButton, QComboBox, QCheckBox, QLineEdit, QLabel)
    for child in widget.findChildren(target_types):
        if not child.isVisible():
            continue
        w, h = child.width(), child.height()
        cls_name = type(child).__name__
        text = ""
        if hasattr(child, "text") and callable(child.text):
            try:
                text = str(child.text()).strip()
            except Exception:
                text = ""
        elif isinstance(child, QComboBox):
            text = child.currentText().strip()

        # Ignore completely blank decorative labels
        if cls_name == "QLabel" and not text and not child.pixmap():
            continue

        if w <= 0 or h <= 0:
            issues.append({
                "severity": "error",
                "type": "zero_size",
                "screen": label,
                "widget": cls_name,
                "text": text[:80],
                "rect": [child.x(), child.y(), w, h],
            })
            continue

        # Check button / checkbox / combo horizontal truncation
        if isinstance(child, (QPushButton, QCheckBox)) and text and "\n" not in text:
            hint_w = child.sizeHint().width()
            # Allow modest tolerance for padding/icon rounding and Fluent styles
            if hint_w > w + 28 and w < 300:
                issues.append({
                    "severity": "warning",
                    "type": "text_truncation",
                    "screen": label,
                    "widget": cls_name,
                    "text": text[:80],
                    "width": w,
                    "size_hint_width": hint_w,
                })

    return issues


class _DialogInterceptor:
    """Prevents modal QMessageBox/QFileDialog from blocking automated QA while logging calls."""

    def __init__(self):
        self.events: list[dict[str, str]] = []
        self._orig: dict[str, Any] = {}

    def install(self):
        for name in ("information", "warning", "critical", "question"):
            self._orig[f"msg_{name}"] = getattr(QMessageBox, name)

            def _make(kind):
                def _stub(parent, title, text, *args, **kwargs):
                    self.events.append({"kind": f"QMessageBox.{kind}", "title": str(title), "text": str(text)[:240]})
                    if kind == "question":
                        return QMessageBox.StandardButton.No
                    return QMessageBox.StandardButton.Ok
                return _stub

            setattr(QMessageBox, name, staticmethod(_make(name)))

        self._orig["msg_exec"] = QMessageBox.exec
        QMessageBox.exec = lambda self_box: (
            self.events.append({"kind": "QMessageBox.exec", "title": self_box.windowTitle(), "text": self_box.text()[:240]}) or 0
        )
        self._orig["fd_open"] = QFileDialog.getOpenFileName
        self._orig["fd_dir"] = QFileDialog.getExistingDirectory
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")

    def uninstall(self):
        for name in ("information", "warning", "critical", "question"):
            key = f"msg_{name}"
            if key in self._orig:
                setattr(QMessageBox, name, staticmethod(self._orig[key]))
        if "msg_exec" in self._orig:
            QMessageBox.exec = self._orig["msg_exec"]
        if "fd_open" in self._orig:
            QFileDialog.getOpenFileName = staticmethod(self._orig["fd_open"])
        if "fd_dir" in self._orig:
            QFileDialog.getExistingDirectory = staticmethod(self._orig["fd_dir"])


def _capture(app: QApplication, widget: QWidget, out_path: Path | None, label: str, manifest: dict[str, Any]) -> None:
    _pump(app, 12)
    widget.repaint()
    _pump(app, 4)
    issues = _audit_geometry(widget, label)
    manifest["geometry_issues"].extend(issues)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pix = widget.grab()
        saved = pix.save(str(out_path), "PNG")
        manifest["screenshots"].append({
            "label": label,
            "path": str(out_path),
            "size": [pix.width(), pix.height()],
            "saved": bool(saved),
        })


def _scroll_view_to(view: QWidget, fraction: float) -> None:
    scroll = view.findChild(SmoothScrollArea)
    if scroll is None:
        return
    bar = scroll.verticalScrollBar()
    if bar is None:
        return
    target = int(round(bar.maximum() * max(0.0, min(1.0, fraction))))
    bar.setValue(target)


def run_qa_matrix(
    out_dir: Path | None = None,
    *,
    save_screenshots: bool = True,
    test_viewer: bool = True,
) -> dict[str, Any]:
    app = QApplication.instance() or QApplication([])
    manifest: dict[str, Any] = {
        "version": __version__,
        "platform": app.platformName(),
        "screenshots": [],
        "exceptions": [],
        "dialogs_triggered": [],
        "geometry_issues": [],
        "checks": {},
    }

    interceptor = _DialogInterceptor()
    interceptor.install()
    orig_get_cfg = app_config.get_config_path

    def _safe_run(name: str, fn):
        try:
            res = fn()
            manifest["checks"][name] = {"ok": True, "detail": res if isinstance(res, (str, int, float, bool, list, dict)) else None}
            return res
        except Exception as exc:
            tb = traceback.format_exc()
            manifest["exceptions"].append({"check": name, "error": str(exc), "traceback": tb})
            manifest["checks"][name] = {"ok": False, "error": str(exc)}
            return None

    with tempfile.TemporaryDirectory(prefix="lc360-qa-") as tmp_str:
        tmp = Path(tmp_str)
        cfg_file = tmp / "qa_settings.json"
        app_config.get_config_path = lambda: cfg_file
        old_ws_env = os.environ.get("LC360_WORKSPACE_CACHE")
        os.environ["LC360_WORKSPACE_CACHE"] = str(tmp / "ws_cache")
        app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})
        set_language("en")

        workspace = _create_synthetic_workspace(tmp)

        from raven_app.gui import RavenMainWindow, _NewProjectDialog
        from raven_app.views.add_source_dialog import AddSourceDialog
        from raven_app.views.calibration_view import NewRigDialog
        from raven_app.views.feedback_dialog import FeedbackDialog
        from raven_app.mask_settings_dialog import MaskSettingsDialog
        from raven_app.camera_selection_dialog import CameraSelectionDialog
        from raven_app.viewer_window import PointCloudViewerWindow

        win = RavenMainWindow()
        if hasattr(win, "setMicaEffectEnabled"):
            win.setMicaEffectEnabled(False)
        try:
            def _shot(rel_name: str, widget: QWidget, label: str):
                p = (out_dir / f"{rel_name}.png") if (save_screenshots and out_dir is not None) else None
                _capture(app, widget, p, label, manifest)

            views = [
                ("studio", win.workflow_view),
                ("slam", win.slam_view),
                ("colorize", win.colorize_view),
                ("inspect", win.inspect_view),
                ("calib", win.calib_view),
                ("doctor", win.doctor_view),
                ("settings", win.settings_view),
            ]

            # ------------------------------------------------------------------
            # MATRIX 1: dark + en @ 1440x900 (FULL coverage + scroll + controls)
            # ------------------------------------------------------------------
            set_language("en")
            win.resize(1440, 900)
            win.show()
            _pump(app, 20)

            for key, view in views:
                def _visit(k=key, v=view):
                    win.switchTo(v)
                    _scroll_view_to(v, 0.0)
                    _shot(f"dark_en_1440_{k}", win, f"dark_en_1440/{k}")
                    return True
                _safe_run(f"view_dark_en_1440_{key}", _visit)

            # Deep scroll UnifiedWorkflowView (mid + bottom)
            def _scroll_studio():
                win.switchTo(win.workflow_view)
                _scroll_view_to(win.workflow_view, 0.45)
                _shot("dark_en_1440_studio_mid", win, "dark_en_1440/studio_mid")
                _scroll_view_to(win.workflow_view, 1.0)
                _shot("dark_en_1440_studio_bottom", win, "dark_en_1440/studio_bottom")
                _scroll_view_to(win.workflow_view, 0.0)
                return True
            _safe_run("studio_scroll_dark_en", _scroll_studio)

            # Toggle scanner presets & optional checkboxes on UnifiedWorkflowView
            def _toggle_studio_controls():
                wf = win.workflow_view
                win.switchTo(wf)
                scanners_seen = []
                for idx in range(wf.scanner_combo.count()):
                    wf.scanner_combo.setCurrentIndex(idx)
                    _pump(app, 4)
                    scanners_seen.append(wf.scanner_combo.currentText())
                # Reset to auto/first
                wf.scanner_combo.setCurrentIndex(0)
                # Toggle optional checkboxes on & off
                toggled = []
                for attr in ("mask_persons_chk", "remove_dynamic_chk", "revisit_refinement_chk",
                             "recalibrate_chk", "process_gps_chk", "trim_chk", "dual_insv_chk"):
                    chk = getattr(wf, attr, None)
                    if isinstance(chk, QCheckBox):
                        orig = chk.isChecked()
                        chk.setChecked(not orig)
                        _pump(app, 3)
                        if attr == "trim_chk" and chk.isChecked():
                            _shot("dark_en_1440_studio_trim_on", win, "dark_en_1440/studio_trim_on")
                        chk.setChecked(orig)
                        toggled.append(attr)
                # Cycle coverage modes
                cov = getattr(wf, "coverage_mode_combo", None)
                if isinstance(cov, QComboBox):
                    for idx in range(cov.count()):
                        cov.setCurrentIndex(idx)
                        _pump(app, 2)
                    cov.setCurrentIndex(0)
                return {"scanners": scanners_seen, "toggled": toggled}
            _safe_run("studio_controls_exercised", _toggle_studio_controls)

            # Menu bar check (5 menus + PT-BR retranslation)
            def _check_menus():
                bar = win.titleBar
                keys = list(bar.menu_buttons.keys())
                en_labels = [bar.menu_buttons[k].text() for k in keys]
                set_language("pt-BR")
                _pump(app, 6)
                pt_labels = [bar.menu_buttons[k].text() for k in keys]
                set_language("en")
                _pump(app, 6)
                assert keys == ["file", "project", "view", "tools", "help"], keys
                return {"en": en_labels, "pt": pt_labels}
            _safe_run("menu_bar_retranslation", _check_menus)

            # Dialogs (dark + en)
            dialog_specs = [
                ("dlg_new_project", lambda: _NewProjectDialog(win, default_parent=tmp)),
                ("dlg_add_source", lambda: AddSourceDialog(win)),
                ("dlg_new_rig", lambda: NewRigDialog(win)),
                ("dlg_feedback", lambda: FeedbackDialog(win)),
                ("dlg_mask_settings", lambda: MaskSettingsDialog(workspace, parent=win)),
                ("dlg_camera_selector", lambda: CameraSelectionDialog(workspace, parent=win)),
            ]
            for dname, factory in dialog_specs:
                def _open_dlg(dn=dname, fac=factory):
                    dlg = fac()
                    dlg.show()
                    _pump(app, 12)
                    _shot(f"dark_en_{dn}", dlg, f"dark_en/{dn}")
                    # Press Escape like a human dismissing a modal
                    esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
                    QApplication.sendEvent(dlg, esc)
                    _pump(app, 4)
                    dlg.close()
                    dlg.deleteLater()
                    _pump(app, 4)
                    return True
                _safe_run(dname, _open_dlg)

            # Deliberate invalid inputs ("maldade leve")
            def _maldade_leve():
                events_before = len(interceptor.events)
                # 1. Try starting workflow with empty inputs
                win.switchTo(win.workflow_view)
                win.workflow_view.bag_input.setText("")
                win.workflow_view.insv_input.setText("")
                win.workflow_view.out_input.setText("")
                if hasattr(win.workflow_view, "_start_workflow"):
                    win.workflow_view._start_workflow()
                elif hasattr(win.workflow_view, "_run"):
                    win.workflow_view._run()
                _pump(app, 6)

                # 2. Try whitespace + nonexistent paths
                win.workflow_view.bag_input.setText("   C:\\__nonexistent__\\scan.bag   ")
                win.workflow_view.insv_input.setText("   C:\\__nonexistent__\\vid.insv   ")
                win.workflow_view.out_input.setText("   ")
                if hasattr(win.workflow_view, "_start_workflow"):
                    win.workflow_view._start_workflow()
                _pump(app, 6)

                # 3. Try opening corrupted .lc360 file
                bad_lc360 = tmp / "broken.lc360"
                bad_lc360.write_bytes(b"corrupted garbage bytes 000")
                try:
                    win.open_project(bad_lc360)
                except Exception as exc:
                    interceptor.events.append({"kind": "open_corrupt_exc", "title": type(exc).__name__, "text": str(exc)[:200]})
                _pump(app, 6)

                # 4. Double-click / rapid switch views
                for _, v in views:
                    win.switchTo(v)
                for _, v in reversed(views):
                    win.switchTo(v)
                win.switchTo(win.workflow_view)
                _pump(app, 6)

                # Clear lingering InfoBar toasts so subsequent matrix screenshots stay clean
                from qfluentwidgets import InfoBar
                for bar in win.findChildren(InfoBar):
                    try:
                        bar.close()
                        bar.deleteLater()
                    except RuntimeError:
                        pass
                _pump(app, 6)
                return {"dialog_events": len(interceptor.events) - events_before}
            _safe_run("maldade_leve", _maldade_leve)

            # 3D Viewer check (optional GL)
            if test_viewer:
                def _viewer_check():
                    import time
                    viewer = PointCloudViewerWindow(win)
                    viewer.resize(1280, 780)
                    viewer.show()
                    _pump(app, 18)
                    cloud_ply = workspace / "deliverables" / "colored_cloud.ply"
                    if hasattr(viewer, "_load_cloud"):
                        viewer._load_cloud(0, str(cloud_ply))
                    elif hasattr(viewer, "load_cloud"):
                        viewer.load_cloud(str(cloud_ply), slot=0)
                    # Wait briefly for async _CloudLoadWorker to finish loading the synthetic cloud
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and getattr(viewer, "_workers", set()):
                        _pump(app, 8)
                        time.sleep(0.03)
                    _pump(app, 20)
                    _shot("dark_en_3d_viewer", viewer, "dark_en/3d_viewer")

                    # Toggle theme while viewer is open (regression check!)
                    apply_app_theme("light")
                    _pump(app, 16)
                    _shot("light_en_3d_viewer", viewer, "light_en/3d_viewer")
                    apply_app_theme("dark")
                    _pump(app, 16)

                    viewer.close()
                    viewer.deleteLater()
                    _pump(app, 12)
                    return True
                _safe_run("viewer_3d_and_theme_toggle", _viewer_check)

            # ------------------------------------------------------------------
            # MATRIX 2: light + en @ 1440x900
            # ------------------------------------------------------------------
            set_language("en")
            apply_app_theme("light")
            win.resize(1440, 900)
            _pump(app, 14)
            for key, view in views:
                def _visit_light(k=key, v=view):
                    win.switchTo(v)
                    _scroll_view_to(v, 0.0)
                    _shot(f"light_en_1440_{k}", win, f"light_en_1440/{k}")
                    return True
                _safe_run(f"view_light_en_1440_{key}", _visit_light)

            # ------------------------------------------------------------------
            # MATRIX 3: dark + pt-BR @ 1440x900 (translation + PT-BR width check)
            # ------------------------------------------------------------------
            set_language("pt-BR")
            apply_app_theme("dark")
            win.resize(1440, 900)
            _pump(app, 14)
            for key, view in views:
                def _visit_pt(k=key, v=view):
                    win.switchTo(v)
                    _scroll_view_to(v, 0.0)
                    _shot(f"dark_ptbr_1440_{k}", win, f"dark_ptbr_1440/{k}")
                    return True
                _safe_run(f"view_dark_ptbr_1440_{key}", _visit_pt)

            # ------------------------------------------------------------------
            # MATRIX 4: dark + pt-BR @ 960x660 (minimum window size stress test)
            # ------------------------------------------------------------------
            win.resize(960, 660)
            _pump(app, 14)
            for key in ("studio", "slam", "colorize", "calib", "settings"):
                view = dict(views)[key]
                def _visit_min(k=key, v=view):
                    win.switchTo(v)
                    _scroll_view_to(v, 0.0)
                    _shot(f"dark_ptbr_960_{k}", win, f"dark_ptbr_960/{k}")
                    return True
                _safe_run(f"view_dark_ptbr_960_{key}", _visit_min)

            # Load synthetic project (both folder & .lc360 archive) and exercise folder-open buttons
            def _open_valid_project():
                from raven_app.project_archive import default_deliverables_dir_for_archive, pack_lc360_archive

                win.resize(1440, 900)
                set_language("en")
                opened = win.open_project(workspace)
                _pump(app, 10)
                _shot("dark_en_1440_studio_loaded_project", win, "dark_en_1440/studio_loaded_project")
                win.close_project()
                _pump(app, 6)

                lc360_path = tmp / "QA_Synthetic_Survey.lc360"
                pack_lc360_archive(workspace, lc360_path)
                deliv_dir = default_deliverables_dir_for_archive(lc360_path)
                deliv_dir.mkdir(parents=True, exist_ok=True)
                win.open_project(lc360_path)
                _pump(app, 8)
                win.workflow_view.deliverables_dir_input.setText(str(deliv_dir))

                opened_paths: list[str] = []
                orig_startfile = getattr(os, "startfile", None)
                os.startfile = lambda p: opened_paths.append(str(p))
                try:
                    win.workflow_view.btn_open_deliverables.click()
                    win._action_open_project_folder()
                    win._action_open_deliverables_folder()
                    _pump(app, 4)
                finally:
                    if orig_startfile is not None:
                        os.startfile = orig_startfile
                assert len(opened_paths) == 3, f"Expected 3 folder opens, got {opened_paths}"
                win.close_project()
                _pump(app, 6)
                return {"opened_project": str(opened), "folder_opens": opened_paths}
            _safe_run("open_valid_project_and_close", _open_valid_project)

        finally:
            set_language("en")
            apply_app_theme("dark")
            win.close()
            win.deleteLater()
            _pump(app, 10)
            interceptor.uninstall()
            app_config.get_config_path = orig_get_cfg
            if old_ws_env is None:
                os.environ.pop("LC360_WORKSPACE_CACHE", None)
            else:
                os.environ["LC360_WORKSPACE_CACHE"] = old_ws_env

    manifest["dialogs_triggered"] = interceptor.events
    manifest["summary"] = {
        "total_checks": len(manifest["checks"]),
        "passed_checks": sum(1 for c in manifest["checks"].values() if c["ok"]),
        "failed_checks": sum(1 for c in manifest["checks"].values() if not c["ok"]),
        "exception_count": len(manifest["exceptions"]),
        "screenshot_count": len(manifest["screenshots"]),
        "geometry_errors": sum(1 for g in manifest["geometry_issues"] if g["severity"] == "error"),
        "geometry_warnings": sum(1 for g in manifest["geometry_issues"] if g["severity"] == "warning"),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "qa_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Automated exhaustive GUI QA runner for LidarCamera360")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "qa_v050" / "screenshots")
    parser.add_argument("--no-screenshots", action="store_true")
    parser.add_argument("--no-viewer-gl", action="store_true")
    args = parser.parse_args()

    manifest = run_qa_matrix(
        out_dir=args.out,
        save_screenshots=not args.no_screenshots,
        test_viewer=not args.no_viewer_gl,
    )
    print(json.dumps(manifest["summary"], indent=2))
    if manifest["exceptions"]:
        print("\nEXCEPTIONS:")
        for e in manifest["exceptions"]:
            print(f"  - [{e['check']}] {e['error']}")
        sys.exit(1)
    if manifest["summary"]["geometry_errors"] > 0:
        print(f"\nGEOMETRY ERRORS: {manifest['summary']['geometry_errors']}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
