"""Tests for top menu bar, project workspace lifecycle, and .lc360 open/save actions."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication, QDialog
from qfluentwidgets import CheckBox

from raven_app import config as app_config
from raven_app import project as lc_project
from raven_app.dense_fusion import write_ply
from raven_app.gui import RavenMainWindow
from raven_app.i18n import set_language
from raven_app.views.menu_title_bar import MenuFluentTitleBar


APP = QApplication.instance() or QApplication([])


def test_menu_title_bar_menus_drag_region_and_retranslation(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    set_language("en")
    win = RavenMainWindow()
    try:
        win.resize(1200, 820)
        win.show()
        APP.processEvents()

        bar = win.titleBar
        assert isinstance(bar, MenuFluentTitleBar)
        assert list(bar.menu_buttons.keys()) == ["file", "project", "view", "tools", "help"]
        assert [bar.menu_buttons[k].text() for k in ("file", "project", "view", "tools", "help")] == [
            "File", "Project", "View", "Tools", "Help"
        ]

        btn_center = bar.menu_buttons["file"].mapTo(bar, QPoint(bar.menu_buttons["file"].width() // 2, bar.menu_buttons["file"].height() // 2))
        assert not bar._isDragRegion(btn_center)
        empty_x = min(bar.width() - 200, bar.menu_bar_widget.geometry().right() + 40)
        assert bar._isDragRegion(QPoint(empty_x, bar.height() // 2))

        set_language("pt-BR")
        APP.processEvents()
        assert [bar.menu_buttons[k].text() for k in ("file", "project", "view", "tools", "help")] == [
            "Arquivo", "Projeto", "Exibir", "Ferramentas", "Ajuda"
        ]

        set_language("en")
        APP.processEvents()
        assert [bar.menu_buttons[k].text() for k in ("file", "project", "view", "tools", "help")] == [
            "File", "Project", "View", "Tools", "Help"
        ]
    finally:
        set_language("en")
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_new_save_open_and_close_project_round_trip(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    win = RavenMainWindow()
    try:
        proj_dir = tmp_path / "RiverMallSurvey"
        created = win.new_project(proj_dir)
        assert created == proj_dir.resolve()
        assert (proj_dir / lc_project.WORKSPACE_FILE).is_file()
        assert win.workflow_view.out_input.text() == str(proj_dir.resolve())
        assert "RiverMallSurvey" in win.windowTitle()

        # Modify controls, save project, close, then reopen and verify state persists
        win.workflow_view.fps_spin.setValue(1.5)
        win.workflow_view.photometric_combo.setCurrentIndex(2)
        win.workflow_view.seed_percent_spin.setValue(75)
        win.workflow_view.revisit_refinement_chk.setChecked(False)
        win.save_project()

        win.close_project()
        assert win.current_project_dir is None
        assert win.workflow_view.out_input.text() == ""
        assert win.workflow_view.fps_spin.value() == 2.0
        assert win.workflow_view.revisit_refinement_chk.isChecked()

        opened = win.open_project(proj_dir)
        assert opened == proj_dir.resolve()
        assert win.workflow_view.fps_spin.value() == 1.5
        assert win.workflow_view.photometric_combo.currentData() == "ppisp-bilateral"
        assert win.workflow_view.seed_percent_spin.value() == 75
        assert not win.workflow_view.revisit_refinement_chk.isChecked()
        assert app_config.get_recent_projects()[0] == str(proj_dir.resolve())
    finally:
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_open_lc360_package_and_gui_export_excludes_lc360(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    assert "lc360" in lc_project.EXPORT_FORMATS
    assert "lc360_archive" in lc_project.EXPORT_FORMATS

    workspace = tmp_path / "workspace"
    (workspace / "deliverables").mkdir(parents=True)
    write_ply(workspace / "deliverables" / "cloud.ply", np.array([[0.0, 0.0, 0.0]]), np.array([[255, 0, 0]], np.uint8))
    lc_project.write_project(workspace, dt_sync=1.25, scanner="raven", app_version="0.5.0")

    pkg_dest = tmp_path / "RiverMallPack.lc360"
    win = RavenMainWindow()
    try:
        win.open_project(workspace)
        pkg = win.save_project_as(pkg_dest)
        assert pkg == pkg_dest.resolve()
        # Single-file compacted .lc360 archive (like LichtFeld Studio .licht)
        assert pkg.is_file()
        from raven_app.project_archive import is_lc360_archive
        assert is_lc360_archive(pkg)
        assert lc_project.validate_project(pkg).ok

        win.close_project()
        opened_pkg = win.open_project(pkg_dest)
        assert opened_pkg == pkg_dest.resolve()
        assert win.current_project_file == pkg_dest.resolve()
        assert "RiverMallPack.lc360" in win.windowTitle()
        assert app_config.get_recent_projects()[0] == str(pkg_dest.resolve())

        # Also verify legacy .lc360 folder packages still open seamlessly
        legacy_folder = lc_project.package_lc360(workspace, tmp_path / "LegacyPack.lc360")
        assert legacy_folder.is_dir()
        opened_legacy = win.open_project(legacy_folder)
        assert opened_legacy == legacy_folder.resolve()
        assert win.current_project_file is None

        # Verify GUI export dialog excludes '.lc360' package options (which live under File -> Save Project As)
        seen_labels = []

        def fake_exec(dialog_self):
            seen_labels.extend(cb.text() for cb in dialog_self.findChildren(CheckBox))
            return QDialog.DialogCode.Rejected

        monkeypatch.setattr(QDialog, "exec", fake_exec)
        win.workflow_view._action_export_from_project(pkg_dest)
        assert seen_labels
        assert all(".lc360" not in label for label in seen_labels)
    finally:
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_lc360_archive_ui_displays_project_file_not_cache_and_manual_edit_syncs(tmp_path, monkeypatch):
    from raven_app.project_archive import workspace_dir_for_archive

    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    set_language("en")
    win = RavenMainWindow()
    try:
        wf = win.workflow_view
        proj_file = (tmp_path / "RiverMallArchive.lc360").resolve()

        # New .lc360 project displays the .lc360 file path, NOT the managed cache directory, and defaults deliverables folder
        created = win.new_project(proj_file)
        assert created == proj_file
        assert wf.out_input.text() == str(proj_file)
        assert "workspaces" not in wf.out_input.text().lower()
        assert "ws_cache" not in wf.out_input.text().lower()
        assert wf.out_label.text() == "Project File (.lc360):"
        assert wf.active_workspace_dir() == workspace_dir_for_archive(proj_file)
        assert not wf.deliverables_dir_row.isHidden()
        assert wf.deliverables_dir_input.text() == str((tmp_path / "RiverMallArchive_deliverables").resolve())

        # Save & reopen preserve the .lc360 display and managed workspace cache dir
        saved = win.save_project()
        assert saved == proj_file
        assert wf.out_input.text() == str(proj_file)
        assert wf.active_workspace_dir() == workspace_dir_for_archive(proj_file)

        # Save As to a new .lc360 path updates UI display to the new .lc360 path
        proj_copy = (tmp_path / "RiverMallCopy.lc360").resolve()
        saved_as = win.save_project_as(proj_copy)
        assert saved_as == proj_copy
        assert wf.out_input.text() == str(proj_copy)
        assert wf.active_workspace_dir() == workspace_dir_for_archive(proj_copy)

        win.close_project()
        assert wf.out_input.text() == ""
        assert wf.out_label.text() == "Output Directory:"
        assert wf.deliverables_dir_row.isHidden()
        assert wf.active_workspace_dir() is None

        reopened = win.open_project(proj_copy)
        assert reopened == proj_copy
        assert wf.out_input.text() == str(proj_copy)
        assert wf.out_label.text() == "Project File (.lc360):"
        assert wf.active_workspace_dir() == workspace_dir_for_archive(proj_copy)

        # Retranslation updates the project file & deliverables folder labels in pt-BR
        set_language("pt-BR")
        APP.processEvents()
        assert wf.out_label.text() == "Arquivo de Projeto (.lc360):"
        assert wf.deliverables_dir_label.text() == "Pasta de entregáveis:"
        set_language("en")
        APP.processEvents()
        assert wf.out_label.text() == "Project File (.lc360):"
        assert wf.deliverables_dir_label.text() == "Deliverables folder:"

        # Project menu includes compact and open-deliverables actions
        menu_texts = [act.text() for act, _key in win._menu_labels if hasattr(act, "text")]
        assert "Reduce Size / Compact Project (.lc360)..." in menu_texts
        assert "Open Deliverables Folder" in menu_texts

        # Manual edit to a plain folder path clears active_project_file and reverts label
        plain_dir = tmp_path / "ManualFolder"
        wf.out_input.setText(str(plain_dir))
        wf.out_input.editingFinished.emit()
        assert wf.active_project_file is None
        assert wf.active_workspace_dir() == plain_dir
        assert wf.out_label.text() == "Output Directory:"
        assert win.current_project_file is None

        # Manual edit to a .lc360 path re-syncs active_project_file and managed workspace dir
        manual_lc360 = (tmp_path / "ManualScan.lc360").resolve()
        wf.out_input.setText(str(manual_lc360))
        wf.out_input.editingFinished.emit()
        assert wf.active_project_file == manual_lc360
        assert wf.active_workspace_dir() == workspace_dir_for_archive(manual_lc360)
        assert wf.out_label.text() == "Project File (.lc360):"
        assert win.current_project_file == manual_lc360

        # Auto-assigning default project from bag also shows .lc360 file path (not cache)
        win.close_project()
        fake_bag = tmp_path / "LIDAR_AutoBag.bag"
        fake_bag.write_bytes(b"bag")
        wf._assign_default_project_for_bag(fake_bag)
        expected_bag_proj = (tmp_path / "AutoBag.lc360").resolve()
        assert wf.out_input.text() == str(expected_bag_proj)
        assert wf.active_project_file == expected_bag_proj
        assert wf.active_workspace_dir() == workspace_dir_for_archive(expected_bag_proj)
        assert wf.out_label.text() == "Project File (.lc360):"

        # Saving an auto-assigned or manually typed new .lc360 project saves directly without a file dialog
        from PyQt6.QtWidgets import QFileDialog
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected Save As dialog"))),
        )
        saved_auto = win.save_project()
        assert saved_auto == expected_bag_proj
        assert expected_bag_proj.is_file()

        # Saving over an existing populated .lc360 typed manually into out_input NEVER wipes its cloud
        from raven_app.project_archive import inspect_lc360_archive, pack_lc360_archive
        win.close_project()
        src_ws = tmp_path / "populated_src"
        (src_ws / "deliverables").mkdir(parents=True)
        write_ply(src_ws / "deliverables" / "cloud.ply", np.array([[0.0, 1.0, 2.0]]), np.array([[255, 0, 0]], np.uint8))
        lc_project.write_project(src_ws, dt_sync=0.75, scanner="raven", app_version="0.5.0")
        populated_arc = pack_lc360_archive(src_ws, tmp_path / "PopulatedManual.lc360", log=lambda *_: None)
        wf.out_input.setText(str(populated_arc))
        wf.out_input.editingFinished.emit()
        wf.active_workspace_dir().mkdir(parents=True, exist_ok=True)
        wf.fps_spin.setValue(3.0)
        assert win.save_project() == populated_arc
        assert inspect_lc360_archive(populated_arc)["artifacts"]["has_colored_ply"]
        assert lc_project.load_workspace_state(populated_arc)["fps"] == 3.0

        # Explicit save_project(plain_folder) while a .lc360 is active switches UI/window to folder mode
        plain_out = tmp_path / "ExplicitPlainOut"
        assert win.save_project(plain_out) == plain_out.resolve()
        assert win.current_project_file is None
        assert wf.active_project_file is None
        assert wf.out_input.text() == str(plain_out.resolve())
        assert wf.out_label.text() == "Output Directory:"

        # When active_project_file is None, active_workspace_dir() reads out_input (never stale _workspace_dir)
        wf._workspace_dir = tmp_path / "stale_cache"
        wf.out_input.blockSignals(True)
        wf.out_input.setText(str(plain_dir))
        wf.out_input.blockSignals(False)
        assert wf.active_workspace_dir() == plain_dir
    finally:
        set_language("en")
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_run_archive_task_threaded_and_error_propagation(tmp_path, monkeypatch):
    import time
    from PyQt6.QtCore import QThread, QTimer
    from PyQt6.QtWidgets import QProgressDialog

    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    win = RavenMainWindow()
    try:
        # Offscreen mode runs synchronously
        assert win._run_archive_task("T", "L", lambda: 42) == 42
        with pytest.raises(RuntimeError, match="sync-boom"):
            win._run_archive_task("T", "L", lambda: (_ for _ in ()).throw(RuntimeError("sync-boom")))

        # Non-offscreen mode runs fn off the GUI thread and propagates results/errors
        monkeypatch.setattr(APP, "platformName", lambda: "windows")
        ran_on_worker = []

        def _worker_fn():
            ran_on_worker.append(QThread.currentThread() != APP.thread())
            return "ok-threaded"

        assert win._run_archive_task("Opening", "Opening .lc360 project...", _worker_fn) == "ok-threaded"
        assert ran_on_worker == [True]

        # Escape / reject cannot dismiss the modal progress dialog prematurely
        still_visible = []

        def _slow_fn():
            time.sleep(0.12)
            return "still-running-ok"

        def _try_reject():
            for w in APP.topLevelWidgets():
                if isinstance(w, QProgressDialog) and w.isVisible():
                    w.reject()
                    still_visible.append(w.isVisible())

        QTimer.singleShot(30, _try_reject)
        assert win._run_archive_task("Packing", "Saving .lc360 project...", _slow_fn) == "still-running-ok"
        assert still_visible == [True]

        with pytest.raises(ValueError, match="thread-boom"):
            win._run_archive_task("Saving", "Saving .lc360 project...", lambda: (_ for _ in ()).throw(ValueError("thread-boom")))
    finally:
        win.close()
        win.deleteLater()
        APP.processEvents()


def test_gui_export_dialog_allows_and_dispatches_on_demand_openmvs_build(tmp_path, monkeypatch):
    """Export dialog keeps missing dense/mesh options selectable when OpenMVS is available and runs only what is needed."""
    from PyQt6.QtWidgets import QDialogButtonBox, QFileDialog
    from raven_app.project_archive import pack_lc360_archive

    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    monkeypatch.setenv("LC360_WORKSPACE_CACHE", str(tmp_path / "ws_cache"))
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    ws = tmp_path / "day1_ws"
    (ws / "deliverables").mkdir(parents=True)
    write_ply(ws / "deliverables" / "cloud.ply", np.array([[0.0, 1.0, 2.0]]), np.array([[200, 100, 50]], np.uint8))
    (ws / "images" / "cam0").mkdir(parents=True)
    (ws / "images" / "cam0" / "frame_000001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (ws / "images" / "cam0" / "frame_000002.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    sparse = ws / "colmap_3dgs" / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 THIN_PRISM_FISHEYE 64 64 20 20 32 32 0 0 0 0 0 0 0 0\n", encoding="utf-8")
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 cam0/frame_000001.jpg\n\n"
        "2 1 0 0 0 -0.5 0 0 1 cam0/frame_000002.jpg\n\n",
        encoding="utf-8",
    )
    lc_project.write_project(ws, dt_sync=0.0, scanner="raven", app_version="0.5.0")
    arc = pack_lc360_archive(ws, tmp_path / "Day1Export.lc360", log=lambda *_: None)

    fake_openmvs = tmp_path / "DensifyPointCloud.exe"
    fake_openmvs.write_bytes(b"exe")
    monkeypatch.setattr("raven_app.views.unified_workflow_view.get_openmvs_bin", lambda: fake_openmvs)
    monkeypatch.setattr("raven_app.views.unified_workflow_view.has_programs", lambda _p: True)

    set_language("en")
    win = RavenMainWindow()
    try:
        win.open_project(arc)
        wf = win.workflow_view
        dest_dir = tmp_path / "exported_mesh"

        observed = {}

        def fake_exec(dlg_self):
            cbs = dlg_self.findChildren(CheckBox)
            btn_box = dlg_self.findChild(QDialogButtonBox)
            ok_btn = btn_box.button(QDialogButtonBox.StandardButton.Ok)
            observed["initial_ok"] = ok_btn.text()
            mesh_cb = next(c for c in cbs if "Textured mesh" in c.text())
            dense_cb = next(c for c in cbs if "Dense fused cloud (.PLY" in c.text())
            observed["mesh_enabled"] = mesh_cb.isEnabled()
            observed["dense_enabled"] = dense_cb.isEnabled()
            observed["mesh_label"] = mesh_cb.text()
            mesh_cb.setChecked(True)
            dense_cb.setChecked(True)
            APP.processEvents()
            observed["build_ok"] = ok_btn.text()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QDialog, "exec", fake_exec)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(dest_dir)))

        dispatched = {}

        def fake_start_job(args, log_path=None, initial_log=None):
            dispatched["args"] = list(args)
            return True

        monkeypatch.setattr(wf.runner, "start_job", fake_start_job)

        wf._action_export_from_project(arc)

        assert observed["mesh_enabled"] is True
        assert observed["dense_enabled"] is True
        assert "extra step" in observed["mesh_label"].lower()
        assert observed["initial_ok"] == "Export"
        assert observed["build_ok"] == "Build & Export"
        assert dispatched["args"][:2] == ["export", "--project"]
        assert "--build-missing" in dispatched["args"]
        assert "dense_ply" in dispatched["args"]
        assert "textured_mesh" in dispatched["args"]
        assert "--optimize-glb" in dispatched["args"]
    finally:
        set_language("en")
        win.close()
        win.deleteLater()
        APP.processEvents()
