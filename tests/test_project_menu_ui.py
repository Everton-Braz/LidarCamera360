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
        APP.processEvents()


def test_open_lc360_package_and_gui_export_excludes_lc360(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "get_config_path", lambda: cfg_file)
    app_config.save_config({"theme": "dark", "language": "en", "recent_projects": []})

    assert "lc360" in lc_project.EXPORT_FORMATS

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
        assert (pkg / lc_project.PROJECT_FILE).is_file()

        win.close_project()
        opened_pkg = win.open_project(pkg_dest)
        assert opened_pkg == pkg_dest.resolve()
        assert "RiverMallPack.lc360" in win.windowTitle()

        # Verify GUI export dialog excludes '.lc360' package option (which now lives under File -> Save Project As)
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
        APP.processEvents()
