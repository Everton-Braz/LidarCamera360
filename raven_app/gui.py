"""Desktop interface built with PyQt6 and qfluentwidgets."""
import os
import sys
from pathlib import Path
from typing import Optional
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QMessageBox, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    Action, FluentIcon, InfoBar, InfoBarPosition, LineEdit, NavigationItemPosition,
    PushButton, RoundMenu, FluentWindow,
    setTheme, Theme, isDarkTheme
)

from raven_app import __version__
from raven_app.process_runner import ProcessRunner
from raven_app.views.unified_workflow_view import UnifiedWorkflowView
from raven_app.views.slam_view import SlamView
from raven_app.views.colorize_view import ColorizeView
from raven_app.views.inspect_view import InspectView
from raven_app.views.calibration_view import CalibrationView
from raven_app.views.doctor_view import DoctorView
from raven_app.views.settings_view import SettingsView
from raven_app.views.feedback_dialog import FeedbackDialog
from raven_app.views.menu_title_bar import MenuFluentTitleBar
from raven_app.config import (
    load_config, get_app_root, get_recent_projects, add_recent_project, clear_recent_projects,
)
from raven_app.project import (
    PROJECT_FILE, WORKSPACE_FILE, audit_workspace, cleanup_workspace,
    find_colored_cloud, find_trajectory, is_project_dir, load_workspace_state,
    package_lc360, save_workspace_state, write_project,
)
from raven_app.project_validate import validate_project
from raven_app.i18n import (
    set_language, tr, register_language_listener, unregister_language_listener
)
try:
    from raven_app.branding import APP_NAME, APP_DESCRIPTION
except ImportError:
    APP_NAME, APP_DESCRIPTION = "RavenCalibrator", "LiDAR and camera calibration"


def _get_app_icon() -> QIcon:
    root = get_app_root()
    for candidate in (root / "assets/app.ico", root / "assets/logo.png"):
        if candidate.is_file():
            return QIcon(str(candidate))
    return QIcon()


class _NewProjectDialog(QDialog):
    """Prompt for project name and parent location when creating a new LidarCamera360 project."""

    def __init__(self, parent=None, default_parent: Optional[Path] = None):
        super().__init__(parent)
        self.setWindowTitle(tr("New Project"))
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name_input = LineEdit(self)
        self.name_input.setPlaceholderText(tr("e.g. RiverMall_Survey"))

        base_dir = default_parent if (default_parent and default_parent.is_dir()) else Path.home() / "Documents"
        self.parent_input = LineEdit(self)
        self.parent_input.setText(str(base_dir))
        btn_browse = PushButton(tr("Browse"), self, icon=FluentIcon.FOLDER)
        btn_browse.clicked.connect(self._browse_parent)
        parent_row = QHBoxLayout()
        parent_row.addWidget(self.parent_input, 1)
        parent_row.addWidget(btn_browse)

        parent_wrap = QWidget(self)
        parent_wrap.setLayout(parent_row)
        parent_row.setContentsMargins(0, 0, 0, 0)

        form.addRow(tr("Project name:"), self.name_input)
        form.addRow(tr("Location:"), parent_wrap)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_parent(self):
        folder = QFileDialog.getExistingDirectory(self, tr("Select Project Location"), self.parent_input.text().strip())
        if folder:
            self.parent_input.setText(folder)

    def _on_accept(self):
        name = self.name_input.text().strip()
        parent = self.parent_input.text().strip()
        if not name or not parent:
            QMessageBox.warning(self, tr("New Project"), tr("Please specify a project name and location."))
            return
        self.accept()

    def destination_dir(self) -> Path:
        return Path(self.parent_input.text().strip()) / self.name_input.text().strip()


class RavenMainWindow(FluentWindow):
    """Main application window built with PyQt6 and qfluentwidgets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitleBar(MenuFluentTitleBar(self))
        self.current_project_dir: Optional[Path] = None
        self._update_window_title()
        self.resize(1160, 820)
        self.setMinimumSize(960, 660)

        # Apply saved theme from configuration
        from raven_app.theme_manager import apply_app_theme
        apply_app_theme()

        # Set application and window icon
        icon = _get_app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
            if hasattr(self, 'titleBar') and hasattr(self.titleBar, 'setIcon'):
                self.titleBar.setIcon(icon)

        # Initialize shared execution runner
        self.runner = ProcessRunner(self)

        # Initialize Sub-interfaces / Views
        self.workflow_view = UnifiedWorkflowView(self.runner, self)
        self.slam_view = SlamView(self.runner, self)
        self.colorize_view = ColorizeView(self.runner, self)
        self.inspect_view = InspectView(self)
        self.calib_view = CalibrationView(self)
        self.doctor_view = DoctorView(self)
        self.settings_view = SettingsView(self)
        self.viewer_window = None

        # Wire up inter-view communication
        self.inspect_view.apply_to_slam_requested.connect(self._on_apply_topics_to_slam)
        self.calib_view.profiles_changed.connect(self.workflow_view._populate_rig_profiles)
        self.workflow_view.project_run_completed.connect(self._on_project_run_completed)

        # Setup Top Menu Bar + Navigation Rail + Global Shortcuts
        self._init_menu_bar()
        self._init_shortcuts()
        self._init_navigation()
        self.titleBar.raise_()

        # Listen for runtime language changes
        register_language_listener(self._on_language_changed_globally)

    def _update_window_title(self):
        if self.current_project_dir is not None:
            self.setWindowTitle(f"{self.current_project_dir.name} — {APP_NAME}")
        else:
            self.setWindowTitle(f"{APP_NAME} • {tr(APP_DESCRIPTION)}")

    def _init_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+N"), self, lambda: self.new_project())
        QShortcut(QKeySequence("Ctrl+O"), self, lambda: self.open_project())
        QShortcut(QKeySequence("Ctrl+S"), self, lambda: self.save_project())
        QShortcut(QKeySequence("Ctrl+Shift+S"), self, lambda: self.save_project_as())
        QShortcut(QKeySequence("Ctrl+E"), self, self._action_export_deliverables)
        QShortcut(QKeySequence("F5"), self, self._action_start_workflow)
        QShortcut(QKeySequence("Ctrl+3"), self, self._open_viewer)
        QShortcut(QKeySequence("Ctrl+,"), self, lambda: self.switchTo(self.settings_view))

    def _init_menu_bar(self):
        title_bar = self.titleBar
        if not isinstance(title_bar, MenuFluentTitleBar):
            return

        self._menu_labels: list[tuple[object, str]] = []

        def _reg_action(icon, key_text: str, handler, shortcut: str | None = None) -> Action:
            act = Action(icon, tr(key_text), self, shortcut=shortcut) if shortcut else Action(icon, tr(key_text), self)
            act.triggered.connect(handler)
            self._menu_labels.append((act, key_text))
            return act

        # 1. File menu
        file_menu = RoundMenu(tr("File"), self)
        self.recent_projects_menu = RoundMenu(tr("Open Recent"), self)
        self.recent_projects_menu.setIcon(FluentIcon.FOLDER)
        self._menu_labels.append((self.recent_projects_menu, "Open Recent"))
        self._refresh_recent_menu()

        file_menu.addAction(_reg_action(FluentIcon.ADD, "New Project...", lambda: self.new_project(), "Ctrl+N"))
        file_menu.addAction(_reg_action(FluentIcon.FOLDER, "Open Project...", lambda: self.open_project(), "Ctrl+O"))
        file_menu.addMenu(self.recent_projects_menu)
        file_menu.addSeparator()
        file_menu.addAction(_reg_action(FluentIcon.SAVE, "Save Project", lambda: self.save_project(), "Ctrl+S"))
        file_menu.addAction(_reg_action(FluentIcon.SAVE_AS, "Save Project As (.lc360)...", lambda: self.save_project_as(), "Ctrl+Shift+S"))
        file_menu.addAction(_reg_action(FluentIcon.CLOSE, "Close Project", self.close_project))
        file_menu.addSeparator()
        file_menu.addAction(_reg_action(FluentIcon.SHARE, "Export Deliverables...", self._action_export_deliverables, "Ctrl+E"))
        file_menu.addSeparator()
        file_menu.addAction(_reg_action(FluentIcon.CLOSE, "Exit", self.close))
        title_bar.add_menu("file", tr("File"), file_menu)

        # 2. Project menu
        project_menu = RoundMenu(tr("Project"), self)
        project_menu.addAction(_reg_action(FluentIcon.PLAY, "Start Unified Workflow", self._action_start_workflow, "F5"))
        project_menu.addSeparator()
        project_menu.addAction(_reg_action(FluentIcon.CHECKBOX, "Validate Project (.lc360)...", lambda: self.validate_current_project()))
        project_menu.addAction(_reg_action(FluentIcon.BROOM, "Clean Intermediate Caches...", lambda: self.clean_project_caches()))
        project_menu.addSeparator()
        project_menu.addAction(_reg_action(FluentIcon.FOLDER, "Open Project Folder", self._action_open_project_folder))
        project_menu.addAction(_reg_action(FluentIcon.TILES, "Rig Profiles...", lambda: self.switchTo(self.calib_view)))
        title_bar.add_menu("project", tr("Project"), project_menu)

        # 3. View menu
        view_menu = RoundMenu(tr("View"), self)
        view_menu.addAction(_reg_action(FluentIcon.APPLICATION, "Unified Studio", lambda: self.switchTo(self.workflow_view)))
        view_menu.addAction(_reg_action(FluentIcon.SPEED_HIGH, "FAST-LIVO2 SLAM", lambda: self.switchTo(self.slam_view)))
        view_menu.addAction(_reg_action(FluentIcon.PALETTE, "Colorize Cloud", lambda: self.switchTo(self.colorize_view)))
        view_menu.addAction(_reg_action(FluentIcon.FOLDER, "Bag Inspector", lambda: self.switchTo(self.inspect_view)))
        view_menu.addAction(_reg_action(FluentIcon.TILES, "Rig Profiles", lambda: self.switchTo(self.calib_view)))
        view_menu.addSeparator()
        view_menu.addAction(_reg_action(FluentIcon.VIEW, "Open 3D Viewer", self._open_viewer, "Ctrl+3"))
        view_menu.addSeparator()
        view_menu.addAction(_reg_action(FluentIcon.SETTING, "Settings", lambda: self.switchTo(self.settings_view), "Ctrl+,"))
        title_bar.add_menu("view", tr("View"), view_menu)

        # 4. Tools menu
        tools_menu = RoundMenu(tr("Tools"), self)
        tools_menu.addAction(_reg_action(FluentIcon.VIEW, "Image Coverage Selector...", lambda: (self.switchTo(self.workflow_view), self.workflow_view._open_camera_selector())))
        tools_menu.addAction(_reg_action(FluentIcon.EDIT, "Mask Settings...", lambda: (self.switchTo(self.workflow_view), self.workflow_view._open_mask_settings())))
        tools_menu.addSeparator()
        tools_menu.addAction(_reg_action(FluentIcon.HEART, "System Doctor", lambda: self.switchTo(self.doctor_view)))
        title_bar.add_menu("tools", tr("Tools"), tools_menu)

        # 5. Help menu
        help_menu = RoundMenu(tr("Help"), self)
        help_menu.addAction(_reg_action(FluentIcon.FEEDBACK, "Send Feedback...", self._open_feedback_dialog))
        help_menu.addSeparator()
        help_menu.addAction(_reg_action(FluentIcon.INFO, "About LidarCamera360", self._action_about))
        title_bar.add_menu("help", tr("Help"), help_menu)

    def _retranslate_menu_bar(self):
        title_bar = self.titleBar
        if not isinstance(title_bar, MenuFluentTitleBar):
            return
        for key, label in (("file", "File"), ("project", "Project"), ("view", "View"), ("tools", "Tools"), ("help", "Help")):
            title_bar.set_menu_text(key, tr(label))
        for item, key_text in getattr(self, "_menu_labels", ()):
            if isinstance(item, RoundMenu):
                item.setTitle(tr(key_text))
            else:
                item.setText(tr(key_text))
        self._refresh_recent_menu()

    def _refresh_recent_menu(self):
        menu = getattr(self, "recent_projects_menu", None)
        if menu is None:
            return
        menu.clear()
        recents = get_recent_projects()
        if not recents:
            empty_act = Action(tr("(No recent projects)"), self)
            empty_act.setEnabled(False)
            menu.addAction(empty_act)
            return
        for raw_path in recents:
            p = Path(raw_path)
            act = Action(FluentIcon.FOLDER, f"{p.name}  ({p.parent})", self)
            act.triggered.connect(lambda _checked=False, target=p: self.open_project(target))
            menu.addAction(act)
        menu.addSeparator()
        act_clear = Action(FluentIcon.DELETE, tr("Clear Recent"), self)
        act_clear.triggered.connect(self._clear_recent_projects)
        menu.addAction(act_clear)

    def _clear_recent_projects(self):
        clear_recent_projects()
        self._refresh_recent_menu()

    def _resolve_active_project_dir(self) -> Optional[Path]:
        if self.current_project_dir is not None and self.current_project_dir.is_dir():
            return self.current_project_dir
        out = self.workflow_view.out_input.text().strip()
        if out and Path(out).is_dir():
            return Path(out).resolve()
        return None

    def new_project(self, folder: Optional[Path | str] = None) -> Optional[Path]:
        """Create a new LidarCamera360 project folder with default workspace settings."""
        if folder is None or isinstance(folder, bool):
            default_parent = self.current_project_dir.parent if self.current_project_dir else None
            dlg = _NewProjectDialog(self, default_parent=default_parent)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return None
            target = dlg.destination_dir()
        else:
            target = Path(folder)
        target = target.resolve()
        target.mkdir(parents=True, exist_ok=True)
        self.workflow_view.reset_to_defaults(output_dir=str(target))
        save_workspace_state(target, self.workflow_view.get_workspace_state())
        self.current_project_dir = target
        add_recent_project(target)
        self._refresh_recent_menu()
        self._update_window_title()
        self.switchTo(self.workflow_view)
        InfoBar.success(
            title=tr("Project created"),
            content=str(target),
            orient=Qt.Orientation.Horizontal,
            position=InfoBarPosition.TOP,
            duration=4000,
            parent=self,
        )
        return target

    def open_project(self, folder: Optional[Path | str] = None) -> Optional[Path]:
        """Open an existing workspace folder or `.lc360` package and restore its settings."""
        if folder is None or isinstance(folder, bool):
            start_dir = str(self.current_project_dir.parent) if self.current_project_dir else ""
            chosen = QFileDialog.getExistingDirectory(
                self, tr("Open Project Folder (.lc360 or workspace)"), start_dir
            )
            if not chosen:
                return None
            target = Path(chosen).resolve()
        else:
            target = Path(folder).resolve()

        if not is_project_dir(target):
            InfoBar.error(
                title=tr("Not a project"),
                content=tr("No project.json, workspace.json, or workflow_config.json was found in that folder."),
                parent=self,
                duration=5000,
            )
            return None

        if (target / PROJECT_FILE).is_file():
            report = validate_project(target)
            if not report.ok:
                detail = "; ".join(f"{f.code}: {f.message}" for f in report.errors[:3])
                InfoBar.error(
                    title=tr("Invalid .lc360 project"),
                    content=detail,
                    parent=self,
                    duration=7000,
                )
                return None

        state = load_workspace_state(target)
        self.workflow_view.apply_workspace_state(state, project_dir=target)
        self.current_project_dir = target
        add_recent_project(target)
        self._refresh_recent_menu()
        self._update_window_title()
        self.switchTo(self.workflow_view)
        kind = ".lc360" if target.suffix.lower() == ".lc360" else tr("workspace")
        InfoBar.success(
            title=tr("Project opened"),
            content=f"{target.name} ({kind})",
            orient=Qt.Orientation.Horizontal,
            position=InfoBarPosition.TOP,
            duration=3500,
            parent=self,
        )
        return target

    def save_project(self, folder: Optional[Path | str] = None) -> Optional[Path]:
        """Save workspace state (and refresh project.json when a colored cloud exists)."""
        if folder is not None and not isinstance(folder, bool):
            target = Path(folder).resolve()
        else:
            target = self._resolve_active_project_dir()
        if target is None:
            return self.save_project_as()

        target.mkdir(parents=True, exist_ok=True)
        state = self.workflow_view.get_workspace_state()
        state["output_dir"] = str(target)
        save_workspace_state(target, state)

        if find_colored_cloud(target) is not None:
            scanner = ["auto", "eagle", "raven"][self.workflow_view.scanner_combo.currentIndex()]
            write_project(
                target,
                dt_sync=float(state.get("dt") or 0.0) if not state.get("auto_sync", True) and state.get("dt") else 0.0,
                scanner="" if scanner == "auto" else scanner,
                rig_profile=state.get("rig_profile", ""),
                insv=state.get("insv", ""),
                app_version=__version__,
            )
        self.current_project_dir = target
        add_recent_project(target)
        self._refresh_recent_menu()
        self._update_window_title()
        InfoBar.success(
            title=tr("Project saved"),
            content=str(target / WORKSPACE_FILE),
            orient=Qt.Orientation.Horizontal,
            position=InfoBarPosition.TOP,
            duration=3000,
            parent=self,
        )
        return target

    def save_project_as(self, dest: Optional[Path | str] = None) -> Optional[Path]:
        """Save a portable validated `.lc360` project package (or workspace copy if unbuilt)."""
        source = self._resolve_active_project_dir()
        has_cloud = source is not None and find_colored_cloud(source) is not None

        if dest is None or isinstance(dest, bool):
            default_base = source.parent if source is not None else (Path.home() / "Documents")
            default_stem = source.stem if source is not None else "NewProject"
            if has_cloud or (source is not None and (source / PROJECT_FILE).is_file()):
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    tr("Save Project As (.lc360)"),
                    str(default_base / f"{default_stem}.lc360"),
                    tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
                )
                if not chosen:
                    return None
                target = Path(chosen)
            else:
                chosen = QFileDialog.getExistingDirectory(
                    self, tr("Save Project Workspace Folder"), str(default_base)
                )
                if not chosen:
                    return None
                target = Path(chosen)
        else:
            target = Path(dest)

        target = target.resolve()
        if source is not None and (has_cloud or (source / PROJECT_FILE).is_file()):
            if not (source / PROJECT_FILE).is_file():
                write_project(source, app_version=__version__)
            if target.suffix.lower() != ".lc360":
                target = target.with_suffix(".lc360")
            try:
                pkg = package_lc360(source, target)
            except Exception as exc:
                InfoBar.error(title=tr("Could not save .lc360 project"), content=str(exc), parent=self, duration=7000)
                return None
            add_recent_project(pkg)
            self._refresh_recent_menu()
            InfoBar.success(
                title=tr("Saved .lc360 project package"),
                content=str(pkg),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=5000,
                parent=self,
            )
            return pkg

        target.mkdir(parents=True, exist_ok=True)
        state = self.workflow_view.get_workspace_state()
        state["output_dir"] = str(target)
        save_workspace_state(target, state)
        self.workflow_view.out_input.setText(str(target))
        self.current_project_dir = target
        add_recent_project(target)
        self._refresh_recent_menu()
        self._update_window_title()
        InfoBar.info(
            title=tr("Project workspace saved"),
            content=tr("Saved workspace to {path}. A portable .lc360 package can be created after running the workflow.").format(path=target),
            parent=self,
            duration=6000,
        )
        return target

    def close_project(self) -> None:
        """Close the active project and reset the workflow view to defaults."""
        self.current_project_dir = None
        self.workflow_view.reset_to_defaults()
        self._update_window_title()

    def _on_project_run_completed(self, output_dir: str) -> None:
        out = (output_dir or "").strip()
        if not out or not Path(out).is_dir():
            return
        target = Path(out).resolve()
        save_workspace_state(target, self.workflow_view.get_workspace_state())
        self.current_project_dir = target
        add_recent_project(target)
        self._refresh_recent_menu()
        self._update_window_title()

    def _action_export_deliverables(self) -> None:
        self.workflow_view._action_export_from_project(self._resolve_active_project_dir())

    def _action_start_workflow(self) -> None:
        self.switchTo(self.workflow_view)
        self.workflow_view._start_workflow()

    def validate_current_project(self, folder: Optional[Path | str] = None) -> None:
        if folder is not None and not isinstance(folder, bool):
            target = Path(folder)
        else:
            target = self._resolve_active_project_dir()
            if target is None or not (target / PROJECT_FILE).is_file():
                chosen = QFileDialog.getExistingDirectory(
                    self, tr("Select Project Folder (.lc360) to Validate"), str(target) if target else ""
                )
                if not chosen:
                    return
                target = Path(chosen)
        if not (target / PROJECT_FILE).is_file():
            InfoBar.warning(
                title=tr("No project.json manifest"),
                content=tr("Run the workflow once or open a completed .lc360 project folder to validate its manifest."),
                parent=self,
                duration=5000,
            )
            return
        report = validate_project(target)
        if report.ok and not report.warnings:
            InfoBar.success(
                title=tr("Project is valid (.lc360 v1)"),
                content=tr("{name} passed schema and asset validation (level {lvl}).").format(
                    name=target.name, lvl=report.level
                ),
                parent=self,
                duration=5000,
            )
        elif report.ok:
            warns = "; ".join(f"{w.code}: {w.message}" for w in report.warnings)
            InfoBar.warning(
                title=tr("Valid with warnings"),
                content=warns,
                parent=self,
                duration=7000,
            )
        else:
            errs = "\n".join(f"[{e.code}] {e.path}: {e.message}" for e in report.errors[:10])
            QMessageBox.critical(self, tr("Project validation failed"), errs)

    def clean_project_caches(self, folder: Optional[Path | str] = None) -> None:
        if folder is not None and not isinstance(folder, bool):
            target = Path(folder)
        else:
            target = self._resolve_active_project_dir()
            if target is None:
                chosen = QFileDialog.getExistingDirectory(self, tr("Select Project Folder to Clean"))
                if not chosen:
                    return
                target = Path(chosen)
        audit = audit_workspace(target)
        cache_bytes = audit["totals_bytes"]["caches"]
        if cache_bytes <= 0:
            InfoBar.info(title=tr("Workspace is clean"), content=tr("No intermediate caches to remove."), parent=self)
            return
        reply = QMessageBox.question(
            self,
            tr("Clean Intermediate Caches"),
            tr("Remove {n} intermediate cache item(s) in '{name}' to free {mb:.1f} MB?\nCore clouds, poses, and deliverables are kept.").format(
                n=len(audit["caches"]), name=target.name, mb=cache_bytes / 1e6
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        res = cleanup_workspace(target)
        InfoBar.success(
            title=tr("Workspace cleaned"),
            content=tr("Freed {mb:.1f} MB of intermediate caches.").format(mb=res["reclaimed_bytes"] / 1e6),
            parent=self,
            duration=5000,
        )

    def _action_open_project_folder(self) -> None:
        target = self._resolve_active_project_dir()
        if target is None or not target.is_dir():
            InfoBar.info(title=tr("No project folder"), content=tr("Create or open a project first."), parent=self)
            return
        if hasattr(os, "startfile"):
            os.startfile(str(target))

    def _action_about(self) -> None:
        QMessageBox.about(
            self,
            tr("About {app}", app=APP_NAME),
            f"<b>{APP_NAME}</b> v{__version__}<br>"
            f"{tr(APP_DESCRIPTION)}<br><br>"
            f"{tr('Project format: .lc360 (schema v1.1)')}<br>"
            "<a href='https://github.com/Everton-Braz/LidarCamera360'>github.com/Everton-Braz/LidarCamera360</a>",
        )

    def _init_navigation(self):
        self.addSubInterface(self.workflow_view, FluentIcon.APPLICATION, tr("Unified Studio"))
        self.addSubInterface(self.slam_view, FluentIcon.SPEED_HIGH, tr("FAST-LIVO2 SLAM"))
        self.addSubInterface(self.colorize_view, FluentIcon.PALETTE, tr("Colorize Cloud"))
        self.addSubInterface(self.inspect_view, FluentIcon.FOLDER, tr("Bag Inspector"))
        self.addSubInterface(self.calib_view, FluentIcon.TILES, tr("Rig Profiles"))
        self.addSubInterface(self.doctor_view, FluentIcon.HEART, tr("System Doctor"))
        self.navigationInterface.addItem(
            "PointCloudViewer", FluentIcon.VIEW, tr("3D Viewer"),
            onClick=self._open_viewer, selectable=False,
        )

        # Bottom navigation item
        self.navigationInterface.addItem(
            "FeedbackAction",
            FluentIcon.FEEDBACK,
            tr("Feedback"),
            onClick=self._open_feedback_dialog,
            position=NavigationItemPosition.BOTTOM,
            selectable=False,
        )
        self.addSubInterface(
            self.settings_view,
            FluentIcon.SETTING,
            tr("Settings"),
            NavigationItemPosition.BOTTOM
        )

        # Default start page: Unified Studio
        self.switchTo(self.workflow_view)

    def _on_language_changed_globally(self, lang_code: str):
        self.retranslate_ui()

    def retranslate_ui(self):
        """Update window title, top menu bar, navigation rail labels, and child views in real-time."""
        self._update_window_title()
        self._retranslate_menu_bar()

        nav_map = {
            self.workflow_view.objectName(): tr("Unified Studio"),
            self.slam_view.objectName(): tr("FAST-LIVO2 SLAM"),
            self.colorize_view.objectName(): tr("Colorize Cloud"),
            self.inspect_view.objectName(): tr("Bag Inspector"),
            self.calib_view.objectName(): tr("Rig Profiles"),
            self.doctor_view.objectName(): tr("System Doctor"),
            "PointCloudViewer": tr("3D Viewer"),
            self.settings_view.objectName(): tr("Settings"),
        }
        for obj_name, text in nav_map.items():
            widget = self.navigationInterface.widget(obj_name)
            if widget is not None:
                widget.setText(text)

        for view in (self.workflow_view, self.slam_view, self.colorize_view,
                     self.inspect_view, self.calib_view, self.doctor_view, self.settings_view):
            if hasattr(view, "retranslate_ui"):
                try:
                    view.retranslate_ui()
                except Exception as e:
                    print(f"[!] Error retranslating {view.objectName()}: {e}")

    def _on_apply_topics_to_slam(self, bag_path: str, lidar: str, imu: str, cam: str):
        self.slam_view.set_bag_and_topics(bag_path, lidar, imu, cam)
        self.workflow_view.bag_input.setText(bag_path)
        if lidar:
            self.workflow_view.lidar_topic.setText(lidar)
        if imu:
            self.workflow_view.imu_topic.setText(imu)
        self.switchTo(self.workflow_view)

    def _open_feedback_dialog(self):
        from raven_app.views.feedback_dialog import FeedbackDialog
        dlg = FeedbackDialog(self)
        dlg.exec()

    def _open_viewer(self):
        from raven_app.viewer_window import PointCloudViewerWindow
        if self.viewer_window is None:
            self.viewer_window = PointCloudViewerWindow(self)
            self.viewer_window.destroyed.connect(lambda: setattr(self, "viewer_window", None))
        def text(name):
            widget = getattr(self.workflow_view, name, None)
            return widget.text().strip() if widget is not None else None
        output = text("out_input")
        trajectory = None
        if output:
            out_path = Path(output)
            from raven_app.slam_source import active_slam_dir
            slam_path = active_slam_dir(out_path)
            for candidate in (slam_path / "result" / "Eagle_Scan.txt",
                              slam_path / "result" / "Eagle_X6_Scan.txt",
                              slam_path / "result" / "Raven_3DMakerPro_Scan.txt",
                              out_path / "slam" / "trajectory.txt", out_path / "trajectory.txt",
                              out_path / "Eagle_Scan.txt", out_path / "Raven_3DMakerPro_Scan.txt"):
                if candidate.is_file():
                    trajectory = str(candidate); break
            if not trajectory and (slam_path / "result").is_dir():
                txts = sorted((slam_path / "result").glob("*.txt"))
                if txts:
                    trajectory = str(txts[0])
            if not trajectory:
                found_traj = find_trajectory(out_path)
                if found_traj is not None:
                    trajectory = str(found_traj)
        colmap = None
        if output:
            for candidate in (Path(output) / "colmap_3dgs", Path(output) / "colmap"):
                if candidate.is_dir():
                    colmap = str(candidate); break
        georef_output = str(Path(output) / "deliverables" / "georeferenced") if output else None
        self.viewer_window.set_dataset_context(
            insv=text("insv_input"), trajectory=trajectory, output=georef_output, colmap_dir=colmap,
        )
        self.viewer_window.show()
        self.viewer_window.raise_()
        self.viewer_window.activateWindow()

    def closeEvent(self, event):
        if self.viewer_window is not None and self.viewer_window.isVisible():
            self.viewer_window.close()
            if self.viewer_window.isVisible():
                event.ignore()
                return
        unregister_language_listener(self._on_language_changed_globally)
        if self.runner.is_busy:
            reply = QMessageBox.question(
                self,
                tr("Job in Progress"),
                tr("A FAST-LIVO2 or Colorization job is currently running.\nDo you want to cancel it and wait for data to flush before closing?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.runner.cancel()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def create_main_window():
    """Factory function for tests and embedding."""
    return RavenMainWindow()


def launch(*, on_ready=None):
    """Launch the Fluent UI desktop application."""
    if os.name == 'nt':
        import ctypes
        # Set explicit AppUserModelID for Windows Taskbar grouping and icon display
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "LidarCamera360.LiDARAndCameraProcessingSuite.1.0"
            )
        except Exception:
            pass

        processes = (ctypes.c_ulong * 2)()
        if ctypes.windll.kernel32.GetConsoleProcessList(processes, 2) == 1:
            ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)

    # Enable High-DPI scaling and load saved language and theme
    cfg = load_config()
    set_language(cfg.get("language", "en"))
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    from raven_app.theme_manager import apply_app_theme
    apply_app_theme(cfg.get("theme", "dark"))

    icon = _get_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    window = RavenMainWindow()
    window.show()

    if on_ready is not None:
        QTimer.singleShot(50, lambda: on_ready(window))

    return app.exec()
