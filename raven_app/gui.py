"""Desktop interface built with PyQt6 and qfluentwidgets."""
import json
import os
import sys
from pathlib import Path
from typing import Optional
from PyQt6.QtCore import QEventLoop, Qt, QThread, QTimer
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    Action, BodyLabel, FluentIcon, InfoBar, InfoBarPosition, LineEdit, NavigationItemPosition,
    PrimaryPushButton, PushButton, RoundMenu, FluentWindow,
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
    find_colored_cloud, find_trajectory, is_project_dir, is_project_path,
    load_workspace_state, save_workspace_state, write_project,
)
from raven_app.project_archive import (
    clean_workspace_cache, create_empty_lc360_archive, inspect_lc360_archive,
    is_lc360_archive, is_workspace_synced_to_archive, open_lc360_workspace,
    pack_lc360_archive, plan_reduce_lc360_size, reduce_lc360_size,
    resolve_deliverables_dir, sync_workspace_to_archive, update_lc360_metadata,
    workspace_dir_for_archive, write_archive_sync_marker,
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

        form.addRow(BodyLabel(tr("Project name:"), self), self.name_input)
        form.addRow(BodyLabel(tr("Location:"), self), parent_wrap)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_ok = PrimaryPushButton(tr("OK"), self)
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_accept)
        btn_cancel = PushButton(tr("Cancel"), self)
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_ok)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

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
        raw = self.name_input.text().strip()
        if not raw.lower().endswith(".lc360"):
            raw = f"{raw}.lc360"
        return Path(self.parent_input.text().strip()) / raw


class _ArchiveWorker(QThread):
    """Run blocking .lc360 archive pack/unpack I/O off the Qt GUI thread."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.result = None
        self.error: Optional[BaseException] = None

    def run(self):
        try:
            self.result = self._fn()
        except BaseException as exc:
            self.error = exc


class _NonCancelableProgressDialog(QProgressDialog):
    """Modal progress dialog that ignores Escape / user close while archive I/O is active."""

    def __init__(self, label: str, parent=None):
        super().__init__(label, None, 0, 0, parent)
        self._allow_close = False

    def allow_close(self) -> None:
        self._allow_close = True

    def reject(self) -> None:
        if self._allow_close:
            super().reject()

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
        else:
            event.ignore()


class RavenMainWindow(FluentWindow):
    """Main application window built with PyQt6 and qfluentwidgets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitleBar(MenuFluentTitleBar(self))
        self.current_project_file: Optional[Path] = None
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
        if self.current_project_file is not None:
            self.setWindowTitle(f"{self.current_project_file.name} — {APP_NAME}")
        elif self.current_project_dir is not None:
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
        file_menu.addAction(_reg_action(FluentIcon.DOCUMENT, "Open Project (.lc360)...", lambda: self.open_project(), "Ctrl+O"))
        file_menu.addAction(_reg_action(FluentIcon.FOLDER, "Open Legacy Folder...", lambda: self.open_legacy_folder()))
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
        project_menu.addAction(_reg_action(FluentIcon.BROOM, "Reduce Size / Compact Project (.lc360)...", lambda: self.compact_current_project()))
        project_menu.addAction(_reg_action(FluentIcon.BROOM, "Clean Intermediate Caches...", lambda: self.clean_project_caches()))
        project_menu.addAction(_reg_action(FluentIcon.DELETE, "Clean Workspace Cache...", lambda: self.clean_app_workspace_cache()))
        project_menu.addSeparator()
        project_menu.addAction(_reg_action(FluentIcon.FOLDER, "Open Project Location", self._action_open_project_folder))
        project_menu.addAction(_reg_action(FluentIcon.FOLDER, "Open Deliverables Folder", self._action_open_deliverables_folder))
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
            icon = FluentIcon.DOCUMENT if p.is_file() else FluentIcon.FOLDER
            act = Action(icon, f"{p.name}  ({p.parent})", self)
            act.triggered.connect(lambda _checked=False, target=p: self.open_project(target))
            menu.addAction(act)
        menu.addSeparator()
        act_clear = Action(FluentIcon.DELETE, tr("Clear Recent"), self)
        act_clear.triggered.connect(self._clear_recent_projects)
        menu.addAction(act_clear)

    def _clear_recent_projects(self):
        clear_recent_projects()
        self._refresh_recent_menu()

    def _run_archive_task(self, title: str, label: str, fn):
        """Run a multi-GB .lc360 archive task off the GUI thread with a modal progress dialog."""
        app = QApplication.instance()
        if app is not None and app.platformName().lower() == "offscreen":
            return fn()

        dlg = _NonCancelableProgressDialog(label, self)
        dlg.setWindowTitle(title)
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setWindowFlags(
            dlg.windowFlags()
            & ~Qt.WindowType.WindowCloseButtonHint
            & ~Qt.WindowType.WindowContextHelpButtonHint
        )
        dlg.setMinimumWidth(360)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)

        worker = _ArchiveWorker(fn, self)
        loop = QEventLoop(self)
        worker.finished.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
        try:
            dlg.show()
            QTimer.singleShot(0, worker.start)
            loop.exec()
        finally:
            if worker.isRunning():
                worker.wait()
            dlg.allow_close()
            dlg.close()
            dlg.deleteLater()
            worker.deleteLater()

        if worker.error is not None:
            raise worker.error
        return worker.result

    def _resolve_active_project_dir(self) -> Optional[Path]:
        ws = self.workflow_view.active_workspace_dir()
        if ws is not None and ws.is_dir():
            return ws.resolve()
        if self.current_project_dir is not None and self.current_project_dir.is_dir():
            return self.current_project_dir
        return None

    def new_project(self, folder: Optional[Path | str] = None) -> Optional[Path]:
        """Create a new LidarCamera360 `.lc360` project file (or folder workspace if given a directory path)."""
        if folder is None or isinstance(folder, bool):
            base_ref = self.current_project_file or self.current_project_dir
            default_parent = base_ref.parent if base_ref else None
            dlg = _NewProjectDialog(self, default_parent=default_parent)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return None
            target = dlg.destination_dir()
        else:
            target = Path(folder)
        target = target.resolve()

        if target.suffix.lower() == ".lc360":
            self.workflow_view.reset_to_defaults(project_file=target)
            state = self.workflow_view.get_workspace_state()
            state.pop("output_dir", None)
            archive = create_empty_lc360_archive(target, state)
            work_dir = open_lc360_workspace(archive, force_refresh=True)
            self.workflow_view.reset_to_defaults(output_dir=str(work_dir), project_file=archive)
            save_workspace_state(work_dir, self.workflow_view.get_workspace_state())
            self.current_project_file = archive
            self.current_project_dir = work_dir
            add_recent_project(archive)
            self._refresh_recent_menu()
            self._update_window_title()
            self.switchTo(self.workflow_view)
            InfoBar.success(
                title=tr("Project created"),
                content=str(archive),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=4000,
                parent=self,
            )
            return archive

        target.mkdir(parents=True, exist_ok=True)
        self.workflow_view.reset_to_defaults(output_dir=str(target), project_file=None)
        save_workspace_state(target, self.workflow_view.get_workspace_state())
        self.current_project_file = None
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

    def open_legacy_folder(self) -> Optional[Path]:
        """Open a legacy folder-based workspace or `.lc360` v1.1 folder package."""
        base_ref = self.current_project_file or self.current_project_dir
        start_dir = str(base_ref.parent) if base_ref else ""
        chosen = QFileDialog.getExistingDirectory(
            self, tr("Open Legacy Project Folder (.lc360 or workspace)"), start_dir
        )
        if not chosen:
            return None
        return self.open_project(Path(chosen))

    def open_project(self, folder: Optional[Path | str] = None) -> Optional[Path]:
        """Open a single-file `.lc360` project archive (or legacy workspace folder) and restore its state."""
        if folder is None or isinstance(folder, bool):
            base_ref = self.current_project_file or self.current_project_dir
            start_dir = str(base_ref.parent) if base_ref else ""
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                tr("Open Project (.lc360)"),
                start_dir,
                tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
            )
            if not chosen:
                return None
            target = Path(chosen).resolve()
        else:
            target = Path(folder).resolve()

        if not is_project_path(target):
            InfoBar.error(
                title=tr("Not a project"),
                content=tr("Not a valid .lc360 project file or workspace folder."),
                parent=self,
                duration=5000,
            )
            return None

        if target.is_file() and is_lc360_archive(target):
            try:
                def _open_archive():
                    info = inspect_lc360_archive(target)
                    if info.get("manifest"):
                        report = validate_project(target)
                        if not report.ok:
                            return None, None, report
                    work_dir = open_lc360_workspace(target)
                    state = load_workspace_state(target)
                    return work_dir, state, None

                work_dir, state, bad_report = self._run_archive_task(
                    tr("Open Project (.lc360)"),
                    tr("Opening .lc360 project..."),
                    _open_archive,
                )
            except Exception as exc:
                InfoBar.error(
                    title=tr("Invalid .lc360 project"),
                    content=str(exc),
                    parent=self,
                    duration=7000,
                )
                return None
            if bad_report is not None:
                detail = "; ".join(f"{f.code}: {f.message}" for f in bad_report.errors[:3])
                InfoBar.error(
                    title=tr("Invalid .lc360 project"),
                    content=detail,
                    parent=self,
                    duration=7000,
                )
                return None
            self.workflow_view.apply_workspace_state(state, project_dir=work_dir, project_file=target)
            self.current_project_file = target
            self.current_project_dir = work_dir
            add_recent_project(target)
            self._refresh_recent_menu()
            self._update_window_title()
            self.switchTo(self.workflow_view)
            size_mb = target.stat().st_size / 1e6
            InfoBar.success(
                title=tr("Project opened"),
                content=f"{target.name} ({size_mb:.1f} MB)",
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=3500,
                parent=self,
            )
            return target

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
        self.workflow_view.apply_workspace_state(state, project_dir=target, project_file=None)
        self.current_project_file = None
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
        """Save workspace state (and sync back into the active `.lc360` single-file archive)."""
        explicit_folder = folder is not None and not isinstance(folder, bool)
        if explicit_folder:
            given = Path(folder).resolve()
            if given.suffix.lower() == ".lc360" and not given.is_dir():
                return self.save_project_as(given)
            target = given
            archive_target: Optional[Path] = None
        else:
            ws = self.workflow_view.active_workspace_dir()
            archive_target = self.workflow_view.active_project_file
            if archive_target is None and ws is None:
                archive_target = self.current_project_file
            target = ws.resolve() if ws is not None else self._resolve_active_project_dir()
        if target is None:
            return self.save_project_as()

        state = self.workflow_view.get_workspace_state()
        scanner = ["auto", "eagle", "raven", "raven_max"][self.workflow_view.scanner_combo.currentIndex()]

        def _persist_workspace_files(ws_root: Path) -> None:
            ws_root.mkdir(parents=True, exist_ok=True)
            state["output_dir"] = str(ws_root)
            save_workspace_state(ws_root, state)
            if find_colored_cloud(ws_root) is not None:
                existing_dt = 0.0
                if (ws_root / PROJECT_FILE).is_file():
                    try:
                        existing_dt = float(
                            json.loads((ws_root / PROJECT_FILE).read_text(encoding="utf-8")).get("dt_sync_seconds", 0.0)
                        )
                    except (OSError, ValueError, TypeError):
                        existing_dt = 0.0
                if not state.get("auto_sync", True) and state.get("dt"):
                    try:
                        resolved_dt = float(state["dt"])
                    except (ValueError, TypeError):
                        resolved_dt = existing_dt
                else:
                    resolved_dt = existing_dt
                write_project(
                    ws_root,
                    dt_sync=resolved_dt,
                    scanner="" if scanner == "auto" else scanner,
                    rig_profile=state.get("rig_profile", ""),
                    insv=state.get("insv", ""),
                    app_version=__version__,
                )

        if archive_target is not None:
            def _save_archive() -> tuple[Path, bool]:
                # Fast metadata-only path when workspace binary artifacts are already synced to .lc360
                if (
                    archive_target.is_file()
                    and is_lc360_archive(archive_target)
                    and is_workspace_synced_to_archive(target, archive_target)
                ):
                    _persist_workspace_files(target)
                    manifest_updates = None
                    if (target / PROJECT_FILE).is_file():
                        try:
                            ws_man = json.loads((target / PROJECT_FILE).read_text(encoding="utf-8"))
                            manifest_updates = {
                                "dt_sync_seconds": ws_man.get("dt_sync_seconds"),
                                "capture": {
                                    k: v for k, v in (ws_man.get("capture") or {}).items()
                                    if k in ("scanner", "insv")
                                },
                            }
                        except (OSError, ValueError):
                            manifest_updates = None
                    return update_lc360_metadata(
                        archive_target,
                        workspace_state=state,
                        manifest_updates=manifest_updates,
                        workspace_dir=target,
                    )
                # Never overwrite a populated .lc360 archive with an empty/unsynced workspace cache.
                if (
                    archive_target.is_file()
                    and is_lc360_archive(archive_target)
                    and not is_workspace_synced_to_archive(target, archive_target)
                    and find_colored_cloud(target) is None
                ):
                    open_lc360_workspace(archive_target, work_dir=target)
                _persist_workspace_files(target)
                return sync_workspace_to_archive(target, archive_target, workspace_state=state), True

            try:
                packed, changed = self._run_archive_task(
                    tr("Save Project"),
                    tr("Saving .lc360 project..."),
                    _save_archive,
                )
            except Exception as exc:
                InfoBar.error(title=tr("Could not save .lc360 project"), content=str(exc), parent=self, duration=7000)
                return None
            self.current_project_file = packed
            self.current_project_dir = target
            self.workflow_view.set_project_destination(workspace_dir=target, project_file=packed)
            self.workflow_view._refresh_deliverable_badges()
            add_recent_project(packed)
            self._refresh_recent_menu()
            self._update_window_title()
            content_msg = str(packed) if changed else f"{packed} ({tr('up to date')})"
            InfoBar.success(
                title=tr("Project saved"),
                content=content_msg,
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=3000,
                parent=self,
            )
            return packed

        _persist_workspace_files(target)
        self.current_project_file = None
        self.current_project_dir = target
        self.workflow_view.set_project_destination(workspace_dir=target, project_file=None)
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
        """Save a single compacted `.lc360` project archive file containing all project assets and stage caches."""
        source = self._resolve_active_project_dir()
        base_ref = self.current_project_file or source

        if dest is None or isinstance(dest, bool):
            default_base = base_ref.parent if base_ref is not None else (Path.home() / "Documents")
            default_stem = base_ref.stem if base_ref is not None else "NewProject"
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
            target = Path(dest)

        target = target.resolve()
        if target.suffix.lower() != ".lc360":
            target = target.with_suffix(".lc360")

        state = self.workflow_view.get_workspace_state()
        try:
            def _pack_as():
                if source is not None and source.is_dir():
                    if find_colored_cloud(source) is not None and not (source / PROJECT_FILE).is_file():
                        write_project(source, app_version=__version__)
                    packed_path = pack_lc360_archive(source, target, workspace_state=state)
                    if workspace_dir_for_archive(packed_path).resolve() == source.resolve():
                        write_archive_sync_marker(source, packed_path)
                        ws_dir = source
                    else:
                        ws_dir = open_lc360_workspace(packed_path)
                else:
                    packed_path = create_empty_lc360_archive(target, state)
                    ws_dir = open_lc360_workspace(packed_path, force_refresh=True)
                return packed_path, ws_dir

            packed, work_dir = self._run_archive_task(
                tr("Save Project As (.lc360)"),
                tr("Saving .lc360 project..."),
                _pack_as,
            )
        except Exception as exc:
            InfoBar.error(title=tr("Could not save .lc360 project"), content=str(exc), parent=self, duration=7000)
            return None

        self.current_project_file = packed
        self.current_project_dir = work_dir
        self.workflow_view.set_project_destination(workspace_dir=work_dir, project_file=packed)
        self.workflow_view._refresh_seed_point_estimate()
        self.workflow_view._refresh_execution_plan_preview()
        add_recent_project(packed)
        self._refresh_recent_menu()
        self._update_window_title()
        InfoBar.success(
            title=tr("Saved .lc360 project file"),
            content=str(packed),
            orient=Qt.Orientation.Horizontal,
            position=InfoBarPosition.TOP,
            duration=5000,
            parent=self,
        )
        return packed

    def close_project(self) -> None:
        """Close the active project and reset the workflow view to defaults."""
        self.current_project_file = None
        self.current_project_dir = None
        self.workflow_view.reset_to_defaults()
        self._update_window_title()

    def _on_project_run_completed(self, output_path: str) -> None:
        out = (output_path or "").strip()
        if not out:
            return
        p = Path(out).resolve()
        if p.is_file() and is_lc360_archive(p):
            # The workflow subprocess already packed workspace.json and all deliverables into `p`.
            # Do NOT synchronously re-pack multi-GB archives on the Qt GUI thread.
            self.current_project_file = p
            work_dir = self._resolve_active_project_dir() or workspace_dir_for_archive(p)
            if work_dir.is_dir():
                save_workspace_state(work_dir, self.workflow_view.get_workspace_state())
            self.current_project_dir = work_dir
            self.workflow_view.set_project_destination(workspace_dir=work_dir, project_file=p)
            add_recent_project(p)
            self._refresh_recent_menu()
            self._update_window_title()
            self.workflow_view._refresh_execution_plan_preview()
            return
        if not p.is_dir():
            return
        save_workspace_state(p, self.workflow_view.get_workspace_state())
        self.current_project_dir = p
        add_recent_project(self.current_project_file or p)
        self._refresh_recent_menu()
        self._update_window_title()
        self.workflow_view._refresh_execution_plan_preview()

    def _action_export_deliverables(self) -> None:
        target = self.current_project_file or self._resolve_active_project_dir()
        self.workflow_view._action_export_from_project(target)

    def _action_start_workflow(self) -> None:
        self.switchTo(self.workflow_view)
        self.workflow_view._start_workflow()

    def validate_current_project(self, folder: Optional[Path | str] = None) -> None:
        if folder is not None and not isinstance(folder, bool):
            target = Path(folder)
        elif self.current_project_file is not None and self.current_project_file.is_file():
            target = self.current_project_file
        else:
            target = self._resolve_active_project_dir()
            if target is None or not (target / PROJECT_FILE).is_file():
                chosen, _ = QFileDialog.getOpenFileName(
                    self,
                    tr("Select .lc360 Project File to Validate"),
                    str(target) if target else "",
                    tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
                )
                if not chosen:
                    return
                target = Path(chosen)
        if target.is_dir() and not (target / PROJECT_FILE).is_file():
            InfoBar.warning(
                title=tr("No project.json manifest"),
                content=tr("Run the workflow once or open a completed .lc360 project to validate its manifest."),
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

    def clean_app_workspace_cache(self) -> None:
        res = clean_workspace_cache(exclude=self.current_project_dir)
        mb = res["reclaimed_bytes"] / 1e6
        if not res["removed"]:
            InfoBar.info(
                title=tr("Workspace cache is clean"),
                content=tr("No inactive unpacked .lc360 caches to remove."),
                parent=self,
            )
        else:
            InfoBar.success(
                title=tr("Workspace cache cleaned"),
                content=tr("Removed {n} inactive cache(s), freeing {mb:.1f} MB. Your .lc360 files are untouched.").format(
                    n=len(res["removed"]), mb=mb
                ),
                parent=self,
                duration=5000,
            )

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
        if self.current_project_file is not None and self.current_project_file.exists():
            target = self.current_project_file.parent
        else:
            target = self._resolve_active_project_dir()
        if target is None or not target.is_dir():
            InfoBar.info(title=tr("No project folder"), content=tr("Create or open a project first."), parent=self)
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(target))
        except Exception as exc:
            InfoBar.error(title=tr("Could not open folder"), content=str(exc), parent=self, duration=5000)

    def _action_open_deliverables_folder(self) -> None:
        target: Optional[Path] = None
        if self.current_project_file is not None:
            ws_state = self.workflow_view.get_workspace_state() if hasattr(self.workflow_view, "get_workspace_state") else {}
            target = resolve_deliverables_dir(self.current_project_file, workspace_state=ws_state)
        else:
            ws = self._resolve_active_project_dir()
            if ws is not None:
                target = ws / "deliverables"
        if target is None or not target.exists():
            InfoBar.info(
                title=tr("No deliverables folder yet"),
                content=tr("Run a workflow or export deliverables first."),
                parent=self,
            )
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(target))
        except Exception as exc:
            InfoBar.error(title=tr("Could not open folder"), content=str(exc), parent=self, duration=5000)

    def compact_current_project(self, archive_path: Optional[Path | str] = None) -> Optional[Path]:
        """Inspect `.lc360` storage breakdown and optionally compact or strip heavy caches."""
        if archive_path is not None and not isinstance(archive_path, bool):
            target = Path(archive_path).resolve()
        elif self.current_project_file is not None and self.current_project_file.is_file():
            target = self.current_project_file
        else:
            base_ref = self.current_project_file or self.current_project_dir
            start_dir = str(base_ref.parent) if base_ref else ""
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                tr("Select .lc360 Project File to Compact"),
                start_dir,
                tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
            )
            if not chosen:
                return None
            target = Path(chosen).resolve()

        if not is_lc360_archive(target):
            InfoBar.info(
                title=tr("Not a .lc360 file"),
                content=tr("Open or select a single-file .lc360 project archive first."),
                parent=self,
            )
            return None

        plan = plan_reduce_lc360_size(target)
        stats = plan["stats"]
        cats = stats["categories"]
        opts = plan["options"]

        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Reduce Size / Compact Project (.lc360)"))
        dlg.setMinimumWidth(500)
        layout = QVBoxLayout(dlg)

        header = QLabel(
            tr("Project: {name} ({mb:.1f} MB across {n} files)").format(
                name=target.name, mb=plan["file_bytes"] / 1e6, n=stats["total_files"]
            )
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        breakdown_lines = []
        cat_labels = [
            ("cloud", tr("Canonical colored cloud (kept)")),
            ("images", tr("Canonical camera frames")),
            ("masks", tr("Person & sky masks")),
            ("slam", tr("Raw SLAM point cloud & logs")),
            ("sfm", tr("SfM sparse feature model")),
            ("dense", tr("OpenMVS dense cloud cache")),
            ("mesh", tr("Embedded baked meshes")),
            ("redundant_bakes", tr("Redundant .pcd / georef bakes")),
            ("metadata", tr("Manifest, poses, trajectory & GPS")),
        ]
        for key, label in cat_labels:
            b = cats.get(key) or {}
            if b.get("file_count", 0) > 0:
                breakdown_lines.append(
                    f"• {label}: {b['compressed_bytes'] / 1e6:.1f} MB ({b['file_count']} files)"
                )
        breakdown_lbl = QLabel("\n".join(breakdown_lines))
        breakdown_lbl.setWordWrap(True)
        layout.addWidget(breakdown_lbl)

        option_specs = [
            ("drop_redundant_bakes", tr("Strip redundant .pcd / georef bakes (re-exportable from cloud)")),
            ("drop_mesh", tr("Strip embedded baked meshes (kept in deliverables folder)")),
            ("recompress_clouds", tr("Recompress uncompressed .ply clouds (Deflate level 1)")),
            ("drop_dense", tr("Drop cached dense_fused.ply (re-run OpenMVS if meshing later)")),
            ("drop_slam", tr("Drop raw SLAM cloud (re-colorize disabled unless re-run)")),
            ("drop_sfm", tr("Drop SfM sparse cache")),
            ("drop_masks", tr("Drop person & sky masks")),
            ("drop_images", tr("Drop canonical camera frames (smallest archive; view/export cloud only)")),
        ]
        checks: dict[str, QCheckBox] = {}
        for key, label in option_specs:
            info = opts[key]
            est_mb = info["bytes"] / 1e6
            cb = QCheckBox(f"{label}  (~{est_mb:.1f} MB)")
            cb.setChecked(bool(info["recommended"]))
            cb.setEnabled(info["bytes"] > 0 or info["files"] > 0)
            checks[key] = cb
            layout.addWidget(cb)

        projected_lbl = QLabel("")
        layout.addWidget(projected_lbl)

        def _update_projection() -> None:
            saved = sum(opts[k]["bytes"] for k, cb in checks.items() if cb.isChecked())
            proj = max(0, plan["file_bytes"] - saved)
            projected_lbl.setText(
                tr("Estimated savings: ~{save:.1f} MB  →  Projected size: ~{proj:.1f} MB").format(
                    save=saved / 1e6, proj=proj / 1e6
                )
            )

        for cb in checks.values():
            cb.stateChanged.connect(_update_projection)
        _update_projection()

        buttons = QDialogButtonBox(dlg)
        btn_inplace = buttons.addButton(tr("Compact In Place"), QDialogButtonBox.ButtonRole.AcceptRole)
        btn_copy = buttons.addButton(tr("Save Compact Copy..."), QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)

        chosen_mode = {"mode": None}
        btn_inplace.clicked.connect(lambda: (chosen_mode.__setitem__("mode", "inplace"), dlg.accept()))
        btn_copy.clicked.connect(lambda: (chosen_mode.__setitem__("mode", "copy"), dlg.accept()))
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted or chosen_mode["mode"] is None:
            return None

        dest: Optional[Path] = None
        if chosen_mode["mode"] == "copy":
            default_copy = target.parent / f"{target.stem}-compact.lc360"
            chosen_path, _ = QFileDialog.getSaveFileName(
                self,
                tr("Save Compact .lc360 Copy"),
                str(default_copy),
                tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
            )
            if not chosen_path:
                return None
            dest = Path(chosen_path).resolve()

        kwargs = {k: bool(cb.isChecked()) for k, cb in checks.items()}
        try:
            res = self._run_archive_task(
                tr("Compact Project"),
                tr("Compacting .lc360 project..."),
                lambda: reduce_lc360_size(target, dest_archive=dest, **kwargs),
            )
        except Exception as exc:
            InfoBar.error(title=tr("Compact failed"), content=str(exc), parent=self, duration=7000)
            return None

        out_path = Path(res["path"])
        if self.current_project_file is not None and out_path == self.current_project_file:
            self.workflow_view._refresh_deliverable_badges()
        InfoBar.success(
            title=tr("Project compacted"),
            content=tr("{name}: {before:.1f} MB → {after:.1f} MB (freed {freed:.1f} MB)").format(
                name=out_path.name,
                before=res["before_bytes"] / 1e6,
                after=res["after_bytes"] / 1e6,
                freed=res["freed_bytes"] / 1e6,
            ),
            parent=self,
            duration=6000,
        )
        return out_path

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
        ws = self.workflow_view.active_workspace_dir()
        output = str(ws) if ws is not None else None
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
            else:
                event.ignore()
                return
        unregister_language_listener(self._on_language_changed_globally)
        try:
            from PyQt6 import sip
            from qfluentwidgets.components.widgets.info_bar import InfoBarManager
            for pos_key in list(InfoBarManager.managers.keys()):
                mgr = InfoBarManager.make(pos_key)
                self.removeEventFilter(mgr)
                grp = mgr.aniGroups.pop(self, None)
                if grp is not None and not sip.isdeleted(grp):
                    grp.stop()
                    grp.clear()
                    grp.deleteLater()
                bars = list(mgr.infoBars.pop(self, []))
                for bar in bars:
                    if sip.isdeleted(bar):
                        continue
                    for prop, lst in (('dropAni', mgr.dropAnis), ('slideAni', mgr.slideAnis)):
                        ani = bar.property(prop)
                        if ani is not None and not sip.isdeleted(ani):
                            try:
                                ani.stop()
                                ani.setTargetObject(None)
                                ani.deleteLater()
                            except RuntimeError:
                                pass
                        if ani in lst:
                            lst.remove(ani)
        except Exception:
            pass
        try:
            from PyQt6 import sip
        except Exception:
            sip = None
        for bar in self.findChildren(InfoBar):
            if sip is not None and sip.isdeleted(bar):
                continue
            try:
                self.removeEventFilter(bar)
                bar.blockSignals(True)
                if hasattr(bar, 'opacityAni') and bar.opacityAni is not None and (sip is None or not sip.isdeleted(bar.opacityAni)):
                    bar.opacityAni.stop()
                for t in bar.findChildren(QTimer):
                    t.stop()
                bar.hide()
                bar.deleteLater()
            except RuntimeError:
                pass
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
