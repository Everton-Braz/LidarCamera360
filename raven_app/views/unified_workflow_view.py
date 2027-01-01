"""Unified processing workflow view."""
import json
import os
import re
import time
from pathlib import Path
from typing import Optional
from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QFrame, QDialog,
    QMessageBox, QSlider, QSizePolicy
)
from qfluentwidgets import (
    CardWidget, ElevatedCardWidget, TitleLabel, SubtitleLabel, BodyLabel,
    CaptionLabel, StrongBodyLabel, PrimaryPushButton, PushButton, ToolButton,
    LineEdit, DoubleSpinBox, SpinBox, ComboBox, CheckBox, SwitchButton,
    ProgressBar, PlainTextEdit, FluentIcon, InfoBar, InfoBarPosition,
    SmoothScrollArea, FlowLayout
)
from raven_app.process_runner import ProcessRunner, make_run_log_path
from raven_app.workflow_progress import (
    STAGE_NAMES, add_stage_ratio, dataset_times_path, estimate_stage_seconds, load_stage_history,
    load_stage_ratios, machine_rates_path, parse_progress_line, plan_workflow_stages,
    save_stage_history, save_stage_ratios, stage_duration_estimates,
)
from raven_app.stage_cache import inspect_project_artifacts
from raven_app.mask_download import MaskResourceDownload
from raven_app.mask_resources import resource_status, resources_ready
from raven_app.bag_io import (detect_bag_topics, find_adjacent_image_bag, find_adjacent_lidar_bag,
                              is_raven_max_capture)
from raven_app.seed_export import dataset_seed_point_count, seed_point_count
from raven_app.i18n import tr, tr_button
from raven_app.config import DEFAULT_OPERATOR_RADIUS_M, get_openmvs_bin, load_config
from raven_app.openmvs_mesh import has_programs

RIG_REFINE_CHOICES = (
    ("Photometric (recommended)", "photometric"),
    ("Time offset only", "dt"),
    ("Off", "none"),
)

DENSE_QUALITY_CHOICES = (
    ("Draft (1024 px)", "draft"),
    ("Balanced (1664 px)", "balanced"),
    ("High (2496 px)", "high"),
    ("Full (3328 px)", "full"),
)


class UnifiedWorkflowView(QWidget):
    """WinUI Fluent view providing single-screen end-to-end processing.

    Inputs: ROS Bag (.bag) + 360° Video (.insv / .mp4) + Output Folder
    Workflow: Video Extraction -> SLAM -> Gyro Sync -> Colorization -> Deliverables
    Outputs: .PLY, .PCD, and COLMAP Dataset ready for 3DGS Training.
    """

    project_run_completed = pyqtSignal(str)

    def __init__(self, runner: ProcessRunner, parent=None):
        super().__init__(parent)
        self.setObjectName("UnifiedWorkflowView")
        self.runner = runner
        self._mask_downloader = None
        self.mask_config = None
        self._camera_selection_path = None
        self.third_camera_configs = []
        self._next_aux_camera_index = 2
        self._current_log_path = None
        self._workflow_started_at = None
        self._stage_started_at = None
        self._stage_root = None
        self._current_stage = 0
        self._current_stage_skipped = False
        self._stage_fraction = 0.0
        self._stage_fraction_from_log = False
        self._seed_full_point_count = None
        self._seed_actual_export_count = None
        self._seed_actual_export_percent = None
        self._stage_history = [[] for _ in STAGE_NAMES]
        self._stage_estimates = [60.0] * len(STAGE_NAMES)
        self._stage_defaults = [60.0] * len(STAGE_NAMES)
        self._dataset_ratios = [[] for _ in STAGE_NAMES]
        self._machine_ratios = [[] for _ in STAGE_NAMES]
        self._estimate_inputs = None
        self._recorded_stages = set()
        self._log_fraction = 0.0
        self._log_fraction_start = None
        self._timelapse_info = None
        self._timelapse_auto_selected_path = None
        self.active_project_file: Optional[Path] = None
        self._workspace_dir: Optional[Path] = None
        self._updating_out_input: bool = False
        self._dynamic_stages: list[dict] = []
        self._dynamic_stage_widgets: dict[str, dict] = {}
        self._dynamic_row_pool: list[dict] = []
        self._active_step_id: Optional[str] = None
        self._recorded_dynamic_steps: set[str] = set()
        self._pending_export_job: Optional[dict] = None
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(1000)
        self._progress_timer.timeout.connect(self._refresh_workflow_progress)
        self._init_ui()
        self._connect_signals()
        self._refresh_mask_resource_state()
        self._refresh_execution_plan_preview()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Scroll area to comfortably accommodate all cards
        scroll = SmoothScrollArea(self)
        scroll.setWidgetResizable(True)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(36, 24, 36, 24)
        layout.setSpacing(16)

        # ----------------------------------------------------------------------
        # Header
        # ----------------------------------------------------------------------
        header_layout = QVBoxLayout()
        header_layout.setSpacing(4)
        self.header_title = TitleLabel(tr("Unified LiDAR-Camera Studio"))
        self.header_subtitle = CaptionLabel(
            tr("Automated end-to-end pipeline: Inputs Selection → FAST-LIVO2 SLAM → "
               "Time Sync → Point Cloud Colorization → 3DGS Deliverables")
        )
        header_layout.addWidget(self.header_title)
        self.header_subtitle.setWordWrap(True)
        header_layout.addWidget(self.header_subtitle)
        layout.addLayout(header_layout)

        # ----------------------------------------------------------------------
        # 1. Dataset Inputs Card
        # ----------------------------------------------------------------------
        inputs_card = CardWidget(content)
        inputs_layout = QVBoxLayout(inputs_card)
        inputs_layout.setContentsMargins(20, 18, 20, 18)
        inputs_layout.setSpacing(12)

        self.inputs_title = SubtitleLabel(tr("1. Input Datasets & Destination"))
        inputs_layout.addWidget(self.inputs_title)

        # Row 1: Bag File
        bag_row = QHBoxLayout()
        self.bag_label = BodyLabel(tr("LiDAR ROS Bag (.bag):"))
        self.bag_label.setFixedWidth(205)
        self.bag_input = LineEdit()
        self.bag_input.setPlaceholderText(tr("Select merged or raw ROS1 bag file (.bag)..."))
        self.btn_browse_bag = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.btn_browse_bag.clicked.connect(self._browse_bag)
        bag_row.addWidget(self.bag_label)
        bag_row.addWidget(self.bag_input)
        bag_row.addWidget(self.btn_browse_bag)
        inputs_layout.addLayout(bag_row)

        # Row 1.5: Front Camera Bag
        image_bag_row = QHBoxLayout()
        self.image_bag_label = BodyLabel(tr("Front Camera Bag (.bag):"))
        self.image_bag_label.setFixedWidth(205)
        self.image_bag_input = LineEdit()
        self.image_bag_input.setPlaceholderText(tr("Optional IMAGE_*.bag for front camera & VIO..."))
        self.image_bag_input.textChanged.connect(self._on_image_bag_changed)
        self.btn_browse_image_bag = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.btn_browse_image_bag.clicked.connect(self._browse_image_bag)
        self.use_bag_images_chk = CheckBox(tr_button("Use Bag images in Colorization & 3DGS"))
        self.use_bag_images_chk.setChecked(False)
        self.use_bag_images_chk.setToolTip(tr("Extract and use frames from the image bag for point cloud colorization and 3DGS dataset export."))
        self.bag_camera_info_label = CaptionLabel("")
        self.bag_camera_info_label.setStyleSheet("color: #888888;")
        self.bag_camera_info_label.setIndent(170 + inputs_layout.spacing())
        self.bag_camera_info_label.setVisible(False)
        image_bag_row.addWidget(self.image_bag_label)
        image_bag_row.addWidget(self.image_bag_input)
        image_bag_row.addWidget(self.btn_browse_image_bag)
        image_bag_row.addWidget(self.use_bag_images_chk)
        inputs_layout.addLayout(image_bag_row)
        inputs_layout.addWidget(self.bag_camera_info_label)

        # Row 1.6: scanner GPS / RTK (GPS_*.bag, RTK_*.bin / NMEA), optional
        gps_row = QHBoxLayout()
        self.gps_file_label = BodyLabel(tr("GPS / RTK file:"))
        self.gps_file_label.setFixedWidth(205)
        self.gps_file_input = LineEdit()
        self.gps_file_input.setPlaceholderText(tr("Optional GPS_*.bag or RTK_*.bin / NMEA file from the scanner..."))
        self.btn_browse_gps = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.btn_browse_gps.clicked.connect(self._browse_gps_file)
        gps_row.addWidget(self.gps_file_label)
        gps_row.addWidget(self.gps_file_input)
        gps_row.addWidget(self.btn_browse_gps)
        inputs_layout.addLayout(gps_row)

        # Row 2: 360 Video
        insv_row = QHBoxLayout()
        self.insv_label = BodyLabel(tr("360° Video (.insv / .mp4):"))
        self.insv_label.setFixedWidth(205)
        self.insv_input = LineEdit()
        self.insv_input.setPlaceholderText(tr("Select 360° video (.insv or .mp4)..."))
        self.btn_browse_insv = PushButton(tr("Browse"), icon=FluentIcon.VIDEO)
        insv_row.addWidget(self.insv_label)
        insv_row.addWidget(self.insv_input)
        insv_row.addWidget(self.btn_browse_insv)
        inputs_layout.addLayout(insv_row)

        # Row 2.1: Dual-file 360 camera option
        dual_insv_opt_row = QHBoxLayout()
        dual_insv_spacer = BodyLabel("")
        dual_insv_spacer.setFixedWidth(205)
        self.dual_insv_chk = CheckBox(tr("Allow two separate lens files (dual-file 360° camera)"))
        self.dual_insv_chk.setChecked(False)
        self.dual_insv_chk.setToolTip(tr("Enable support for dual-file 360 cameras where front and rear lenses are saved in separate .insv files."))
        dual_insv_opt_row.addWidget(dual_insv_spacer)
        dual_insv_opt_row.addWidget(self.dual_insv_chk)
        dual_insv_opt_row.addStretch()
        inputs_layout.addLayout(dual_insv_opt_row)

        # Row 2.2: Secondary INSV file (Rear lens _10_)
        self.secondary_insv_container = QWidget()
        secondary_insv_container_layout = QVBoxLayout(self.secondary_insv_container)
        secondary_insv_container_layout.setContentsMargins(0, 0, 0, 0)
        secondary_insv_container_layout.setSpacing(4)

        secondary_insv_row = QHBoxLayout()
        secondary_insv_label = BodyLabel(tr("Second Lens (.insv):"))
        secondary_insv_label.setFixedWidth(205)
        self.secondary_insv_input = LineEdit()
        self.secondary_insv_input.setPlaceholderText(tr("Secondary .insv file (rear lens _10_)"))
        self.btn_browse_secondary_insv = PushButton(tr("Browse"), icon=FluentIcon.VIDEO)
        secondary_insv_row.addWidget(secondary_insv_label)
        secondary_insv_row.addWidget(self.secondary_insv_input)
        secondary_insv_row.addWidget(self.btn_browse_secondary_insv)
        secondary_insv_container_layout.addLayout(secondary_insv_row)

        secondary_info_row = QHBoxLayout()
        sec_info_spacer = BodyLabel("")
        sec_info_spacer.setFixedWidth(205)
        self.secondary_insv_info_label = CaptionLabel("")
        secondary_info_row.addWidget(sec_info_spacer)
        secondary_info_row.addWidget(self.secondary_insv_info_label)
        secondary_info_row.addStretch()
        secondary_insv_container_layout.addLayout(secondary_info_row)

        self.secondary_insv_container.setVisible(False)
        inputs_layout.addWidget(self.secondary_insv_container)

        # Signal connections for INSV
        self.btn_browse_insv.clicked.connect(self._browse_insv)
        self.btn_browse_secondary_insv.clicked.connect(self._browse_secondary_insv)
        self.dual_insv_chk.stateChanged.connect(self._on_dual_insv_toggled)
        self.insv_input.textChanged.connect(self._on_insv_changed)
        self.secondary_insv_input.textChanged.connect(self._on_secondary_insv_changed)

        # Row 2.5: Auxiliary image/video cameras
        aux_row = FlowLayout()
        self.aux_label = BodyLabel(tr("Auxiliary Camera:"))
        self.aux_label.setFixedWidth(205)
        self.aux_input = LineEdit()
        self.aux_input.setPlaceholderText(tr("No auxiliary cameras configured."))
        self.aux_input.setMinimumWidth(270)
        self.aux_input.setReadOnly(True)
        self.btn_add_source = PushButton(tr("Add Camera Source..."), icon=FluentIcon.ADD)
        self.btn_add_source.clicked.connect(self._open_add_source_dialog)
        self.btn_clear_source = PushButton(tr("Clear All"), icon=FluentIcon.DELETE)
        self.btn_clear_source.clicked.connect(self._clear_aux_source)
        aux_row.addWidget(self.aux_label)
        aux_row.addWidget(self.aux_input)
        aux_row.addWidget(self.btn_add_source)
        aux_row.addWidget(self.btn_clear_source)
        inputs_layout.addLayout(aux_row)

        self.aux_sources_widget = QWidget(inputs_card)
        self.aux_sources_layout = QVBoxLayout(self.aux_sources_widget)
        self.aux_sources_layout.setContentsMargins(205, 0, 0, 0)
        self.aux_sources_layout.setSpacing(6)
        inputs_layout.addWidget(self.aux_sources_widget)
        self._refresh_aux_sources_ui()

        # Row 3: Output / Workspace Folder
        out_row = QHBoxLayout()
        self.out_label = BodyLabel(tr("Output Directory:"))
        self.out_label.setFixedWidth(205)
        self.out_input = LineEdit()
        self.out_input.setPlaceholderText(tr("Select output folder or open/create a .lc360 project via File menu..."))
        self.btn_browse_out = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.btn_browse_out.clicked.connect(self._browse_output)
        out_row.addWidget(self.out_label)
        out_row.addWidget(self.out_input)
        out_row.addWidget(self.btn_browse_out)
        inputs_layout.addLayout(out_row)

        self.project_banner_label = CaptionLabel("")
        self.project_banner_label.setWordWrap(True)
        self.project_banner_label.setStyleSheet("color: #38bdf8; padding-left: 174px;")
        self.project_banner_label.setVisible(False)
        inputs_layout.addWidget(self.project_banner_label)

        layout.addWidget(inputs_card)

        # ----------------------------------------------------------------------
        # 2. Pipeline Configuration Card
        # ----------------------------------------------------------------------
        config_card = CardWidget(content)
        config_layout = QVBoxLayout(config_card)
        config_layout.setContentsMargins(20, 18, 20, 18)
        config_layout.setSpacing(14)

        self.config_title = SubtitleLabel(tr("2. Pipeline Processing Options"))
        config_layout.addWidget(self.config_title)

        grid = QVBoxLayout()
        grid.setSpacing(10)

        # Scanner Preset Selector
        scanner_row = FlowLayout()
        self.scanner_label = CaptionLabel(tr("Scanner Hardware Preset:"))
        self.scanner_combo = ComboBox()
        self.scanner_combo.addItems([
            tr("Auto-Detect (Eagle / Raven)"),
            tr("Eagle (Livox Mid-360)"),
            tr("Raven (Vanjee 722z)"),
            tr("Raven Max (Vanjee 722z)")
        ])
        self.scanner_combo.currentIndexChanged.connect(self._on_preset_changed)
        scanner_row.addWidget(self.scanner_label)
        scanner_row.addWidget(self.scanner_combo)
        grid.addLayout(scanner_row)

        threads_layout = scanner_row
        self.threads_caption = CaptionLabel(tr("CPU Threads:"))
        self.threads_spin = SpinBox()
        self.threads_spin.setRange(1, 64)
        self.threads_spin.setValue(4)
        threads_layout.addWidget(self.threads_caption)
        threads_layout.addWidget(self.threads_spin)

        # SLAM options
        self.lio_switch = SwitchButton(text=tr("Enable LiDAR + IMU Odometry (Fast LIO)"))
        self.lio_switch.setOnText(tr("LiDAR + IMU (LIO)"))
        self.lio_switch.setOffText(tr("LiDAR + camera + IMU (VIO)"))
        self.lio_switch.setChecked(True)
        grid.addWidget(self.lio_switch)

        # Topics
        topics_layout = FlowLayout()
        self.lidar_caption = CaptionLabel(tr("LiDAR Topic:"))
        self.lidar_topic = LineEdit()
        self.lidar_topic.setText("/vanjee_722z")
        self.lidar_topic.setMinimumWidth(200)
        topics_layout.addWidget(self.lidar_caption)
        topics_layout.addWidget(self.lidar_topic)
        self.imu_caption = CaptionLabel(tr("IMU Topic:"))
        self.imu_topic = LineEdit()
        self.imu_topic.setText("/vanjee_imu_packets")
        self.imu_topic.setMinimumWidth(220)
        topics_layout.addWidget(self.imu_caption)
        topics_layout.addWidget(self.imu_topic)
        grid.addLayout(topics_layout)

        # Separator line
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        config_layout.addLayout(grid)
        config_layout.addWidget(sep)

        # Sync & Colorization row
        sync_row = FlowLayout()
        self.auto_sync_chk = CheckBox(tr("Auto IMU Gyro Cross-Correlation"))
        self.auto_sync_chk.setChecked(True)
        self.auto_sync_chk.stateChanged.connect(self._toggle_auto_sync)
        sync_row.addWidget(self.auto_sync_chk)

        self.dt_caption = CaptionLabel(tr("Manual Δt (s):"))
        self.dt_input = LineEdit()
        self.dt_input.setPlaceholderText(tr("e.g. 1.892"))
        self.dt_input.setFixedWidth(130)
        self.dt_input.setEnabled(False)
        sync_row.addWidget(self.dt_caption)
        sync_row.addWidget(self.dt_input)

        self.fps_caption = CaptionLabel(tr("Extraction FPS:"))
        self.fps_spin = DoubleSpinBox()
        self.fps_spin.setRange(0.1, 60.0)
        self.fps_spin.setValue(2.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setToolTip(tr("Extraction rate is capped by the source video. For a 2 fps timelapse, use 2; a higher value does not create extra frames."))
        sync_row.addWidget(self.fps_caption)
        sync_row.addWidget(self.fps_spin)

        config_layout.addLayout(sync_row)

        # Dataset Trimming & Chunking Controls
        trim_row = FlowLayout()
        self.trim_chk = CheckBox(tr("Trim dataset"))
        self.trim_chk.setToolTip(tr("Trim seconds from beginning and end of dataset synchronously for both bag and video."))
        self.trim_chk.stateChanged.connect(self._toggle_trim_controls)
        self.trim_chk.setMinimumWidth(self.trim_chk.sizeHint().width() + 24)
        trim_row.addWidget(self.trim_chk)

        self.trim_start_label = CaptionLabel(tr("Start at (s):"))
        self.trim_start_spin = DoubleSpinBox()
        self.trim_start_spin.setRange(0.0, 7200.0)
        self.trim_start_spin.setValue(0.0)
        self.trim_start_spin.setSingleStep(1.0)
        self.trim_start_spin.setEnabled(False)
        self.trim_start_spin.setFixedWidth(130)
        trim_row.addWidget(self.trim_start_label)
        trim_row.addWidget(self.trim_start_spin)

        self.trim_end_label = CaptionLabel(tr("Keep until (s, 0 = end):"))
        self.trim_end_spin = DoubleSpinBox()
        self.trim_end_spin.setRange(0.0, 7200.0)
        self.trim_end_spin.setValue(0.0)
        self.trim_end_spin.setSingleStep(1.0)
        self.trim_end_spin.setEnabled(False)
        self.trim_end_spin.setFixedWidth(130)
        trim_row.addWidget(self.trim_end_label)
        trim_row.addWidget(self.trim_end_spin)

        self.trim_timebase_label = CaptionLabel(tr("Time reference:"))
        self.trim_timebase_combo = ComboBox()
        self.trim_timebase_combo.addItem(tr("LiDAR / Real time (s)"), userData="lidar")
        self.trim_timebase_combo.addItem(tr("Video playback (player timeline)"), userData="video_playback")
        self.trim_timebase_combo.setMinimumWidth(220)
        self.trim_timebase_combo.setEnabled(False)
        self.trim_timebase_combo.setToolTip(tr("Choose whether Start/Keep until values are real-world LiDAR seconds or video player timeline seconds (useful for timelapses)."))
        trim_row.addWidget(self.trim_timebase_label)
        trim_row.addWidget(self.trim_timebase_combo)

        self.btn_export_trim = PushButton(tr("Save Trimmed..."), icon=FluentIcon.CUT)
        self.btn_export_trim.setToolTip(tr("Export the trimmed Bag and Video to a standalone folder."))
        self.btn_export_trim.clicked.connect(self._action_export_trimmed_dataset)
        trim_row.addWidget(self.btn_export_trim)

        self.btn_chunk_dataset = PushButton(tr("Divide in Chunks..."), icon=FluentIcon.TILES)
        self.btn_chunk_dataset.setToolTip(tr("Divide dataset into overlapping chunks with temporal interpolation."))
        self.btn_chunk_dataset.clicked.connect(self._action_open_chunk_dialog)
        config_layout.addLayout(trim_row)

        self.trim_info_label = CaptionLabel("")
        self.trim_info_label.setWordWrap(True)
        self.trim_info_label.setVisible(False)
        config_layout.addWidget(self.trim_info_label)

        self.trim_start_spin.valueChanged.connect(self._update_trim_preview)
        self.trim_end_spin.valueChanged.connect(self._update_trim_preview)
        self.trim_timebase_combo.currentIndexChanged.connect(self._update_trim_preview)

        chunk_row = FlowLayout()
        chunk_row.addWidget(self.btn_chunk_dataset)
        chunk_row.addWidget(CaptionLabel(tr("Chunks:")))
        self.chunk_count_spin = SpinBox()
        self.chunk_count_spin.setRange(1, 99)
        self.chunk_count_spin.setValue(4)
        self.chunk_count_spin.setToolTip(tr("How many chunks to divide the (trimmed) dataset into."))
        chunk_row.addWidget(self.chunk_count_spin)
        chunk_row.addWidget(CaptionLabel(tr("Overlap (s):")))
        self.chunk_overlap_spin = DoubleSpinBox()
        self.chunk_overlap_spin.setRange(0.0, 600.0)
        self.chunk_overlap_spin.setValue(30.0)
        chunk_row.addWidget(self.chunk_overlap_spin)
        config_layout.addLayout(chunk_row)

        # Colorization & Recalibration Method
        method_row = FlowLayout()
        self.method_label = CaptionLabel(tr("Colorization & Recalibration:"))
        method_row.addWidget(self.method_label)
        self.method_combo = ComboBox()
        self.method_combo.addItems([
            tr("Reconstruction-based colorization"),
            tr("Trajectory-based colorization"),
            tr("Compare both methods")
        ])
        self.method_combo.setCurrentIndex(0)
        method_row.addWidget(self.method_combo)
        config_layout.addLayout(method_row)

        photometric_row = FlowLayout()
        self.photometric_caption = CaptionLabel(tr("Photometric compensation:"))
        self.photometric_combo = ComboBox()
        self.photometric_combo.addItem(tr("Off"), userData="off")
        self.photometric_combo.addItem(tr("Log-linear"), userData="loglinear")
        self.photometric_combo.addItem(tr("PPISP + bilateral grid"), userData="ppisp-bilateral")
        self.photometric_combo.setCurrentIndex(0)
        self.photometric_combo.setFixedWidth(190)
        self.photometric_combo.currentIndexChanged.connect(self._update_photometric_controls)
        self.photometric_params_caption = CaptionLabel(tr("Photometric parameters:"))
        self.photometric_params_input = LineEdit()
        self.photometric_params_input.setPlaceholderText(tr("Optional fitted JSON file"))
        self.photometric_params_btn = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.photometric_params_btn.clicked.connect(self._browse_photometric_params)
        photometric_row.addWidget(self.photometric_caption)
        photometric_row.addWidget(self.photometric_combo)
        photometric_row.addWidget(self.photometric_params_caption)
        photometric_row.addWidget(self.photometric_params_input)
        self.photometric_params_input.setMinimumWidth(240)
        photometric_row.addWidget(self.photometric_params_btn)
        config_layout.addLayout(photometric_row)
        self._update_photometric_controls()

        recalib_row = QHBoxLayout()
        self.recalibrate_chk = CheckBox(tr("Auto-Recalibrate Spatial Extrinsics from SfM Alignment"))
        self.recalibrate_chk.setChecked(True)
        recalib_row.addWidget(self.recalibrate_chk)
        recalib_row.addStretch()
        config_layout.addLayout(recalib_row)

        rig_row = FlowLayout()
        self.rig_profile_label = CaptionLabel(tr("Rig profile:"))
        self.rig_profile_combo = ComboBox()
        self.rig_profile_combo.setMinimumWidth(260)
        self.btn_new_rig = PushButton(tr("New..."), icon=FluentIcon.ADD)
        self.btn_new_rig.setToolTip(tr("Create a new hardware rig profile (wizard)"))
        self.btn_new_rig.clicked.connect(self._on_new_rig)
        self.btn_manage_rigs = PushButton(tr("Manage..."), icon=FluentIcon.TILES)
        self.btn_manage_rigs.setToolTip(tr("Open the Rig Profiles manager to view, edit, or delete profiles"))
        self.btn_manage_rigs.clicked.connect(self._on_manage_rigs)
        self._populate_rig_profiles()
        self.rig_refine_label = CaptionLabel(tr("Rig refinement:"))
        self.rig_refine_combo = ComboBox()
        for text, mode in RIG_REFINE_CHOICES:
            self.rig_refine_combo.addItem(tr(text), userData=mode)
        self.rig_refine_combo.setCurrentIndex(0)
        self.time_window_label = CaptionLabel(tr("Time window (s):"))
        self.time_window_spin = DoubleSpinBox()
        self.time_window_spin.setRange(0.0, 120.0)
        self.time_window_spin.setSingleStep(1.0)
        self.time_window_spin.setValue(6.0)
        self._update_rig_tooltips()
        rig_row.addWidget(self.rig_profile_label)
        rig_row.addWidget(self.rig_profile_combo)
        rig_row.addWidget(self.btn_new_rig)
        rig_row.addWidget(self.btn_manage_rigs)
        rig_row.addWidget(self.rig_refine_label)
        rig_row.addWidget(self.rig_refine_combo)
        rig_row.addWidget(self.time_window_label)
        rig_row.addWidget(self.time_window_spin)
        config_layout.addLayout(rig_row)

        self.revisit_refinement_chk = CheckBox(tr("Global Pose Graph SLAM Optimization (Loop Closure)"))
        self.revisit_refinement_chk.setChecked(True)
        self.revisit_refinement_chk.setToolTip(tr("Eliminates duplicate walls, ghosting, and trajectory drift by optimizing revisit loops with pose-graph SLAM. Optional; adds processing time."))
        config_layout.addWidget(self.revisit_refinement_chk)

        self.remove_dynamic_chk = CheckBox(tr("Remove moving objects and people from the point cloud"))
        self.remove_dynamic_chk.setChecked(True)
        self._update_rig_tooltips()
        config_layout.addWidget(self.remove_dynamic_chk)

        coverage_row = FlowLayout()
        self.coverage_mode_label = CaptionLabel(tr("Image coverage (Post-SfM):"))
        self.coverage_mode_combo = ComboBox()
        self.coverage_mode_combo.setMinimumWidth(250)
        self.coverage_mode_combo.addItem(tr("Off (use all images)"), userData="off")
        self.coverage_mode_combo.addItem(tr("Auto — Smart Coverage (LiDAR + Overlap)"), userData="auto")
        self.coverage_mode_combo.addItem(tr("Auto — Distinct Cameras (Overlap)"), userData="distinct")
        self.coverage_mode_combo.addItem(tr("Auto — Every N-th image"), userData="every_n")
        self.coverage_mode_combo.addItem(tr("Auto — Random %"), userData="random")
        self.coverage_mode_combo.addItem(tr("Manual selection"), userData="manual")
        self.coverage_mode_combo.setCurrentIndex(1)
        self.coverage_mode_combo.setToolTip(
            tr("SfM always uses 100% of frames. Select fewer redundant frames after SfM to speed up Colorization, 3DGS training, and OpenMVS densification/meshing.")
        )
        self.coverage_mode_combo.currentIndexChanged.connect(self._update_coverage_controls)

        self.coverage_overlap_label = CaptionLabel(tr("Max overlap:"))
        self.coverage_overlap_spin = SpinBox()
        self.coverage_overlap_spin.setRange(5, 95)
        self.coverage_overlap_spin.setValue(65)
        self.coverage_overlap_spin.setSuffix("%")

        self.coverage_views_label = CaptionLabel(tr("Views/point:"))
        self.coverage_views_spin = SpinBox()
        self.coverage_views_spin.setRange(1, 8)
        self.coverage_views_spin.setValue(3)

        self.coverage_every_n_label = CaptionLabel(tr("Every N:"))
        self.coverage_every_n_spin = SpinBox()
        self.coverage_every_n_spin.setRange(1, 50)
        self.coverage_every_n_spin.setValue(2)

        self.coverage_percent_label = CaptionLabel(tr("Keep:"))
        self.coverage_percent_spin = SpinBox()
        self.coverage_percent_spin.setRange(1, 100)
        self.coverage_percent_spin.setValue(50)
        self.coverage_percent_spin.setSuffix("%")

        self.coverage_scope_label = CaptionLabel(tr("Apply to:"))
        self.coverage_scope_combo = ComboBox()
        self.coverage_scope_combo.addItem(tr("Colorization + 3DGS + Dense/Mesh"), userData="all")
        self.coverage_scope_combo.addItem(tr("3DGS + Dense/Mesh only"), userData="export_only")

        self.btn_camera_selector = PushButton(tr("Select Images..."), icon=FluentIcon.CAMERA)
        self.btn_camera_selector.setToolTip(tr("Open interactive 2D map and image coverage selector"))
        self.btn_camera_selector.clicked.connect(self._open_camera_selector)

        coverage_row.addWidget(self.coverage_mode_label)
        coverage_row.addWidget(self.coverage_mode_combo)
        coverage_row.addWidget(self.coverage_overlap_label)
        coverage_row.addWidget(self.coverage_overlap_spin)
        coverage_row.addWidget(self.coverage_views_label)
        coverage_row.addWidget(self.coverage_views_spin)
        coverage_row.addWidget(self.coverage_every_n_label)
        coverage_row.addWidget(self.coverage_every_n_spin)
        coverage_row.addWidget(self.coverage_percent_label)
        coverage_row.addWidget(self.coverage_percent_spin)
        coverage_row.addWidget(self.coverage_scope_label)
        coverage_row.addWidget(self.coverage_scope_combo)
        coverage_row.addWidget(self.btn_camera_selector)
        config_layout.addLayout(coverage_row)
        self.coverage_status_label = CaptionLabel("")
        self.coverage_status_label.setVisible(False)
        config_layout.addWidget(self.coverage_status_label)
        self._update_coverage_controls()

        mask_row = FlowLayout()
        self.mask_persons_chk = CheckBox(tr("Generate masks"))
        self.mask_persons_chk.setChecked(True)
        self.mask_persons_chk.setToolTip(tr("RF-DETR masks people; use Mask settings to mark your scanner or mount."))
        self.mask_model_btn = PushButton(tr("Download model RF-DETR"), icon=FluentIcon.DOWNLOAD)
        self.mask_backend_label = CaptionLabel(tr("Mask backend:"))
        self.mask_backend_combo = ComboBox()
        self.mask_backend_combo.addItem(tr("Vulkan"), userData="vulkan")
        self.mask_backend_combo.addItem(tr("TensorRT"), userData="tensorrt")
        self.mask_backend_combo.setCurrentIndex(1)
        self.mask_backend_combo.currentIndexChanged.connect(self._refresh_mask_resource_state)
        self.mask_backend_combo.currentIndexChanged.connect(self._update_mask_backend_tooltip)
        self._update_mask_backend_tooltip()
        self.mask_model_btn.clicked.connect(self._download_rf_detr)
        self.mask_settings_btn = PushButton(tr("Mask settings..."))
        self.mask_settings_btn.clicked.connect(self._open_mask_settings)
        self.operator_radius_caption = CaptionLabel(tr("Operator removal radius (m):"))
        self.operator_radius_spin = DoubleSpinBox()
        self.operator_radius_spin.setRange(0.0, 5.0)
        self.operator_radius_spin.setDecimals(2)
        self.operator_radius_spin.setSingleStep(0.10)
        self.operator_radius_spin.setValue(DEFAULT_OPERATOR_RADIUS_M)
        self.operator_radius_spin.setToolTip(tr("0 disables geometry removal. A positive radius enables person masks and protects dense planar surfaces such as doors and walls."))
        self.operator_radius_spin.valueChanged.connect(lambda value: self.mask_persons_chk.setChecked(True) if value > 0 else None)
        # The radius only acts with person masks; keep its value while masks are off.
        self.mask_persons_chk.toggled.connect(self.operator_radius_spin.setEnabled)
        self.operator_radius_spin.setEnabled(self.mask_persons_chk.isChecked())
        mask_row.addWidget(self.mask_persons_chk)
        mask_row.addWidget(self.mask_backend_label)
        mask_row.addWidget(self.mask_backend_combo)
        config_layout.addLayout(mask_row)

        mask_controls_row = FlowLayout()
        mask_controls_row.addWidget(self.mask_model_btn)
        mask_controls_row.addWidget(self.mask_settings_btn)
        mask_controls_row.addWidget(self.operator_radius_caption)
        mask_controls_row.addWidget(self.operator_radius_spin)
        config_layout.addLayout(mask_controls_row)

        self.vulkan_chk = CheckBox(tr("Use Vulkan for point-cloud colorization"))
        self.vulkan_chk.setChecked(True)
        self.vulkan_chk.setToolTip(tr("This setting accelerates point-cloud colorization. Choose the RF-DETR mask backend separately above."))
        config_layout.addWidget(self.vulkan_chk)

        self.process_gps_chk = CheckBox(tr("Automatically georeference using GPS (scanner GPS/RTK or INSV, when available)"))
        self.process_gps_chk.setChecked(True)
        self.process_gps_chk.stateChanged.connect(self._toggle_gps_formats)
        config_layout.addWidget(self.process_gps_chk)

        layout.addWidget(config_card)

        # ----------------------------------------------------------------------
        # 3. Deliverables Output Selection Card
        # ----------------------------------------------------------------------
        output_card = ElevatedCardWidget(content)
        output_layout = QVBoxLayout(output_card)
        output_layout.setContentsMargins(20, 18, 20, 18)
        output_layout.setSpacing(10)

        self.output_title = SubtitleLabel(tr("3. Deliverables of this run"))
        self.output_subtitle = CaptionLabel(tr("Reusable project data is saved inside your .lc360 file. Final deliverables (PLY/PCD, 3DGS dataset, dense cloud, mesh) are written to the deliverables folder next to it."))
        output_layout.addWidget(self.output_title)
        self.output_subtitle.setWordWrap(True)
        output_layout.addWidget(self.output_subtitle)

        self._last_auto_deliverables_dir = ""
        self.deliverables_dir_row = QWidget(output_card)
        deliv_dir_layout = QHBoxLayout(self.deliverables_dir_row)
        deliv_dir_layout.setContentsMargins(0, 2, 0, 4)
        deliv_dir_layout.setSpacing(8)
        self.deliverables_dir_label = BodyLabel(tr("Deliverables folder:"))
        self.deliverables_dir_input = LineEdit()
        self.deliverables_dir_input.setPlaceholderText(tr("Folder where final PLY, 3DGS, dense cloud, and mesh are written..."))
        self.btn_browse_deliverables = PushButton(tr("Browse"), icon=FluentIcon.FOLDER)
        self.btn_browse_deliverables.clicked.connect(self._browse_deliverables_dir)
        self.btn_open_deliverables = ToolButton(FluentIcon.FOLDER)
        self.btn_open_deliverables.setToolTip(tr("Open deliverables folder"))
        self.btn_open_deliverables.clicked.connect(self._open_deliverables_dir)
        deliv_dir_layout.addWidget(self.deliverables_dir_label)
        deliv_dir_layout.addWidget(self.deliverables_dir_input, 1)
        deliv_dir_layout.addWidget(self.btn_browse_deliverables)
        deliv_dir_layout.addWidget(self.btn_open_deliverables)
        self.deliverables_dir_row.setVisible(False)
        output_layout.addWidget(self.deliverables_dir_row)

        def _make_badge():
            lbl = CaptionLabel("")
            lbl.setStyleSheet("color: #4ade80; font-weight: 600;")
            lbl.setVisible(False)
            return lbl

        ply_row = QHBoxLayout()
        self.chk_ply = CheckBox(tr("Export Colored Point Cloud (.PLY)"))
        self.chk_ply.setChecked(True)
        self.badge_ply = _make_badge()
        ply_row.addWidget(self.chk_ply)
        ply_row.addWidget(self.badge_ply)
        ply_row.addStretch()
        output_layout.addLayout(ply_row)

        pcd_row = QHBoxLayout()
        self.chk_pcd = CheckBox(tr("Export Colored Point Cloud (.PCD)"))
        self.chk_pcd.setChecked(False)
        self.badge_pcd = _make_badge()
        pcd_row.addWidget(self.chk_pcd)
        pcd_row.addWidget(self.badge_pcd)
        pcd_row.addStretch()
        output_layout.addLayout(pcd_row)

        colmap_row = QHBoxLayout()
        self.chk_colmap = CheckBox(tr("Metric-Scaled 3DGS COLMAP Dataset"))
        self.chk_colmap.setChecked(True)
        self.badge_colmap = _make_badge()
        colmap_row.addWidget(self.chk_colmap)
        colmap_row.addWidget(self.badge_colmap)
        colmap_row.addStretch()
        output_layout.addLayout(colmap_row)

        dense_layout = FlowLayout()
        self.chk_dense = CheckBox(tr("Dense photogrammetry from the fisheye photos (OpenMVS, optional)"))
        self.chk_dense.setChecked(False)
        self.dense_quality_combo = ComboBox()
        for label, value in DENSE_QUALITY_CHOICES:
            self.dense_quality_combo.addItem(tr(label), userData=value)
        self.dense_quality_combo.setCurrentIndex(1)
        self.badge_dense = _make_badge()
        dense_layout.addWidget(self.chk_dense)
        dense_layout.addWidget(self.dense_quality_combo)
        dense_layout.addWidget(self.badge_dense)
        self.chk_dense_mesh = CheckBox(tr("Textured mesh (GLB)"))
        self.chk_dense_mesh.setChecked(True)
        self.badge_mesh = _make_badge()
        dense_layout.addWidget(self.chk_dense_mesh)
        dense_layout.addWidget(self.badge_mesh)
        self.chk_dense_mesh_opt = CheckBox(tr("Optimize GLB (Web/Draco)"))
        self.chk_dense_mesh_opt.setChecked(True)
        dense_layout.addWidget(self.chk_dense_mesh_opt)
        output_layout.addLayout(dense_layout)

        seed_layout = QGridLayout()
        seed_layout.setColumnStretch(1, 1)
        self.seed_percent_label = BodyLabel(tr("3DGS LiDAR seed export:"))
        self.seed_percent_slider = QSlider(Qt.Orientation.Horizontal, output_card)
        self.seed_percent_slider.setObjectName("seedPercentSlider")
        self.seed_percent_slider.setRange(1, 100)
        self.seed_percent_slider.setValue(100)
        self.seed_percent_slider.setToolTip(tr("Choose the percentage of LiDAR points to include in the 3DGS seed."))
        self.seed_percent_spin = SpinBox(output_card)
        self.seed_percent_spin.setObjectName("seedPercentSpin")
        self.seed_percent_spin.setRange(1, 100)
        self.seed_percent_spin.setValue(100)
        self.seed_percent_spin.setSuffix("%")
        self.seed_percent_spin.setToolTip(tr("Type the percentage of LiDAR points to include in the 3DGS seed."))
        seed_layout.addWidget(self.seed_percent_label, 0, 0)
        seed_layout.addWidget(self.seed_percent_slider, 0, 1)
        seed_layout.addWidget(self.seed_percent_spin, 0, 2)
        output_layout.addLayout(seed_layout)

        self.seed_point_count_label = CaptionLabel("")
        self.seed_point_count_label.setWordWrap(True)
        output_layout.addWidget(self.seed_point_count_label)

        self.georef_formats_label = CaptionLabel(tr("Automatic georeferenced cloud formats:"))
        output_layout.addWidget(self.georef_formats_label)
        georef_formats_layout = QHBoxLayout()
        self.chk_geo_laz = CheckBox(tr("LAZ")); self.chk_geo_laz.setChecked(True)
        self.chk_geo_las = CheckBox(tr("LAS"))
        self.chk_geo_ply = CheckBox(tr("PLY"))
        self.chk_geo_pcd = CheckBox(tr("PCD"))
        self.chk_geo_geojson = CheckBox(tr("GeoJSON")); self.chk_geo_geojson.setChecked(True)
        for checkbox in (self.chk_geo_laz, self.chk_geo_las, self.chk_geo_ply, self.chk_geo_pcd, self.chk_geo_geojson):
            georef_formats_layout.addWidget(checkbox)
        georef_formats_layout.addStretch()
        output_layout.addLayout(georef_formats_layout)

        self.gps_formats_label = CaptionLabel(tr("GPS metadata formats (select one or more):"))
        output_layout.addWidget(self.gps_formats_label)
        gps_formats_layout = QHBoxLayout()
        self.chk_gps_geojson = CheckBox(tr("GeoJSON"))
        self.chk_gps_geojson.setChecked(True)
        self.chk_gps_gpx = CheckBox(tr("GPX"))
        self.chk_gps_gpx.setChecked(True)
        self.chk_gps_csv = CheckBox(tr("CSV"))
        self.chk_gps_csv.setChecked(True)
        gps_formats_layout.addWidget(self.chk_gps_geojson)
        gps_formats_layout.addWidget(self.chk_gps_gpx)
        gps_formats_layout.addWidget(self.chk_gps_csv)
        gps_formats_layout.addStretch()
        output_layout.addLayout(gps_formats_layout)
        self._toggle_gps_formats()

        self._extra_widgets = [self.chk_pcd, self.georef_formats_label, self.chk_geo_laz, self.chk_geo_las,
                               self.chk_geo_ply, self.chk_geo_pcd, self.chk_geo_geojson, self.gps_formats_label,
                               self.chk_gps_geojson, self.chk_gps_gpx, self.chk_gps_csv, self.process_gps_chk]
        show_extra = bool(load_config().get("show_extra_formats", False))
        self.process_gps_chk.setChecked(show_extra)
        for widget in self._extra_widgets:
            widget.setVisible(show_extra)

        self.btn_export_project = PushButton(tr("Export from project..."), icon=FluentIcon.SHARE)
        self.btn_export_project.setToolTip(tr("Write PCD, LAZ/LAS, georeferenced cloud, GPS track, trajectory, LichtFeld Studio LiDAR dataset or .MCAP from an existing project."))
        self.btn_export_project.clicked.connect(self._action_export_from_project)
        output_layout.addWidget(self.btn_export_project)

        # Optional (Settings > Deliverables): hand-off to programs the user owns
        self._photogrammetry_runner = ProcessRunner(self)
        self._photogrammetry_runner.finished.connect(self._on_photogrammetry_finished)
        self._photogrammetry_buttons = {}
        photogrammetry_row = QHBoxLayout()
        for program, name in (('realityscan', 'RealityScan'), ('metashape', 'Metashape')):
            button = PushButton(tr("Open in {program}...", program=name), icon=FluentIcon.SHARE)
            button.setToolTip(tr("Export the fisheye photos, masks, poses and LiDAR of a 3DGS dataset, and open them if the program is installed."))
            button.clicked.connect(lambda _=False, p=program: self._action_open_photogrammetry(p))
            button.setVisible(bool(load_config().get("show_photogrammetry_export", False)))
            self._photogrammetry_buttons[program] = button
            photogrammetry_row.addWidget(button)
        photogrammetry_row.addStretch()
        output_layout.addLayout(photogrammetry_row)

        layout.addWidget(output_card)

        # ----------------------------------------------------------------------
        # 4. Action & Status Bar
        # ----------------------------------------------------------------------
        action_card = CardWidget(content)
        action_layout = QVBoxLayout(action_card)
        action_layout.setContentsMargins(20, 14, 20, 14)
        action_layout.setSpacing(10)

        action_header = QVBoxLayout()
        action_buttons = FlowLayout()

        status_box = QVBoxLayout()
        self.status_title = StrongBodyLabel(tr("Status: Ready"))
        self.status_desc = CaptionLabel(tr("Select a LiDAR bag plus a camera source (INSV video or image bag), then click 'Start Unified Workflow'."))
        self.status_desc.setWordWrap(True)
        status_box.addWidget(self.status_title)
        status_box.addWidget(self.status_desc)
        action_header.addLayout(status_box)

        self.btn_run = PrimaryPushButton(tr("Start Unified Workflow"), icon=FluentIcon.PLAY)
        self.btn_run.clicked.connect(self._start_workflow)
        self.btn_cancel = PushButton(tr_button("Cancel & Save"), icon=FluentIcon.CLOSE)
        self.btn_cancel.clicked.connect(self._cancel_workflow)
        self.btn_cancel.setEnabled(False)

        action_buttons.addWidget(self.btn_run)
        action_buttons.addWidget(self.btn_cancel)
        action_header.addLayout(action_buttons)
        action_layout.addLayout(action_header)

        overall_row = QHBoxLayout()
        self.overall_progress_label = BodyLabel(tr("Overall progress: 0%"))
        self.overall_progress_label.setMinimumWidth(140)
        self.overall_progress_bar = ProgressBar()
        self.overall_progress_bar.setRange(0, 100)
        self.overall_progress_bar.setValue(0)
        self.eta_label = CaptionLabel(tr("Estimated time: waiting to start"))
        self.eta_label.setMinimumWidth(120)
        self.eta_label.setWordWrap(True)
        overall_row.addWidget(self.overall_progress_label)
        overall_row.addWidget(self.overall_progress_bar, 1)
        overall_row.addWidget(self.eta_label)
        action_layout.addLayout(overall_row)

        self.current_step_label = StrongBodyLabel(tr("Execution plan"))
        action_layout.addWidget(self.current_step_label)

        self.cached_stages_label = CaptionLabel("")
        self.cached_stages_label.setWordWrap(True)
        self.cached_stages_label.setStyleSheet("color: #4ade80;")
        self.cached_stages_label.setVisible(False)
        action_layout.addWidget(self.cached_stages_label)

        self.dynamic_steps_widget = QWidget(action_card)
        self.dynamic_steps_layout = QVBoxLayout(self.dynamic_steps_widget)
        self.dynamic_steps_layout.setContentsMargins(0, 2, 0, 2)
        self.dynamic_steps_layout.setSpacing(6)
        action_layout.addWidget(self.dynamic_steps_widget)
        layout.addWidget(action_card)

        # ----------------------------------------------------------------------
        # 5. Live Streaming Console
        # ----------------------------------------------------------------------
        log_card = CardWidget(content)
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(16, 12, 16, 12)
        log_layout.setSpacing(8)

        log_header = QHBoxLayout()
        self.log_title = SubtitleLabel(tr("Live Workflow Execution Console"))
        self.btn_clear_log = ToolButton(FluentIcon.DELETE)
        self.btn_clear_log.setToolTip(tr("Clear visible log (saved file remains)"))
        self.btn_clear_log.clicked.connect(self._clear_log)
        self.btn_export_log = ToolButton(FluentIcon.DOWNLOAD)
        self.btn_export_log.setToolTip(tr("Export log..."))
        self.btn_export_log.clicked.connect(self._export_log)
        log_header.addWidget(self.log_title)
        log_header.addStretch()
        log_header.addWidget(self.btn_export_log)
        log_header.addWidget(self.btn_clear_log)
        log_layout.addLayout(log_header)

        self.log_console = PlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(240)
        self.log_console.setMinimumWidth(0)
        self.log_console.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.log_console.setStyleSheet(
            "PlainTextEdit { background-color: #0c1219; color: #a9c7df; "
            "font-family: 'Consolas', 'Courier New'; font-size: 12px; border-radius: 6px; padding: 8px; }"
        )
        log_layout.addWidget(self.log_console)
        layout.addWidget(log_card)

        scroll.setWidget(content)
        scroll.enableTransparentBackground()
        content.setAutoFillBackground(False)
        main_layout.addWidget(scroll)

    def active_workspace_dir(self) -> Optional[Path]:
        """Return the filesystem workspace directory (managed cache when a .lc360 file is active)."""
        if self.active_project_file is not None:
            if self._workspace_dir is not None:
                return self._workspace_dir
            from raven_app.project_archive import workspace_dir_for_archive
            return workspace_dir_for_archive(self.active_project_file)
        raw = self.out_input.text().strip()
        return Path(raw) if raw else None

    def _update_out_label(self) -> None:
        if self.active_project_file is not None:
            self.out_label.setText(tr("Project File (.lc360):"))
        else:
            self.out_label.setText(tr("Output Directory:"))

    def _sync_deliverables_dir_for_project(self, proj: Optional[Path]) -> None:
        if proj is None:
            self.deliverables_dir_row.setVisible(False)
            if self.deliverables_dir_input.text().strip() == self._last_auto_deliverables_dir:
                self.deliverables_dir_input.clear()
            self._last_auto_deliverables_dir = ""
            return
        from raven_app.project_archive import default_deliverables_dir_for_archive
        auto_dir = str(default_deliverables_dir_for_archive(proj))
        cur = self.deliverables_dir_input.text().strip()
        self.deliverables_dir_input.setPlaceholderText(auto_dir)
        if not cur or cur == self._last_auto_deliverables_dir:
            self.deliverables_dir_input.setText(auto_dir)
        self._last_auto_deliverables_dir = auto_dir
        self.deliverables_dir_row.setVisible(True)

    def _browse_deliverables_dir(self) -> None:
        start = self.deliverables_dir_input.text().strip()
        if not start and self.active_project_file is not None:
            start = str(self.active_project_file.parent)
        chosen = QFileDialog.getExistingDirectory(self, tr("Select Deliverables Folder"), start)
        if chosen:
            self.deliverables_dir_input.setText(chosen)

    def _open_deliverables_dir(self) -> None:
        raw = self.deliverables_dir_input.text().strip()
        target = Path(raw) if raw else None
        if target is None and self.active_project_file is not None:
            from raven_app.project_archive import default_deliverables_dir_for_archive
            target = default_deliverables_dir_for_archive(self.active_project_file)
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
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        except Exception as exc:
            InfoBar.error(
                title=tr("Could not open folder"),
                content=str(exc),
                parent=self,
                duration=5000,
            )

    def set_project_destination(
        self,
        *,
        workspace_dir: Optional[Path | str] = None,
        project_file: Optional[Path | str] = None,
    ) -> None:
        """Set active .lc360 project file and workspace directory without exposing internal cache paths."""
        proj = Path(project_file).resolve() if project_file else None
        if proj is not None:
            from raven_app.project_archive import workspace_dir_for_archive
            work = Path(workspace_dir).resolve() if workspace_dir else workspace_dir_for_archive(proj)
            display = str(proj)
        else:
            work = Path(workspace_dir) if workspace_dir else None
            display = str(workspace_dir) if workspace_dir else ""
        self.active_project_file = proj
        self._workspace_dir = work
        self._update_out_label()
        self._sync_deliverables_dir_for_project(proj)
        self._updating_out_input = True
        try:
            if self.out_input.text() != display:
                self.out_input.setText(display)
        finally:
            self._updating_out_input = False

    def _sync_manual_out_input(self, text: str) -> None:
        if self._updating_out_input:
            return
        raw = (text or "").strip()
        if not raw:
            self.active_project_file = None
            self._workspace_dir = None
        else:
            p = Path(raw)
            try:
                is_existing_dir = p.is_dir()
            except OSError:
                is_existing_dir = False
            if p.suffix.lower() == ".lc360" and not is_existing_dir:
                from raven_app.project_archive import workspace_dir_for_archive
                try:
                    resolved = p.resolve()
                except OSError:
                    resolved = p
                self.active_project_file = resolved
                self._workspace_dir = workspace_dir_for_archive(resolved)
            else:
                self.active_project_file = None
                self._workspace_dir = p
        self._update_out_label()
        self._sync_deliverables_dir_for_project(self.active_project_file)
        win = self.window()
        if hasattr(win, "current_project_file"):
            win.current_project_file = self.active_project_file
            win.current_project_dir = self._workspace_dir
            if hasattr(win, "_update_window_title"):
                win._update_window_title()

    def _on_out_input_changed(self, text: str) -> None:
        self._sync_manual_out_input(text)

    def _on_out_input_editing_finished(self) -> None:
        self._sync_manual_out_input(self.out_input.text())
        self._refresh_seed_point_estimate()
        self._refresh_execution_plan_preview()

    def get_workspace_state(self) -> dict:
        """Capture input paths and pipeline/deliverable controls for project workspace persistence."""
        ws = self.active_workspace_dir()
        return {
            "bag": self.bag_input.text().strip(),
            "image_bag": self.image_bag_input.text().strip(),
            "gps_file": self.gps_file_input.text().strip(),
            "use_bag_images": bool(self.use_bag_images_chk.isChecked()),
            "insv": self.insv_input.text().strip(),
            "dual_insv": bool(self.dual_insv_chk.isChecked()),
            "secondary_insv": self.secondary_insv_input.text().strip(),
            "output_dir": str(ws) if ws is not None else "",
            "deliverables_dir": self.deliverables_dir_input.text().strip(),
            "third_cameras": [cfg.to_dict() for cfg in self.third_camera_configs],
            "scanner_index": int(self.scanner_combo.currentIndex()),
            "lio": bool(self.lio_switch.isChecked()),
            "threads": int(self.threads_spin.value()),
            "lidar_topic": self.lidar_topic.text().strip(),
            "imu_topic": self.imu_topic.text().strip(),
            "auto_sync": bool(self.auto_sync_chk.isChecked()),
            "dt": self.dt_input.text().strip(),
            "fps": float(self.fps_spin.value()),
            "trim": bool(self.trim_chk.isChecked()),
            "trim_start": float(self.trim_start_spin.value()),
            "trim_end": float(self.trim_end_spin.value()),
            "trim_timebase": str(self.trim_timebase_combo.currentData() or "lidar"),
            "method_index": int(self.method_combo.currentIndex()),
            "photometric": str(self.photometric_combo.currentData() or "off"),
            "photometric_params": self.photometric_params_input.text().strip(),
            "recalibrate": bool(self.recalibrate_chk.isChecked()),
            "rig_profile": str(self.rig_profile_combo.currentData() or ""),
            "rig_refine": str(self.rig_refine_combo.currentData() or "photometric"),
            "time_window": float(self.time_window_spin.value()),
            "revisit_refinement": bool(self.revisit_refinement_chk.isChecked()),
            "remove_dynamic": bool(self.remove_dynamic_chk.isChecked()),
            "coverage_mode": str(self.coverage_mode_combo.currentData() or "auto"),
            "coverage_overlap": int(self.coverage_overlap_spin.value()),
            "coverage_views": int(self.coverage_views_spin.value()),
            "coverage_every_n": int(self.coverage_every_n_spin.value()),
            "coverage_percent": int(self.coverage_percent_spin.value()),
            "coverage_scope": str(self.coverage_scope_combo.currentData() or "all"),
            "mask_persons": bool(self.mask_persons_chk.isChecked()),
            "mask_backend": str(self.mask_backend_combo.currentData() or "tensorrt"),
            "operator_radius": float(self.operator_radius_spin.value()),
            "vulkan": bool(self.vulkan_chk.isChecked()),
            "export_ply": bool(self.chk_ply.isChecked()),
            "export_pcd": bool(self.chk_pcd.isChecked()),
            "export_colmap": bool(self.chk_colmap.isChecked()),
            "export_dense": bool(self.chk_dense.isChecked()),
            "dense_quality": str(self.dense_quality_combo.currentData() or "balanced"),
            "dense_mesh": bool(self.chk_dense_mesh.isChecked()),
            "dense_mesh_opt": bool(self.chk_dense_mesh_opt.isChecked()),
            "seed_percent": int(self.seed_percent_spin.value()),
        }

    def apply_workspace_state(
        self,
        state: dict,
        *,
        project_dir: Optional[Path] = None,
        project_file: Optional[Path] = None,
    ) -> None:
        """Restore input paths and pipeline settings from a workspace state dictionary."""
        from raven_app.third_camera import ThirdCameraConfig
        state = dict(state or {})

        def _set_combo_data(combo, data, default_idx=0):
            idx = combo.findData(data)
            if idx < 0:
                idx = default_idx
            if 0 <= idx < combo.count():
                combo.setCurrentIndex(idx)

        self.bag_input.setText(str(state.get("bag", "") or ""))
        self.image_bag_input.setText(str(state.get("image_bag", "") or ""))
        self.gps_file_input.setText(str(state.get("gps_file", "") or ""))
        self.use_bag_images_chk.setChecked(bool(state.get("use_bag_images", False)))
        self.dual_insv_chk.setChecked(bool(state.get("dual_insv", False)))
        self.secondary_insv_input.setText(str(state.get("secondary_insv", "") or ""))
        self.insv_input.setText(str(state.get("insv", "") or ""))
        ws_target = project_dir if project_dir is not None else (state.get("output_dir", "") or None)
        self.set_project_destination(workspace_dir=ws_target, project_file=project_file)
        saved_deliv = str(state.get("deliverables_dir") or "").strip()
        if saved_deliv:
            self.deliverables_dir_input.setText(saved_deliv)

        raw_aux = state.get("third_cameras")
        self.third_camera_configs = []
        if isinstance(raw_aux, list):
            for entry in raw_aux:
                if isinstance(entry, dict):
                    self.third_camera_configs.append(ThirdCameraConfig.from_dict(entry))
        self._refresh_aux_sources_ui()

        scanner_idx = int(state.get("scanner_index", 0))
        if 0 <= scanner_idx < self.scanner_combo.count():
            self.scanner_combo.setCurrentIndex(scanner_idx)
        self.lio_switch.setChecked(bool(state.get("lio", True)))
        self.threads_spin.setValue(int(state.get("threads", 4)))
        self.lidar_topic.setText(str(state.get("lidar_topic") or "/vanjee_722z"))
        self.imu_topic.setText(str(state.get("imu_topic") or "/vanjee_imu_packets"))
        self.auto_sync_chk.setChecked(bool(state.get("auto_sync", True)))
        self.dt_input.setText(str(state.get("dt", "") or ""))
        self.fps_spin.setValue(float(state.get("fps", 2.0)))

        self.trim_chk.setChecked(bool(state.get("trim", False)))
        self.trim_start_spin.setValue(float(state.get("trim_start", 0.0)))
        self.trim_end_spin.setValue(float(state.get("trim_end", 0.0)))
        _set_combo_data(self.trim_timebase_combo, state.get("trim_timebase", "lidar"), 0)

        method_idx = int(state.get("method_index", 0))
        if 0 <= method_idx < self.method_combo.count():
            self.method_combo.setCurrentIndex(method_idx)
        _set_combo_data(self.photometric_combo, state.get("photometric", "off"), 0)
        self.photometric_params_input.setText(str(state.get("photometric_params", "") or ""))
        self.recalibrate_chk.setChecked(bool(state.get("recalibrate", True)))

        self._populate_rig_profiles()
        rig_val = str(state.get("rig_profile", "") or "").strip()
        if rig_val:
            matched_idx = -1
            rig_name = Path(rig_val).name
            for i in range(self.rig_profile_combo.count()):
                item_val = str(self.rig_profile_combo.itemData(i) or "")
                if item_val and (item_val == rig_val or Path(item_val).name == rig_name):
                    matched_idx = i
                    break
            if matched_idx >= 0:
                self.rig_profile_combo.setCurrentIndex(matched_idx)

        _set_combo_data(self.rig_refine_combo, state.get("rig_refine", "photometric"), 0)
        self.time_window_spin.setValue(float(state.get("time_window", 6.0)))
        self.revisit_refinement_chk.setChecked(bool(state.get("revisit_refinement", True)))
        self.remove_dynamic_chk.setChecked(bool(state.get("remove_dynamic", True)))

        _set_combo_data(self.coverage_mode_combo, state.get("coverage_mode", "auto"), 1)
        self.coverage_overlap_spin.setValue(int(state.get("coverage_overlap", 65)))
        self.coverage_views_spin.setValue(int(state.get("coverage_views", 3)))
        self.coverage_every_n_spin.setValue(int(state.get("coverage_every_n", 2)))
        self.coverage_percent_spin.setValue(int(state.get("coverage_percent", 50)))
        _set_combo_data(self.coverage_scope_combo, state.get("coverage_scope", "all"), 0)

        _set_combo_data(self.mask_backend_combo, state.get("mask_backend", "tensorrt"), 1)
        self.operator_radius_spin.setValue(float(state.get("operator_radius", DEFAULT_OPERATOR_RADIUS_M)))
        self.mask_persons_chk.setChecked(bool(state.get("mask_persons", True)))
        self.vulkan_chk.setChecked(bool(state.get("vulkan", True)))

        self.chk_ply.setChecked(bool(state.get("export_ply", True)))
        self.chk_pcd.setChecked(bool(state.get("export_pcd", False)))
        self.chk_colmap.setChecked(bool(state.get("export_colmap", True)))
        self.chk_dense.setChecked(bool(state.get("export_dense", False)))
        _set_combo_data(self.dense_quality_combo, state.get("dense_quality", "balanced"), 1)
        self.chk_dense_mesh.setChecked(bool(state.get("dense_mesh", True)))
        self.chk_dense_mesh_opt.setChecked(bool(state.get("dense_mesh_opt", True)))
        self.seed_percent_spin.setValue(int(state.get("seed_percent", 100)))

        self._update_coverage_controls()
        self._update_photometric_controls()
        self._toggle_seed_export_controls()
        self._refresh_mask_resource_state()
        self._refresh_seed_point_estimate()
        self._refresh_execution_plan_preview()

    def reset_to_defaults(self, *, output_dir: str = "", project_file: Optional[Path] = None) -> None:
        """Reset inputs and restore the current application default settings."""
        self.mask_config = None
        self._camera_selection_path = None
        self._seed_actual_export_count = None
        self._seed_full_point_count = None
        self._seed_actual_export_percent = None
        self.active_project_file = Path(project_file).resolve() if project_file is not None else None
        self.mask_settings_btn.setText(tr('Mask settings...'))
        self.coverage_status_label.setText("")
        self.apply_workspace_state(
            {"output_dir": output_dir},
            project_dir=Path(output_dir) if output_dir else None,
            project_file=self.active_project_file,
        )

    def _connect_signals(self):
        self.runner.started.connect(self._on_job_started)
        self.runner.finished.connect(self._on_job_finished)
        self.runner.log_received.connect(self._on_log_received)
        self.runner.error_occurred.connect(self._on_error_occurred)
        self.seed_percent_slider.valueChanged.connect(self.seed_percent_spin.setValue)
        self.seed_percent_spin.valueChanged.connect(self.seed_percent_slider.setValue)
        self.seed_percent_spin.valueChanged.connect(self._update_seed_point_estimate)
        self.out_input.textChanged.connect(self._on_out_input_changed)
        self.out_input.textChanged.connect(self._refresh_seed_point_estimate)
        self.out_input.textChanged.connect(self._refresh_execution_plan_preview)
        self.out_input.editingFinished.connect(self._on_out_input_editing_finished)
        self.chk_colmap.stateChanged.connect(self._toggle_seed_export_controls)
        self.chk_dense.stateChanged.connect(self._toggle_seed_export_controls)
        self.chk_dense_mesh.stateChanged.connect(self._toggle_seed_export_controls)
        for ctrl in (
            self.chk_ply, self.chk_pcd, self.chk_colmap, self.chk_dense,
            self.chk_dense_mesh, self.chk_dense_mesh_opt, self.mask_persons_chk,
            self.remove_dynamic_chk, self.recalibrate_chk, self.process_gps_chk,
        ):
            ctrl.stateChanged.connect(self._refresh_execution_plan_preview)
        self.method_combo.currentIndexChanged.connect(self._refresh_execution_plan_preview)
        self.dense_quality_combo.currentIndexChanged.connect(self._refresh_execution_plan_preview)
        self._toggle_seed_export_controls()
        self._refresh_seed_point_estimate()

    def _toggle_seed_export_controls(self, state=None):
        colmap_enabled = self.chk_colmap.isChecked()
        self.seed_percent_label.setEnabled(colmap_enabled)
        self.seed_percent_slider.setEnabled(colmap_enabled)
        self.seed_percent_spin.setEnabled(colmap_enabled)
        openmvs = get_openmvs_bin()
        found = openmvs.is_file()
        can_mesh = has_programs(openmvs) if found else False
        # Dense photogrammetry & textured mesh can be selected independently of 3DGS export;
        # cached poses/images/3DGS data inside the .lc360 project are reused automatically.
        self.chk_dense.setEnabled(found)
        self.dense_quality_combo.setEnabled(found and self.chk_dense.isChecked())
        self.chk_dense_mesh.setEnabled(can_mesh and self.chk_dense.isChecked())
        self.chk_dense_mesh.setToolTip(
            tr("Also turns the dense cloud into a surface, with its texture copied from the fisheye photos. Passers-by masked out of the photos leave no texture.")
            if can_mesh else tr("Needs ReconstructMesh and TextureMesh of the OpenMVS fisheye build, beside DensifyPointCloud."))
        self.chk_dense_mesh_opt.setEnabled(
            can_mesh and self.chk_dense.isChecked() and self.chk_dense_mesh.isChecked()
        )
        self.chk_dense_mesh_opt.setToolTip(
            tr("Compresses GLB geometry with Draco and textures with high-quality WebP while keeping full resolution.")
        )
        self.chk_dense.setToolTip(
            tr("Builds a dense cloud from each fisheye photo as a whole and fills its gaps with the LiDAR. Reuses completed stages from your .lc360 project automatically.")
            if found else tr("OpenMVS (fisheye build) was not found. Set its folder in Settings > Deliverables."))
        self._update_seed_point_estimate()

    def _refresh_seed_point_estimate(self, text=None):
        ws = self.active_workspace_dir()
        output = str(ws) if ws is not None else ""
        self._seed_full_point_count = dataset_seed_point_count(output) if output else None
        self._seed_actual_export_count = None
        self._seed_actual_export_percent = None
        self._update_seed_point_estimate()

    def _update_seed_point_estimate(self, value=None):
        if not self.chk_colmap.isChecked():
            self.seed_point_count_label.setText(tr("3DGS seed export is disabled."))
            return

        percent = self.seed_percent_spin.value()
        total = self._seed_full_point_count
        if total is None:
            self.seed_point_count_label.setText(
                tr("3DGS seed point count is pending until the LiDAR cloud is available ({percent}% selected).")
                .format(percent=percent)
            )
            return

        if self._seed_actual_export_count is not None and self._seed_actual_export_percent == percent:
            count = self._seed_actual_export_count
            text = tr("3DGS seed exported: {count:,} of {total:,} points ({percent}% requested).")
        else:
            count = seed_point_count(total, percent)
            text = tr("Estimated 3DGS seed: {count:,} of {total:,} points ({percent}% selected).")
        self.seed_point_count_label.setText(text.format(count=count, total=total, percent=percent))

    def _on_preset_changed(self, index: int):
        if index == 1:  # Eagle
            self.lidar_topic.setText("/livox/lidar")
            self.imu_topic.setText("/livox/imu")
        elif index in (2, 3):  # Raven / Raven Max
            self.lidar_topic.setText("/vanjee_722z")
            self.imu_topic.setText("/vanjee_imu_packets")
        else:  # Auto-Detect
            bag = self.bag_input.text().strip()
            if bag and Path(bag).is_file():
                self._auto_detect_bag(bag)

    def _auto_detect_bag(self, bag_path: str):
        try:
            detected = detect_bag_topics([bag_path])
            if detected.get('lidar_topic'):
                self.lidar_topic.setText(detected['lidar_topic'])
            if detected.get('imu_topic'):
                self.imu_topic.setText(detected['imu_topic'])
            stype = detected.get('scanner_type', '')
            if stype == 'eagle':
                self.scanner_combo.blockSignals(True)
                self.scanner_combo.setCurrentIndex(1)
                self.scanner_combo.blockSignals(False)
            elif stype == 'raven':
                self.scanner_combo.blockSignals(True)
                self.scanner_combo.setCurrentIndex(3 if is_raven_max_capture(bag_path) else 2)
                self.scanner_combo.blockSignals(False)
        except Exception:
            pass

    def _toggle_auto_sync(self, state):
        self.dt_input.setEnabled(not self.auto_sync_chk.isChecked())

    def _toggle_trim_controls(self, state):
        enabled = bool(state)
        self.trim_start_spin.setEnabled(enabled)
        self.trim_end_spin.setEnabled(enabled)
        self.trim_timebase_combo.setEnabled(enabled)
        self._update_trim_preview()

    @staticmethod
    def _format_mmss(sec: float) -> str:
        total_tenths = max(0, int(round(float(sec) * 10.0)))
        mm, tenths = divmod(total_tenths, 600)
        ss = tenths / 10.0
        if tenths % 10 == 0:
            return f"{mm:02d}:{int(ss):02d}"
        return f"{mm:02d}:{ss:04.1f}"

    def _refresh_timelapse_info(self, path_str: str):
        p_str = (path_str or "").strip()
        if not p_str or not Path(p_str).is_file():
            self._timelapse_info = None
            if self._timelapse_auto_selected_path is not None:
                self.trim_timebase_combo.setCurrentIndex(0)
                self._timelapse_auto_selected_path = None
            self._update_trim_preview()
            return
        try:
            from raven_app.dataset_trim import inspect_timelapse_timing
            info = inspect_timelapse_timing(p_str)
        except Exception:
            info = None
        self._timelapse_info = info
        if info is not None:
            if p_str != self._timelapse_auto_selected_path:
                self.trim_timebase_combo.setCurrentIndex(1)
                self._timelapse_auto_selected_path = p_str
        elif self._timelapse_auto_selected_path is not None:
            self.trim_timebase_combo.setCurrentIndex(0)
            self._timelapse_auto_selected_path = None
        self._update_trim_preview()

    def _update_trim_preview(self, *args):
        info = self._timelapse_info
        mode = self.trim_timebase_combo.currentData() or "lidar"
        if info is not None:
            cap_dur = float(info["capture_duration_sec"])
            play_dur = float(info["playback_duration_sec"])
            cap_fps = float(info["capture_fps"])
            speedup = float(info["speedup"])
            base = tr("Timelapse detected ({cap_fps:.2g} fps): {play_dur} video playback = {cap_dur} real time ({speedup:.1f}×).").format(
                cap_fps=cap_fps,
                play_dur=self._format_mmss(play_dur),
                cap_dur=f"{cap_dur:.1f}s ({self._format_mmss(cap_dur)})",
                speedup=speedup,
            )
            if self.trim_chk.isChecked():
                import numpy as np
                from raven_app.dataset_trim import estimate_timelapse_conversion
                start_v = float(self.trim_start_spin.value())
                end_v = float(self.trim_end_spin.value())
                times = np.asarray(info.get("capture_times", ()), dtype=np.float64)
                if mode == "video_playback":
                    eff_end_play = end_v if end_v > 0 else play_dur
                    real_s = estimate_timelapse_conversion(info, start_v, from_playback=True)
                    real_e = estimate_timelapse_conversion(info, eff_end_play, from_playback=True)
                    if real_e < real_s:
                        frames = 0
                    elif len(times):
                        frames = int(np.searchsorted(times, real_e, side="right") - np.searchsorted(times, real_s, side="left"))
                    else:
                        frames = max(0, int(round((real_e - real_s) * cap_fps)) + 1)
                    conv = tr("Playback {s_mmss}–{e_mmss} → ~{real_s:.1f}s–{real_e:.1f}s real time (~{frames} frames).").format(
                        s_mmss=self._format_mmss(start_v),
                        e_mmss=self._format_mmss(eff_end_play),
                        real_s=real_s,
                        real_e=real_e,
                        frames=frames,
                    )
                else:
                    eff_end_real = end_v if end_v > 0 else cap_dur
                    play_s = estimate_timelapse_conversion(info, start_v, from_playback=False)
                    play_e = estimate_timelapse_conversion(info, eff_end_real, from_playback=False)
                    if eff_end_real < start_v:
                        frames = 0
                    elif len(times):
                        frames = int(np.searchsorted(times, eff_end_real, side="right") - np.searchsorted(times, start_v, side="left"))
                    else:
                        frames = max(0, int(round((eff_end_real - start_v) * cap_fps)) + 1)
                    conv = tr("Real time {s:.1f}s–{e:.1f}s → ~{play_s_mmss}–{play_e_mmss} video playback (~{frames} frames).").format(
                        s=start_v,
                        e=eff_end_real,
                        play_s_mmss=self._format_mmss(play_s),
                        play_e_mmss=self._format_mmss(play_e),
                        frames=frames,
                    )
                self.trim_info_label.setText(f"{base} {conv}")
            else:
                self.trim_info_label.setText(base)
            self.trim_info_label.setVisible(True)
        elif self.trim_chk.isChecked() and mode == "video_playback":
            self.trim_info_label.setText(tr("Video playback times will be aligned to the LiDAR bag using Δt."))
            self.trim_info_label.setVisible(True)
        else:
            self.trim_info_label.setText("")
            self.trim_info_label.setVisible(False)

    def _secondary_video_for_cut(self):
        """The second lens file when dual-file INSV is on; None lets the cut find a _10_ partner itself."""
        if self.dual_insv_chk.isChecked():
            sec = self.secondary_insv_input.text().strip()
            if sec and Path(sec).is_file():
                return sec
        return None

    def _load_cut_dataset_aux_cameras(self, folder: Path):
        """A chunk or trim folder holds the auxiliary cameras cut with it; load them in place of the current ones."""
        from raven_app.dataset_trim import AUX_CONFIG_NAME
        from raven_app.third_camera import load_third_camera_configs
        folder = Path(folder)
        cfg_path = folder / AUX_CONFIG_NAME
        is_cut = (folder / "trim_manifest.json").is_file() or (folder.parent / "chunks_manifest.json").is_file()
        if not (cfg_path.is_file() and is_cut):
            return
        try:
            configs = load_third_camera_configs(cfg_path)
        except Exception as exc:
            InfoBar.warning(title=tr("Auxiliary cameras not loaded"), content=str(exc), parent=self, duration=5000)
            return
        self.third_camera_configs = list(configs)
        self._refresh_aux_sources_ui()
        InfoBar.info(
            title=tr("Auxiliary cameras loaded"),
            content=tr("{n} auxiliary camera(s) cut with this dataset were loaded from {name}.").format(
                n=len(configs), name=AUX_CONFIG_NAME),
            parent=self, duration=5000)

    def _turn_off_trim_for_cut_dataset(self, bag_path):
        """A bag made by Trim/Chunks is already cut; the trim values on screen belong to the source."""
        from raven_app.dataset_trim import cut_dataset_sync
        if not self.trim_chk.isChecked() or cut_dataset_sync(bag_path) is None:
            return
        self.trim_chk.setChecked(False)
        InfoBar.info(
            title=tr("Trim turned off"),
            content=tr("'{name}' was already cut by Trim/Chunks, so it is processed whole.").format(name=Path(bag_path).name),
            parent=self, duration=6000)

    def _confirm_trim_of_cut_dataset(self, bag_path):
        """Cutting a Trim/Chunks output again is allowed, but usually means the old trim values were left on."""
        from raven_app.dataset_trim import cut_dataset_sync
        if not self.trim_chk.isChecked() or cut_dataset_sync(bag_path) is None:
            return True
        answer = QMessageBox.question(
            self, tr("Cut this dataset again?"),
            tr("'{name}' was already cut by Trim/Chunks. 'Trim dataset' is on, so it would be cut again: "
               "start at {start:.1f}s of the cut files. Yes cuts it again; No processes it whole.").format(
                name=Path(bag_path).name, start=float(self.trim_start_spin.value())),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.No:
            self.trim_chk.setChecked(False)
        return True

    def _action_export_trimmed_dataset(self):
        """Export trimmed bag and video directly to disk."""
        bag = self.bag_input.text().strip()
        insv = self.insv_input.text().strip()
        if not bag or not Path(bag).is_file():
            InfoBar.warning(title=tr("Missing LiDAR Bag"), content=tr("Please select a valid ROS bag file first."), parent=self)
            return
        if not insv or not Path(insv).is_file():
            InfoBar.warning(title=tr("Missing 360 Video"), content=tr("Please select a valid INSV/MP4 video first."), parent=self)
            return
        out_dir = QFileDialog.getExistingDirectory(self, tr("Select Directory to Save Trimmed Dataset"))
        if not out_dir:
            return
        trim_start = float(self.trim_start_spin.value()) if self.trim_chk.isChecked() else 0.0
        trim_end = float(self.trim_end_spin.value()) if self.trim_chk.isChecked() else 0.0
        trim_time_base = self.trim_timebase_combo.currentData() or "lidar"
        dt_val = None
        if self.dt_input.text().strip():
            try: dt_val = float(self.dt_input.text().strip())
            except ValueError: pass
        try:
            from raven_app.dataset_trim import trim_dataset_synchronized
            res = trim_dataset_synchronized(
                bag_path=bag, video_path=insv, output_dir=out_dir,
                trim_start_sec=trim_start, trim_end_sec=0.0, end_at_sec=trim_end, dt_sync=dt_val,
                secondary_video_path=self._secondary_video_for_cut(),
                auxiliary_cameras=self._active_aux_camera_configs(),
                trim_time_base=trim_time_base,
            )
            if res.get("video_frames") and res.get("video_playback_duration") is not None:
                msg = tr("Trimmed bag ({b_dur:.1f}s) and timelapse video ({v_dur:.1f}s real / {p_dur:.1f}s playback, {frames} frames) saved to {path}").format(
                    b_dur=res['bag_duration'],
                    v_dur=res['video_duration'],
                    p_dur=res['video_playback_duration'],
                    frames=res['video_frames'],
                    path=out_dir,
                )
            else:
                msg = tr("Trimmed bag ({b_dur:.1f}s) and video ({v_dur:.1f}s) saved to {path}").format(
                    b_dur=res['bag_duration'], v_dur=res['video_duration'], path=out_dir
                )
            InfoBar.success(
                title=tr("Dataset Trimmed Successfully"),
                content=msg,
                parent=self, duration=6000
            )
        except Exception as e:
            InfoBar.error(title=tr("Trimming Failed"), content=str(e), parent=self, duration=6000)

    def _action_open_chunk_dialog(self):
        """Divide dataset into overlapping chunks with temporal interpolation."""
        bag = self.bag_input.text().strip()
        insv = self.insv_input.text().strip()
        if not bag or not Path(bag).is_file() or not insv or not Path(insv).is_file():
            InfoBar.warning(title=tr("Missing Inputs"), content=tr("Please select both a valid ROS bag and video first."), parent=self)
            return
        out_dir = QFileDialog.getExistingDirectory(self, tr("Select Directory to Save Dataset Chunks"))
        if not out_dir:
            return
        trim_start = float(self.trim_start_spin.value()) if self.trim_chk.isChecked() else 0.0
        trim_end = float(self.trim_end_spin.value()) if self.trim_chk.isChecked() else 0.0
        trim_time_base = self.trim_timebase_combo.currentData() or "lidar"
        dt_val = None
        if self.dt_input.text().strip():
            try: dt_val = float(self.dt_input.text().strip())
            except ValueError: pass
        try:
            from raven_app.dataset_trim import split_dataset_into_chunks
            chunks = split_dataset_into_chunks(
                bag_path=bag, video_path=insv, output_dir=out_dir,
                chunk_duration_sec=300.0, overlap_sec=float(self.chunk_overlap_spin.value()),
                num_chunks=int(self.chunk_count_spin.value()),
                trim_start_sec=trim_start, trim_end_sec=0.0, end_at_sec=trim_end, dt_sync=dt_val,
                secondary_video_path=self._secondary_video_for_cut(),
                auxiliary_cameras=self._active_aux_camera_configs(),
                trim_time_base=trim_time_base,
            )
            InfoBar.success(
                title=tr("Chunks Created Successfully"),
                content=tr("Generated {count} synchronized overlapping chunks in {path}").format(
                    count=len(chunks), path=out_dir
                ), parent=self, duration=6000
            )
        except Exception as e:
            InfoBar.error(title=tr("Chunking Failed"), content=str(e), parent=self, duration=6000)

    def _action_export_from_project(self, project_dir=None):
        from PyQt6.QtWidgets import QFileDialog, QDialog, QDialogButtonBox, QScrollArea, QWidget, QVBoxLayout as _V, QHBoxLayout as _H
        from raven_app.lichtfeld_mcap_export import inspect_lichtfeld_mcap_sources
        from raven_app.project import (
            EXPORT_FORMATS, EXPORT_LABELS, PROJECT_FILE, audit_workspace, cleanup_workspace,
            export_from_project, is_project_path,
        )
        from raven_app.project_archive import is_lc360_archive, resolve_deliverables_dir

        target_path: Optional[Path] = None
        if isinstance(project_dir, (str, Path)) and str(project_dir).strip():
            cand = Path(project_dir)
            if cand.exists():
                target_path = cand
        if target_path is None and self.active_project_file is not None and self.active_project_file.is_file():
            target_path = self.active_project_file
        if target_path is None:
            ws = self.active_workspace_dir()
            if ws is not None and is_project_path(ws):
                target_path = ws
        if target_path is None:
            base_hint = self.active_project_file or self.active_workspace_dir()
            start_dir = (
                str(base_hint.parent if base_hint.is_file() else base_hint)
                if base_hint is not None and base_hint.exists()
                else ""
            )
            chosen_file, _ = QFileDialog.getOpenFileName(
                self,
                tr("Select .lc360 Project File"),
                start_dir,
                tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
            )
            if chosen_file:
                target_path = Path(chosen_file)
            else:
                chosen_dir = QFileDialog.getExistingDirectory(
                    self, tr("Project folder (contains project.json)"),
                    start_dir if start_dir and Path(start_dir).is_dir() else "",
                )
                if not chosen_dir:
                    return
                target_path = Path(chosen_dir)

        is_archive = is_lc360_archive(target_path)
        if not is_archive and not (target_path / PROJECT_FILE).is_file():
            InfoBar.error(
                title=tr("Not a project"),
                content=tr("No completed .lc360 project or project.json was found at that location."),
                parent=self, duration=5000,
            )
            return

        artifacts = inspect_project_artifacts(target_path)
        has_colmap_or_poses = bool(
            artifacts.get('has_colmap') or (artifacts.get('has_poses') and artifacts.get('has_frames'))
        )
        openmvs_bin = get_openmvs_bin()
        has_openmvs_dense = bool(openmvs_bin and Path(openmvs_bin).is_file())
        has_openmvs_mesh = bool(has_openmvs_dense and has_programs(openmvs_bin))
        can_build_dense = bool(has_colmap_or_poses and has_openmvs_dense)
        can_build_mesh = bool(has_colmap_or_poses and has_openmvs_mesh)
        try:
            mcap_info = inspect_lichtfeld_mcap_sources(target_path)
        except Exception:
            mcap_info = {'ready': False, 'bag_path': None, 'calib_path': None, 'has_frames_or_insv': False, 'reason': ''}

        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Export from project"))
        dialog.setMinimumWidth(560)
        box = _V(dialog)
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(400)
        inner = QWidget(scroll)
        inner_box = _V(inner)
        checks = {}
        extra_steps: dict[str, Optional[str]] = {}
        availability = {
            'ply': artifacts.get('has_colored_cloud', False),
            'pcd': artifacts.get('has_colored_cloud', False),
            'laz': artifacts.get('has_colored_cloud', False),
            'las': artifacts.get('has_colored_cloud', False),
            'dense_ply': artifacts.get('has_dense_cloud', False),
            'dense_laz': artifacts.get('has_dense_cloud', False),
            'dense_las': artifacts.get('has_dense_cloud', False),
            'dense_pcd': artifacts.get('has_dense_cloud', False),
            'textured_mesh': artifacts.get('has_textured_mesh', False),
            'colmap': has_colmap_or_poses,
            'lichtfeld': has_colmap_or_poses,
            'lichtfeld_mcap': True,
            'realityscan': has_colmap_or_poses,
            'metashape': has_colmap_or_poses,
            'trajectory': artifacts.get('has_trajectory', False),
            'georef': artifacts.get('has_colored_cloud', False),
            'gps': True,
        }
        for fmt in EXPORT_FORMATS:
            if fmt in ('lc360', 'lc360_archive'):
                continue
            already_ready = bool(availability.get(fmt, True))
            extra_kind: Optional[str] = None
            if not already_ready:
                if fmt in ('dense_ply', 'dense_laz', 'dense_las', 'dense_pcd') and can_build_dense:
                    extra_kind = 'dense'
                elif fmt == 'textured_mesh' and can_build_mesh:
                    extra_kind = 'mesh' if artifacts.get('has_dense_cloud', False) else 'dense+mesh'

            extra_steps[fmt] = extra_kind
            base_label = tr(EXPORT_LABELS[fmt])
            if extra_kind == 'dense':
                label = f"{base_label}  ({tr('extra step: OpenMVS dense')})"
            elif extra_kind == 'mesh':
                label = f"{base_label}  ({tr('extra step: OpenMVS mesh')})"
            elif extra_kind == 'dense+mesh':
                label = f"{base_label}  ({tr('extra step: OpenMVS dense + mesh')})"
            else:
                label = base_label

            cb = CheckBox(label)
            if extra_kind is not None:
                cb.setToolTip(
                    tr("Not yet built in this project. Selecting it will run only the required OpenMVS step automatically (reusing SLAM, poses, and images) before exporting.")
                )
            elif not already_ready:
                cb.setEnabled(False)
                if fmt in ('dense_ply', 'dense_laz', 'dense_las', 'dense_pcd', 'textured_mesh') and not has_openmvs_dense:
                    cb.setToolTip(tr("OpenMVS (fisheye build) was not found. Set its folder in Settings > External Tools to build dense clouds or meshes."))
                elif fmt in ('dense_ply', 'dense_laz', 'dense_las', 'dense_pcd', 'textured_mesh') and not has_colmap_or_poses:
                    cb.setToolTip(tr("Camera poses and frames are required before OpenMVS dense or mesh generation can run."))
                else:
                    cb.setToolTip(tr("Not yet generated in this project."))
            checks[fmt] = cb
            inner_box.addWidget(cb)
        inner_box.addStretch(1)
        scroll.setWidget(inner)
        box.addWidget(scroll)

        build_opts_box = QWidget(dialog)
        build_opts_layout = _V(build_opts_box)
        build_opts_layout.setContentsMargins(4, 6, 4, 2)
        build_opts_layout.setSpacing(6)

        qual_row = _H()
        qual_lbl = BodyLabel(tr("OpenMVS quality:"))
        qual_combo = ComboBox(build_opts_box)
        for q_label, q_val in DENSE_QUALITY_CHOICES:
            qual_combo.addItem(tr(q_label), userData=q_val)
        qual_combo.setCurrentIndex(self.dense_quality_combo.currentIndex())
        qual_row.addWidget(qual_lbl)
        qual_row.addWidget(qual_combo)
        qual_row.addStretch(1)
        build_opts_layout.addLayout(qual_row)

        mesh_row_widget = QWidget(build_opts_box)
        mesh_row = _H(mesh_row_widget)
        mesh_row.setContentsMargins(0, 0, 0, 0)
        mesh_fmt_lbl = BodyLabel(tr("Mesh format:"))
        mesh_fmt_combo = ComboBox(mesh_row_widget)
        mesh_fmt_combo.addItem("GLB", userData="glb")
        mesh_fmt_combo.addItem("OBJ", userData="obj")
        chk_opt_glb = CheckBox(tr("Optimize GLB (Web/Draco)"))
        chk_opt_glb.setChecked(self.chk_dense_mesh_opt.isChecked())
        mesh_row.addWidget(mesh_fmt_lbl)
        mesh_row.addWidget(mesh_fmt_combo)
        mesh_row.addWidget(chk_opt_glb)
        mesh_row.addStretch(1)
        build_opts_layout.addWidget(mesh_row_widget)

        extra_notice_lbl = CaptionLabel("")
        extra_notice_lbl.setWordWrap(True)
        extra_notice_lbl.setStyleSheet("color: #fbbf24;")
        build_opts_layout.addWidget(extra_notice_lbl)
        build_opts_box.setVisible(False)
        box.addWidget(build_opts_box)

        lichtfeld_opts_box = QWidget(dialog)
        lichtfeld_opts_layout = _V(lichtfeld_opts_box)
        lichtfeld_opts_layout.setContentsMargins(4, 4, 4, 2)
        lichtfeld_opts_layout.setSpacing(6)
        lf_pts_row = _H()
        lf_pts_lbl = BodyLabel(tr("Max LiDAR surfels (LichtFeld):"))
        lf_pts_combo = ComboBox(lichtfeld_opts_box)
        for lp_label, lp_val in (
            ("2,000,000 (Recommended)", 2_000_000),
            ("3,500,000 (Large scene)", 3_500_000),
            ("1,000,000 (Low VRAM)", 1_000_000),
            ("Unlimited", 0),
        ):
            lf_pts_combo.addItem(tr(lp_label), userData=lp_val)
        lf_pts_row.addWidget(lf_pts_lbl)
        lf_pts_row.addWidget(lf_pts_combo)
        lf_pts_row.addStretch(1)
        lichtfeld_opts_layout.addLayout(lf_pts_row)
        lichtfeld_opts_box.setVisible(False)
        box.addWidget(lichtfeld_opts_box)

        mcap_opts_box = QWidget(dialog)
        mcap_opts_layout = _V(mcap_opts_box)
        mcap_opts_layout.setContentsMargins(4, 4, 4, 2)
        mcap_opts_layout.setSpacing(6)

        mcap_bag_row = _H()
        mcap_bag_lbl = BodyLabel(tr("LiDAR .bag:"))
        mcap_bag_input = LineEdit(mcap_opts_box)
        mcap_bag_input.setPlaceholderText(tr("Auto-detected or select .bag..."))
        if mcap_info.get('bag_path'):
            mcap_bag_input.setText(str(mcap_info['bag_path']))
        mcap_bag_btn = PushButton(tr("Browse"), mcap_opts_box)

        def _browse_mcap_bag():
            bag_start = mcap_bag_input.text().strip() or str(target_path.parent if is_archive else target_path)
            picked, _ = QFileDialog.getOpenFileName(
                dialog, tr("Select LiDAR ROS Bag (.bag)"), bag_start, tr("ROS Bag (*.bag);;All files (*.*)")
            )
            if picked:
                mcap_bag_input.setText(picked)

        mcap_bag_btn.clicked.connect(_browse_mcap_bag)
        mcap_bag_row.addWidget(mcap_bag_lbl)
        mcap_bag_row.addWidget(mcap_bag_input, 1)
        mcap_bag_row.addWidget(mcap_bag_btn)
        mcap_opts_layout.addLayout(mcap_bag_row)

        mcap_cfg_row = _H()
        mcap_fps_lbl = BodyLabel(tr("Frames:"))
        mcap_fps_combo = ComboBox(mcap_opts_box)
        for fps_label, fps_val in (
            ("Reuse extracted frames (default)", None),
            ("1.0 fps (from INSV)", 1.0),
            ("2.0 fps (from INSV)", 2.0),
            ("3.0 fps (from INSV)", 3.0),
        ):
            mcap_fps_combo.addItem(tr(fps_label), userData=fps_val)
        mcap_rot_lbl = BodyLabel(tr("Orientation:"))
        mcap_rot_combo = ComboBox(mcap_opts_box)
        for rot_label, rot_val in (
            ("Auto (from IMU gravity)", "auto"),
            ("Always rotate 180°", "always"),
            ("Never rotate", "never"),
        ):
            mcap_rot_combo.addItem(tr(rot_label), userData=rot_val)
        mcap_cfg_row.addWidget(mcap_fps_lbl)
        mcap_cfg_row.addWidget(mcap_fps_combo)
        mcap_cfg_row.addWidget(mcap_rot_lbl)
        mcap_cfg_row.addWidget(mcap_rot_combo)
        mcap_opts_layout.addLayout(mcap_cfg_row)

        mcap_warn_lbl = CaptionLabel("")
        mcap_warn_lbl.setWordWrap(True)
        mcap_warn_lbl.setStyleSheet("color: #fbbf24;")
        mcap_opts_layout.addWidget(mcap_warn_lbl)
        mcap_opts_box.setVisible(False)
        box.addWidget(mcap_opts_box)

        cache_bytes = 0 if is_archive else audit_workspace(target_path)['totals_bytes']['caches']
        chk_clean = CheckBox(
            tr("Also prune intermediate caches after export (frees {mb:.1f} MB)").format(mb=cache_bytes / 1e6)
        )
        chk_clean.setEnabled(cache_bytes > 0)
        chk_clean.setVisible(not is_archive)
        box.addWidget(chk_clean)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)

        def _update_export_dialog_state(*_args):
            checked_extra = {
                extra_steps[f] for f, cb in checks.items()
                if cb.isChecked() and extra_steps.get(f) is not None
            }
            need_mesh_build = bool(checks['textured_mesh'].isChecked() and extra_steps.get('textured_mesh') is not None)
            build_opts_box.setVisible(bool(checked_extra))
            mesh_row_widget.setVisible(need_mesh_build)
            chk_opt_glb.setEnabled(need_mesh_build and str(mesh_fmt_combo.currentData()) == "glb")
            if 'dense+mesh' in checked_extra or ('dense' in checked_extra and 'mesh' in checked_extra):
                extra_notice_lbl.setText(
                    tr("Extra step required: OpenMVS will build the dense cloud and textured mesh (reusing existing SLAM, poses, and images) before exporting.")
                )
            elif 'mesh' in checked_extra:
                extra_notice_lbl.setText(
                    tr("Extra step required: OpenMVS will build the textured mesh from your cached dense cloud (no dense re-run) before exporting.")
                )
            elif 'dense' in checked_extra:
                extra_notice_lbl.setText(
                    tr("Extra step required: OpenMVS will build the dense cloud (reusing existing SLAM, poses, and images) before exporting.")
                )
            else:
                extra_notice_lbl.setText("")

            lf_checked = bool('lichtfeld' in checks and checks['lichtfeld'].isChecked())
            lichtfeld_opts_box.setVisible(lf_checked)
            mcap_checked = bool('lichtfeld_mcap' in checks and checks['lichtfeld_mcap'].isChecked())
            mcap_opts_box.setVisible(mcap_checked)
            bag_text = mcap_bag_input.text().strip()
            bag_missing = mcap_checked and (not bag_text or not Path(bag_text).is_file())
            if mcap_checked and bag_missing:
                mcap_warn_lbl.setText(tr("Select an existing LiDAR .bag file to export the .MCAP package."))
            elif mcap_checked and not mcap_info.get('calib_path'):
                mcap_warn_lbl.setText(tr("Warning: rig calibration JSON was not detected; export may require calibration."))
            else:
                mcap_warn_lbl.setText("")
            mcap_warn_lbl.setVisible(bool(mcap_warn_lbl.text()))

            if ok_btn is not None:
                ok_btn.setText(tr("Build & Export") if checked_extra else tr("Export"))
                ok_btn.setEnabled(not bag_missing)

        for cb in checks.values():
            cb.stateChanged.connect(_update_export_dialog_state)
        mesh_fmt_combo.currentIndexChanged.connect(_update_export_dialog_state)
        mcap_bag_input.textChanged.connect(_update_export_dialog_state)
        _update_export_dialog_state()

        if not dialog.exec():
            return
        chosen = [f for f, c in checks.items() if c.isChecked()]
        do_clean = chk_clean.isChecked() and not is_archive
        if not chosen and not do_clean:
            return

        needs_build = any(extra_steps.get(f) is not None for f in chosen)
        needs_async_export = needs_build or any(f in ('lichtfeld', 'lichtfeld_mcap') for f in chosen)
        chosen_quality = str(qual_combo.currentData() or "balanced")
        chosen_mesh_fmt = str(mesh_fmt_combo.currentData() or "glb")
        chosen_opt_glb = bool(chk_opt_glb.isChecked() and chosen_mesh_fmt == "glb")
        chosen_lf_max_pts = int(lf_pts_combo.currentData() if lf_pts_combo.currentData() is not None else 2_000_000)
        chosen_mcap_bag = mcap_bag_input.text().strip()
        chosen_mcap_fps = mcap_fps_combo.currentData()
        chosen_mcap_rot = str(mcap_rot_combo.currentData() or "auto")

        errors, written = [], 0
        dest = ""
        if chosen:
            if is_archive:
                if self.active_project_file is not None and target_path.resolve() == self.active_project_file and self.deliverables_dir_input.text().strip():
                    default_export_dest = self.deliverables_dir_input.text().strip()
                else:
                    default_export_dest = str(resolve_deliverables_dir(target_path))
            else:
                default_export_dest = str(target_path / 'exports')
            dest = QFileDialog.getExistingDirectory(self, tr("Destination folder"), default_export_dest)
            if not dest:
                return

        if needs_async_export:
            if self.runner.is_busy:
                InfoBar.warning(
                    title=tr("Workflow busy"),
                    content=tr("Wait for the active job to finish before starting an on-demand build & export."),
                    parent=self, duration=5000,
                )
                return
            args = [
                "export",
                "--project", str(target_path),
                "--formats", *chosen,
                "--dest", str(dest),
            ]
            if needs_build:
                args.extend([
                    "--build-missing",
                    "--dense-quality", chosen_quality,
                    "--mesh-format", chosen_mesh_fmt,
                ])
                if chosen_opt_glb:
                    args.append("--optimize-glb")
            if 'lichtfeld' in chosen:
                args.extend(["--lichtfeld-max-points", str(chosen_lf_max_pts)])
            if 'lichtfeld_mcap' in chosen:
                if chosen_mcap_bag:
                    args.extend(["--mcap-bag", chosen_mcap_bag])
                if chosen_mcap_fps is not None:
                    args.extend(["--mcap-fps", str(chosen_mcap_fps)])
                args.extend(["--mcap-rotate-180", chosen_mcap_rot])
            if do_clean:
                args.append("--clean-caches")

            self._pending_export_job = {
                "dest": str(dest),
                "formats": list(chosen),
                "target": str(target_path),
            }
            self._dynamic_stages = []
            self._rebuild_dynamic_step_rows([])
            self.overall_progress_bar.setValue(0)
            self.overall_progress_label.setText(tr("Overall progress: 0%"))
            self.eta_label.setText(tr("Building & exporting...") if needs_build else tr("Exporting LichtFeld Studio package..."))
            self.log_console.clear()
            log_path = make_run_log_path(str(dest), f"{target_path.stem}_export")
            initial_msg = (
                f">>> Building & Exporting Deliverables: {' '.join(args)}"
                if needs_build
                else f">>> Exporting LichtFeld Studio Package: {' '.join(args)}"
            )
            if self.runner.start_job(
                args,
                log_path=log_path,
                initial_log=initial_msg,
            ):
                self._current_log_path = log_path
                InfoBar.info(
                    title=tr("Building & Exporting") if needs_build else tr("Exporting LichtFeld Studio"),
                    content=(
                        tr("Running only the required extra OpenMVS step(s); existing stages are reused.")
                        if needs_build
                        else tr("Packaging LichtFeld Studio output(s) in background. See progress in console.")
                    ),
                    orient=Qt.Orientation.Horizontal,
                    position=InfoBarPosition.TOP,
                    duration=5000,
                    parent=self,
                )
            else:
                self._pending_export_job = None
            return

        if chosen:
            groups: list[list[str]] = []
            for group_keys in (('ply', 'pcd', 'laz', 'las'), ('dense_ply', 'dense_laz', 'dense_las', 'dense_pcd')):
                batch = [f for f in chosen if f in group_keys]
                if batch:
                    groups.append(batch)
            grouped = {f for g in groups for f in g}
            for fmt in chosen:
                if fmt not in grouped:
                    groups.append([fmt])
            for batch in groups:
                try:
                    written += sum(len(v) for v in export_from_project(target_path, batch, dest).values())
                except Exception as exc:
                    errors.append(f"{', '.join(batch)}: {exc}")
        reclaimed_mb = 0.0
        if do_clean:
            try:
                reclaimed_mb = cleanup_workspace(target_path)['reclaimed_bytes'] / 1e6
            except Exception as exc:
                errors.append(f"clean: {exc}")
        if errors:
            InfoBar.warning(title=tr("Some exports failed"), content="\n".join(errors), parent=self, duration=10000)
        elif chosen and do_clean:
            InfoBar.success(title=tr("Export finished"),
                            content=f"{written} " + tr("file(s) in") + f" {dest} · {reclaimed_mb:.1f} MB freed",
                            parent=self, duration=6000)
        elif do_clean:
            InfoBar.success(title=tr("Workspace cleaned"),
                            content=tr("Freed {mb:.1f} MB of intermediate caches.").format(mb=reclaimed_mb),
                            parent=self, duration=6000)
        else:
            InfoBar.success(title=tr("Export finished"), content=f"{written} " + tr("file(s) in") + f" {dest}",
                            parent=self, duration=6000)

    def _action_open_photogrammetry(self, program):
        from PyQt6.QtWidgets import QFileDialog
        from raven_app.photogrammetry_export import PROGRAMS, find_program
        if self._photogrammetry_runner.is_busy:
            return
        ws = self.active_workspace_dir()
        default = ws / 'colmap_3dgs' if ws is not None else None
        folder = QFileDialog.getExistingDirectory(self, tr("3DGS dataset folder (colmap_3dgs)"),
                                                  str(default) if default and default.is_dir() else "")
        if not folder:
            return
        if not (Path(folder) / 'sparse' / '0' / 'images.txt').is_file():
            InfoBar.error(title=tr("Not a 3DGS dataset"), content=tr("sparse/0/images.txt was not found in that folder."),
                          parent=self, duration=5000)
            return
        installed = find_program(program, str(load_config().get(f'{program}_path', '') or '')) is not None
        args = ['photogrammetry-export', '--program', program, '--colmap', folder] + (['--open'] if installed else [])
        self._photogrammetry_job = (PROGRAMS[program], Path(folder) / program, installed)
        if self._photogrammetry_runner.start_job(args, log_path=make_run_log_path(folder, f'{program}_export')):
            for button in self._photogrammetry_buttons.values():
                button.setEnabled(False)
            InfoBar.info(title=tr("Exporting for {program}", program=PROGRAMS[program]),
                         content=tr("The photos are being prepared; this takes a few minutes."), parent=self, duration=6000)

    def _on_photogrammetry_finished(self, code: int):
        for button in self._photogrammetry_buttons.values():
            button.setEnabled(True)
        name, folder, installed = self._photogrammetry_job
        if code:
            InfoBar.error(title=tr("Export for {program} failed", program=name),
                          content=f"{tr('Log:')} {self._photogrammetry_runner.log_path}", parent=self, duration=10000)
        else:
            text = tr("Files in {folder}", folder=str(folder))
            if not installed:
                text += "\n" + tr("{program} was not found on this computer, so nothing was opened.", program=name)
            InfoBar.success(title=tr("Export finished"), content=text, parent=self, duration=8000)

    def _toggle_gps_formats(self, state=None):
        enabled = self.process_gps_chk.isChecked()
        for checkbox in (self.chk_gps_geojson, self.chk_gps_gpx, self.chk_gps_csv,
                         self.chk_geo_laz, self.chk_geo_las, self.chk_geo_ply,
                         self.chk_geo_pcd, self.chk_geo_geojson):
            checkbox.setEnabled(enabled)

    def _browse_bag(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select ROS Bag (.bag)", "", "ROS Bag files (*.bag);;All files (*.*)"
        )
        if path:
            p = Path(path)
            detected = detect_bag_topics([path])
            if not detected.get('has_lidar'):
                cand_lidar = find_adjacent_lidar_bag(p)
                if cand_lidar and cand_lidar.is_file():
                    self.bag_input.setText(str(cand_lidar))
                    self._auto_detect_bag(str(cand_lidar))
                    self.image_bag_input.setText(str(p))
                    InfoBar.info(
                        title=tr("Auto-Assigned LiDAR & Image Bags"),
                        content=tr("'{img}' contains camera images. Automatically assigned '{lidar}' as LiDAR Bag and '{img}' as Front Camera Bag.").format(
                            img=p.name, lidar=cand_lidar.name
                        ),
                        orient=Qt.Orientation.Horizontal,
                        position=InfoBarPosition.TOP,
                        duration=6000,
                        parent=self
                    )
                    self._assign_default_project_for_bag(cand_lidar)
                    return
                else:
                    InfoBar.warning(
                        title=tr("No LiDAR Points in Bag"),
                        content=tr("The selected bag '{name}' does not contain LiDAR point cloud topics.").format(name=p.name),
                        orient=Qt.Orientation.Horizontal,
                        position=InfoBarPosition.TOP,
                        duration=5000,
                        parent=self
                    )

            self.bag_input.setText(path)
            self._auto_detect_bag(path)
            self._load_cut_dataset_aux_cameras(p.parent)
            self._turn_off_trim_for_cut_dataset(p)
            cand = find_adjacent_image_bag(p)
            if cand and cand.is_file() and not self.image_bag_input.text().strip():
                self.image_bag_input.setText(str(cand))
            if is_raven_max_capture(p) and not self.insv_input.text().strip():
                # Its two built-in cameras are the photo source, with their own masks and mount.
                for i in range(self.rig_profile_combo.count()):
                    if Path(str(self.rig_profile_combo.itemData(i) or '')).stem == 'raven_max':
                        self.rig_profile_combo.setCurrentIndex(i)
                        break
                if self.image_bag_input.text().strip():
                    self.use_bag_images_chk.setChecked(True)
            if not self.gps_file_input.text().strip():
                from raven_app.scanner_gps import find_adjacent_gps_file
                gps_cand = find_adjacent_gps_file(p)
                if gps_cand:
                    self.gps_file_input.setText(str(gps_cand))
                    self.process_gps_chk.setChecked(True)   # a scanner GPS file turns georeferencing on
            # Auto-suggest a single-file .lc360 project beside the bag if no destination is set yet
            self._assign_default_project_for_bag(p)

    def _assign_default_project_for_bag(self, bag_path: Path):
        if self.active_project_file is not None or self.active_workspace_dir() is not None:
            return
        from raven_app.project_archive import workspace_dir_for_archive
        stem = bag_path.stem
        if stem.upper().startswith("LIDAR_") and len(stem) > 6:
            stem = stem[6:]
        proj_file = (bag_path.parent / f"{stem}.lc360").resolve()
        if proj_file.is_dir():
            work_dir = proj_file
            self.set_project_destination(workspace_dir=work_dir, project_file=None)
            win = self.window()
            if hasattr(win, "current_project_file") and win.current_project_file is None:
                win.current_project_dir = work_dir
                if hasattr(win, "_update_window_title"):
                    win._update_window_title()
        else:
            work_dir = workspace_dir_for_archive(proj_file)
            self.set_project_destination(workspace_dir=work_dir, project_file=proj_file)
            win = self.window()
            if hasattr(win, "current_project_file") and win.current_project_file is None:
                win.current_project_file = proj_file
                win.current_project_dir = work_dir
                if hasattr(win, "_update_window_title"):
                    win._update_window_title()
        self._refresh_seed_point_estimate()
        self._refresh_execution_plan_preview()

    def _on_image_bag_changed(self, text: str):
        from pathlib import Path
        p = Path(text.strip())
        if p.is_file():
            from raven_app.bag_io import discover_bag_image_topics
            topics = discover_bag_image_topics(p)
            if topics:
                summary = ", ".join(f"{t['topic']} ({t['msgcount']} frames)" for t in topics)
                self.bag_camera_info_label.setText(tr(f"Detected {len(topics)} image topic(s): {summary}"))
            else:
                self.bag_camera_info_label.setText(tr("No image topics found in this bag."))
        else:
            self.bag_camera_info_label.setText("")
        self.bag_camera_info_label.setVisible(bool(self.bag_camera_info_label.text()))

    def _browse_image_bag(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Select Front Camera Bag (.bag)"), "", tr("ROS Bag files (*.bag);;All files (*.*)")
        )
        if path:
            self.image_bag_input.setText(path)
            self._on_image_bag_changed(path)

    def _browse_gps_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Select GPS / RTK file"), "",
            tr("GPS / RTK (*.bag *.bin *.nmea *.txt *.log);;All files (*.*)"))
        if path:
            self.gps_file_input.setText(path)
            self.process_gps_chk.setChecked(True)

    def _browse_insv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Select 360° Video (.insv / .mp4)"), "", tr("360° Video (*.insv *.mp4);;All files (*.*)")
        )
        if path:
            self.insv_input.setText(path)

    def _browse_secondary_insv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Select Secondary 360 Video (Rear Lens)"), "",
            tr("360° Video (*.insv *.mp4);;All files (*.*)")
        )
        if path:
            self.secondary_insv_input.setText(path)

    def _on_dual_insv_toggled(self, state):
        is_checked = bool(state)
        self.secondary_insv_container.setVisible(is_checked)
        if not is_checked:
            self.secondary_insv_info_label.setText("")
        else:
            # If primary already has a path, trigger check
            self._on_insv_changed(self.insv_input.text())

    def _on_insv_changed(self, text):
        from raven_app.video import find_partner_insv
        p_str = text.strip()
        if not p_str:
            self.secondary_insv_info_label.setText("")
            self._refresh_timelapse_info("")
            return
        p = Path(p_str)
        if not p.is_file():
            self._refresh_timelapse_info("")
            return
        name = p.name
        if '_00_' in name or '_10_' in name:
            c0, c1 = find_partner_insv(p)
            if c0 and c1:
                # Both exist: auto-enable dual_insv and populate fields
                if not self.dual_insv_chk.isChecked():
                    self.dual_insv_chk.setChecked(True)
                # Ensure c0 is in insv_input and c1 is in secondary_insv_input
                if str(c0) != p_str:
                    self.insv_input.blockSignals(True)
                    self.insv_input.setText(str(c0))
                    self.insv_input.blockSignals(False)
                if self.secondary_insv_input.text().strip() != str(c1):
                    self.secondary_insv_input.setText(str(c1))
                self.secondary_insv_info_label.setText(
                    tr(f"[+] Auto-paired Dual-File INSV: cam0 ({c0.name}) + cam1 ({c1.name})")
                )
            else:
                # One lens file detected but partner not found in folder (Decision 1A)
                if not self.dual_insv_chk.isChecked():
                    self.dual_insv_chk.setChecked(True)
                missing = name.replace('_00_', '_10_') if '_00_' in name else name.replace('_10_', '_00_')
                self.secondary_insv_info_label.setText(
                    tr(f"[!] Warning: Partner lens file '{missing}' not found in folder. Please browse manually.")
                )
        self._refresh_timelapse_info(self.insv_input.text().strip())

    def _on_secondary_insv_changed(self, text):
        sec_str = text.strip()
        if sec_str and Path(sec_str).is_file():
            prim_str = self.insv_input.text().strip()
            if prim_str and Path(prim_str).is_file():
                self.secondary_insv_info_label.setText(
                    tr(f"[+] Dual-File INSV configured: {Path(prim_str).name} + {Path(sec_str).name}")
                )

    def _open_add_source_dialog(self):
        from raven_app.views.add_source_dialog import AddSourceDialog
        from raven_app.third_camera import ThirdCameraConfig
        camera_name = self._next_aux_camera_name()
        dialog = AddSourceDialog(
            parent=self,
            config=ThirdCameraConfig(camera_name=camera_name),
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            config = dialog.get_config()
            if not config.source_path:
                return
            config.camera_name = camera_name
            self.third_camera_configs.append(config)
            self._refresh_aux_sources_ui()

    def _edit_aux_source(self, index):
        from raven_app.views.add_source_dialog import AddSourceDialog
        if not 0 <= index < len(self.third_camera_configs):
            return
        current = self.third_camera_configs[index]
        dialog = AddSourceDialog(parent=self, config=current)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            config = dialog.get_config()
            config.camera_name = current.camera_name
            self.third_camera_configs[index] = config
            self._refresh_aux_sources_ui()

    def _remove_aux_source(self, index):
        if 0 <= index < len(self.third_camera_configs):
            del self.third_camera_configs[index]
            self._refresh_aux_sources_ui()

    def _next_aux_camera_name(self):
        used = {str(config.camera_name).casefold() for config in self.third_camera_configs}
        while f"cam{self._next_aux_camera_index}".casefold() in used:
            self._next_aux_camera_index += 1
        name = f"cam{self._next_aux_camera_index}"
        self._next_aux_camera_index += 1
        return name

    def _refresh_aux_sources_ui(self):
        while self.aux_sources_layout.count():
            item = self.aux_sources_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

        if not self.third_camera_configs:
            self.aux_input.clear()
            self.aux_input.setPlaceholderText(tr("No auxiliary cameras configured."))
            self.btn_clear_source.setEnabled(False)
            empty = CaptionLabel(tr("Add one or more image or video sources to include additional camera views."))
            empty.setWordWrap(True)
            self.aux_sources_layout.addWidget(empty)
            return

        self.aux_input.setText(
            tr("{n} auxiliary camera(s) configured").format(n=len(self.third_camera_configs))
        )
        self.btn_clear_source.setEnabled(True)
        for index, config in enumerate(self.third_camera_configs):
            row = QWidget(self.aux_sources_widget)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            source_name = Path(config.source_path).name if config.source_path else tr("No source selected")
            details = BodyLabel(
                f"{config.camera_name}: {source_name} ({config.camera_model}, {config.fps:g} fps)"
            )
            details.setToolTip(str(config.source_path))
            row_layout.addWidget(details, 1)
            edit = PushButton(tr("Configure"))
            edit.clicked.connect(lambda _checked=False, row_index=index: self._edit_aux_source(row_index))
            row_layout.addWidget(edit)
            remove = PushButton(tr("Remove"), icon=FluentIcon.DELETE)
            remove.clicked.connect(lambda _checked=False, row_index=index: self._remove_aux_source(row_index))
            row_layout.addWidget(remove)
            self.aux_sources_layout.addWidget(row)

    def _clear_aux_source(self):
        self.third_camera_configs.clear()
        self._refresh_aux_sources_ui()

    def _active_aux_camera_configs(self):
        return [config for config in self.third_camera_configs
                if config.enabled and str(config.source_path).strip()]

    def _configured_aux_camera_names(self):
        return [config.camera_name for config in self.third_camera_configs
                if str(config.source_path).strip()]

    def _save_aux_camera_bundle(self, path):
        cameras = [config.to_dict() for config in self._active_aux_camera_configs()]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps({"cameras": cameras}, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _browse_photometric_params(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Select photometric parameter JSON"), "", "JSON files (*.json);;All files (*.*)"
        )
        if path:
            self.photometric_params_input.setText(path)

    def showEvent(self, event):
        super().showEvent(event)
        self._populate_rig_profiles()

    def _populate_rig_profiles(self, select_path=None):
        """Fill the hardware rig profile selector; the default profile comes first."""
        from raven_app.profile_manager import list_available_profiles
        prev_selected = select_path or self.rig_profile_combo.currentData()
        self.rig_profile_combo.blockSignals(True)
        self.rig_profile_combo.clear()
        profiles = list_available_profiles()
        idx_to_select = 0
        for i, profile in enumerate(profiles):
            label = profile['name'] + (f" ({tr('default')})" if profile.get('is_default') else '')
            self.rig_profile_combo.addItem(label, userData=profile['path'])
            if prev_selected and Path(profile['path']) == Path(prev_selected):
                idx_to_select = i
        if self.rig_profile_combo.count() > 0:
            self.rig_profile_combo.setCurrentIndex(idx_to_select)
        self.rig_profile_combo.blockSignals(False)

    def _on_new_rig(self):
        """Open the New Rig Wizard directly from the workflow view."""
        from raven_app.views.calibration_view import NewRigDialog
        from raven_app.rig_profile import save_profile, user_profiles_dir
        dialog = NewRigDialog(self.window())
        if not dialog.exec():
            return
        try:
            profile = dialog.build()
            path = save_profile(profile, user_profiles_dir() / f'{profile.profile_id}.json')
            self._populate_rig_profiles(select_path=path)
            InfoBar.success(
                title=tr("Profile created"),
                content=tr("Rig profile '{name}' was created and selected.", name=profile.name),
                parent=self,
                position=InfoBarPosition.TOP,
                duration=4000
            )
        except Exception as exc:
            InfoBar.error(
                title=tr("Error creating profile"),
                content=str(exc),
                parent=self,
                position=InfoBarPosition.TOP,
                duration=6000
            )

    def _on_manage_rigs(self):
        """Navigate to the Rig Profiles view (CalibrationView)."""
        main_win = self.window()
        if hasattr(main_win, 'calib_view') and hasattr(main_win, 'switchTo'):
            main_win.switchTo(main_win.calib_view)

    def _update_rig_tooltips(self):
        self.rig_profile_combo.setToolTip(tr(
            "Hardware profile of your scanner + camera mount. It is the starting point of the "
            "per-capture refinement and the reference that rejects implausible calibrations."))
        self.rig_refine_combo.setToolTip(tr(
            "Photometric: refines the time offset and the mount by multi-view colour consistency; "
            "kept only if it improves held-out frames. Time offset only: faster. Off: use the profile as is."))
        self.time_window_spin.setToolTip(tr(
            "Each LiDAR point is coloured only from frames taken within this many seconds of its "
            "scan, so cars or people that moved between passes do not leave ghost colours. 0 disables."))
        if hasattr(self, 'remove_dynamic_chk'):
            self.remove_dynamic_chk.setToolTip(tr(
                "Deletes what moved during the capture before colorization: spots that other scans saw "
                "through are carved out. With person masks, people standing still are also removed where "
                "most views mask them. All exported clouds and the 3DGS seed come out clean."))

    def _rig_args(self):
        args = ["--rig-refine", str(self.rig_refine_combo.currentData()),
                "--time-window", f"{float(self.time_window_spin.value()):g}"]
        if self.remove_dynamic_chk.isChecked():
            args.append("--remove-dynamic")
        profile = self.rig_profile_combo.currentData()
        if profile:
            args.extend(["--profile", str(profile)])
        return args

    def _update_photometric_controls(self, *_):
        enabled = self.photometric_combo.currentData() != "off"
        self.photometric_params_caption.setEnabled(enabled)
        self.photometric_params_input.setEnabled(enabled)
        self.photometric_params_btn.setEnabled(enabled)

    def _download_rf_detr(self):
        if self.runner.is_busy:
            InfoBar.warning(title=tr('Processing is active'), content=tr('Wait for the current task to finish before downloading RF-DETR resources.'), parent=self)
            return
        backend = self.mask_backend_combo.currentData()
        if resources_ready(backend):
            label = tr('Vulkan') if backend == 'vulkan' else tr('TensorRT')
            InfoBar.success(title=tr('RF-DETR is ready'), content=tr('The model and {backend} mask resources are verified.').format(backend=label), parent=self)
            return
        if resource_status(backend) == 'executor-missing':
            InfoBar.error(title=tr('Mask backend unavailable'), content=tr('This build has no executor for the selected mask backend. Choose the other backend, or install a release that bundles it.'), parent=self)
            return
        if backend == 'vulkan':
            prompt = tr('Verify or download the 139 MB RF-DETR model and prepare its Vulkan cache (~130 MB). This uses Vulkan and does not download TensorRT. Resources stay outside the portable app.')
        else:
            prompt = tr('Verify or download the 139 MB RF-DETR model. If needed, download about 1.3 GB of NVIDIA TensorRT runtime; extraction may need up to 3 GB of temporary disk space. Resources stay outside the portable app.')
        answer = QMessageBox.question(
            self, tr('Prepare RF-DETR masks'), prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        downloader = MaskResourceDownload(backend, self)
        self._mask_downloader = downloader
        downloader.progress.connect(self._on_mask_download_progress)
        downloader.completed.connect(self._on_mask_download_completed)
        self.mask_model_btn.setEnabled(False)
        self.mask_backend_combo.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.mask_model_btn.setText(tr('Preparing RF-DETR...'))
        self.mask_model_btn.setIcon(FluentIcon.SYNC)
        if not downloader.start():
            self._on_mask_download_completed(2, tr('Could not start the resource downloader.'))

    def _update_mask_backend_tooltip(self, *_args):
        if self.mask_backend_combo.currentData() == 'vulkan':
            text = tr('Use Vulkan for person-mask inference; no TensorRT runtime is required. Point-cloud colorization has a separate setting.')
        else:
            text = tr('Use NVIDIA TensorRT for person-mask inference; its optional runtime is downloaded separately. Point-cloud colorization has a separate setting.')
        self.mask_backend_combo.setToolTip(text)

    def _on_mask_download_progress(self, resource, percent):
        title = {
            'model': tr('RF-DETR model'),
            'runtime': tr('TensorRT runtime'),
            'install': tr('Installing TensorRT'),
            'vulkan': tr('Preparing Vulkan model'),
        }.get(resource, tr('Preparing RF-DETR'))
        self.mask_model_btn.setText(f'{title}: {percent}%' if percent else f'{title}...')

    def _on_mask_download_completed(self, code, output):
        downloader, self._mask_downloader = self._mask_downloader, None
        self.mask_model_btn.setEnabled(True)
        self.mask_backend_combo.setEnabled(True)
        self.btn_run.setEnabled(True)
        if downloader is not None:
            downloader.deleteLater()
        self._refresh_mask_resource_state()
        backend = self.mask_backend_combo.currentData()
        if code == 0 and resources_ready(backend):
            label = tr('Vulkan') if backend == 'vulkan' else tr('TensorRT')
            InfoBar.success(title=tr('RF-DETR resources ready'), content=tr('The model and {backend} mask resources are verified and saved in the user cache.').format(backend=label), parent=self)
        else:
            detail = output[-700:] if output else tr('Check your internet connection and available disk space, then retry.')
            InfoBar.error(title=tr('RF-DETR download failed'), content=detail, parent=self, duration=8000)

    def _refresh_mask_resource_state(self, *_args):
        if self._mask_downloader is not None:
            return
        backend = self.mask_backend_combo.currentData()
        status = resource_status(backend)
        # Stays clickable when the executor is missing, so the click explains what to do.
        self.mask_model_btn.setEnabled(True)
        if status == 'ready':
            label = tr('Vulkan') if backend == 'vulkan' else tr('TensorRT')
            self.mask_model_btn.setText(tr('RF-DETR ready ({backend})').format(backend=label))
            self.mask_model_btn.setIcon(FluentIcon.ACCEPT)
            self.mask_model_btn.setToolTip(tr('The model, selected mask executor and required resources are verified.'))
        elif status == 'model-missing':
            self.mask_model_btn.setText(tr('Download model RF-DETR'))
            self.mask_model_btn.setIcon(FluentIcon.DOWNLOAD)
            self.mask_model_btn.setToolTip(tr('Download the verified RF-DETR model and prepare the selected mask backend.'))
        elif status == 'runtime-missing':
            self.mask_model_btn.setText(tr('Download TensorRT runtime'))
            self.mask_model_btn.setIcon(FluentIcon.DOWNLOAD)
            self.mask_model_btn.setToolTip(tr('The RF-DETR model is present. Download the optional NVIDIA TensorRT runtime for this backend.'))
        elif status == 'schedule-missing':
            self.mask_model_btn.setText(tr('Prepare Vulkan masks'))
            self.mask_model_btn.setIcon(FluentIcon.SYNC)
            self.mask_model_btn.setToolTip(tr('The model is downloaded. Prepare the Vulkan schedule; TensorRT is not needed.'))
        else:
            self.mask_model_btn.setText(tr('Mask executor missing'))
            self.mask_model_btn.setIcon(FluentIcon.INFO)
            self.mask_model_btn.setToolTip(tr('This build has no executor for the selected mask backend. '
                                              'Choose the other backend, or install a release that bundles it.'))

    def _update_coverage_controls(self, *_args):
        mode = str(self.coverage_mode_combo.currentData() or "off")
        show_overlap = mode in ("auto", "distinct")
        show_views = mode == "auto"
        show_every_n = mode == "every_n"
        show_percent = mode == "random"
        show_scope = mode != "off"
        self.coverage_overlap_label.setVisible(show_overlap)
        self.coverage_overlap_spin.setVisible(show_overlap)
        self.coverage_views_label.setVisible(show_views)
        self.coverage_views_spin.setVisible(show_views)
        self.coverage_every_n_label.setVisible(show_every_n)
        self.coverage_every_n_spin.setVisible(show_every_n)
        self.coverage_percent_label.setVisible(show_percent)
        self.coverage_percent_spin.setVisible(show_percent)
        self.coverage_scope_label.setVisible(show_scope)
        self.coverage_scope_combo.setVisible(show_scope)
        self.coverage_status_label.setVisible(mode == "manual" and bool(self.coverage_status_label.text()))

    def _open_camera_selector(self):
        from raven_app.camera_selection_dialog import CameraSelectionDialog
        ws = self.active_workspace_dir()
        dlg = CameraSelectionDialog(str(ws) if ws is not None and ws.is_dir() else None, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            sel_path = dlg.selection_path()
            if sel_path is not None:
                self._camera_selection_path = str(sel_path)
            summary = dlg.selection_summary()
            idx_manual = self.coverage_mode_combo.findData("manual")
            if idx_manual >= 0:
                self.coverage_mode_combo.setCurrentIndex(idx_manual)
            self.coverage_status_label.setText(
                tr("Manual selection: {sel} / {total} images").format(
                    sel=summary.get("selected_count", 0),
                    total=summary.get("total_count", 0),
                )
            )
            self._update_coverage_controls()

    def _open_mask_settings(self):
        from raven_app.mask_settings_dialog import MaskSettingsDialog
        from raven_app.person_masks import read_mask_config
        output = self.active_workspace_dir()
        config = self.mask_config
        settings_path = output / 'mask_settings.json' if output else None
        if config is None and settings_path and settings_path.is_file():
            try:
                config = read_mask_config(settings_path)
            except (OSError, ValueError) as exc:
                InfoBar.error(title=tr('Invalid mask settings'), content=str(exc),
                              position=InfoBarPosition.TOP, parent=self)
                return
        if config is None:
            from raven_app.person_masks import profile_mask_defaults
            config = profile_mask_defaults(self.rig_profile_combo.currentData())
        sec_insv = None
        if hasattr(self, 'dual_insv_chk') and self.dual_insv_chk.isChecked():
            sec_text = self.secondary_insv_input.text().strip()
            if sec_text and Path(sec_text).is_file():
                sec_insv = Path(sec_text)

        dialog = MaskSettingsDialog(output, config, self,
                                    backend=self.mask_backend_combo.currentData(),
                                    insv_path=self.insv_input.text().strip() or None,
                                    fps=self.fps_spin.value(),
                                    camera_names=self._configured_aux_camera_names(),
                                    auxiliary_sources=self.third_camera_configs,
                                    secondary_insv_path=sec_insv,
                                    profile=self.rig_profile_combo.currentData(),
                                    profile_name=self.rig_profile_combo.currentText())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.mask_config = dialog.settings()
            self.mask_persons_chk.setChecked(True)
            count = sum(sum(map(len, self.mask_config[key].values())) for key in ('rectangles', 'ellipses', 'polygons'))
            self.mask_settings_btn.setText(tr('Mask settings ({n} shapes)').format(n=count))
            if dialog.saved_to_profile:
                InfoBar.success(
                    title=tr('Masks saved to the rig profile'),
                    content=tr('Runs with {name} start from these masks. Saved in {path}').format(
                        name=self.rig_profile_combo.currentText(), path=dialog.saved_to_profile),
                    position=InfoBarPosition.TOP, parent=self, duration=6000)

    def _browse_output(self):
        from raven_app.project_archive import workspace_dir_for_archive
        base = self.active_project_file or self.active_workspace_dir()
        start = str(base) if base else ""
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Select Project File (.lc360)"),
            start,
            tr("LidarCamera360 Project (*.lc360);;All files (*.*)"),
        )
        if chosen:
            proj = Path(chosen).resolve()
            if proj.is_dir():
                work_dir = proj
                self.set_project_destination(workspace_dir=work_dir, project_file=None)
                win = self.window()
                if hasattr(win, "current_project_file"):
                    win.current_project_file = None
                    win.current_project_dir = work_dir
                    if hasattr(win, "_update_window_title"):
                        win._update_window_title()
            else:
                if proj.suffix.lower() != ".lc360":
                    proj = proj.with_suffix(".lc360")
                work_dir = workspace_dir_for_archive(proj)
                self.set_project_destination(workspace_dir=work_dir, project_file=proj)
                win = self.window()
                if hasattr(win, "current_project_file"):
                    win.current_project_file = proj
                    win.current_project_dir = work_dir
                    if hasattr(win, "_update_window_title"):
                        win._update_window_title()
            self._refresh_seed_point_estimate()
            self._refresh_execution_plan_preview()

    def _clear_log(self):
        self.log_console.clear()

    def _export_log(self):
        source = self._current_log_path
        default_path = str(source) if source else 'workflow.log'
        target, _ = QFileDialog.getSaveFileName(
            self, tr('Export workflow log'), default_path,
            tr('Log files (*.log);;Text files (*.txt);;All files (*.*)')
        )
        if not target:
            return
        try:
            content = source.read_text(encoding='utf-8') if source and source.is_file() else self.log_console.toPlainText()
            Path(target).write_text(content, encoding='utf-8')
        except OSError as exc:
            InfoBar.error(title=tr('Cannot export log'), content=str(exc),
                          position=InfoBarPosition.TOP, parent=self)

    def _current_plan_kwargs(self, method_key: Optional[str] = None) -> dict:
        if method_key is None:
            method_key = ["sfm", "direct", "all"][self.method_combo.currentIndex()]
        densify = 'openmvs' if (self.chk_dense.isEnabled() and self.chk_dense.isChecked()) else 'off'
        dense_quality = str(self.dense_quality_combo.currentData() or 'balanced')
        dense_mesh = 'glb' if (
            densify == 'openmvs' and self.chk_dense_mesh.isChecked() and self.chk_dense_mesh.isEnabled()
        ) else None
        optimize_glb = bool(
            dense_mesh == 'glb' and self.chk_dense_mesh_opt.isChecked() and self.chk_dense_mesh_opt.isEnabled()
        )
        return dict(
            use_masks=self.mask_persons_chk.isChecked(),
            mask_backend=str(self.mask_backend_combo.currentData() or 'tensorrt'),
            use_vulkan=self.vulkan_chk.isChecked(),
            export_ply=self.chk_ply.isChecked(),
            export_pcd=self.chk_pcd.isChecked(),
            export_colmap=self.chk_colmap.isChecked(),
            process_gps=self.process_gps_chk.isChecked(),
            method=method_key,
            recalibrate=self.recalibrate_chk.isChecked(),
            fps=self.fps_spin.value(),
            remove_dynamic=self.remove_dynamic_chk.isChecked(),
            rig_refine=str(self.rig_refine_combo.currentData() or 'none'),
            densify=densify,
            dense_quality=dense_quality,
            dense_mesh=dense_mesh,
            optimize_glb=optimize_glb,
            project_file=self.active_project_file,
        )

    def _refresh_deliverable_badges(self) -> dict:
        ws = self.active_workspace_dir()
        out = str(ws) if ws is not None else ""
        target = self.active_project_file if (self.active_project_file and self.active_project_file.is_file()) else out
        artifacts = inspect_project_artifacts(target) if target else inspect_project_artifacts(None)
        if out and Path(out).is_dir() and target != out:
            ws_art = inspect_project_artifacts(out)
            for k, v in ws_art.items():
                if isinstance(v, bool) and v:
                    artifacts[k] = True
                elif k in ('image_count', 'mask_count') and v > artifacts.get(k, 0):
                    artifacts[k] = v
                elif k in ('dense_quality', 'textured_mesh_ext') and v and not artifacts.get(k):
                    artifacts[k] = v

        def _set_badge(lbl, ready: bool, text: str = ""):
            if ready:
                lbl.setText(text or tr("✓ In project"))
                lbl.setVisible(True)
            else:
                lbl.setVisible(False)

        ext_info = artifacts.get("external_deliverables") or {}
        _set_badge(
            self.badge_ply,
            artifacts.get("has_colored_ply", False),
            tr("✓ Exported") if ext_info.get("has_ply") else tr("✓ In project"),
        )
        _set_badge(
            self.badge_pcd,
            artifacts.get("has_colored_pcd", False),
            tr("✓ Exported") if ext_info.get("has_pcd") else tr("✓ In project"),
        )
        _set_badge(
            self.badge_colmap,
            artifacts.get("has_colmap", False),
            tr("✓ Exported") if ext_info.get("has_colmap") else tr("✓ In project"),
        )
        dq = artifacts.get("dense_quality")
        _set_badge(
            self.badge_dense,
            artifacts.get("has_dense_cloud", False),
            tr("✓ In project ({q})").format(q=dq) if dq else tr("✓ In project"),
        )
        mesh_label = tr("✓ In project")
        if artifacts.get("has_textured_mesh"):
            ext = str(artifacts.get("textured_mesh_ext") or "glb").upper()
            if ext_info.get("has_textured_mesh"):
                mesh_label = (
                    tr("✓ Exported ({ext} · Draco)").format(ext=ext)
                    if artifacts.get("has_optimized_glb")
                    else tr("✓ Exported ({ext})").format(ext=ext)
                )
            else:
                mesh_label = (
                    tr("✓ In project ({ext} · Draco)").format(ext=ext)
                    if artifacts.get("has_optimized_glb")
                    else tr("✓ In project ({ext})").format(ext=ext)
                )
        _set_badge(self.badge_mesh, artifacts.get("has_textured_mesh", False), mesh_label)

        # Update active project banner in Section 1
        if self.active_project_file is not None:
            parts = []
            if artifacts.get("has_colored_ply"):
                parts.append("PLY")
            if artifacts.get("has_colmap"):
                parts.append("3DGS")
            if artifacts.get("has_dense_cloud"):
                parts.append(tr("Dense"))
            if artifacts.get("has_textured_mesh"):
                parts.append(tr("Mesh"))
            if artifacts.get("image_count", 0) > 0:
                parts.append(tr("{n} images").format(n=artifacts["image_count"]))
            size_part = ""
            if self.active_project_file.is_file():
                size_mb = self.active_project_file.stat().st_size / 1e6
                size_part = f" · {size_mb:.1f} MB"
            summary = " · ".join(parts) if parts else tr("New empty project")
            self.project_banner_label.setText(
                tr("Project file: {name}{size} — {summary}").format(
                    name=self.active_project_file.name, size=size_part, summary=summary
                )
            )
            self.project_banner_label.setVisible(True)
        else:
            self.project_banner_label.setVisible(False)
        return artifacts

    def _acquire_dynamic_row(self, index: int) -> dict:
        """Return a pooled row widget (creating it once and reusing it across plan updates)."""
        while len(self._dynamic_row_pool) <= index:
            row_widget = QWidget(self.dynamic_steps_widget)
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(2, 1, 2, 1)
            row_layout.setSpacing(10)

            icon_lbl = CaptionLabel("○", row_widget)
            icon_lbl.setFixedWidth(16)
            icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            text_lbl = CaptionLabel("", row_widget)
            text_lbl.setWordWrap(True)
            text_lbl.setMinimumWidth(190)

            bar = ProgressBar(row_widget)
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setMinimumWidth(90)

            state_lbl = CaptionLabel("", row_widget)
            state_lbl.setFixedWidth(84)
            state_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            row_layout.addWidget(icon_lbl)
            row_layout.addWidget(text_lbl, 2)
            row_layout.addWidget(bar, 2)
            row_layout.addWidget(state_lbl)
            self.dynamic_steps_layout.addWidget(row_widget)
            self._dynamic_row_pool.append({
                'row': row_widget,
                'icon': icon_lbl,
                'label': text_lbl,
                'bar': bar,
                'state': state_lbl,
            })
        return self._dynamic_row_pool[index]

    def _rebuild_dynamic_step_rows(self, stages: list[dict]) -> None:
        self._dynamic_stage_widgets.clear()
        cached_stages = [s for s in stages if s.get('status') == 'cached']
        active_stages = [s for s in stages if s.get('status') not in ('cached', 'skipped')]

        if cached_stages:
            names = ", ".join(tr(s['label']) for s in cached_stages)
            self.cached_stages_label.setText(
                tr("✓ Reused from project cache ({n}): {names}").format(n=len(cached_stages), names=names)
            )
            self.cached_stages_label.setVisible(True)
        else:
            self.cached_stages_label.setVisible(False)

        for idx, stage in enumerate(active_stages):
            step_id = str(stage['id'])
            slot = self._acquire_dynamic_row(idx)
            slot['row'].setVisible(True)
            self._dynamic_stage_widgets[step_id] = {**slot, 'stage': stage}
            self._sync_dynamic_row_visual(step_id)

        for idx in range(len(active_stages), len(self._dynamic_row_pool)):
            self._dynamic_row_pool[idx]['row'].setVisible(False)

    def _sync_dynamic_row_visual(self, step_id: str) -> None:
        entry = self._dynamic_stage_widgets.get(step_id)
        if not entry:
            return
        stage = entry['stage']
        status = stage.get('status', 'pending')
        detail = stage.get('detail', '')
        pct = int(max(0, min(100, round(float(stage.get('fraction', 0.0)) * 100.0))))
        base_label = tr(stage['label'])
        entry['label'].setText(f"{base_label} — {detail}" if detail else base_label)
        if status == 'running':
            entry['icon'].setText("●")
            entry['icon'].setStyleSheet("color: #22d3ee; font-weight: bold;")
            entry['bar'].setValue(min(99, pct) if pct < 100 else 99)
            entry['state'].setText(f"{entry['bar'].value()}%")
            entry['state'].setStyleSheet("color: #22d3ee; font-weight: 600;")
        elif status == 'done':
            entry['icon'].setText("✓")
            entry['icon'].setStyleSheet("color: #4ade80; font-weight: bold;")
            entry['bar'].setValue(100)
            entry['state'].setText(tr("Done"))
            entry['state'].setStyleSheet("color: #4ade80;")
        elif status == 'failed':
            entry['icon'].setText("✕")
            entry['icon'].setStyleSheet("color: #f87171; font-weight: bold;")
            entry['state'].setText(tr("Failed"))
            entry['state'].setStyleSheet("color: #f87171;")
        else:
            entry['icon'].setText("○")
            entry['icon'].setStyleSheet("color: #94a3b8;")
            entry['bar'].setValue(0)
            entry['state'].setText(tr("Pending"))
            entry['state'].setStyleSheet("color: #94a3b8;")

    def _refresh_execution_plan_preview(self, *_args) -> None:
        if self.runner.is_busy:
            return
        self._refresh_deliverable_badges()
        ws = self.active_workspace_dir()
        out = str(ws) if ws is not None else ""
        bag = self.bag_input.text().strip()
        insv = self.insv_input.text().strip()
        stages = plan_workflow_stages(out or None, bag or None, insv or None, **self._current_plan_kwargs())
        self._dynamic_stages = [dict(s, fraction=1.0 if s['status'] == 'cached' else 0.0, detail='') for s in stages]
        self._rebuild_dynamic_step_rows(self._dynamic_stages)

        pending = [s for s in self._dynamic_stages if s['status'] == 'pending']
        cached = [s for s in self._dynamic_stages if s['status'] == 'cached']
        if not pending and cached:
            self.current_step_label.setText(tr("Up to date: all selected deliverables are already in this project"))
            self.eta_label.setText(tr("Nothing to recompute"))
        elif cached:
            self.current_step_label.setText(
                tr("Execution plan: {run} step(s) to run · {reused} cached stage(s) reused").format(
                    run=len(pending), reused=len(cached)
                )
            )
            est_total = sum(float(s.get('estimated_seconds', 0.0)) for s in pending)
            self.eta_label.setText(tr("Estimated time: about {time}").format(time=self._format_duration(est_total)))
        else:
            self.current_step_label.setText(tr("Execution plan: {run} step(s)").format(run=len(pending)))
            self.eta_label.setText(tr("Estimated time: waiting to start"))

    def _start_workflow(self):
        bag = self.bag_input.text().strip()
        insv = self.insv_input.text().strip()
        ws = self.active_workspace_dir()
        out = str(ws) if ws is not None else ""

        project_target = self.active_project_file if (self.active_project_file and self.active_project_file.is_file()) else out
        artifacts = inspect_project_artifacts(project_target) if project_target else inspect_project_artifacts(None)
        if out and Path(out).is_dir() and project_target != out:
            ws_art = inspect_project_artifacts(out)
            if ws_art.get("can_run_incremental_deliverables"):
                artifacts = ws_art
        has_bag = bool(bag and Path(bag).is_file())
        incremental_project_mode = (
            not has_bag and bool(artifacts.get("can_run_incremental_deliverables"))
        )

        if not incremental_project_mode:
            if not has_bag:
                InfoBar.error(
                    title=tr("Invalid LiDAR Bag"),
                    content=tr("Please select a valid ROS bag file (.bag), or open a completed .lc360 project to build additional deliverables."),
                    orient=Qt.Orientation.Horizontal,
                    position=InfoBarPosition.TOP,
                    duration=4000,
                    parent=self
                )
                return

            detected_bag = detect_bag_topics([bag])
            if not detected_bag.get('has_lidar'):
                cand_lidar = find_adjacent_lidar_bag(Path(bag))
                hint = tr(" Did you mean '{cand}'?").format(cand=cand_lidar.name) if cand_lidar else ""
                InfoBar.error(
                    title=tr("Invalid LiDAR Bag"),
                    content=tr("The selected bag '{name}' does not contain any LiDAR point clouds.{hint}").format(
                        name=Path(bag).name, hint=hint
                    ),
                    orient=Qt.Orientation.Horizontal,
                    position=InfoBarPosition.TOP,
                    duration=6000,
                    parent=self
                )
                return

            if not self._confirm_trim_of_cut_dataset(bag):
                return

            has_insv = bool(insv and Path(insv).is_file())
            has_aux = bool(self.third_camera_configs)
            has_bag_images = bool(self.use_bag_images_chk.isChecked() and Path(self.image_bag_input.text().strip()).is_file())
            if not has_insv and not has_aux and not has_bag_images and not artifacts.get("has_frames"):
                InfoBar.error(
                    title=tr("Missing Image Source"),
                    content=tr("Please specify a 360 video (.insv/.mp4), an auxiliary camera, or enable and select an Image Bag."),
                    orient=Qt.Orientation.Horizontal,
                    position=InfoBarPosition.TOP,
                    duration=3500,
                    parent=self
                )
                return

        if not out and self.active_project_file is None:
            InfoBar.error(
                title=tr("Missing Output Folder"),
                content=tr("Please specify an output folder or create/open a .lc360 project."),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=3500,
                parent=self
            )
            return

        self._refresh_seed_point_estimate()

        if self.process_gps_chk.isChecked() and not any(
            checkbox.isChecked() for checkbox in (
                self.chk_gps_geojson, self.chk_gps_gpx, self.chk_gps_csv
            )
        ):
            InfoBar.error(
                title=tr("GPS output format required"),
                content=tr("Select at least one GPS metadata format or disable GPS processing."),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=3500,
                parent=self
            )
            return

        if self.process_gps_chk.isChecked() and not any(
            checkbox.isChecked() for checkbox in (
                self.chk_geo_laz, self.chk_geo_las, self.chk_geo_ply,
                self.chk_geo_pcd, self.chk_geo_geojson
            )
        ):
            InfoBar.error(
                title=tr("Georeferenced output format required"),
                content=tr("Select at least one georeferenced output format or disable automatic GPS georeferencing."),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=3500,
                parent=self
            )
            return

        method_key = ["sfm", "direct", "all"][self.method_combo.currentIndex()]
        scanner_key = ["auto", "eagle", "raven", "raven_max"][self.scanner_combo.currentIndex()]

        args = [
            "workflow",
            "--scanner", scanner_key,
            "--lidar-topic", self.lidar_topic.text().strip() or "/vanjee_722z",
            "--imu-topic", self.imu_topic.text().strip() or "/vanjee_imu_packets",
            "--threads", str(self.threads_spin.value()),
            "--fps", str(self.fps_spin.value()),
            "--method", method_key,
        ]
        if has_bag:
            args.extend(["--bag", bag])
        if out:
            args.extend(["--output", out])
        if self.active_project_file is not None:
            args.extend(["--project", str(self.active_project_file)])
            deliv_override = self.deliverables_dir_input.text().strip()
            if deliv_override:
                args.extend(["--deliverables-dir", deliv_override])

        if insv and Path(insv).is_file():
            args.extend(["--insv", insv])

        if self.dual_insv_chk.isChecked() and self.secondary_insv_input.text().strip():
            args.extend(["--secondary-insv", self.secondary_insv_input.text().strip()])

        if self.gps_file_input.text().strip() and Path(self.gps_file_input.text().strip()).is_file():
            args.extend(["--gps-file", self.gps_file_input.text().strip()])
        if self.image_bag_input.text().strip():
            args.extend(["--image-bag", self.image_bag_input.text().strip()])
            if self.use_bag_images_chk.isChecked():
                args.append("--use-image-bag")

        args.extend(["--photometric", str(self.photometric_combo.currentData())])
        photometric_params = self.photometric_params_input.text().strip()
        if photometric_params and self.photometric_combo.currentData() != "off":
            args.extend(["--photometric-params", photometric_params])

        if self._active_aux_camera_configs() and out:
            out_p = Path(out)
            out_p.mkdir(parents=True, exist_ok=True)
            cfg_path = out_p / "third_camera.json"
            self._save_aux_camera_bundle(cfg_path)
            args.extend(["--third-camera", str(cfg_path)])

        if self.recalibrate_chk.isChecked():
            args.append("--recalibrate")
        else:
            args.append("--no-recalibrate")
        args.extend(self._rig_args())

        cov_mode = str(self.coverage_mode_combo.currentData() or "off")
        if cov_mode != "off":
            args.extend([
                "--coverage-mode", cov_mode,
                "--coverage-scope", str(self.coverage_scope_combo.currentData() or "all"),
                "--coverage-overlap", str(self.coverage_overlap_spin.value()),
                "--coverage-views", str(self.coverage_views_spin.value()),
                "--coverage-every-n", str(self.coverage_every_n_spin.value()),
                "--coverage-percent", str(self.coverage_percent_spin.value()),
            ])
            if cov_mode == "manual" and self._camera_selection_path:
                args.extend(["--coverage-selection", self._camera_selection_path])

        if self.trim_chk.isChecked():
            if self.trim_start_spin.value() > 0:
                args.extend(["--trim-start", str(float(self.trim_start_spin.value()))])
            if self.trim_end_spin.value() > 0:
                args.extend(["--trim-end-at", str(float(self.trim_end_spin.value()))])
            if (self.trim_timebase_combo.currentData() or "lidar") == "video_playback":
                args.extend(["--trim-time-base", "video-playback"])

        if method_key in ("sfm", "all"):
            args.append("--run-spirula")

        if self.mask_persons_chk.isChecked():
            args.append("--mask-persons")
            args.extend(['--mask-backend', self.mask_backend_combo.currentData()])
            if out:
                settings_path = Path(out).resolve() / 'mask_settings.json'
                if self.mask_config is not None:
                    try:
                        settings_path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = settings_path.with_suffix('.tmp')
                        temporary.write_text(json.dumps(self.mask_config, indent=2), encoding='utf-8')
                        temporary.replace(settings_path)
                    except OSError as exc:
                        InfoBar.error(title=tr('Cannot save mask settings'), content=str(exc),
                                      position=InfoBarPosition.TOP, parent=self)
                        return
                if settings_path.is_file():
                    args.extend(['--mask-config', str(settings_path)])
            args.extend(["--operator-radius", str(self.operator_radius_spin.value())])

        if self.lio_switch.isChecked():
            args.append("--lio")
        else:
            args.append("--vio")

        if self.revisit_refinement_chk.isChecked():
            args.append("--revisit-refinement")
        else:
            args.append("--no-revisit-refinement")

        if not self.auto_sync_chk.isChecked() and self.dt_input.text().strip():
            args.extend(["--dt", self.dt_input.text().strip()])

        if not self.vulkan_chk.isChecked():
            args.append("--no-vulkan")

        if self.chk_ply.isChecked():
            args.append("--export-ply")
        if self.chk_pcd.isChecked():
            args.append("--export-pcd")
        if self.chk_colmap.isChecked():
            args.append("--export-colmap")
            args.extend(["--seed-percent", str(self.seed_percent_spin.value())])
        if self.chk_dense.isEnabled() and self.chk_dense.isChecked():
            args.extend(["--densify", "openmvs", "--dense-quality", str(self.dense_quality_combo.currentData())])
            if self.chk_dense_mesh.isChecked() and self.chk_dense_mesh.isEnabled():
                args.extend(["--dense-mesh", "glb"])
                if self.chk_dense_mesh_opt.isChecked() and self.chk_dense_mesh_opt.isEnabled():
                    args.append("--optimize-glb")

        if self.process_gps_chk.isChecked():
            args.append("--process-gps")
            gps_formats = []
            if self.chk_gps_geojson.isChecked():
                gps_formats.append("geojson")
            if self.chk_gps_gpx.isChecked():
                gps_formats.append("gpx")
            if self.chk_gps_csv.isChecked():
                gps_formats.append("csv")
            args.extend(["--gps-formats", *gps_formats])
            geo_formats = [name for name, checkbox in (
                ("laz", self.chk_geo_laz), ("las", self.chk_geo_las),
                ("ply", self.chk_geo_ply), ("pcd", self.chk_geo_pcd),
                ("geojson", self.chk_geo_geojson)) if checkbox.isChecked()]
            if geo_formats:
                args.extend(["--geo-formats", *geo_formats])

        work_dir_str = out or str(self.active_project_file.parent)
        if self.active_project_file is not None and out:
            try:
                from raven_app.project import save_workspace_state
                save_workspace_state(out, self.get_workspace_state())
            except OSError:
                pass
        self._prepare_workflow_progress(work_dir_str, bag if has_bag else "", insv, method_key)
        log_name = self.active_project_file.stem if self.active_project_file else Path(work_dir_str).name
        log_path = make_run_log_path(work_dir_str, f'{log_name}_workflow')
        if self.runner.start_job(
            args, log_path=log_path,
            initial_log=f">>> Starting Unified Workflow: {' '.join(args)}"
        ):
            self._current_log_path = log_path

    def _cancel_workflow(self):
        self.status_title.setText(tr("Status: Cancelling..."))
        self.status_desc.setText(tr("Gracefully saving accumulated SLAM and colorization data..."))
        self.btn_cancel.setEnabled(False)
        self.runner.cancel()

    def _on_job_started(self):
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        if self._pending_export_job is not None:
            self.status_title.setText(tr("Status: Building & Exporting Deliverables"))
            self.status_desc.setText(tr("Running only the required extra step(s) and exporting to the destination folder."))
        else:
            self.status_title.setText(tr("Status: Workflow Running"))
            self.status_desc.setText(tr("Executing active pipeline steps and reusing cached project stages."))
        self._workflow_started_at = time.monotonic()
        self._stage_started_at = None
        self._current_stage = 0
        self._active_step_id = None
        self._current_stage_skipped = False
        self._stage_fraction = 0.0
        self._stage_fraction_from_log = False
        self._log_fraction = 0.0
        self._log_fraction_start = None
        self._timelapse_info = None
        self._timelapse_auto_selected_path = None
        self._recorded_stages = set()
        self._recorded_dynamic_steps = set()
        self.overall_progress_bar.setValue(0)
        self._refresh_workflow_progress()
        self._progress_timer.start()

    def _on_job_finished(self, code: int):
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._progress_timer.stop()

        export_job = self._pending_export_job
        self._pending_export_job = None

        if code == 0:
            if self._active_step_id:
                self._finish_dynamic_step(self._active_step_id)
            if self._current_stage:
                self._complete_progress_stage(self._current_stage)
            for s in self._dynamic_stages:
                if s['status'] in ('pending', 'running'):
                    s['status'] = 'done'
                    s['fraction'] = 1.0
                    self._sync_dynamic_row_visual(s['id'])
            self.overall_progress_bar.setValue(100)
            self.overall_progress_label.setText(tr("Overall progress: 100%"))
            elapsed = time.monotonic() - self._workflow_started_at if self._workflow_started_at else 0
            self.eta_label.setText(tr("Completed in {time}").format(time=self._format_duration(elapsed)))
            done_n = sum(1 for s in self._dynamic_stages if s['status'] == 'done')
            cached_n = sum(1 for s in self._dynamic_stages if s['status'] == 'cached')
            if cached_n:
                self.current_step_label.setText(
                    tr("Completed {done} step(s) · {cached} cached stage(s) reused").format(done=done_n, cached=cached_n)
                )
            else:
                self.current_step_label.setText(tr("All workflow steps completed"))

            if export_job is not None:
                self.status_title.setText(tr("Status: Export Completed"))
                msg = tr("Exported {n} deliverable type(s) to {dest}").format(
                    n=len(export_job["formats"]), dest=export_job["dest"]
                )
                self.status_desc.setText(msg)
                InfoBar.success(
                    title=tr("Export finished"),
                    content=msg,
                    orient=Qt.Orientation.Horizontal,
                    position=InfoBarPosition.TOP,
                    duration=6000,
                    parent=self,
                )
                self._refresh_execution_plan_preview()
                ws = self.active_workspace_dir()
                self.project_run_completed.emit(str(self.active_project_file or (ws if ws is not None else "")))
                return

            self.status_title.setText(tr("Status: Completed Successfully"))
            if self.active_project_file is not None:
                msg = tr("Project '{name}' updated with all deliverables.").format(name=self.active_project_file.name)
            else:
                msg = tr("Deliverables saved in 'deliverables/'. 3DGS dataset in 'colmap_3dgs/'.")
            self.status_desc.setText(msg)
            InfoBar.success(
                title=tr("Unified Workflow Complete"),
                content=msg,
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=6000,
                parent=self
            )
            self._refresh_deliverable_badges()
            ws = self.active_workspace_dir()
            self.project_run_completed.emit(str(self.active_project_file or (ws if ws is not None else "")))
        elif code == 130:
            self.status_title.setText(tr("Status: Cancelled & Flushed"))
            self.status_desc.setText(tr("Workflow cancelled by user. Completed steps and partial data are saved."))
        else:
            if self._active_step_id:
                s = self._find_dynamic_stage(self._active_step_id)
                if s is not None:
                    s['status'] = 'failed'
                    self._sync_dynamic_row_visual(self._active_step_id)
            self.status_title.setText(tr("Status: Failed (exit code {code})").format(code=code))
            active_s = self._find_dynamic_stage(self._active_step_id) if self._active_step_id else None
            current = tr(active_s['label']) if active_s else tr("preparation")
            self.status_desc.setText(tr("Failed during {step}. Check the saved log below.").format(step=current))
            InfoBar.error(
                title=tr("Export failed") if export_job is not None else tr("Workflow Failed"),
                content=tr("Execution exited with code {code}.", code=code),
                orient=Qt.Orientation.Horizontal,
                position=InfoBarPosition.TOP,
                duration=5000,
                parent=self
            )

    def _on_log_received(self, line: str):
        visible_lines = []
        for item in line.splitlines(keepends=True):
            stripped = item.strip()
            self._update_workflow_progress_from_line(stripped)
            match = re.search(
                r"3DGS seed export:\s*([\d,]+)\s*/\s*([\d,]+)\s*points\s*\(requested\s*([\d.]+)%",
                stripped,
                re.IGNORECASE,
            )
            if match:
                self._seed_actual_export_count = int(match.group(1).replace(",", ""))
                self._seed_full_point_count = int(match.group(2).replace(",", ""))
                self._seed_actual_export_percent = float(match.group(3))
                self._update_seed_point_estimate()
            if not stripped.startswith(("[WORKFLOW_PLAN]", "[STEP_START]", "[STEP_CACHED]", "[STEP_PROGRESS]", "[STEP_DONE]", "[STEP_SKIPPED]", "[STEP_FAILED]")):
                visible_lines.append(item)
        if visible_lines:
            self.log_console.insertPlainText("".join(visible_lines))
            self.log_console.ensureCursorVisible()

    def _find_dynamic_stage(self, step_id: Optional[str]) -> Optional[dict]:
        if not step_id:
            return None
        for s in self._dynamic_stages:
            if s.get('id') == step_id:
                return s
        return None

    def _prepare_workflow_progress(self, output_dir, bag_path, insv_path, method):
        self._stage_root = Path(output_dir)
        self._stage_history = load_stage_history(self._stage_root)
        self._dataset_ratios = load_stage_ratios(dataset_times_path(self._stage_root))
        self._machine_ratios = load_stage_ratios(machine_rates_path())
        plan_kwargs = self._current_plan_kwargs(method_key=method)
        self._estimate_inputs = ((self._stage_root, bag_path, insv_path), dict(
            use_masks=plan_kwargs['use_masks'],
            mask_backend=plan_kwargs['mask_backend'],
            use_vulkan=plan_kwargs['use_vulkan'],
            export_colmap=plan_kwargs['export_colmap'],
            method=method,
            recalibrate=plan_kwargs['recalibrate'],
            fps=plan_kwargs['fps'],
            remove_dynamic=plan_kwargs['remove_dynamic'],
            rig_refine=plan_kwargs['rig_refine'],
            densify=plan_kwargs['densify'],
            dense_quality=plan_kwargs['dense_quality'],
            dense_mesh=plan_kwargs['dense_mesh'],
        ))
        self._stage_defaults = [0.0] * len(STAGE_NAMES)
        self._reestimate_stages(after_stage=0)

        stages = plan_workflow_stages(self._stage_root, bag_path or None, insv_path or None, **plan_kwargs)
        self._dynamic_stages = [dict(s, fraction=1.0 if s['status'] == 'cached' else 0.0, detail='') for s in stages]
        self._rebuild_dynamic_step_rows(self._dynamic_stages)
        pending = [s for s in self._dynamic_stages if s['status'] == 'pending']
        total = sum(float(s.get('estimated_seconds', 1.0)) for s in pending)
        self.eta_label.setText(tr("Estimated remaining: about {time}").format(time=self._format_duration(total)))

    def _reestimate_stages(self, after_stage):
        """Recompute the stages after ``after_stage`` from what is on disk now (frames, SLAM cloud)."""
        if not self._estimate_inputs:
            return
        args, kwargs = self._estimate_inputs
        try:
            defaults = estimate_stage_seconds(*args, **kwargs)
        except Exception:
            return
        estimates = stage_duration_estimates(
            defaults, self._stage_history, self._dataset_ratios, self._machine_ratios)
        for index in range(after_stage, len(STAGE_NAMES)):
            self._stage_defaults[index] = defaults[index]
            self._stage_estimates[index] = estimates[index]

    def _ensure_dynamic_stage(self, step_id: str, label: str, status: str = 'pending', legacy_index: int | None = None) -> dict:
        existing = self._find_dynamic_stage(step_id)
        if existing is not None:
            if label:
                existing['label'] = label
            return existing
        stage = {
            'id': step_id,
            'label': label or step_id,
            'status': status,
            'reason': '',
            'detail': '',
            'fraction': 1.0 if status in ('cached', 'done') else 0.0,
            'estimated_seconds': 30.0,
            'legacy_index': legacy_index,
        }
        self._dynamic_stages.append(stage)
        self._rebuild_dynamic_step_rows(self._dynamic_stages)
        return stage

    def _finish_dynamic_step(self, step_id: str, *, detail: str = '', skipped: bool = False) -> None:
        stage = self._find_dynamic_stage(step_id)
        if stage is None or step_id in self._recorded_dynamic_steps:
            return
        self._recorded_dynamic_steps.add(step_id)
        stage['status'] = 'skipped' if skipped else 'done'
        stage['fraction'] = 1.0
        if detail:
            stage['detail'] = detail
        self._sync_dynamic_row_visual(step_id)
        legacy_idx = stage.get('legacy_index')
        if (
            not skipped
            and legacy_idx is not None
            and self._active_step_id == step_id
            and self._stage_started_at is not None
        ):
            self._record_legacy_stage_timing(int(legacy_idx) + 1)

    def _record_legacy_stage_timing(self, stage_num: int) -> None:
        index = stage_num - 1
        if index < 0 or index >= len(STAGE_NAMES) or stage_num in self._recorded_stages:
            return
        self._recorded_stages.add(stage_num)
        if self._stage_started_at is not None:
            duration = max(0.0, time.monotonic() - self._stage_started_at)
            if not self._current_stage_skipped:
                self._stage_history[index].append(duration)
                self._stage_history[index] = self._stage_history[index][-5:]
                default = self._stage_defaults[index]
                learned = add_stage_ratio(self._dataset_ratios, index, duration, default)
                add_stage_ratio(self._machine_ratios, index, duration, default)
                if self._stage_root is not None:
                    try:
                        save_stage_history(self._stage_root, self._stage_history)
                        if learned:
                            save_stage_ratios(dataset_times_path(self._stage_root), self._dataset_ratios)
                            save_stage_ratios(machine_rates_path(), self._machine_ratios)
                    except OSError:
                        pass
            self._stage_started_at = None

    def _update_header_for_active_step(self) -> None:
        active_list = [s for s in self._dynamic_stages if s['status'] not in ('cached', 'skipped')]
        cur = self._find_dynamic_stage(self._active_step_id)
        if cur is not None and active_list:
            pos = next((i + 1 for i, s in enumerate(active_list) if s['id'] == cur['id']), 1)
            self.current_step_label.setText(
                tr("In progress ({current}/{total}): {name}").format(
                    current=pos, total=len(active_list), name=tr(cur['label'])
                )
            )
            detail = cur.get('detail') or tr(cur['label'])
            self.status_desc.setText(tr("Current step: {name}").format(name=detail))

    def _update_workflow_progress_from_line(self, line):
        event = parse_progress_line(line)
        if not event:
            return
        kind = event['kind']
        if kind == 'plan':
            self._dynamic_stages = [
                dict(
                    s,
                    fraction=1.0 if s.get('status') == 'cached' else 0.0,
                    detail='',
                    estimated_seconds=float(s.get('estimated_seconds', 10.0)),
                )
                for s in event['stages']
            ]
            self._rebuild_dynamic_step_rows(self._dynamic_stages)
            self._refresh_workflow_progress()
            return
        if kind == 'step_cached':
            step_id = event['id']
            stage = self._ensure_dynamic_stage(step_id, event.get('label', step_id), status='cached')
            stage['status'] = 'cached'
            stage['reason'] = event.get('reason', '')
            stage['fraction'] = 1.0
            if self._active_step_id == step_id:
                self._active_step_id = None
                self._stage_started_at = None
            self._rebuild_dynamic_step_rows(self._dynamic_stages)
            self._refresh_workflow_progress()
            return
        if kind == 'step_start':
            step_id = event['id']
            if self._active_step_id and self._active_step_id != step_id:
                self._finish_dynamic_step(self._active_step_id)
            stage = self._ensure_dynamic_stage(step_id, event.get('label', step_id), status='running')
            was_cached = stage.get('status') == 'cached'
            stage['status'] = 'running'
            stage['fraction'] = 0.0
            stage['detail'] = ''
            self._active_step_id = step_id
            self._current_stage = int(stage['legacy_index']) + 1 if stage.get('legacy_index') is not None else 0
            self._stage_started_at = time.monotonic()
            self._stage_fraction = 0.0
            self._stage_fraction_from_log = False
            self._log_fraction = 0.0
            self._log_fraction_start = None
            self._current_stage_skipped = False
            if was_cached or step_id not in self._dynamic_stage_widgets:
                self._rebuild_dynamic_step_rows(self._dynamic_stages)
            else:
                self._sync_dynamic_row_visual(step_id)
            self._update_header_for_active_step()
            self._refresh_workflow_progress()
            return
        if kind == 'step_progress':
            step_id = event['id']
            stage = self._find_dynamic_stage(step_id)
            if stage is not None:
                frac = float(event['fraction'])
                if self._log_fraction_start is None or frac < self._log_fraction:
                    self._log_fraction_start = (time.monotonic(), frac)
                self._log_fraction = frac
                self._stage_fraction_from_log = True
                stage['fraction'] = max(float(stage.get('fraction', 0.0)), min(0.97, frac))
                if event.get('detail'):
                    stage['detail'] = event['detail']
                self._sync_dynamic_row_visual(step_id)
                self._update_header_for_active_step()
            self._refresh_workflow_progress()
            return
        if kind == 'step_done':
            self._finish_dynamic_step(event['id'], detail=event.get('detail', ''))
            if self._active_step_id == event['id']:
                self._active_step_id = None
            self._refresh_workflow_progress()
            return
        if kind == 'step_skipped':
            self._finish_dynamic_step(event['id'], detail=event.get('reason', ''), skipped=True)
            if self._active_step_id == event['id']:
                self._active_step_id = None
            self._rebuild_dynamic_step_rows(self._dynamic_stages)
            self._refresh_workflow_progress()
            return
        if kind == 'step_failed':
            stage = self._find_dynamic_stage(event['id'])
            if stage is not None:
                stage['status'] = 'failed'
                stage['detail'] = event.get('reason', '')
                self._sync_dynamic_row_visual(event['id'])
            self._refresh_workflow_progress()
            return
        if kind == 'stage':
            # Backwards-compatible handling for legacy [STAGE N/7] log lines
            stage_num = min(max(event['stage'], 1), len(STAGE_NAMES))
            name = event.get('name') or STAGE_NAMES[stage_num - 1]
            legacy_ids = ('frames', 'sync', 'slam', 'sfm', 'masks', 'colorize', 'colmap_3dgs')
            step_id = legacy_ids[stage_num - 1]
            if self._current_stage and stage_num > self._current_stage:
                for finished in range(self._current_stage, stage_num):
                    self._complete_progress_stage(finished)
                if self._current_stage <= 3 < stage_num or self._current_stage <= 1 < stage_num:
                    self._reestimate_stages(after_stage=stage_num - 1)
            if stage_num != self._current_stage:
                self._current_stage = stage_num
                self._active_step_id = step_id
                self._stage_started_at = time.monotonic()
                self._stage_fraction = 0.0
                self._stage_fraction_from_log = False
                self._log_fraction = 0.0
                self._log_fraction_start = None
                self._current_stage_skipped = (
                    stage_num == 5 and name.casefold().startswith('skipping'))
                dyn = self._ensure_dynamic_stage(step_id, name, status='running', legacy_index=stage_num - 1)
                dyn['status'] = 'running'
                dyn['fraction'] = 0.0
                if step_id not in self._dynamic_stage_widgets:
                    self._rebuild_dynamic_step_rows(self._dynamic_stages)
                else:
                    self._sync_dynamic_row_visual(step_id)
            self._update_header_for_active_step()
        elif kind == 'stage_fraction' and (self._active_step_id or self._current_stage):
            target_id = event.get('step_id') or self._active_step_id
            if target_id and target_id != self._active_step_id:
                cand = self._find_dynamic_stage(target_id)
                if cand is not None and cand['status'] in ('pending', 'running'):
                    if self._active_step_id:
                        self._finish_dynamic_step(self._active_step_id)
                    cand['status'] = 'running'
                    self._active_step_id = target_id
                    self._stage_started_at = time.monotonic()
                    self._stage_fraction = 0.0
                    self._log_fraction = 0.0
                    self._log_fraction_start = None
                    self._sync_dynamic_row_visual(target_id)
                    self._update_header_for_active_step()
            fraction = float(event.get('step_fraction', event['fraction']))
            if self._log_fraction_start is None or fraction < self._log_fraction:
                self._log_fraction_start = (time.monotonic(), fraction)
            self._log_fraction = fraction
            self._stage_fraction_from_log = True
            detail = event.get('detail')
            cur = self._find_dynamic_stage(self._active_step_id)
            if cur is not None and detail:
                cur['detail'] = detail
                self._sync_dynamic_row_visual(cur['id'])
            if detail:
                self.status_desc.setText(tr("Current step: {name}").format(name=detail))
        elif kind == 'masks_ready' and (self._active_step_id == 'masks' or self._current_stage == 5) and not (
                self._estimate_inputs and self._estimate_inputs[1].get('remove_dynamic')):
            self._log_fraction = max(self._log_fraction, 0.99)
            self._stage_fraction_from_log = True
        elif kind == 'complete':
            if self._active_step_id:
                self._finish_dynamic_step(self._active_step_id)
            for stage_num in range(1, len(STAGE_NAMES) + 1):
                self._complete_progress_stage(stage_num)
            for s in self._dynamic_stages:
                if s['status'] in ('pending', 'running'):
                    s['status'] = 'done'
                    s['fraction'] = 1.0
                    self._sync_dynamic_row_visual(s['id'])
            self.current_step_label.setText(tr("All workflow steps completed"))
        self._refresh_workflow_progress()

    def _complete_progress_stage(self, stage):
        legacy_ids = ('frames', 'sync', 'slam', 'sfm', 'masks', 'colorize', 'colmap_3dgs')
        index = stage - 1
        if 0 <= index < len(legacy_ids):
            dyn = self._find_dynamic_stage(legacy_ids[index])
            if dyn is not None and dyn['status'] != 'cached':
                dyn['status'] = 'done'
                dyn['fraction'] = 1.0
                self._sync_dynamic_row_visual(dyn['id'])
        self._record_legacy_stage_timing(stage)

    def _refresh_workflow_progress(self):
        if self._workflow_started_at is None:
            return
        now = time.monotonic()
        elapsed_total = max(0.0, now - self._workflow_started_at)
        active_list = [s for s in self._dynamic_stages if s['status'] not in ('cached', 'skipped')]
        if not active_list:
            self.overall_progress_bar.setValue(0)
            self.overall_progress_label.setText(tr("Overall progress: 0%"))
            return

        current_remaining = 0.0
        cur_index = -1
        weights = [max(1.0, float(s.get('estimated_seconds', 10.0))) for s in active_list]
        fractions = [1.0 if s['status'] == 'done' else float(s.get('fraction', 0.0)) for s in active_list]

        for idx, s in enumerate(active_list):
            if s['id'] == self._active_step_id and s['status'] == 'running':
                cur_index = idx
                stage_elapsed = max(0.0, now - (self._stage_started_at or now))
                estimate = weights[idx]
                if stage_elapsed > 0.9 * estimate:
                    estimate = stage_elapsed / 0.9
                    s['estimated_seconds'] = estimate
                    weights[idx] = estimate
                log_fraction = min(0.97, self._log_fraction) if self._stage_fraction_from_log else 0.0
                fraction = max(self._stage_fraction, log_fraction, min(0.95, stage_elapsed / estimate))
                self._stage_fraction = fraction
                s['fraction'] = fraction
                fractions[idx] = fraction
                self._sync_dynamic_row_visual(s['id'])
                current_remaining = estimate * (1.0 - fraction)
                if self._log_fraction_start is not None and self._log_fraction < 1.0:
                    started, start_fraction = self._log_fraction_start
                    progressed = self._log_fraction - start_fraction
                    if progressed > 0.05:
                        loop_remaining = (now - started) * (1.0 - self._log_fraction) / progressed
                        current_remaining = max(current_remaining, loop_remaining)
                break

        total_weight = max(1.0, sum(weights))
        overall = sum(w * f for w, f in zip(weights, fractions)) / total_weight
        percent = max(0, min(99, round(overall * 100)))
        self.overall_progress_bar.setValue(percent)
        self.overall_progress_label.setText(tr("Overall progress: {percent}%").format(percent=percent))

        if cur_index >= 0:
            future = sum(weights[cur_index + 1:])
            remaining = current_remaining + future
            estimate_text = tr("Estimated left: about {time}").format(time=self._format_duration(remaining))
        else:
            remaining = max(0.0, total_weight - elapsed_total)
            estimate_text = tr("Estimated remaining: about {time}").format(time=self._format_duration(remaining))
        self.eta_label.setText(f"{self._format_duration(elapsed_total)} elapsed · {estimate_text}")

    @staticmethod
    def _format_duration(seconds):
        seconds = max(0, int(round(seconds)))
        hours, rem = divmod(seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            return f"{hours}h {minutes:02d}m"
        if minutes:
            return f"{minutes}m {seconds:02d}s"
        return f"{seconds}s"

    def _on_error_occurred(self, err: str):
        self.log_console.appendPlainText(f"\n[ERROR] {err}\n")

    def retranslate_ui(self):
        """Update all text elements dynamically when the language changes."""
        self.header_title.setText(tr("Unified LiDAR-Camera Studio"))
        self.header_subtitle.setText(
            tr("Automated end-to-end pipeline: Inputs Selection → FAST-LIVO2 SLAM → "
               "Time Sync → Point Cloud Colorization → 3DGS Deliverables")
        )
        self.inputs_title.setText(tr("1. Input Datasets & Destination"))
        self.bag_label.setText(tr("LiDAR ROS Bag (.bag):"))
        self.bag_input.setPlaceholderText(tr("Select merged or raw ROS1 bag file (.bag)..."))
        self.btn_browse_bag.setText(tr("Browse"))
        self.image_bag_label.setText(tr("Front Camera Bag (.bag):"))
        self.image_bag_input.setPlaceholderText(tr("Optional IMAGE_*.bag for front camera & VIO..."))
        self.btn_browse_image_bag.setText(tr("Browse"))
        self.use_bag_images_chk.setText(tr_button("Use Bag images in Colorization & 3DGS"))
        self.gps_file_label.setText(tr("GPS / RTK file:"))
        self.gps_file_input.setPlaceholderText(tr("Optional GPS_*.bag or RTK_*.bin / NMEA file from the scanner..."))
        self.btn_browse_gps.setText(tr("Browse"))
        self.insv_label.setText(tr("360° Video (.insv / .mp4):"))
        self.insv_input.setPlaceholderText(tr("Select 360° video (.insv or .mp4)..."))
        self.btn_browse_insv.setText(tr("Browse"))
        self.dual_insv_chk.setText(tr("Allow two separate lens files (dual-file 360° camera)"))
        self.aux_label.setText(tr("Auxiliary Camera:"))
        self.aux_input.setPlaceholderText(tr("No auxiliary cameras configured."))
        self.btn_add_source.setText(tr("Add Camera Source..."))
        self.btn_clear_source.setText(tr("Clear All"))
        self._refresh_aux_sources_ui()
        self._update_out_label()
        self.out_input.setPlaceholderText(tr("Select output folder or open/create a .lc360 project via File menu..."))
        self.btn_browse_out.setText(tr("Browse"))

        self.config_title.setText(tr("2. Pipeline Processing Options"))
        self.scanner_label.setText(tr("Scanner Hardware Preset:"))
        self.lio_switch.setText(tr("Enable LiDAR + IMU Odometry (Fast LIO)"))
        self.lio_switch.setOnText(tr("LiDAR + IMU (LIO)"))
        self.lio_switch.setOffText(tr("LiDAR + camera + IMU (VIO)"))
        self.threads_caption.setText(tr("CPU Threads:"))
        self.lidar_caption.setText(tr("LiDAR Topic:"))
        self.imu_caption.setText(tr("IMU Topic:"))
        self.auto_sync_chk.setText(tr("Auto IMU Gyro Cross-Correlation"))
        self.dt_caption.setText(tr("Manual Δt (s):"))
        self.fps_caption.setText(tr("Extraction FPS:"))
        self.fps_spin.setToolTip(tr("Extraction rate is capped by the source video. For a 2 fps timelapse, use 2; a higher value does not create extra frames."))
        self.trim_chk.setText(tr("Trim dataset"))
        self.trim_start_label.setText(tr("Start at (s):"))
        self.trim_end_label.setText(tr("Keep until (s, 0 = end):"))
        self.trim_timebase_label.setText(tr("Time reference:"))
        self.trim_timebase_combo.setItemText(0, tr("LiDAR / Real time (s)"))
        self.trim_timebase_combo.setItemText(1, tr("Video playback (player timeline)"))
        self.trim_timebase_combo.setToolTip(tr("Choose whether Start/Keep until values are real-world LiDAR seconds or video player timeline seconds (useful for timelapses)."))
        self.btn_export_trim.setText(tr("Save Trimmed..."))
        self.btn_chunk_dataset.setText(tr("Divide in Chunks..."))
        self._update_trim_preview()
        self.method_label.setText(tr("Colorization & Recalibration:"))

        cur_idx = self.method_combo.currentIndex()
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        self.method_combo.addItems([
            tr("Reconstruction-based colorization"),
            tr("Trajectory-based colorization"),
            tr("Compare both methods")
        ])
        self.method_combo.setCurrentIndex(cur_idx)
        self.method_combo.blockSignals(False)

        self.photometric_caption.setText(tr("Photometric compensation:"))
        photo_idx = self.photometric_combo.currentIndex()
        self.photometric_combo.blockSignals(True)
        self.photometric_combo.setItemText(0, tr("Off"))
        self.photometric_combo.setItemText(1, tr("Log-linear"))
        self.photometric_combo.setItemText(2, tr("PPISP + bilateral grid"))
        self.photometric_combo.setCurrentIndex(photo_idx)
        self.photometric_combo.blockSignals(False)
        self.photometric_params_caption.setText(tr("Photometric parameters:"))
        self.photometric_params_input.setPlaceholderText(tr("Optional fitted JSON file"))
        self.photometric_params_btn.setText(tr("Browse"))
        self._update_photometric_controls()

        self.recalibrate_chk.setText(tr("Auto-Recalibrate Spatial Extrinsics from SfM Alignment"))
        self.rig_profile_label.setText(tr("Rig profile:"))
        self.btn_new_rig.setText(tr("New..."))
        self.btn_manage_rigs.setText(tr("Manage..."))
        self.rig_refine_label.setText(tr("Rig refinement:"))
        for index, (text, _mode) in enumerate(RIG_REFINE_CHOICES):
            self.rig_refine_combo.setItemText(index, tr(text))
        self.time_window_label.setText(tr("Time window (s):"))
        self.remove_dynamic_chk.setText(tr("Remove moving objects and people from the point cloud"))
        self.coverage_mode_label.setText(tr("Image coverage (Post-SfM):"))
        cov_labels = (
            "Off (use all images)",
            "Auto — Smart Coverage (LiDAR + Overlap)",
            "Auto — Distinct Cameras (Overlap)",
            "Auto — Every N-th image",
            "Auto — Random %",
            "Manual selection",
        )
        cov_idx = self.coverage_mode_combo.currentIndex()
        self.coverage_mode_combo.blockSignals(True)
        for i, text in enumerate(cov_labels):
            self.coverage_mode_combo.setItemText(i, tr(text))
        self.coverage_mode_combo.setCurrentIndex(cov_idx)
        self.coverage_mode_combo.blockSignals(False)
        self.coverage_overlap_label.setText(tr("Max overlap:"))
        self.coverage_views_label.setText(tr("Views/point:"))
        self.coverage_every_n_label.setText(tr("Every N:"))
        self.coverage_percent_label.setText(tr("Keep:"))
        self.coverage_scope_label.setText(tr("Apply to:"))
        self.coverage_scope_combo.setItemText(0, tr("Colorization + 3DGS + Dense/Mesh"))
        self.coverage_scope_combo.setItemText(1, tr("3DGS + Dense/Mesh only"))
        self.btn_camera_selector.setText(tr("Select Images..."))
        self._update_rig_tooltips()
        self.mask_persons_chk.setText(tr("Generate masks"))
        self.mask_persons_chk.setToolTip(tr("RF-DETR masks people; use Mask settings to mark your scanner or mount."))
        self.mask_backend_label.setText(tr("Mask backend:"))
        self.mask_backend_combo.setItemText(0, tr("Vulkan"))
        self.mask_backend_combo.setItemText(1, tr("TensorRT"))
        self._update_mask_backend_tooltip()
        shapes = sum(sum(map(len, self.mask_config[key].values()))
                     for key in ('rectangles', 'ellipses', 'polygons')) if self.mask_config else 0
        self.mask_settings_btn.setText(tr('Mask settings ({n} shapes)').format(n=shapes) if self.mask_config else tr('Mask settings...'))
        if self._mask_downloader is None:
            self._refresh_mask_resource_state()
        self.operator_radius_caption.setText(tr("Operator removal radius (m):"))
        self.operator_radius_spin.setToolTip(tr("0 disables geometry removal. A positive radius enables person masks and protects dense planar surfaces such as doors and walls."))
        self.vulkan_chk.setText(tr("Use Vulkan for point-cloud colorization"))
        self.vulkan_chk.setToolTip(tr("This setting accelerates point-cloud colorization. Choose the RF-DETR mask backend separately above."))
        self.process_gps_chk.setText(tr("Automatically georeference using GPS (scanner GPS/RTK or INSV, when available)"))
        self.output_title.setText(tr("3. Deliverables of this run"))
        self.output_subtitle.setText(tr("Reusable project data is saved inside your .lc360 file. Final deliverables (PLY/PCD, 3DGS dataset, dense cloud, mesh) are written to the deliverables folder next to it."))
        self.deliverables_dir_label.setText(tr("Deliverables folder:"))
        if self.active_project_file is None:
            self.deliverables_dir_input.setPlaceholderText(tr("Folder where final PLY, 3DGS, dense cloud, and mesh are written..."))
        self.btn_browse_deliverables.setText(tr("Browse"))
        self.btn_open_deliverables.setToolTip(tr("Open deliverables folder"))
        self.chk_ply.setText(tr("Export Colored Point Cloud (.PLY)"))
        self.chk_pcd.setText(tr("Export Colored Point Cloud (.PCD)"))
        self.chk_colmap.setText(tr("Metric-Scaled 3DGS COLMAP Dataset"))
        self.chk_dense.setText(tr("Dense photogrammetry from the fisheye photos (OpenMVS, optional)"))
        for index, (label, _) in enumerate(DENSE_QUALITY_CHOICES):
            self.dense_quality_combo.setItemText(index, tr(label))
        self.chk_dense_mesh.setText(tr("Textured mesh (GLB)"))
        self.chk_dense_mesh_opt.setText(tr("Optimize GLB (Web/Draco)"))
        for program, name in (('realityscan', 'RealityScan'), ('metashape', 'Metashape')):
            self._photogrammetry_buttons[program].setText(tr("Open in {program}...", program=name))
        self._toggle_seed_export_controls()
        self.seed_percent_label.setText(tr("3DGS LiDAR seed export:"))
        self.seed_percent_slider.setToolTip(tr("Choose the percentage of LiDAR points to include in the 3DGS seed."))
        self.seed_percent_spin.setToolTip(tr("Type the percentage of LiDAR points to include in the 3DGS seed."))
        self._update_seed_point_estimate()
        self.georef_formats_label.setText(tr("Automatic georeferenced cloud formats:"))
        self.gps_formats_label.setText(tr("GPS metadata formats (select one or more):"))
        self.chk_gps_geojson.setText(tr("GeoJSON"))
        self.chk_gps_gpx.setText(tr("GPX"))
        self.chk_gps_csv.setText(tr("CSV"))
        self.btn_export_project.setText(tr("Export from project..."))
        self.btn_export_project.setToolTip(tr("Write PCD, LAZ/LAS, georeferenced cloud, GPS track, trajectory, LichtFeld Studio LiDAR dataset or .MCAP from an existing project."))
        self.btn_run.setText(tr("Start Unified Workflow"))
        self.btn_cancel.setText(tr_button("Cancel & Save"))
        self.log_title.setText(tr("Live Workflow Execution Console"))
        self.btn_clear_log.setToolTip(tr("Clear visible log (saved file remains)"))
        self.btn_export_log.setToolTip(tr("Export log..."))

        if not self.runner.is_busy:
            self.status_title.setText(tr("Status: Ready"))
            self.status_desc.setText(tr("Select a LiDAR bag plus a camera source (INSV video or image bag), then click 'Start Unified Workflow'."))
            self._refresh_execution_plan_preview()
