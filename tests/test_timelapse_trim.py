"""Tests for timelapse playback-vs-capture trimming, bounds resolution, and UI integration."""
import json
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from raven_app import dataset_trim as dt

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_playback_capture_conversion_roundtrip(tmp_path, monkeypatch):
    video = tmp_path / "tl.insv"
    video.write_bytes(b"x")
    # 2 fps capture over 750s -> 1500 frames played at 30 fps (50s playback)
    n = 1500
    pts = np.arange(n, dtype=np.float64) / 30.0
    cap = np.arange(n, dtype=np.float64) * 0.5 + 0.03

    monkeypatch.setattr(dt, "capture_times", lambda p: cap)
    monkeypatch.setattr(dt, "_video_packets", lambda p: (pts, np.ones(n, dtype=bool)))

    t_cap = dt.playback_to_capture_sec(video, 32.0)
    assert t_cap == pytest.approx(32.0 * 30.0 * 0.5 + 0.03, abs=1e-6)
    assert dt.capture_to_playback_sec(video, t_cap) == pytest.approx(32.0, abs=1e-6)

    info = {
        "capture_times": cap,
        "playback_fps": 30.0,
        "playback_duration_sec": 50.0,
    }
    assert dt.estimate_timelapse_conversion(info, 32.0, from_playback=True) == pytest.approx(t_cap, abs=1e-6)
    assert dt.estimate_timelapse_conversion(info, t_cap, from_playback=False) == pytest.approx(32.0, abs=1e-6)


@pytest.mark.parametrize("dt_sync,expected_bag_end,expected_vid_start,expected_vid_end", [
    (-4.48, 484.48, 0.0, 480.0),
    (5.0, 475.0, 5.0, 480.0),
])
def test_trim_video_playback_bounds_no_extra_tail(tmp_path, monkeypatch, dt_sync, expected_bag_end, expected_vid_start, expected_vid_end):
    n = 1500
    pts = np.arange(n, dtype=np.float64) / 30.0
    cap = np.arange(n, dtype=np.float64) * 0.5
    calls = {}

    monkeypatch.setattr(dt, "get_bag_time_bounds", lambda p: (0, int(742e9), 742.0))
    monkeypatch.setattr(dt, "capture_times", lambda p: cap)
    monkeypatch.setattr(dt, "_video_packets", lambda p: (pts, np.ones(n, dtype=bool)))
    monkeypatch.setattr(dt, "write_gps_sidecar", lambda *a, **k: None)

    def fake_bag(src, dst, start_sec, end_sec, progress_callback=None):
        calls["bag"] = (start_sec, end_sec)
        return {"duration_seconds": end_sec - start_sec, "messages": 100}

    def fake_timelapse(src, dst, times, t_start, t_end, ffmpeg_bin="ffmpeg"):
        calls["video"] = (t_start, t_end)
        return {
            "duration_seconds": t_end - t_start,
            "playback_duration_seconds": 32.0,
            "start_sec": t_start,
            "frames": 960,
        }

    monkeypatch.setattr(dt, "slice_bag", fake_bag)
    monkeypatch.setattr(dt, "slice_timelapse_video", fake_timelapse)

    bag = tmp_path / "run.bag"
    insv = tmp_path / "vid.insv"
    bag.write_bytes(b"b")
    insv.write_bytes(b"v")

    res = dt.trim_dataset_synchronized(
        bag, insv, tmp_path / "out",
        trim_start_sec=0.0,
        end_at_sec=32.0,
        dt_sync=dt_sync,
        trim_time_base="video_playback",
    )

    assert calls["bag"][0] == pytest.approx(0.0)
    assert calls["bag"][1] == pytest.approx(expected_bag_end, abs=1e-3)
    assert calls["video"][0] == pytest.approx(expected_vid_start, abs=1e-3)
    assert calls["video"][1] == pytest.approx(expected_vid_end, abs=1e-3)
    assert res["trim_time_base"] == "video_playback"
    assert res["video_frames"] == 960
    assert res["video_playback_duration"] == pytest.approx(32.0)


def test_chunks_video_playback_bounds(tmp_path, monkeypatch):
    n = 1500
    pts = np.arange(n, dtype=np.float64) / 30.0
    cap = np.arange(n, dtype=np.float64) * 0.5
    bag_calls = []
    vid_calls = []

    monkeypatch.setattr(dt, "get_bag_time_bounds", lambda p: (0, int(742e9), 742.0))
    monkeypatch.setattr(dt, "capture_times", lambda p: cap)
    monkeypatch.setattr(dt, "_video_packets", lambda p: (pts, np.ones(n, dtype=bool)))
    monkeypatch.setattr(dt, "write_gps_sidecar", lambda *a, **k: None)

    def fake_bag(src, dst, start_sec, end_sec, progress_callback=None):
        bag_calls.append((start_sec, end_sec))
        return {"duration_seconds": end_sec - start_sec, "messages": 10}

    def fake_timelapse(src, dst, times, t_start, t_end, ffmpeg_bin="ffmpeg"):
        vid_calls.append((t_start, t_end))
        return {
            "duration_seconds": t_end - t_start,
            "playback_duration_seconds": (t_end - t_start) / 15.0,
            "start_sec": t_start,
            "frames": int((t_end - t_start) * 2),
        }

    monkeypatch.setattr(dt, "slice_bag", fake_bag)
    monkeypatch.setattr(dt, "slice_timelapse_video", fake_timelapse)

    bag = tmp_path / "run.bag"
    insv = tmp_path / "vid.insv"
    bag.write_bytes(b"b")
    insv.write_bytes(b"v")

    chunks = dt.split_dataset_into_chunks(
        bag, insv, tmp_path / "chunks",
        num_chunks=2, overlap_sec=20.0,
        trim_start_sec=0.0, end_at_sec=32.0,
        dt_sync=-4.0, trim_time_base="video_playback",
    )
    assert len(chunks) == 2
    assert bag_calls[0][0] == pytest.approx(0.0)
    assert bag_calls[-1][1] == pytest.approx(484.0, abs=1e-3)
    # Chunk 1 ends at ~252s bag -> ~248s video (not 252s)
    assert vid_calls[0][1] == pytest.approx(bag_calls[0][1] - 4.0, abs=1e-3)
    summary = json.loads((tmp_path / "chunks" / "chunks_manifest.json").read_text())
    assert summary["trim_time_base"] == "video_playback"


def test_slice_timelapse_video_handles_empty_keyframe_prefix_and_extra_packets(tmp_path, monkeypatch):
    src = tmp_path / "in.insv"
    dst = tmp_path / "out.insv"
    src.write_bytes(b"x")
    times = np.arange(10, dtype=np.float64) * 0.5
    src_pts = np.arange(10, dtype=np.float64) / 30.0
    # First 3 packets are NOT marked as keyframes
    src_key = np.array([False, False, False, True, False, False, False, False, False, False])
    # Simulate ffmpeg writing 8 packets instead of 6
    out_pts = np.arange(8, dtype=np.float64) / 30.0

    def fake_packets(path):
        if Path(path) == dst:
            return out_pts, np.ones(8, dtype=bool)
        return src_pts, src_key

    class Done:
        returncode, stderr = 0, ""

    monkeypatch.setattr(dt, "_video_packets", fake_packets)
    monkeypatch.setattr(dt.subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(dt, "get_video_duration", lambda p: 8.0 / 30.0)

    res = dt.slice_timelapse_video(src, dst, times, 1.0, 2.5)
    assert res["frames"] == 8
    sidecar = json.loads(Path(str(dst) + dt.SIDECAR_SUFFIX).read_text())
    assert len(sidecar["times"]) == 8
    assert res["playback_duration_seconds"] == pytest.approx(8.0 / 30.0)


def test_unified_workflow_ui_timelapse_detection_and_cli_flag(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    from raven_app.process_runner import ProcessRunner
    from raven_app.views.unified_workflow_view import UnifiedWorkflowView

    _app = QApplication.instance() or QApplication([])
    bag = tmp_path / "scan.bag"
    insv = tmp_path / "timelapse.insv"
    bag.write_bytes(b"b")
    insv.write_bytes(b"v")

    cap = np.arange(1477, dtype=np.float64) * 0.500453 + 0.033362
    fake_info = {
        "is_timelapse": True,
        "frame_count": 1477,
        "capture_duration_sec": float(cap[-1]),
        "playback_duration_sec": 49.28,
        "capture_fps": 2.0,
        "playback_fps": 30000.0 / 1001.0,
        "speedup": 15.0,
        "capture_times": cap,
    }
    monkeypatch.setattr(dt, "inspect_timelapse_timing", lambda p: fake_info if str(p) == str(insv) else None)

    runner = ProcessRunner()
    runner.start_job = Mock(return_value=True)
    view = UnifiedWorkflowView(runner)
    try:
        view.bag_input.setText(str(bag))
        view.insv_input.setText(str(insv))
        view.out_input.setText(str(tmp_path / "out"))

        assert view.trim_timebase_combo.currentData() == "video_playback"
        assert "15.0" in view.trim_info_label.text()

        view.trim_chk.setChecked(True)
        view.trim_start_spin.setValue(0.0)
        view.trim_end_spin.setValue(32.0)

        info_text = view.trim_info_label.text()
        assert "00:32" in info_text
        assert "960" in info_text

        view._start_workflow()
        args = runner.start_job.call_args.args[0]
        assert "--trim-end-at" in args
        assert args[args.index("--trim-time-base") + 1] == "video-playback"
    finally:
        view.close()


def test_real_riobranco_timelapse_0_to_32s_playback(tmp_path):
    base = Path(r"C:\Users\Everton-PC\Downloads\Lidou\20261203RioBranco")
    bag = base / "LIDAR_20261203RioBranco.bag"
    insv = base / "VID_20261203_142350_00_316.insv"
    if not bag.exists() or not insv.exists():
        pytest.skip("RioBranco dataset not present on machine")

    res = dt.trim_dataset_synchronized(
        bag_path=bag,
        video_path=insv,
        output_dir=tmp_path / "riobranco_0to32s_playback",
        trim_start_sec=0.0,
        end_at_sec=32.0,
        dt_sync=-4.480842,
        trim_time_base="video_playback",
    )
    assert 483.5 <= res["bag_duration"] <= 485.5
    assert 479.0 <= res["video_duration"] <= 481.0
    assert 31.5 <= res["video_playback_duration"] <= 32.5
    assert 950 <= res["video_frames"] <= 970
