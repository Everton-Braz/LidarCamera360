"""Exhaustive headless QA matrix for LidarCamera360 v0.5.0.

Covers:
1. CLI root --version, --help, and --headless guard.
2. Every documented CLI subcommand (--help returns 0, no import crashes).
3. Deliberate invalid / malicious CLI arguments (fail gracefully, no unhandled traceback).
4. Functional headless smoke tests (doctor JSON, profile CRUD read/validate, extract-gps
   valid + no-fix NMEA, gui --smoke-test, .lc360 validation/clean/compact).
5. Static i18n completeness and format-placeholder audit against locales/pt-BR.json.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pytest

from raven_app import __version__
from raven_app.project import write_project
from raven_app.project_archive import create_empty_lc360_archive, is_lc360_archive
from raven_app.project_validate import validate_project

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "lidarcamera360.py"

ALL_SUBCOMMANDS = [
    "gui",
    "doctor",
    "download-mask-resources",
    "extract-insv",
    "extract-insv-frame",
    "extract-gps",
    "mask-persons",
    "photometric-fit",
    "georeference",
    "inspect-bag",
    "export-bag",
    "slam",
    "calibrate",
    "refine-3dgs-poses",
    "profile",
    "colorize",
    "workflow",
    "mcp",
    "update",
    "feedback",
    "bug-report",
    "export",
    "clean",
    "dense",
    "select-cameras",
    "photogrammetry-export",
    "lichtfeld-export",
    "lichtfeld-mcap-export",
    "lichtfeld-apply-slam-calib",
    "optimize-glb",
    "trim",
    "chunk",
    "compact",
]


def _run_cli(*args: str, cwd: Path | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        cwd=str(cwd or ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _assert_no_traceback(proc: subprocess.CompletedProcess[str], args: tuple[str, ...]) -> None:
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert "Traceback (most recent call last)" not in combined, (
        f"Unhandled traceback for CLI args {args}:\n{combined}"
    )


class TestCliRootAndHelp:
    def test_version_matches_package(self):
        proc = _run_cli("--version")
        assert proc.returncode == 0, proc.stderr
        assert __version__ in (proc.stdout + proc.stderr)
        _assert_no_traceback(proc, ("--version",))

    def test_root_help_lists_all_subcommands(self):
        proc = _run_cli("--help")
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout + proc.stderr
        for cmd in ALL_SUBCOMMANDS:
            assert cmd in out, f"Subcommand '{cmd}' missing from --help output"

    def test_headless_without_subcommand_exits_2(self):
        proc = _run_cli("--headless")
        assert proc.returncode == 2, f"Expected exit 2, got {proc.returncode}: {proc.stdout} {proc.stderr}"
        _assert_no_traceback(proc, ("--headless",))

    @pytest.mark.parametrize("subcmd", ALL_SUBCOMMANDS)
    def test_subcommand_help(self, subcmd: str):
        proc = _run_cli(subcmd, "--help")
        assert proc.returncode == 0, f"{subcmd} --help failed ({proc.returncode}): {proc.stderr}"
        assert "usage:" in (proc.stdout + proc.stderr).lower()
        _assert_no_traceback(proc, (subcmd, "--help"))


class TestCliInvalidInputs:
    @pytest.mark.parametrize(
        "args",
        [
            ("--headless", "nonexistent-command"),
            ("--headless", "colorize", "--dataset", "__missing_dir__", "--fps", "nan"),
            ("--headless", "colorize", "--dataset", "__missing_dir__", "--fps", "-1"),
            ("--headless", "extract-insv", "--insv", "__missing__.insv", "--output", "__out__"),
            ("--headless", "extract-gps", "--insv", "__missing__.insv"),
            ("--headless", "inspect-bag", "--bag", "__missing__.bag"),
            ("--headless", "profile", "show", "__no_such_profile__"),
            ("--headless", "select-cameras", "--dataset", "__missing_dir__", "--mode", "bogus"),
            ("--headless", "optimize-glb", "--input", "__missing__.glb"),
            ("--headless", "compact", "--project", "__missing__.lc360"),
            ("--headless", "clean", "--dataset", "__missing_dir__", "--dry-run"),
            ("--headless", "workflow", "--bag", "__missing__.bag", "--video", "__missing__.insv", "--scanner", "bogus_scanner"),
        ],
    )
    def test_invalid_inputs_fail_gracefully(self, args: tuple[str, ...], tmp_path: Path):
        proc = _run_cli(*args, cwd=tmp_path)
        assert proc.returncode != 0, f"Expected non-zero exit for invalid args {args}, got 0"
        _assert_no_traceback(proc, args)


class TestHeadlessFunctionalSmoke:
    def test_doctor_json_schema(self):
        proc = _run_cli("--headless", "doctor", timeout=45)
        assert proc.returncode == 0, proc.stderr
        _assert_no_traceback(proc, ("--headless", "doctor"))
        data = json.loads(proc.stdout)
        assert isinstance(data, dict)
        assert "native_exit_code" in data or "pyav" in data or "platform" in data

    def test_gui_smoke_test_offscreen(self):
        # gui --smoke-test opens the OpenGL 3D viewer, so it needs the native QPA backend.
        env = os.environ.copy()
        env.pop("QT_QPA_PLATFORM", None)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [sys.executable, str(ENTRY), "gui", "--smoke-test"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert '"gui_ready": true' in proc.stdout, proc.stdout

    def test_profile_list_and_raven_max(self):
        proc_list = _run_cli("--headless", "profile", "list")
        assert proc_list.returncode == 0, proc_list.stderr
        assert "raven_max" in (proc_list.stdout + proc_list.stderr).lower()

        proc_show = _run_cli("--headless", "profile", "show", "raven_max")
        assert proc_show.returncode == 0, proc_show.stderr
        out = proc_show.stdout + proc_show.stderr
        assert "cam2" in out and "cam3" in out

    def test_extract_gps_valid_and_no_fix_nmea(self, tmp_path: Path):
        def _nmea(body: str) -> str:
            chk = 0
            for ch in body:
                chk ^= ord(ch)
            return f"${body}*{chk:02X}\r\n"

        valid_nmea = tmp_path / "RTK_valid.nmea"
        valid_nmea.write_text(
            _nmea("GPGGA,120000.00,2330.0000,S,04630.0000,W,4,12,0.7,760.0,M,0.0,M,,")
            + _nmea("GPRMC,120000.00,A,2330.0000,S,04630.0000,W,1.2,90.0,010126,0.0,W")
            + _nmea("GPGGA,120005.00,2330.0100,S,04630.0100,W,4,12,0.7,760.5,M,0.0,M,,")
            + _nmea("GPRMC,120005.00,A,2330.0100,S,04630.0100,W,1.2,90.0,010126,0.0,W"),
            encoding="ascii",
        )
        empty_nmea = tmp_path / "RTK_nofix.nmea"
        empty_nmea.write_text(
            _nmea("GPGGA,120000.00,,,,,0,00,99.9,,,,,,"),
            encoding="ascii",
        )

        # Call scanner_gps directly (fast, deterministic)
        from raven_app.scanner_gps import read_scanner_gps

        res_ok = read_scanner_gps(valid_nmea)
        assert res_ok is not None
        assert res_ok.get("status") in ("ok", "valid") or len(res_ok.get("fixes", [])) >= 2, res_ok

        res_empty = read_scanner_gps(empty_nmea)
        assert res_empty is not None
        assert res_empty.get("status") == "no_valid_gps" or len(res_empty.get("fixes", [])) == 0, res_empty

    def test_lc360_valid_and_corrupted_handling(self, tmp_path: Path):
        archive = tmp_path / "Sample.lc360"
        create_empty_lc360_archive(archive, {"scanner": "raven", "app_version": __version__})
        assert archive.is_file()
        assert is_lc360_archive(archive)

        report_ok = validate_project(archive)
        assert report_ok is not None

        corrupt = tmp_path / "Corrupt.lc360"
        corrupt.write_bytes(b"NOT_A_VALID_ZIP_OR_LC360_PAYLOAD_123456")
        assert not is_lc360_archive(corrupt)
        # Validate must report invalid cleanly without crashing with zipfile internals
        try:
            report_bad = validate_project(corrupt)
            assert not getattr(report_bad, "ok", True) or (isinstance(report_bad, dict) and not report_bad.get("ok", True))
        except (ValueError, OSError, zipfile.BadZipFile):
            pass

    def test_clean_dry_run_on_minimal_project(self, tmp_path: Path):
        import numpy as np
        from raven_app.dense_fusion import write_ply

        proj = tmp_path / "MinimalProj"
        (proj / "deliverables").mkdir(parents=True)
        write_ply(proj / "deliverables" / "cloud.ply", np.array([[0.0, 0.0, 0.0]]), np.array([[255, 0, 0]], np.uint8))
        write_project(proj, dt_sync=0.0, scanner="raven", app_version=__version__)
        proc = _run_cli("--headless", "clean", "--project", str(proj), "--dry-run", cwd=tmp_path)
        _assert_no_traceback(proc, ("clean", "--dry-run"))
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


class TestI18nAudit:
    @staticmethod
    def _extract_tr_keys() -> dict[str, list[str]]:
        keys: dict[str, list[str]] = {}
        for py_file in sorted((ROOT / "raven_app").rglob("*.py")):
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(src, filename=str(py_file))
            except SyntaxError:
                continue
            rel = str(py_file.relative_to(ROOT))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                    if name == "tr" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        key = node.args[0].value
                        if key.strip():
                            keys.setdefault(key, []).append(f"{rel}:{node.lineno}")
        return keys

    def test_pt_br_json_valid_and_placeholders_match(self):
        locale_path = ROOT / "locales" / "pt-BR.json"
        assert locale_path.is_file()
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 100

        placeholder_re = re.compile(r"\{([a-zA-Z0-9_.:!%+-]*)\}")
        mismatches = []
        for en_key, pt_val in data.items():
            if not isinstance(pt_val, str):
                mismatches.append(f"Non-string value for {en_key!r}: {type(pt_val).__name__}")
                continue
            en_ph = sorted(placeholder_re.findall(en_key))
            pt_ph = sorted(placeholder_re.findall(pt_val))
            if en_ph != pt_ph:
                mismatches.append(f"Placeholder mismatch: {en_key!r} {en_ph} vs {pt_val!r} {pt_ph}")

        assert not mismatches, "pt-BR.json placeholder/type issues:\n" + "\n".join(mismatches[:30])

    def test_pt_br_coverage_report(self):
        locale_path = ROOT / "locales" / "pt-BR.json"
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        used = self._extract_tr_keys()
        missing = sorted(k for k in used if k not in data)

        # Write report so QA and developers can inspect exact missing keys
        out_dir = ROOT / "artifacts" / "qa_v050"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "i18n_missing_pt_br.json").write_text(
            json.dumps(
                {
                    "total_tr_keys": len(used),
                    "translated": len(used) - len(missing),
                    "missing_count": len(missing),
                    "missing": {k: used[k][:3] for k in missing},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        # Allow us to see missing keys cleanly during QA report; flag if completely empty
        assert len(used) > 50
        # Enforce high pt-BR translation coverage (>= 98%)
        coverage = (len(used) - len(missing)) / max(1, len(used))
        assert coverage >= 0.98, (
            f"pt-BR translation coverage too low: {coverage:.1%} ({len(missing)}/{len(used)} missing). "
            f"See artifacts/qa_v050/i18n_missing_pt_br.json"
        )


class TestStaticUndefinedNames:
    def test_no_undefined_names_in_raven_app(self):
        import shutil

        ruff = shutil.which("ruff")
        if ruff is None:
            pytest.skip("ruff not installed")
        proc = subprocess.run(
            [ruff, "check", str(ROOT / "raven_app"), "--select", "F821,F822,F823"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert proc.returncode == 0, f"Undefined names detected in raven_app/:\n{proc.stdout}\n{proc.stderr}"
