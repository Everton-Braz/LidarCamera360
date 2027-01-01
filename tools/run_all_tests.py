"""Run every tests/test_*.py file in an isolated pytest subprocess.

Isolating each file avoids cross-test PyQt6/qfluentwidgets C++ teardown crashes
on Windows while running up to 4 files in parallel for fast full-suite checks.

Usage:
    python tools/run_all_tests.py
    python tools/run_all_tests.py --workers 4 --timeout 180
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"

_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)\b")


def _parse_counts(output: str) -> dict[str, int]:
    counts: dict[str, int] = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    summary_line = ""
    for ln in reversed(lines):
        if _COUNT_RE.search(ln) and (" in " in ln or ln.startswith("=")):
            summary_line = ln
            break
    if not summary_line:
        return counts
    for num_s, kind in _COUNT_RE.findall(summary_line):
        num = int(num_s)
        if kind in ("error", "errors"):
            counts["errors"] += num
        elif kind in counts:
            counts[kind] += num
    return counts


def _run_file(path: Path, timeout: int) -> dict:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["PYTHONUTF8"] = "1"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-m", "pytest", str(path), "-q", "--tb=short"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        counts = _parse_counts(proc.stdout or "")
        return {
            "file": path.name,
            "returncode": proc.returncode,
            "seconds": round(dt, 2),
            "counts": counts,
            "tail": "" if proc.returncode == 0 else combined[-1800:],
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        dt = time.perf_counter() - t0
        return {
            "file": path.name,
            "returncode": -1,
            "seconds": round(dt, 2),
            "counts": {"passed": 0, "failed": 0, "errors": 0, "skipped": 0},
            "tail": f"TIMEOUT after {timeout}s",
            "timeout": True,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all pytest files in isolated subprocesses.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    files = sorted(TESTS_DIR.glob("test_*.py"))
    if not files:
        print("No test files found.", file=sys.stderr)
        return 2

    t_start = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_run_file, f, args.timeout): f for f in files}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            status = "PASS" if res["returncode"] == 0 else ("TIMEOUT" if res["timeout"] else f"FAIL({res['returncode']})")
            c = res["counts"]
            print(
                f"[{status:7s}] {res['file']:<42s} {res['seconds']:6.2f}s  "
                f"p={c['passed']} f={c['failed']} e={c['errors']} s={c['skipped']}",
                flush=True,
            )

    results.sort(key=lambda r: r["file"])
    totals = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    failed_files = []
    for r in results:
        for k in totals:
            totals[k] += r["counts"][k]
        if r["returncode"] != 0:
            failed_files.append(r)

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "files_total": len(results),
        "files_passed": len(results) - len(failed_files),
        "files_failed": len(failed_files),
        "elapsed_seconds": elapsed,
        "totals": totals,
    }
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    if failed_files:
        print("\nFAILED FILES:")
        for r in failed_files:
            print(f"\n--- {r['file']} (rc={r['returncode']}) ---")
            print(r["tail"])

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return 0 if not failed_files else 1


if __name__ == "__main__":
    raise SystemExit(main())
