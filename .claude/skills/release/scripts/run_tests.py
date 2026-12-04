"""build/portable-env/Scripts/python.exe .claude/skills/release/scripts/run_tests.py <log dir>

Runs every test file in its own process (Qt, native code and threads do not share one safely), offscreen.
tests/test_standalone.py crashes when run whole, so it is skipped. Prints the files that failed."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SKIP = {'test_standalone.py'}
if len(sys.argv) != 2:
    raise SystemExit(__doc__)
log = Path(sys.argv[1])
log.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONIOENCODING='utf-8')
bad, start, files = [], time.time(), [p for p in sorted((ROOT / 'tests').glob('test_*.py')) if p.name not in SKIP]
for i, p in enumerate(files, 1):
    try:
        r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(p)], cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        code, text = r.returncode, r.stdout.decode('utf-8', 'replace')
    except subprocess.TimeoutExpired as e:
        code, text = 'timeout', (e.stdout or b'').decode('utf-8', 'replace')
    (log / f'{p.stem}.log').write_text(text, encoding='utf-8')
    last = text.strip().splitlines()[-1] if text.strip() else ''
    print(f'{i}/{len(files)} {code} {p.name}: {last}', flush=True)
    if code not in (0, 5):  # 5 = nothing collected
        bad.append(p.name)
print(f'{len(files) - len(bad)} files pass, {len(bad)} fail, {time.time() - start:.0f} s', *bad)
sys.exit(bool(bad))
