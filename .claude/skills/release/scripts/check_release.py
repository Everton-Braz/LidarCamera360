"""python check_release.py <version, e.g. v0.5.0>

Read-only checks before publishing: version strings, changelog, notes, checksums of dist/, git state, private
information in the texts. Words that must never appear (one per line) are read from promo/private_words.txt (local).
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2 or not re.fullmatch(r'v\d+\.\d+\.\d+', sys.argv[1]):
    raise SystemExit(__doc__)
version, num = sys.argv[1], sys.argv[1][1:]
ROOT = Path(__file__).resolve().parents[4]
to_fix = 0


def say(ok, text):
    global to_fix
    to_fix += not ok
    print('ok   ' if ok else 'FIX  ', text)


def read(name):
    p = ROOT / name
    return p.read_text(encoding='utf-8', errors='replace') if p.is_file() else ''


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, encoding='utf-8').stdout.strip()


for name, want in (('raven_app/__init__.py', f"__version__ = '{num}'"), ('native/CMakeLists.txt', f'VERSION {num} '),
                   ('native/main.cpp', f'fastlivo2 native {num}'), ('README.md', f'releases/tag/{version}'),
                   ('CHANGELOG.md', f'## [{version}]')):
    say(want in read(name), f'{name}: {want}')
notes = read(f'docs/releases/{version}.md')
say(bool(notes), f'docs/releases/{version}.md exists')
say('limitation' in notes.lower(), 'the notes have known limitations')
built = None
for name in (f'LidarCamera360-{version}-windows-x64.zip', 'LidarCamera360_portable.exe', 'OpenMVS-fisheye-source.zip'):
    p = ROOT / 'dist' / name
    if not p.is_file():
        say(False, f'dist/{name} is missing')
        continue
    with open(p, 'rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    say(f'{digest}  {name}' in notes, f'dist/{name}: SHA-256 is in the notes')
    if name.startswith('LidarCamera360-'):
        built = p.stat().st_mtime
branch = git('branch', '--show-current')
say(branch in ('dev', 'main'), f'branch {branch}')
say(not git('status', '--porcelain'), 'working tree clean')
last_code = git('log', '-1', '--format=%ct %h', '--', '.', ':!docs', ':!tests', ':!.claude', ':!*.md')
if built and last_code:
    say(int(last_code.split()[0]) <= built, f'binaries are newer than the last code commit ({last_code.split()[1]})')
say(not git('tag', '-l', version), f'tag {version} does not exist yet')
print('      ', len(git('log', '--oneline', 'origin/main..HEAD').splitlines()), 'commits ahead of origin/main')

words = [w.strip() for w in read('promo/private_words.txt').splitlines() if w.strip() and not w.startswith('#')]
if not words:
    print('       promo/private_words.txt is missing: names are not searched for')
patterns = [(re.escape(w), w) for w in words] + [
    (r'[A-Z]:[\\/]+Users[\\/]+\w', 'personal path'),
    (r'[\w.+-]+@(?!anthropic)[\w-]+\.\w{2,}', 'e-mail'),
    (r'-?\b\d{1,2}\.\d{5,}\s*[,; ]\s*-?\d{1,3}\.\d{5,}', 'coordinates')]
promo = ROOT / 'promo' / version
texts = [ROOT / 'README.md', ROOT / 'CHANGELOG.md', ROOT / 'docs' / 'releases' / f'{version}.md', promo / 'posts.md',
         promo / 'banner.json', *(promo / 'film' / 'src').glob('*.rs'),
         *(ROOT / '.claude' / 'skills' / 'release').rglob('*.md')]
for p in texts:
    for i, line in enumerate(read(p.relative_to(ROOT)).splitlines(), 1):
        for rx, what in patterns:
            if re.search(rx, line, re.I):
                say(False, f'{p.relative_to(ROOT).as_posix()}:{i}: {what}: {line.strip()[:90]}')
print('ready' if not to_fix else f'{to_fix} to fix')
sys.exit(bool(to_fix))
