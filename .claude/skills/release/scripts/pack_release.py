"""python pack_release.py <version, e.g. v0.5.0> <stage dir, e.g. build/release-v0.5.0>

Zips <stage>/LidarCamera360 and puts the zip, the folder and the portable exe in dist/. What was in dist/ is renamed,
never deleted. Prints the SHA-256 lines for the release notes."""
import hashlib
import shutil
import sys
import time
import zipfile
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
version, stage = sys.argv[1], Path(sys.argv[2])
dist, src = Path('dist'), stage / 'LidarCamera360'
zip_path, exe = dist / f'LidarCamera360-{version}-windows-x64.zip', dist / 'LidarCamera360_portable.exe'
assert src.is_dir() and (stage / exe.name).is_file(), f'{stage} lacks the folder or the portable exe'
stamp = time.strftime('%Y%m%d-%H%M%S')
for old in (zip_path, exe, dist / 'LidarCamera360'):
    if old.exists():
        old.rename(old.with_name(f'{old.name}.previous-{stamp}'))
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as f:
    for p in sorted(src.rglob('*')):
        if p.is_file():
            f.write(p, (Path(src.name) / p.relative_to(src)).as_posix())
with zipfile.ZipFile(zip_path) as f:
    assert f.testzip() is None, 'the zip is damaged'
    print(len(f.namelist()), 'files in the zip')
shutil.copy2(stage / exe.name, exe)
shutil.copytree(src, dist / src.name)
for p in (zip_path, exe, dist / 'OpenMVS-fisheye-source.zip'):
    with open(p, 'rb') as f:
        print(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {p.name}", flush=True)
