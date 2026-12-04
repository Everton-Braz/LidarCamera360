"""Package the native estimator, app runtime and third-party notices."""
import argparse
import hashlib
import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raven_app.branding import APP_NAME


def main():
    p = argparse.ArgumentParser(description=f"Package {APP_NAME} into standalone Windows binary")
    p.add_argument('--vcpkg-root', type=Path, default=None, help="Path to vcpkg root (optional)")
    p.add_argument('--onefile', action='store_true', help="Package as single-file portable executable")
    p.add_argument('--bundle-spirula', action='store_true', help='Compatibility flag; Spirula is always bundled')
    p.add_argument('--incremental', action='store_true', help='Reuse PyInstaller analysis cache')
    p.add_argument('--with-person-masker', action='store_true', help='Bundle RF-DETR model and TensorRT runtime for offline masking (large)')
    p.add_argument('--dist-root', type=Path, default=ROOT / 'dist',
                   help='Destination root for the packaged app (default: dist)')
    a = p.parse_args()
    dist_root = a.dist_root.resolve()
    vcpkg = a.vcpkg_root or (Path(os.environ['VCPKG_ROOT']) if 'VCPKG_ROOT' in os.environ else None)

    # Validate required runtime modules are installed
    for module in ('PyQt6', 'numpy', 'scipy', 'cv2', 'av', 'qfluentwidgets',
                   'onnx',
                   'pyproj', 'laspy', 'lazrs', 'piexif', 'tifffile', 'jsonschema'):
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            raise SystemExit(f'{module} must be installed. Check requirements.txt.')

    native_dirs = [ROOT / 'build/native/Release', ROOT / 'bin']
    native = next((d for d in native_dirs if (d / 'fastlivo2.exe').is_file()), None)
    if native is None:
        raise SystemExit('Build the native engine first (fastlivo2.exe missing in build/ or bin/)')

    stage = ROOT / 'build/package-data'
    licenses = stage / 'licenses'
    licenses.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'FAST-LIVO2/LICENSE').is_file():
        shutil.copy2(ROOT / 'FAST-LIVO2/LICENSE', licenses / 'FAST-LIVO2.txt')
    # The project's own terms, the audit and the source locations of every GPL program.
    shutil.copy2(ROOT / 'LICENSE', licenses / 'LidarCamera360-MIT.txt')
    shutil.copy2(ROOT / 'THIRD_PARTY_NOTICES.md', licenses / 'THIRD_PARTY_NOTICES.md')
    for f in (ROOT / 'licenses').glob('*'):
        if f.is_file() and f.name != 'FAST-LIVO2-LICENSE.txt':
            shutil.copy2(f, licenses / f.name)

    for project in ('Sophus', 'rpg_vikit'):
        proj_dir = ROOT / 'build/deps-src' / project
        if proj_dir.is_dir():
            for f in proj_dir.rglob('*'):
                if f.is_file() and f.name.lower() in ('license', 'license.txt', 'copying'):
                    shutil.copy2(f, licenses / (project + '-' + str(f.relative_to(proj_dir)).replace('/', '_').replace('\\', '_')))

    if a.vcpkg_root and (a.vcpkg_root / 'installed/x64-windows/share').is_dir():
        for f in (a.vcpkg_root / 'installed/x64-windows/share').glob('*/copyright'):
            shutil.copy2(f, licenses / (f.parent.name + '.txt'))

    snapshots = {}
    for f in sorted((ROOT / 'FAST-LIVO2').rglob('*')):
        if f.is_file() and f.suffix in ('.cpp', '.h', '.yaml', '.txt'):
            snapshots[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (stage / 'source-manifest.json').write_text(json.dumps(snapshots, indent=2))

    cmd = [
        sys.executable, '-m', 'PyInstaller.utils.cliutils.makespec',
        '--name', APP_NAME,
        '--onefile' if a.onefile else '--onedir',
        '--windowed',
        '--specpath', str(ROOT / 'build'),
        '--paths', str(ROOT),
        '--collect-submodules', 'rosbags',
        '--collect-all', 'qfluentwidgets',
        '--collect-all', 'av',
        '--collect-all', 'pyproj',
        '--collect-all', 'laspy',
        '--collect-all', 'lazrs',
        '--collect-all', 'jsonschema',
        '--collect-all', 'tifffile',
        '--hidden-import', 'onnx',
        '--hidden-import', 'DracoPy',
        '--add-data', f'{ROOT / "FAST-LIVO2/config"};FAST-LIVO2/config',
        '--add-data', f'{ROOT / "calibracao_rigida_raven_insta360.json"};.',
        '--add-data', f'{ROOT / "raven_app/schema"};raven_app/schema',
        '--add-data', f'{stage};.',
    ]
    if (ROOT / 'assets/app.ico').is_file():
        cmd += ['--icon', str(ROOT / 'assets/app.ico')]
    if (ROOT / 'assets').is_dir():
        cmd += ['--add-data', f'{ROOT / "assets"};assets']
    if (ROOT / 'configs').is_dir():
        cmd += ['--add-data', f'{ROOT / "configs"};configs']
    if (ROOT / 'locales').is_dir():
        cmd += ['--add-data', f'{ROOT / "locales"};locales']
    # Conda-based Python keeps the stdlib SQLite and zstd runtimes outside its DLLs folder.
    sqlite = Path(sys.base_prefix) / 'Library/bin/sqlite3.dll'
    if sqlite.is_file():
        cmd += ['--add-binary', f'{sqlite};.']
    conda_zstd = Path(sys.base_prefix) / 'Library/bin/zstd.dll'
    if conda_zstd.is_file():
        cmd += ['--add-binary', f'{conda_zstd};.']
        bin_zstd = ROOT / 'bin/zstd.dll'
        if bin_zstd.is_file() and bin_zstd.read_bytes() != conda_zstd.read_bytes():
            shutil.copy2(conda_zstd, bin_zstd)

    added_binaries = set()
    def add_binary(src, dst='bin'):
        p = Path(src).resolve()
        if p not in added_binaries and p.is_file():
            added_binaries.add(p)
            cmd.extend(['--add-binary', f'{p};{dst}'])

    if (ROOT / 'docs/STANDALONE.md').is_file():
        cmd += ['--add-data', f'{ROOT / "docs/STANDALONE.md"};docs']

    rfdetr_source = ROOT / 'native/rfdetr_masker'
    masker_candidates = (ROOT / 'build/rfdetr-masker/Release/rfdetr-masker.exe',
                         ROOT / 'bin/rfdetr-masker.exe')
    masker_exe = next((path for path in masker_candidates if path.is_file()), None)
    if masker_exe is None:
        raise SystemExit('Build native/rfdetr_masker first (rfdetr-masker.exe is required for lazy RF-DETR downloads)')
    add_binary(masker_exe, 'bin')
    if rfdetr_source.is_dir():
        cmd += ['--add-data', f'{rfdetr_source};licenses/rfdetr/source']
    for notice in ('LICENSE', 'NVIDIA-TensorRT-LICENSE.txt', 'THIRD_PARTY_NOTICES.md'):
        source = rfdetr_source / notice
        if source.is_file():
            shutil.copy2(source, licenses / f'RF-DETR-{notice}')

    for name in ('torch', 'tensorflow', 'matplotlib', 'pandas', 'IPython', 'pytest', 'open3d', 'PyQt5', 'PySide6'):
        cmd += ['--exclude-module', name]

    for f in sorted(native.glob('*')):
        if f.suffix.lower() in ('.exe', '.dll'):
            add_binary(f, 'bin')

    mola_candidates = (ROOT / 'build/native/mola_tools/Release/mola_optimizer.exe',
                       ROOT / 'bin/mola_optimizer.exe')
    mola_exe = next((path for path in mola_candidates if path.is_file()), None)
    if mola_exe is not None:
        add_binary(mola_exe, 'bin')

    spirula = ROOT / 'spirula/spirula.exe'
    if not spirula.is_file():
        spirula = ROOT / 'bin/spirula.exe'
    if not spirula.is_file():
        raise SystemExit('Standalone build requires spirula/spirula.exe')
    add_binary(spirula, 'bin')
    for dependency in spirula.parent.glob('*.dll'):
        add_binary(dependency, 'bin')

    # Prefer the current standalone Vulkan target. The legacy native path can
    # contain an older RVC1/RVC2 protocol binary and would silently drop the
    # optional RVC3/RVC4 photometric payload during packaging.
    gpu_dirs = [ROOT / 'build/vulkan/Release', ROOT / 'build/native/vulkan_colorizer/Release', ROOT / 'bin']
    gpu = next((d for d in gpu_dirs if (d / 'vulkan_colorizer.exe').is_file()), None)
    if gpu is None:
        raise SystemExit('Build vulkan_colorizer before packaging')
    for binary in gpu.iterdir():
        if binary.suffix.lower() in ('.exe', '.dll'):
            add_binary(binary, 'bin')

    for shader in ('occlusion_zbuf', 'colorize_consensus', 'resolve_consensus'):
        source = gpu / 'shaders' / (shader + '.spv')
        if not source.is_file():
            source = ROOT / 'native/vulkan_colorizer/shaders' / (shader + '.spv')
        if not source.is_file():
            raise SystemExit(f'Missing compiled shader: {source}')
        cmd += ['--add-data', f'{source};bin/shaders']

    vulkan_mask_candidates = (ROOT / 'build/vulkan-rfdetr/Release/rfdetr-vulkan.exe',
                              ROOT / 'build/vulkan-rfdetr/rfdetr-vulkan.exe',
                              ROOT / 'bin/rfdetr-vulkan.exe')
    vulkan_masker = next((path for path in vulkan_mask_candidates if path.is_file()), None)
    if vulkan_masker is None:
        raise SystemExit('Build native/vulkan_rfdetr first (rfdetr-vulkan.exe is required for Vulkan RF-DETR masks)')
    add_binary(vulkan_masker, 'bin')
    vulkan_mask_shaders = ('ops.comp.spv', 'matmul.comp.spv', 'reduce.comp.spv')
    for shader in vulkan_mask_shaders:
        candidates = (vulkan_masker.parent / 'shaders' / shader,
                      vulkan_masker.parent / shader,
                      vulkan_masker.parent.parent / shader,
                      ROOT / 'native/vulkan_rfdetr/shaders' / shader)
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            raise SystemExit(f'Missing compiled RF-DETR Vulkan shader: {shader}')
        cmd += ['--add-data', f'{source};bin/shaders']
    vulkan_mask_source = ROOT / 'native/vulkan_rfdetr'
    if vulkan_mask_source.is_dir():
        cmd += ['--add-data', f'{vulkan_mask_source};licenses/rfdetr/vulkan-source']
    exporter = ROOT / 'tools/export_rfdetr_vulkan.py'
    if not exporter.is_file():
        raise SystemExit('RF-DETR Vulkan model exporter is missing')
    cmd += ['--add-data', f'{exporter};tools']
    shape_overrides = ROOT / 'tools/vendor/rfdetr-seg-medium-shape-overrides.json'
    if not shape_overrides.is_file():
        raise SystemExit('Pinned RF-DETR static shape metadata is missing')
    cmd += ['--add-data', f'{shape_overrides};tools/vendor']

    if a.with_person_masker:
        masker_dir = masker_exe.parent
        model = ROOT / 'models/rfdetr-seg-medium.onnx'
        if not model.is_file():
            raise SystemExit('Build native/rfdetr_masker and stage models/rfdetr-seg-medium.onnx first')
        for required in ('nvinfer_10.dll', 'nvonnxparser_10.dll', 'nvinfer_builder_resource_10.dll', 'nvinfer_plugin_10.dll'):
            if not (masker_dir / required).is_file():
                raise SystemExit(f'RF-DETR ONNX deployment requires {required}; stage the complete runtime')
        for binary in masker_dir.iterdir():
            if binary.suffix.lower() == '.dll':
                add_binary(binary, 'bin')
        cmd += ['--add-data', f'{model};models']

    if vcpkg and (vcpkg / 'installed/x64-windows/bin').is_dir():
        vcpkg_bin = vcpkg / 'installed/x64-windows/bin'
        for dll in vcpkg_bin.glob('*.dll'):
            add_binary(dll, 'bin')
            add_binary(dll, '.')

    entry = ROOT / 'lidarcamera360.py' if (ROOT / 'lidarcamera360.py').is_file() else ROOT / 'raven.py'
    cmd.append(str(entry))
    print(f"[*] Running PyInstaller packaging ({'ONEFILE' if a.onefile else 'ONEDIR'})...")
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    if sys.platform == 'win32':
        paths = [
            str(Path(os.environ['SystemRoot']) / 'System32'),
            str(Path(sys.base_prefix)),
            str(Path(sys.base_prefix) / 'Scripts'),
            str(Path(sys.base_prefix) / 'Library/bin'),
            str(Path(sys.base_prefix) / 'Library/usr/bin'),
        ]
        existing = env.get('PATH', '')
        env['PATH'] = os.pathsep.join([p for p in paths if Path(p).is_dir()] + ([existing] if existing else []))
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    spec = ROOT / 'build' / f'{APP_NAME}.spec'
    openmvs = ROOT / 'openmvs'
    if (openmvs / 'DensifyPointCloud.exe').is_file():
        # As a plain tree: given as data, its DLLs would be copied again among the app's own.
        text = spec.read_text(encoding='utf-8')
        if text.count('    a.datas,\n') != 1:
            raise SystemExit(f'Unexpected PyInstaller spec, OpenMVS cannot be added: {spec}')
        spec.write_text(text.replace('    a.datas,\n', f"    a.datas,\n    Tree({str(openmvs)!r}, prefix='openmvs'),\n"),
                        encoding='utf-8')
    else:
        print('[!] openmvs/ is missing: the package will not make dense clouds and meshes (see tools/stage_openmvs.py)')
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', *([] if a.incremental else ['--clean']),
                    '--distpath', str(dist_root / 'single-file' if a.onefile else dist_root),
                    '--workpath', str(ROOT / 'build/pyinstaller'), str(spec)], check=True, cwd=ROOT, env=env)

    output = dist_root / 'single-file' if a.onefile else dist_root / APP_NAME
    output.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'docs/STANDALONE.md').is_file():
        shutil.copy2(ROOT / 'docs/STANDALONE.md', output / 'README.md')
    # Also make the native engine runnable on its own, without relying on the
    # parent bootloader's DLL directory or a system Visual C++ installation.
    if a.onefile:
        portable_target = dist_root / f'{APP_NAME}_portable.exe'
        try:
            shutil.copy2(output / f'{APP_NAME}.exe', portable_target)
        except PermissionError:
            old = dist_root / f'{APP_NAME}_portable.exe.old'
            try:
                if old.exists():
                    old.unlink()
            except Exception:
                pass
            try:
                os.rename(portable_target, old)
                shutil.copy2(output / f'{APP_NAME}.exe', portable_target)
            except Exception as exc:
                print(f"[!] Could not overwrite {portable_target.name} (app is running): {exc}")
                print(f"[*] The new binary is available at: {output / f'{APP_NAME}.exe'}")
        print(f"[+] Portable executable saved to: {portable_target}")
    else:
        internal = output / '_internal'
        bin_dir = internal / 'bin'
        if bin_dir.is_dir():
            for pattern in ('vcruntime*.dll', 'msvcp*.dll', 'vcomp*.dll', 'concrt*.dll'):
                for f in internal.glob(pattern):
                    shutil.copy2(f, bin_dir / f.name)
        # Copy vcpkg runtime DLLs if available so native executables run standalone
        if vcpkg and (vcpkg / 'installed/x64-windows/bin').is_dir():
            vcpkg_bin = vcpkg / 'installed/x64-windows/bin'
            for dll in vcpkg_bin.glob('*.dll'):
                if not (internal / dll.name).is_file():
                    shutil.copy2(dll, internal / dll.name)
                if bin_dir.is_dir() and not (bin_dir / dll.name).is_file():
                    shutil.copy2(dll, bin_dir / dll.name)
        # Also mirror any opencv and system dlls into bin_dir
        if bin_dir.is_dir():
            for pattern in ('*opencv*.dll', '*boost*.dll', '*pcl*.dll', '*z*.dll', '*yaml*.dll'):
                for f in internal.glob(pattern):
                    if not (bin_dir / f.name).is_file():
                        shutil.copy2(f, bin_dir / f.name)
    print(output / f'{APP_NAME}.exe')


if __name__=='__main__':main()
