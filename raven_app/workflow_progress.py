"""Parsing and lightweight ETA estimates for the unified workflow UI."""
import json
import os
import re
import statistics
from pathlib import Path


STAGE_NAMES = (
    'Extract video frames',
    'Synchronize timestamps',
    'FAST-LIVO2 SLAM',
    'SfM alignment and rig calibration',
    'Generate person masks',
    'Point-cloud colorization',
    'Georeferencing and 3DGS deliverables',
)

_STAGE_LINE = re.compile(r'^\[STAGE\s+(\d+)/(\d+)\]\s*(.*)$')
_PLAN_LINE = re.compile(r'^\[WORKFLOW_PLAN\]\s*(\{.*\})$')
_STEP_START_LINE = re.compile(r'^\[STEP_START\]\s*([^|\s]+)\s*\|\s*(.*)$')
_STEP_CACHED_LINE = re.compile(r'^\[STEP_CACHED\]\s*([^|\s]+)\s*\|\s*([^|]*)(?:\|\s*(.*))?$')
_STEP_PROGRESS_LINE = re.compile(r'^\[STEP_PROGRESS\]\s*([^|\s]+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\|\s*(.*))?$')
_STEP_DONE_LINE = re.compile(r'^\[STEP_DONE\]\s*([^|\s]+)\s*(?:\|\s*(.*))?$')
_STEP_SKIPPED_LINE = re.compile(r'^\[STEP_SKIPPED\]\s*([^|\s]+)\s*(?:\|\s*(.*))?$')
_STEP_FAILED_LINE = re.compile(r'^\[STEP_FAILED\]\s*([^|\s]+)\s*(?:\|\s*(.*))?$')
_VULKAN_LINE = re.compile(r'Vulkan frames\s+(\d+)/(\d+)', re.IGNORECASE)
_PROJECTED_LINE = re.compile(r'\[(\d+)\s*/\s*(\d+)\]\s+(?:Projected frames|SLAM scans mapped)', re.IGNORECASE)
_MASKS_READY = re.compile(
    r'(?:\[\+\]\s+\d+ combined foreground masks ready|'
    r'\[\*\]\s+Reusing \d+ combined foreground masks)', re.IGNORECASE
)
_OPENMVS_DMAP_LINE = re.compile(
    r'\[OpenMVS\]\s+Densify depth maps\s*\(pass\s+(\d+)/(\d+)\):\s*(\d+)/(\d+)', re.IGNORECASE
)
_OPENMVS_FUSE_LINE = re.compile(r'\[OpenMVS\]\s+Densify:\s*fusing depth maps', re.IGNORECASE)
_OPENMVS_MESH_LINE = re.compile(
    r'\[OpenMVS\]\s+(ReconstructMesh|TextureMesh):\s*(.+?)\s*\((\d+)/(\d+)\)', re.IGNORECASE
)
_OPENMVS_PREP_LINE = re.compile(r'\[\+\]\s+\d+\s+(?:fisheye|pinhole)\b.*photos prepared', re.IGNORECASE)
_OPENMVS_GUIDANCE_LINE = re.compile(r'\[\+\]\s+LiDAR guidance:', re.IGNORECASE)
_COLMAP_DONE_LINE = re.compile(r'\[\+\]\s+COLMAP 3DGS dataset generation complete:', re.IGNORECASE)
_OPENMVS_QUALITY_WIDTH = {'draft': 1024, 'balanced': 1664, 'high': 2496, 'full': 3328}


def emit_workflow_plan(stages: list[dict]) -> None:
    payload = {'stages': [
        {
            'id': str(s['id']),
            'label': str(s['label']),
            'status': str(s.get('status', 'pending')),
            **({'reason': str(s['reason'])} if s.get('reason') else {}),
            **({'estimated_seconds': round(float(s['estimated_seconds']), 2)} if s.get('estimated_seconds') is not None else {}),
            **({'legacy_index': int(s['legacy_index'])} if s.get('legacy_index') is not None else {}),
        }
        for s in stages
    ]}
    print(f'[WORKFLOW_PLAN] {json.dumps(payload, ensure_ascii=False)}', flush=True)


def emit_step_start(step_id: str, label: str) -> None:
    print(f'[STEP_START] {step_id} | {label}', flush=True)


def emit_step_cached(step_id: str, label: str, reason: str = '') -> None:
    suffix = f' | {reason}' if reason else ''
    print(f'[STEP_CACHED] {step_id} | {label}{suffix}', flush=True)


def emit_step_progress(step_id: str, fraction: float, detail: str = '') -> None:
    pct = max(0.0, min(100.0, float(fraction) * 100.0))
    suffix = f' | {detail}' if detail else ''
    print(f'[STEP_PROGRESS] {step_id} | {pct:.1f}{suffix}', flush=True)


def emit_step_done(step_id: str, detail: str = '') -> None:
    suffix = f' | {detail}' if detail else ''
    print(f'[STEP_DONE] {step_id}{suffix}', flush=True)


def emit_step_skipped(step_id: str, reason: str = '') -> None:
    suffix = f' | {reason}' if reason else ''
    print(f'[STEP_SKIPPED] {step_id}{suffix}', flush=True)


def emit_step_failed(step_id: str, reason: str = '') -> None:
    suffix = f' | {reason}' if reason else ''
    print(f'[STEP_FAILED] {step_id}{suffix}', flush=True)


def parse_progress_line(line):
    """Return a compact event parsed from a workflow/native progress line."""
    text = str(line).strip()
    match = _PLAN_LINE.match(text)
    if match:
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload, dict) and isinstance(payload.get('stages'), list):
                return {'kind': 'plan', 'stages': payload['stages']}
        except ValueError:
            pass
    match = _STEP_START_LINE.match(text)
    if match:
        return {'kind': 'step_start', 'id': match.group(1), 'label': match.group(2).strip()}
    match = _STEP_CACHED_LINE.match(text)
    if match:
        return {
            'kind': 'step_cached',
            'id': match.group(1),
            'label': match.group(2).strip(),
            'reason': (match.group(3) or '').strip(),
        }
    match = _STEP_PROGRESS_LINE.match(text)
    if match:
        return {
            'kind': 'step_progress',
            'id': match.group(1),
            'fraction': max(0.0, min(1.0, float(match.group(2)) / 100.0)),
            'detail': (match.group(3) or '').strip(),
        }
    match = _STEP_DONE_LINE.match(text)
    if match:
        return {'kind': 'step_done', 'id': match.group(1), 'detail': (match.group(2) or '').strip()}
    match = _STEP_SKIPPED_LINE.match(text)
    if match:
        return {'kind': 'step_skipped', 'id': match.group(1), 'reason': (match.group(2) or '').strip()}
    match = _STEP_FAILED_LINE.match(text)
    if match:
        return {'kind': 'step_failed', 'id': match.group(1), 'reason': (match.group(2) or '').strip()}
    match = _STAGE_LINE.match(text)
    if match:
        stage, total = int(match.group(1)), int(match.group(2))
        return {'kind': 'stage', 'stage': stage, 'total': total,
                'name': match.group(3).rstrip('. ')}
    match = _VULKAN_LINE.search(text) or _PROJECTED_LINE.search(text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        if total > 0:
            return {'kind': 'stage_fraction', 'fraction': max(0., min(1., done / total))}
    match = _OPENMVS_DMAP_LINE.search(text)
    if match:
        p_idx, p_tot, done, total = (int(match.group(k)) for k in range(1, 5))
        if p_tot > 0 and total > 0:
            sub = ((p_idx - 1) + min(done, total) / total) / p_tot
            return {
                'kind': 'stage_fraction',
                'step_id': 'dense_openmvs',
                'step_fraction': round(0.15 + 0.75 * max(0., min(1., sub)), 4),
                'fraction': round(0.20 + 0.50 * max(0., min(1., sub)), 4),
                'detail': f'OpenMVS densification (pass {p_idx}/{p_tot}: {done}/{total} depth maps)',
            }
    if _OPENMVS_FUSE_LINE.search(text):
        return {
            'kind': 'stage_fraction',
            'step_id': 'dense_openmvs',
            'step_fraction': 0.92,
            'fraction': 0.72,
            'detail': 'OpenMVS: fusing dense point cloud',
        }
    match = _OPENMVS_MESH_LINE.search(text)
    if match:
        prog, step_desc, done, total = match.group(1), match.group(2).strip(), int(match.group(3)), int(match.group(4))
        if total > 0:
            sub = max(0., min(1., done / total))
            if prog.lower() == 'reconstructmesh':
                frac = 0.76 + 0.12 * sub
                step_frac = 0.05 + 0.45 * sub
                label = f'OpenMVS mesh reconstruction: {step_desc} ({done}/{total})'
            else:
                frac = 0.88 + 0.10 * sub
                step_frac = 0.50 + 0.48 * sub
                label = f'OpenMVS mesh texturing: {step_desc} ({done}/{total})'
            return {
                'kind': 'stage_fraction',
                'step_id': 'mesh_openmvs',
                'step_fraction': round(step_frac, 4),
                'fraction': round(frac, 4),
                'detail': label,
            }
    if _OPENMVS_GUIDANCE_LINE.search(text):
        return {
            'kind': 'stage_fraction',
            'step_id': 'dense_openmvs',
            'step_fraction': 0.15,
            'fraction': 0.20,
            'detail': 'OpenMVS: estimating dense depth maps',
        }
    if _OPENMVS_PREP_LINE.search(text):
        return {
            'kind': 'stage_fraction',
            'step_id': 'dense_openmvs',
            'step_fraction': 0.08,
            'fraction': 0.14,
            'detail': 'OpenMVS: computing LiDAR visibility',
        }
    if _COLMAP_DONE_LINE.search(text):
        return {
            'kind': 'stage_fraction',
            'step_id': 'colmap_3dgs',
            'step_fraction': 1.0,
            'fraction': 0.08,
            'detail': 'COLMAP 3DGS dataset ready',
        }
    if _MASKS_READY.search(text):
        return {'kind': 'masks_ready'}
    if '[SUCCESS] Unified Workflow Complete' in text:
        return {'kind': 'complete'}
    return None


def _pcd_point_count(path):
    try:
        with Path(path).open('rb') as stream:
            for _ in range(64):
                line = stream.readline()
                if not line:
                    break
                fields = line.decode('ascii', errors='ignore').strip().split()
                if len(fields) == 2 and fields[0].upper() in {'POINTS', 'WIDTH'}:
                    return max(0, int(fields[1]))
                if fields and fields[0].upper() == 'DATA':
                    break
    except (OSError, ValueError):
        pass
    return 0


def _bag_seconds(bag):
    """Recording length from the bag index (no message is read), or None."""
    try:
        from rosbags.highlevel import AnyReader
        with AnyReader([Path(bag)]) as reader:
            seconds = reader.duration / 1e9
        return seconds if seconds > 0 else None
    except Exception:
        return None


def _active_slam_dir(root):
    manifest = root / 'active_slam.json'
    try:
        selected = root / json.loads(manifest.read_text(encoding='utf-8'))['relative_directory']
        if selected.is_dir():
            return selected
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return root / 'slam_out'


def estimate_stage_seconds(output_dir, bag_path, insv_path, *,
                            use_masks=True, use_vulkan=True, export_colmap=True,
                            method='sfm', recalibrate=True, fps=None, lenses=2,
                            remove_dynamic=False, rig_refine='none', mask_backend='vulkan',
                            densify='off', dense_quality='balanced', dense_mesh=None,
                            aux_images=0):
    """Estimate stage durations from cached artifacts, input sizes, and workload.

    Rates come from local runs (CUDA decode, Vulkan, TensorRT masks); the UI scales them by what
    this machine measured on earlier runs (machine rates) and prefers this dataset's own timings.
    """
    root = Path(output_dir)
    bag = Path(bag_path) if bag_path else None
    video = Path(insv_path) if insv_path else None
    images_dir = root / 'images'
    image_count = 0
    for camera in ('cam0', 'cam1'):
        try:
            image_count += sum(1 for p in (images_dir / camera).iterdir()
                               if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        except OSError:
            pass
    frames_ready = image_count > 2
    video_bytes = video.stat().st_size if video and video.is_file() else 0
    if not frames_ready:
        # Before extraction: one sharp frame per lens per 1/fps seconds of recording.
        seconds = (_bag_seconds(bag) if bag and bag.is_file() else None) or (video_bytes / 7.5e6 if video_bytes else 0)
        image_count = max(2, round(seconds * float(fps or 1.0) * max(1, lenses))) if seconds else 600

    slam_dir = _active_slam_dir(root)
    raw_pcd = slam_dir / 'pcd' / 'all_raw_points.pcd'
    trajectories = list((slam_dir / 'result').glob('*.txt')) if (slam_dir / 'result').is_dir() else []
    cached_slam = raw_pcd.is_file() and bool(trajectories)
    if cached_slam and bag and bag.is_file():
        try:  # a cache made from another recording is not reused
            inputs = json.loads((slam_dir / 'input_config.json').read_text(encoding='utf-8'))
            cached_slam = int(inputs.get('size', -1)) == bag.stat().st_size
        except (OSError, ValueError, TypeError):
            pass
    points = _pcd_point_count(raw_pcd) if cached_slam else 0
    run_json = slam_dir / 'run.json'
    if not points and cached_slam and run_json.is_file():
        try:
            points = int(json.loads(run_json.read_text(encoding='utf-8')).get('points', 0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            points = 0
    if not points and bag and bag.is_file():
        points = int(bag.stat().st_size * 0.03)
    points = max(points, 1_000_000)

    sfm = method in {'sfm', 'all'}
    sparse_ready = (root / 'sparse' / '0' / 'points3D.bin').is_file()
    bag_bytes = bag.stat().st_size if bag and bag.is_file() else 300_000_000
    mask_count = 0
    for camera in ('cam0', 'cam1'):
        try:
            mask_count += sum(1 for p in (root / 'masks' / camera).iterdir() if p.suffix.lower() == '.png')
        except OSError:
            pass
    try:
        inference = json.loads((root / 'masks' / 'manifest.json').read_text(encoding='utf-8')).get('inference')
    except (OSError, ValueError, AttributeError):
        inference = None
    masks_reused = frames_ready and mask_count >= image_count and inference is not None
    # Upright tiles (mask_tiles): 22 views per image at ~80/s on TensorRT, 7 at ~8/s on Vulkan.
    mask_seconds = 0.0 if masks_reused or not use_masks else image_count * (0.3 if mask_backend == 'tensorrt' else 1.0)
    if sparse_ready:
        alignment_seconds = 30.0 if recalibrate or sfm else 5.0
    elif sfm:
        alignment_seconds = 15.0 + 0.1 * image_count + mask_seconds  # Spirula SfM needs the person masks first
    else:
        alignment_seconds = 5.0
    masks_in_stage5 = not (sfm and not sparse_ready)
    mask_stage = (mask_seconds if masks_in_stage5 else 0.0) + (points / 55_000. if remove_dynamic else 0.0)
    colorize = (20.0 + points / 150_000. + image_count / 7.24 * (points / 30_301_126) * (1.0 if use_vulkan else 3.0)
                + (80.0 if rig_refine and rig_refine != 'none' else 0.0)
                # standing-person vote: ~0.3 s per view of a 5.5 M point cloud on 6 threads
                + (image_count * points / 18.5e6 if remove_dynamic and use_masks else 0.0))

    # Count any auxiliary camera frames on disk too, since OpenMVS densifies all cameras
    extra_images = int(aux_images or 0)
    if images_dir.is_dir():
        try:
            for sub in images_dir.iterdir():
                if sub.is_dir() and sub.name not in ('cam0', 'cam1'):
                    extra_images += sum(
                        1 for p in sub.iterdir()
                        if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
                    )
        except OSError:
            pass
    dense_image_count = image_count + extra_images

    stage7 = (20.0 + points / 200_000. + 0.05 * image_count) if export_colmap else 20.0
    if export_colmap and densify == 'openmvs':
        width = _OPENMVS_QUALITY_WIDTH.get(str(dense_quality or 'balanced').lower(), 1664)
        q_scale = (width / 1664.0) ** 2
        # Calibrated from RTX GPU runs: ~0.22 s/img prep+guidance + ~1.10 s/img PatchMatch+fusion @ 1664 px
        stage7 += dense_image_count * (0.22 + 1.10 * q_scale)
        if dense_mesh:
            mesh_rate = 0.20 if str(dense_mesh).lower() == 'ply' else 0.55
            stage7 += dense_image_count * mesh_rate * max(0.5, q_scale ** 0.5)
    elif export_colmap and densify == 'roma':
        stage7 += 60.0 + 0.4 * dense_image_count

    return [
        1.0 if frames_ready else (max(20., video_bytes / 22e6) if video_bytes else 0.1 * image_count),
        5.0,
        1.0 if cached_slam else max(10., bag_bytes / 2.8e6),
        alignment_seconds,
        mask_stage,
        colorize,
        stage7,
    ]


MAX_STAGE_RATIOS = 8
STAGE_RATIO_LIMITS = (0.2, 5.0)
MIN_LEARNED_STAGE_SECONDS = 5.0


def dataset_times_path(output_dir):
    return Path(output_dir) / 'logs' / 'workflow_stage_times.json'


def machine_rates_path():
    """Measured/estimated stage ratios of this computer, shared by every dataset."""
    base = os.environ.get('APPDATA')
    return (Path(base) if base else Path.home() / '.config') / 'LidarCamera360' / 'workflow_stage_rates.json'


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_stage_ratios(path):
    """Per-stage lists of actual/estimated duration ratios saved at ``path``."""
    stored = _read_json(path).get('ratios', {})
    low, high = STAGE_RATIO_LIMITS
    ratios = []
    for i in range(1, len(STAGE_NAMES) + 1):
        try:
            values = [min(high, max(low, float(v))) for v in stored.get(str(i), [])]
        except (TypeError, ValueError, AttributeError):
            values = []
        ratios.append(values[-MAX_STAGE_RATIOS:])
    return ratios


def save_stage_ratios(path, ratios):
    data = _read_json(path)
    data['ratios'] = {str(i + 1): [round(float(v), 4) for v in values[-MAX_STAGE_RATIOS:]]
                      for i, values in enumerate(ratios)}
    _write_json(path, data)


def add_stage_ratio(ratios, index, actual_seconds, estimated_seconds):
    """Learn how this run compared with the workload estimate. Trivial or skipped stages teach nothing."""
    if estimated_seconds <= MIN_LEARNED_STAGE_SECONDS or actual_seconds < 1.0:
        return False  # a step that ends within a second reused its outputs
    low, high = STAGE_RATIO_LIMITS
    ratio = min(high, max(low, actual_seconds / estimated_seconds))
    ratios[index] = (list(ratios[index]) + [ratio])[-MAX_STAGE_RATIOS:]
    return True


def load_stage_history(output_dir):
    path = dataset_times_path(output_dir)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        stages = data.get('stages', {})
        if '7' not in stages and '6' in stages:
            # Older history combined masks and colorization in stage 5, and
            # stored deliverables in stage 6. Do not reuse the mixed duration.
            return ([list(map(float, stages.get(str(i), [])))[-5:] for i in range(1, 5)]
                    + [[], [], list(map(float, stages.get('6', [])))[-5:]])
        return [list(map(float, stages.get(str(i), [])))[-5:] for i in range(1, 8)]
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return [[] for _ in range(7)]


def save_stage_history(output_dir, history):
    path = dataset_times_path(output_dir)
    data = _read_json(path)
    data['stages'] = {str(i + 1): list(map(float, durations[-5:])) for i, durations in enumerate(history)}
    _write_json(path, data)


def stage_duration_estimates(defaults, history, dataset_ratios=None, machine_ratios=None):
    """Scale each workload estimate by what was measured before.

    Order: this dataset's ratios, this dataset's older absolute timings, this computer's ratios
    from other datasets, then the plain estimate. Cached, skipped and trivial stages keep their estimate.
    """
    estimates = []
    for i, default in enumerate(map(float, defaults)):
        own = dataset_ratios[i] if dataset_ratios else []
        legacy = history[i] if history and i < len(history) else []
        machine = machine_ratios[i] if machine_ratios else []
        if default <= MIN_LEARNED_STAGE_SECONDS:
            estimates.append(default)
        elif own:
            estimates.append(default * statistics.median(own))
        elif legacy:
            estimates.append(statistics.median(legacy))
        elif machine:
            estimates.append(default * statistics.median(machine))
        else:
            estimates.append(default)
    return estimates


def plan_workflow_stages(
    output_dir,
    bag_path=None,
    insv_path=None,
    *,
    use_masks: bool = True,
    use_vulkan: bool = True,
    export_ply: bool = True,
    export_pcd: bool = False,
    export_colmap: bool = True,
    process_gps: bool = False,
    gps_signature: str | None = None,
    method: str = 'sfm',
    recalibrate: bool = True,
    fps: float | None = 2.0,
    lenses: int = 2,
    remove_dynamic: bool = False,
    rig_refine: str = 'none',
    mask_backend: str = 'tensorrt',
    densify: str = 'off',
    dense_quality: str = 'balanced',
    dense_mesh: str | None = None,
    optimize_glb: bool = False,
    project_file: Path | str | None = None,
    rebuild: set[str] | tuple[str, ...] = (),
    aux_images: int = 0,
) -> list[dict]:
    """Build the dynamic, real-time list of workflow stages (cached vs pending) for this run.

    Only includes stages that actually belong to the user's selected pipeline & deliverables,
    marking stages whose outputs are already cached as ``'cached'`` so the UI can show
    exactly what will be reused, what is in progress, and what remains.
    """
    from raven_app.stage_cache import inspect_project_artifacts

    rebuild_set = set(rebuild or ())
    inspect_target = project_file if (project_file and Path(project_file).is_file()) else output_dir
    artifacts = inspect_project_artifacts(inspect_target) if inspect_target else inspect_project_artifacts(None)
    # Also check unpacked workspace if both exist
    if output_dir and Path(output_dir).is_dir() and inspect_target != output_dir:
        ws_artifacts = inspect_project_artifacts(output_dir)
        for key, val in ws_artifacts.items():
            if isinstance(val, bool) and val:
                artifacts[key] = True
            elif key in ('image_count', 'mask_count') and val > artifacts.get(key, 0):
                artifacts[key] = val
            elif key in ('dense_quality', 'textured_mesh_ext') and val and not artifacts.get(key):
                artifacts[key] = val

    base_estimates = estimate_stage_seconds(
        output_dir or '.', bag_path, insv_path,
        use_masks=use_masks, use_vulkan=use_vulkan, export_colmap=export_colmap,
        method=method, recalibrate=recalibrate, fps=fps, lenses=lenses,
        remove_dynamic=remove_dynamic, rig_refine=rig_refine, mask_backend=mask_backend,
        densify='off', aux_images=aux_images,
    )
    img_count = max(artifacts.get('image_count', 0), 20)
    dense_width = _OPENMVS_QUALITY_WIDTH.get(str(dense_quality or 'balanced').lower(), 1664)
    q_scale = (dense_width / 1664.0) ** 2

    stages: list[dict] = []

    def add_stage(
        step_id: str,
        label: str,
        *,
        cached: bool,
        reason: str = '',
        est: float = 10.0,
        legacy_index: int | None = None,
    ) -> None:
        stages.append({
            'id': step_id,
            'label': label,
            'status': 'cached' if cached else 'pending',
            'reason': reason if cached else '',
            'estimated_seconds': 0.5 if cached else max(1.0, float(est)),
            'legacy_index': legacy_index,
        })

    # 1. Frames
    frames_cached = bool(artifacts.get('has_frames'))
    add_stage(
        'frames', 'Extract video frames',
        cached=frames_cached,
        reason=f"{artifacts.get('image_count', 0)} frames ready" if frames_cached else '',
        est=base_estimates[0], legacy_index=0,
    )

    # 2. Temporal Sync
    sync_cached = bool(artifacts.get('has_sync')) and frames_cached
    add_stage(
        'sync', 'Synchronize timestamps',
        cached=sync_cached,
        reason='Cached time offset' if sync_cached else '',
        est=base_estimates[1], legacy_index=1,
    )

    # 3. SLAM
    slam_cached = bool(artifacts.get('has_slam')) and 'slam' not in rebuild_set
    add_stage(
        'slam', 'FAST-LIVO2 SLAM',
        cached=slam_cached,
        reason='Cached SLAM trajectory & cloud' if slam_cached else '',
        est=base_estimates[2], legacy_index=2,
    )

    # 4. SfM / Calibration
    if method in ('sfm', 'all') or recalibrate:
        sfm_cached = (
            bool(artifacts.get('has_sfm'))
            and slam_cached
            and 'sfm' not in rebuild_set
            and 'slam' not in rebuild_set
        )
        sfm_label = (
            'SfM alignment and rig calibration'
            if method in ('sfm', 'all')
            else 'Rig calibration'
        )
        add_stage(
            'sfm', sfm_label,
            cached=sfm_cached,
            reason='Cached alignment & calibration' if sfm_cached else '',
            est=base_estimates[3], legacy_index=3,
        )

    # 5. Person masks (only when enabled)
    if use_masks:
        masks_cached = bool(artifacts.get('has_masks'))
        add_stage(
            'masks', 'Generate person masks',
            cached=masks_cached,
            reason=f"{artifacts.get('mask_count', 0)} masks ready" if masks_cached else '',
            est=base_estimates[4], legacy_index=4,
        )

    # 5b. Moving-object removal (only when enabled)
    if remove_dynamic:
        dyn_cached = bool(artifacts.get('has_colored_cloud')) and slam_cached and 'slam' not in rebuild_set
        add_stage(
            'dynamic_filter', 'Remove moving objects',
            cached=dyn_cached,
            reason='Already filtered' if dyn_cached else '',
            est=max(10.0, base_estimates[4] * 0.5), legacy_index=4,
        )

    # 6. Point-cloud colorization
    need_ply = bool(export_ply)
    need_pcd = bool(export_pcd)
    cloud_ready = bool(artifacts.get('has_colored_cloud')) and 'colorize' not in rebuild_set and 'slam' not in rebuild_set
    if need_ply and not artifacts.get('has_colored_ply') and not artifacts.get('has_colored_cloud'):
        cloud_ready = False
    add_stage(
        'colorize', 'Point-cloud colorization',
        cached=cloud_ready,
        reason='Cached colored point cloud' if cloud_ready else '',
        est=base_estimates[5], legacy_index=5,
    )

    # 6b. Fast PCD conversion if colored cloud exists as PLY and PCD was newly requested
    if need_pcd and cloud_ready and not artifacts.get('has_colored_pcd'):
        add_stage(
            'export_pcd', 'Export colored cloud (.PCD)',
            cached=False, est=8.0, legacy_index=6,
        )

    # 7. GPS & Georeferencing (only when enabled).  The outputs belong to the GPS source that made
    # them: a changed or new source (an empty result included) is not a reusable result.
    stored_gps = artifacts.get('gps_source_signature')
    gps_cached = bool(artifacts.get('has_gps')) and (
        stored_gps is None or gps_signature is None or stored_gps == gps_signature)
    if process_gps:
        add_stage(
            'georef', 'GPS & automatic georeferencing',
            cached=gps_cached,
            reason='Cached GPS outputs' if gps_cached else '',
            est=15.0, legacy_index=6,
        )

    # 8. 3DGS / COLMAP dataset (when selected OR required as input for OpenMVS/RoMa)
    need_colmap = bool(export_colmap) or densify in ('openmvs', 'roma')
    if need_colmap:
        colmap_cached = (
            bool(artifacts.get('has_colmap'))
            and cloud_ready
            and 'colmap' not in rebuild_set
            and 'colorize' not in rebuild_set
        )
        add_stage(
            'colmap_3dgs', '3DGS / COLMAP dataset',
            cached=colmap_cached,
            reason='Cached 3DGS dataset' if colmap_cached else '',
            est=base_estimates[6], legacy_index=6,
        )

    # 9. Dense photogrammetry (OpenMVS or RoMa)
    if densify == 'openmvs':
        same_quality = (
            not artifacts.get('dense_quality')
            or str(artifacts.get('dense_quality')).lower() == str(dense_quality or 'balanced').lower()
        )
        dense_cached = (
            bool(artifacts.get('has_dense_cloud'))
            and same_quality
            and 'dense' not in rebuild_set
            and 'colmap' not in rebuild_set
        )
        dense_est = img_count * (0.22 + 1.10 * q_scale)
        add_stage(
            'dense_openmvs', f'Dense photogrammetry (OpenMVS · {dense_quality})',
            cached=dense_cached,
            reason=f'Cached dense cloud ({dense_quality})' if dense_cached else '',
            est=dense_est, legacy_index=6,
        )
        if dense_mesh:
            mesh_fmt = str(dense_mesh).lower()
            mesh_ready = (
                (bool(artifacts.get('has_mesh')) if mesh_fmt == 'ply'
                 else (bool(artifacts.get('has_textured_mesh')) and artifacts.get('textured_mesh_ext') == mesh_fmt))
                and dense_cached
                and 'mesh' not in rebuild_set
            )
            mesh_est = img_count * (0.20 if mesh_fmt == 'ply' else 0.55) * max(0.5, q_scale ** 0.5)
            mesh_label = 'Surface mesh (.PLY)' if mesh_fmt == 'ply' else f'Textured mesh ({mesh_fmt.upper()})'
            add_stage(
                'mesh_openmvs', mesh_label,
                cached=mesh_ready,
                reason='Cached mesh' if mesh_ready else '',
                est=mesh_est, legacy_index=6,
            )
            if mesh_fmt == 'glb' and optimize_glb:
                opt_ready = bool(artifacts.get('has_optimized_glb')) and mesh_ready
                add_stage(
                    'optimize_glb', 'Optimize GLB (Web/Draco)',
                    cached=opt_ready,
                    reason='Already optimized' if opt_ready else '',
                    est=12.0, legacy_index=6,
                )
    elif densify == 'roma':
        add_stage(
            'dense_roma', 'Dense matching (RoMa v2)',
            cached=False,
            est=60.0 + 0.4 * img_count, legacy_index=6,
        )

    # 10. Export final deliverables + save/pack .lc360 project archive when working on a .lc360 file
    any_pending = any(s['status'] == 'pending' for s in stages)
    if project_file and any_pending:
        add_stage(
            'export_deliverables',
            'Export final deliverables',
            cached=False,
            est=3.0,
            legacy_index=None,
        )
    if project_file or any_pending:
        add_stage(
            'project_save',
            'Save .lc360 project' if project_file else 'Update project manifest',
            cached=not any_pending,
            reason='Project up to date' if not any_pending else '',
            est=5.0 if project_file else 1.0,
            legacy_index=None,
        )

    return stages
