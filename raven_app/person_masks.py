"""Headless combined foreground masks: 255 keeps a pixel, 0 excludes it.

Camera-relative names retain the source extension (cam0/frame.jpg.png), so
the same files can be consumed by COLMAP/Spirula without collisions.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

from raven_app.config import get_app_root, get_config_dir
from raven_app.mask_resources import (MODEL_SHA256, download_progress, ensure_resources,
                                      masker_environment, resolve_masker_executable,
                                      resolve_model, resolve_vulkan_executable,
                                      resolve_vulkan_shaders_dir)
from raven_app import mask_tiles


def _file_digest_hex(stream):
    if hasattr(hashlib, 'file_digest'):
        return hashlib.file_digest(stream, 'sha256').hexdigest()
    h = hashlib.sha256()
    while chunk := stream.read(65536):
        h.update(chunk)
    return h.hexdigest()


def mask_path(image_path, images_dir, masks_dir):
    relative = Path(image_path).resolve().relative_to(Path(images_dir).resolve())
    return Path(masks_dir) / (relative.as_posix() + '.png')


def check_masks_match_frames(masks_dir, images_dir, tolerance_s=0.05):
    """Refuse a mask set generated for a different frame extraction.

    Masks are matched to images by file name, which is only meaningful when both
    come from the same extraction: masks from a 1 fps extraction applied to 2 fps
    images land on the wrong frames from the second frame on.  The mask set's own
    extraction manifest is ``<masks_dir>/../images/frames.json``.
    """
    mask_manifest = Path(masks_dir).parent / 'images' / 'frames.json'
    image_manifest = Path(images_dir) / 'frames.json'
    if (not mask_manifest.is_file() or not image_manifest.is_file()
            or mask_manifest.resolve() == image_manifest.resolve()):
        return
    try:
        masks = json.loads(mask_manifest.read_text(encoding='utf-8'))
        images = json.loads(image_manifest.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    mask_fps = (masks.get('signature') or {}).get('fps')
    image_fps = (images.get('signature') or {}).get('fps')
    if mask_fps is not None and image_fps is not None and mask_fps != image_fps:
        raise ValueError(f'Person masks in {masks_dir} were generated for a {mask_fps} fps extraction, '
                         f'but the images were extracted at {image_fps} fps; regenerate the masks '
                         '(--mask-persons) instead of reusing them')
    mask_times, image_times = masks.get('timestamps') or {}, images.get('timestamps') or {}
    shifted = [name for name in image_times.keys() & mask_times.keys()
               if abs(float(image_times[name]) - float(mask_times[name])) > tolerance_s]
    if shifted:
        raise ValueError(f'Person masks in {masks_dir} belong to a different frame extraction '
                         f'({len(shifted)} frames have other capture times, e.g. {sorted(shifted)[0]}); '
                         'regenerate the masks (--mask-persons) instead of reusing them')


def load_keep_mask(image_path, images_dir, masks_dir):
    path = mask_path(image_path, images_dir, masks_dir)
    if not path.is_file():
        raise ValueError(f'Missing person mask: {path}')
    mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f'Invalid person mask: {path}')
    return mask


def keep_samples(mask, u, v):
    """Reject if ANY of the four bilinear color taps overlaps a person."""
    x, y = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    valid = (x >= 0) & (y >= 0) & (x + 1 < mask.shape[1]) & (y + 1 < mask.shape[0])
    result = np.zeros(len(x), dtype=bool)
    xv, yv = x[valid], y[valid]
    result[valid] = ((mask[yv, xv] == 255) & (mask[yv, xv + 1] == 255)
                     & (mask[yv + 1, xv] == 255) & (mask[yv + 1, xv + 1] == 255))
    return result


DEFAULT_MASK_CONFIG = {'schema': 1, 'fisheye_border_percent': 0.0,
                       'fisheye_border_percent_by_camera': {},
                       'rectangles': {}, 'ellipses': {}, 'polygons': {}}


IMAGE_ORIENTATIONS = ('portrait', 'landscape', 'square')


def image_orientation(shape):
    """Return 'portrait', 'landscape', or 'square' for an image shape (height, width, ...)."""
    height, width = int(shape[0]), int(shape[1])
    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid image dimensions: {shape}')
    if height > width:
        return 'portrait'
    if width > height:
        return 'landscape'
    return 'square'


def mask_orientation_mismatch(config, camera, shape):
    """Return a clear error message if saved mask orientation disagrees with ``shape``, else None."""
    config = normalize_mask_config(config)
    expected = (config.get('image_aspect_by_camera') or {}).get(camera)
    if not expected:
        return None
    actual = image_orientation(shape)
    if actual != expected:
        return (f"Mask settings for '{camera}' were saved for {expected} frames, "
                f"but the current frame is {actual} ({int(shape[1])}x{int(shape[0])}). "
                f"Update or reset mask_settings.json (or remove the stale profile mask override).")
    return None


def normalize_mask_config(config=None):
    """Validate portable, normalized per-camera mask settings."""
    config = DEFAULT_MASK_CONFIG if config is None else config
    if not isinstance(config, dict) or set(config) - {
            'schema', 'fisheye_border_percent', 'fisheye_border_percent_by_camera',
            'rectangles', 'ellipses', 'polygons', 'image_aspect_by_camera'}:
        raise ValueError('Mask settings must contain only schema, border percentage, orientation and per-camera shapes')
    if config.get('schema', 1) != 1:
        raise ValueError('Unsupported mask settings schema')
    border = config.get('fisheye_border_percent', 0.0)
    if not isinstance(border, (int, float)) or not math.isfinite(border) or not 0 <= border <= 25:
        raise ValueError('Fisheye border cutoff must be between 0 and 25 percent')
    result = {'schema': 1, 'fisheye_border_percent': float(border)}
    camera_borders = config.get('fisheye_border_percent_by_camera', {})
    if not isinstance(camera_borders, dict):
        raise ValueError('Fisheye border percentages must be grouped by camera')
    result['fisheye_border_percent_by_camera'] = {}
    for camera, value in camera_borders.items():
        if not isinstance(camera, str) or not camera or '/' in camera or '\\' in camera:
            raise ValueError('Fisheye border camera must be a camera folder name')
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 25:
            raise ValueError('Fisheye border cutoff must be between 0 and 25 percent')
        result['fisheye_border_percent_by_camera'][camera] = float(value)
    for shape in ('rectangles', 'ellipses'):
        groups = config.get(shape, {})
        if not isinstance(groups, dict):
            raise ValueError(f'Mask {shape} must be grouped by camera')
        cleaned = {}
        for camera, boxes in groups.items():
            if not isinstance(camera, str) or not camera or '/' in camera or '\\' in camera:
                raise ValueError(f'Mask {shape} camera must be a camera folder name')
            if not isinstance(boxes, list):
                raise ValueError(f'Mask {shape} for {camera} must be a list')
            cleaned[camera] = []
            for box in boxes:
                if not isinstance(box, (tuple, list)) or len(box) != 4:
                    raise ValueError(f'Each mask {shape} shape needs four normalized coordinates')
                if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
                    raise ValueError(f'Mask {shape} coordinates must be finite numbers')
                x0, y0, x1, y1 = map(float, box)
                if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                    raise ValueError(f'Mask {shape} coordinates must satisfy 0 <= start < end <= 1')
                cleaned[camera].append([x0, y0, x1, y1])
        result[shape] = cleaned
    polygons = config.get('polygons', {})
    if not isinstance(polygons, dict):
        raise ValueError('Mask polygons must be grouped by camera')
    result['polygons'] = {}
    for camera, shapes in polygons.items():
        if not isinstance(camera, str) or not camera or '/' in camera or '\\' in camera:
            raise ValueError('Mask polygon camera must be a camera folder name')
        if not isinstance(shapes, list):
            raise ValueError(f'Mask polygons for {camera} must be a list')
        result['polygons'][camera] = []
        for polygon in shapes:
            if not isinstance(polygon, list) or len(polygon) < 3:
                raise ValueError('Each mask polygon needs at least three normalized points')
            points = []
            for point in polygon:
                if (not isinstance(point, (tuple, list)) or len(point) != 2
                        or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in point)):
                    raise ValueError('Mask polygon points need two finite normalized coordinates')
                x, y = map(float, point)
                if not 0 <= x <= 1 or not 0 <= y <= 1:
                    raise ValueError('Mask polygon points must be between 0 and 1')
                points.append([x, y])
            result['polygons'][camera].append(points)
    aspects = config.get('image_aspect_by_camera')
    if aspects is not None:
        if not isinstance(aspects, dict):
            raise ValueError('Mask image orientations must be grouped by camera')
        cleaned_aspects = {}
        for camera, value in aspects.items():
            if not isinstance(camera, str) or not camera or '/' in camera or '\\' in camera:
                raise ValueError('Mask orientation camera must be a camera folder name')
            if value not in IMAGE_ORIENTATIONS:
                raise ValueError(f"Mask orientation for {camera} must be one of {', '.join(IMAGE_ORIENTATIONS)}")
            cleaned_aspects[camera] = str(value)
        if cleaned_aspects:
            result['image_aspect_by_camera'] = cleaned_aspects
    return result


def read_mask_config(config=None):
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding='utf-8'))
    return normalize_mask_config(config)


def profile_mask_config(profile=None, is_eagle=False):
    """Mask settings stored under ``mask_settings`` in a rig profile, or None.

    The rig mount (fisheye border, scanner body at the image bottom) is the same in
    every capture with that hardware, so the profile carries it as the default.
    """
    from raven_app.profile_manager import resolve_profile
    path = resolve_profile(profile, is_eagle=is_eagle)
    if path is None:
        return None
    saved = profile_mask_path(path)
    if saved.is_file():
        return read_mask_config(saved)
    settings = json.loads(Path(path).read_text(encoding='utf-8')).get('mask_settings')
    return normalize_mask_config(settings) if settings else None


def profile_mask_path(profile_path):
    """Where the user's own masks for a profile live: next to the user profiles, kept across updates.

    Kept apart from the profile file so a bundled profile stays read-only and still gets its
    calibration updates.
    """
    from raven_app.rig_profile import user_profiles_dir
    return user_profiles_dir() / 'masks' / f'{Path(profile_path).stem}.json'


def save_profile_mask_config(profile, config):
    """Save mask settings as the default for a rig profile; returns the file written."""
    from raven_app.profile_manager import resolve_profile
    path = resolve_profile(profile)
    if path is None:
        raise ValueError('No rig profile selected')
    target = profile_mask_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(normalize_mask_config(config), indent=2), encoding='utf-8')
    return target


def resolve_mask_config(mask_config=None, profile=None, is_eagle=False):
    """Explicit mask settings win; otherwise the rig profile's; otherwise none."""
    if mask_config is not None:
        return mask_config
    config = profile_mask_config(profile, is_eagle=is_eagle)
    if config is not None:
        print('[*] Mask settings from the rig profile (fisheye border and scanner body)')
    return config


def profile_mask_defaults(profile=None):
    """Profile mask settings to prefill the editor; None when unavailable."""
    try:
        return profile_mask_config(profile)
    except (OSError, ValueError):
        return None


def fisheye_cutoff_radius(shape, percent):
    """Radius of a centered circle excluding approximately `percent` of pixels.

    The circle-square intersection area is solved analytically so 1% is a
    gentle corner cleanup rather than an immediate jump to an inscribed circle.
    """
    if percent <= 0:
        return None
    height, width = shape[:2]
    if height > 0 and width > 1.8 * height:
        return None
    half_w, half_h = width * .5, height * .5

    def kept_area(radius):
        full_to = min(half_w, math.sqrt(max(radius * radius - half_h * half_h, 0.0)))
        limit = min(half_w, radius)

        def integral(x):
            return .5 * (x * math.sqrt(max(radius * radius - x * x, 0.0))
                         + radius * radius * math.asin(min(1.0, x / radius)))

        return 4 * (half_h * full_to + integral(limit) - integral(full_to))

    low, high = 0.0, math.hypot(half_w, half_h)
    target = width * height * (1 - percent / 100)
    for _ in range(48):
        middle = (low + high) * .5
        if kept_area(middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) * .5


def fisheye_border_percent(config, camera):
    """Return this camera's border cutoff, falling back to the legacy default."""
    config = normalize_mask_config(config)
    return config['fisheye_border_percent_by_camera'].get(
        camera, config['fisheye_border_percent'])


def static_keep_mask(shape, camera, config):
    """255 outside user-defined fixed exclusions, 0 inside them."""
    config = normalize_mask_config(config)
    height, width = shape[:2]
    keep = np.full((height, width), 255, np.uint8)
    radius = fisheye_cutoff_radius(shape, fisheye_border_percent(config, camera))
    if radius is not None:
        yy, xx = np.ogrid[:height, :width]
        keep[(xx - (width - 1) * .5) ** 2 + (yy - (height - 1) * .5) ** 2 > radius ** 2] = 0
    for x0, y0, x1, y1 in config['rectangles'].get(camera, []):
        keep[int(y0 * height):math.ceil(y1 * height), int(x0 * width):math.ceil(x1 * width)] = 0
    for x0, y0, x1, y1 in config['ellipses'].get(camera, []):
        cx, cy = (x0 + x1) * width * .5, (y0 + y1) * height * .5
        rx, ry = (x1 - x0) * width * .5, (y1 - y0) * height * .5
        left, right = max(0, int(x0 * width)), min(width, math.ceil(x1 * width))
        top, bottom = max(0, int(y0 * height)), min(height, math.ceil(y1 * height))
        yy, xx = np.ogrid[top:bottom, left:right]
        keep[top:bottom, left:right][((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1] = 0
    for polygon in config['polygons'].get(camera, []):
        points = np.asarray([[round(x * (width - 1)), round(y * (height - 1))]
                             for x, y in polygon], dtype=np.int32)
        cv2.fillPoly(keep, [points], 0)
    return keep


def apply_mask_exclusions(mask, camera, config):
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError('Expected a grayscale uint8 mask')
    result = mask.copy()
    result[static_keep_mask(mask.shape, camera, config) == 0] = 0
    return result


def fixed_keep_samples(shape, u, v, camera, config):
    """Exclude four-tap color samples that touch a user-defined fixed region."""
    config = normalize_mask_config(config)
    height, width = shape[:2]
    x, y = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    keep = (x >= 0) & (y >= 0) & (x + 1 < width) & (y + 1 < height)
    radius = fisheye_cutoff_radius(shape, fisheye_border_percent(config, camera))
    if radius is not None:
        dx = np.maximum(abs(x - (width - 1) * .5), abs(x + 1 - (width - 1) * .5))
        dy = np.maximum(abs(y - (height - 1) * .5), abs(y + 1 - (height - 1) * .5))
        keep &= dx * dx + dy * dy <= radius * radius
    for x0, y0, x1, y1 in config['rectangles'].get(camera, []):
        left, top = int(x0 * width), int(y0 * height)
        right, bottom = math.ceil(x1 * width), math.ceil(y1 * height)
        keep &= ~((x + 1 >= left) & (x < right) & (y + 1 >= top) & (y < bottom))
    for x0, y0, x1, y1 in config['ellipses'].get(camera, []):
        cx, cy = (x0 + x1) * width * .5, (y0 + y1) * height * .5
        rx, ry = (x1 - x0) * width * .5, (y1 - y0) * height * .5
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            keep &= ((x + du - cx) / rx) ** 2 + ((y + dv - cy) / ry) ** 2 > 1
    for polygon in config['polygons'].get(camera, []):
        points = np.asarray([[px * (width - 1), py * (height - 1)] for px, py in polygon], dtype=float)
        taps_x = np.stack((x, x + 1, x, x + 1))
        taps_y = np.stack((y, y, y + 1, y + 1))
        inside = np.zeros(taps_x.shape, dtype=bool)
        for i in range(len(points)):
            x0, y0 = points[i]
            x1, y1 = points[(i + 1) % len(points)]
            if y0 == y1:
                continue
            crosses = ((y0 > taps_y) != (y1 > taps_y)) & (
                taps_x < (x1 - x0) * (taps_y - y0) / (y1 - y0) + x0)
            inside ^= crosses
        keep &= ~inside.any(axis=0)
    return keep


def mask_evidence(masks_dir):
    """Directory holding person evidence and the fixed-exclusion config of a mask set."""
    person_dir = Path(masks_dir) / 'persons'
    manifest = Path(masks_dir) / 'manifest.json'
    metadata = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
    if metadata.get('schema') == 2 and not person_dir.is_dir():
        raise ValueError('Legacy combined masks need their person-only layer for geometry removal')
    evidence_dir = person_dir if metadata.get('schema') != 3 and person_dir.is_dir() else masks_dir
    # Schema 3 and 4 masks bake fixed exclusions into the PNG; exclude those regions from votes.
    config = (normalize_mask_config(metadata.get('mask_config'))
              if metadata.get('schema') in (3, 4) else None)
    return evidence_dir, config


def protect_planar(points, tree, candidates):
    """True for candidate points lying on a locally supported plane (door, wall, floor).

    A person mask labels image pixels, not the depth of the object at that
    pixel, so mask-voted points on planes are kept.
    """
    planar = np.zeros(len(candidates), dtype=bool)
    for reach, minimum in ((.10, 16), (.30, 12)):
        pending = np.flatnonzero(~planar)
        if not len(pending):
            break
        neighbors = tree.query(points[candidates[pending]], k=32,
                               distance_upper_bound=reach, workers=-1)[1]
        for i, ids in enumerate(neighbors):
            local = points[ids[ids < len(points)]]
            if len(local) < minimum:
                continue
            center = local.mean(axis=0)
            centered = local - center
            eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(local))
            candidate = points[candidates[pending[i]]]
            residual = abs((candidate - center) @ eigenvectors[:, 0])
            if eigenvalues[1] > 0.000025 and eigenvalues[0] < .04 * eigenvalues[1] and residual < .025:
                planar[pending[i]] = True
                continue
            # Trim isolated foreground returns before fitting the nearby
            # fixed surface. A person in front of a sparse floor otherwise
            # makes its covariance look non-planar.
            for _ in range(2):
                center = local.mean(axis=0)
                centered = local - center
                eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(local))
                distances = np.abs(centered @ eigenvectors[:, 0])
                local = local[distances <= np.quantile(distances, .8)]
            center = local.mean(axis=0)
            centered = local - center
            eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(local))
            # The queried point must lie on the plane. This stops a person
            # standing in front of a door/floor from inheriting its support.
            residual = abs((candidate - center) @ eigenvectors[:, 0])
            planar[pending[i]] = (len(local) >= 8 and eigenvalues[1] > 0.000025
                                  and eigenvalues[0] < .04 * eigenvalues[1]
                                  and residual < .025)
    return planar


def masked_operator_keep(points, views, images_dir, masks_dir, radius, project):
    """Remove near-camera geometry only with repeated person-mask evidence.

    At least two masked observations and a strict majority are required.
    Clear nearby views provide contrary evidence. Dense planar geometry is also
    retained: a silhouette alone cannot distinguish a person from a door behind
    one. This is a conservative filter, not a dynamic SLAM classifier.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Operator radius must be finite and positive')
    from scipy.spatial import cKDTree
    evidence_dir, config = mask_evidence(masks_dir)
    tree = cKDTree(points)
    person = np.zeros(len(points), dtype=np.uint32)
    observed = np.zeros(len(points), dtype=np.uint32)
    for image, rotation, center, params in views:
        indices = np.asarray(tree.query_ball_point(center, radius), dtype=np.int64)
        if not len(indices):
            continue
        camera = (np.asarray(rotation) @ (points[indices] - center).T).T
        forward = camera[:, 2] > .15
        indices, camera = indices[forward], camera[forward]
        if not len(indices):
            continue
        mask = load_keep_mask(image, images_dir, evidence_dir)
        u, v, _ = project(camera, params)
        valid = ((u >= 0) & (v >= 0) & (u < mask.shape[1] - 1) & (v < mask.shape[0] - 1))
        if params[-1] >= -997.0 and mask.shape[0] == mask.shape[1]:
            valid &= np.hypot(u - params[2], v - params[3]) < 1620.0 * min(mask.shape) / 3840.0
        if config is not None:
            camera_name = Path(image).resolve().relative_to(Path(images_dir).resolve()).parts[0]
            valid &= fixed_keep_samples(mask.shape, u, v, camera_name, config)
        indices, u, v = indices[valid], u[valid], v[valid]
        observed[indices] += 1
        person[indices[~keep_samples(mask, u, v)]] += 1
    remove = (person >= 2) & (person.astype(np.uint64) * 2 > observed)
    candidates = np.flatnonzero(remove)
    if len(candidates):
        # A person mask labels image pixels, not the depth of the object at that
        # pixel. Protect locally supported planes such as doors and walls before
        # deleting any LiDAR return. Process only mask-voted points to keep this
        # inexpensive for multi-million-point clouds.
        planar = protect_planar(points, tree, candidates)
        remove[candidates[planar]] = False
        print(f'[*] Protected {int(planar.sum()):,} mask-voted points on planar surfaces (including floors)')
    print(f'[*] Mask-supported operator removal ({radius:g} m): {int(remove.sum()):,}/{len(points):,} points')
    if remove.all():
        raise ValueError('Person masks would remove the entire cloud')
    return ~remove


# Low on purpose: a missed person stays in the color and 3DGS training, while a
# false detection only costs a patch that other frames usually show.
DEFAULT_THRESHOLD = 0.35


def generate_person_masks(dataset, model_path=None, threshold=DEFAULT_THRESHOLD, margin=0.03,
                          mask_config=None, backend='vulkan'):
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('Person score threshold must be between 0 and 1')
    if not math.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError('Person mask margin must be between 0 and 1')
    if backend not in ('vulkan', 'tensorrt'):
        raise ValueError(f'Unknown RF-DETR mask backend: {backend}')
    config = read_mask_config(mask_config)
    executable = resolve_vulkan_executable() if backend == 'vulkan' else resolve_masker_executable()
    if executable is None:
        raise RuntimeError(f'Built-in RF-DETR {backend} executor is missing from this app build')
    dataset = Path(dataset)
    images = dataset / 'images'
    sources = sorted(p for p in images.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff') and p.is_file())
    if not sources:
        raise ValueError(f'No source images in {images}')
    model = resolve_model(model_path)
    if model is None:
        fingerprint = MODEL_SHA256
    else:
        with model.open('rb') as stream:
            fingerprint = _file_digest_hex(stream)
    masks = dataset / 'masks'
    masks.mkdir(parents=True, exist_ok=True)
    manifest = masks / 'manifest.json'
    settings = {'schema': 4, 'model_sha256': fingerprint, 'mask_backend': backend,
                'threshold': threshold, 'margin': margin,
                'polarity': 'white_keep_black_foreground', 'naming': 'image_relative_name_plus_png',
                'mask_config': config,
                'inference': {'version': mask_tiles.VERSION, 'levels': [list(v) for v in mask_tiles.LEVELS[backend]]},
                'sources': {p.relative_to(images).as_posix(): [p.stat().st_size, p.stat().st_mtime_ns] for p in sources}}
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if (all(previous.get(k) == v for k, v in settings.items())
                and not (masks / 'persons').exists()
                and all(mask_path(p, images, masks).is_file() for p in sources)):
            print(f'[*] Reusing {len(sources)} combined foreground masks')
            return masks
    # Only fetch resources after confirming this dataset needs fresh inference.
    # A completed mask manifest can therefore be reused without a network call.
    model, inference_model = ensure_resources(
        download_progress, backend=backend, model_path=model
    )
    with model.open('rb') as stream:
        settings['model_sha256'] = _file_digest_hex(stream)
    # Invalidate completion before running: interrupted/failed batches cannot be reused.
    manifest.unlink(missing_ok=True)
    started = time.perf_counter()
    root = get_app_root()
    # Vulkan consumes the generated RVK schedule, while TensorRT consumes the
    # ONNX model. The TensorRT runtime directory is supplied through PATH.
    backend_model = inference_model if backend == 'vulkan' else model
    options = ['--model', str(backend_model.resolve()), '--threshold', str(threshold), '--margin', str(margin)]
    if backend == 'tensorrt':
        cache = Path(os.environ['RAVEN_RFDETR_CACHE']) if os.environ.get('RAVEN_RFDETR_CACHE') else (
            get_config_dir() / 'rfdetr-cache' if getattr(sys, 'frozen', False) else root / 'models')
        cache.mkdir(parents=True, exist_ok=True)
        options.extend(['--cache-dir', str(cache.resolve())])
        environment = masker_environment(executable)
    else:
        shaders = resolve_vulkan_shaders_dir(executable)
        if shaders is None:
            raise RuntimeError('RF-DETR Vulkan compiled shaders are missing from this app build')
        options.extend(['--shaders', str(shaders)])
        environment = os.environ.copy()
    # Captured: the executor prints one line per tile, which would bury the run log.
    run_options = {'env': environment, 'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT}
    if os.name == 'nt':
        # The masker is a console-subsystem executable; do not open a separate window for it.
        run_options['creationflags'] = subprocess.CREATE_NO_WINDOW

    def detect(input_dir, output_dir):
        result = subprocess.run([str(executable), '--input', str(input_dir), '--output', str(output_dir), *options],
                                **run_options)
        if result.returncode:
            output = (result.stdout or b'').decode('utf-8', 'replace').strip()
            raise RuntimeError(f'RF-DETR {backend} executor failed ({result.returncode}): {output[-2000:]}')

    static_masks = {}

    def camera_of(source):
        parts = source.relative_to(images).parts
        return parts[0] if len(parts) > 1 else ''

    def keep_for(shape, source):
        key = (camera_of(source), tuple(shape))
        if key not in static_masks:
            static_masks[key] = static_keep_mask(shape, key[0], config)
        return static_masks[key]

    def finish(source, mask):
        with Image.open(source) as image:
            dimensions = (image.height, image.width)
        if mask.shape != dimensions:
            raise ValueError(f'Mask dimensions invalid for {source}')
        mask[keep_for(dimensions, source) == 0] = 0
        success, encoded = cv2.imencode('.png', mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not success:
            raise OSError(f'Cannot encode combined mask for {source}')
        target = mask_path(source, images, masks)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(target)

    for stale in dataset.glob('.mask-tiles-*'):
        shutil.rmtree(stale, ignore_errors=True)
    by_camera = {}
    for source in sources:
        by_camera.setdefault(camera_of(source), []).append(source)
    for camera, frames in by_camera.items():
        with Image.open(frames[0]) as sample:
            mismatch = mask_orientation_mismatch(config, camera, (sample.height, sample.width))
        if mismatch:
            raise ValueError(mismatch)
    turns = {}
    with tempfile.TemporaryDirectory(prefix='.mask-tiles-', dir=dataset.resolve(), ignore_cleanup_errors=True) as work:
        detector = mask_tiles.TiledDetector(work, detect, mask_tiles.LEVELS[backend], keep_for)
        for camera, frames in by_camera.items():
            turns[camera], counts = detector.upright_rotation(frames)
            if turns[camera]:
                print(f'[*] {camera}: images are stored turned; detecting people rotated {90 * turns[camera]} deg '
                      f'({counts[turns[camera]]} people found in the test frames instead of {counts[0]})')
        detector.passes, done = 0, 0
        for start in range(0, len(sources), mask_tiles.CHUNK):
            jobs = [(source, turns[camera_of(source)]) for source in sources[start:start + mask_tiles.CHUNK]]
            detector.run(jobs, finish)
            done += len(jobs)
            print(f'[*] Person masks: {done}/{len(sources)} images '
                  f'({detector.passes / done:.0f} views each, {time.perf_counter() - started:.0f} s)', flush=True)
    # Schema 2 kept a duplicate person-only PNG tree. Remove it only after
    # every combined mask is valid; schema 3 reconstructs fixed exclusions from
    # the manifest and therefore needs just one PNG per frame.
    old_person_dir = masks / 'persons'
    if old_person_dir.exists():
        resolved_masks = masks.resolve()
        resolved_old = old_person_dir.resolve()
        if resolved_old == resolved_masks or not resolved_old.is_relative_to(resolved_masks):
            raise ValueError('Refusing to remove person masks outside the mask directory')
        shutil.rmtree(old_person_dir)
    settings.update(camera_rotation_deg={camera: 90 * value for camera, value in turns.items()},
                    image_count=len(sources), elapsed_seconds=time.perf_counter() - started)
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    temporary.replace(manifest)
    print(f'[+] {len(sources)} combined foreground masks ready: {masks}')
    return masks
