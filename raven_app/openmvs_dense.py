"""Dense photogrammetry from the fisheye photos with OpenMVS, guided by the LiDAR.

Runs on the 3DGS export (metric poses, masks, LiDAR seed) and writes only to its own folder:

    <colmap_3dgs>/dense_openmvs/
        dense_photo.ply     what the photos alone reconstructed
        dense_fused.ply     every photo point + the LiDAR points where the photos have none (mode 'fused')
        report.json         settings, counts, timings, and the accuracy measured against the LiDAR
        work/               images, masks, scene and depth maps (deleted unless keep_work)

The photos are never cut into pinhole faces. Each one stays a single fisheye: it is resampled once to the
ideal equidistant fisheye (pixel radius = f * theta), which only removes the calibrated lens distortion.
OpenMVS has no fisheye model, so this needs the patched DensifyPointCloud (third_party/openmvs): there, the
camera type OpenMVS calls SPHERICAL is this fisheye, on a square image spanning FISHEYE_FOV radians. A stock
OpenMVS would read the same file as a 360 panorama, so `check_binary` refuses a program without the patch.

The LiDAR guides it: points seen by each photo give OpenMVS the neighbour photos and the starting depths.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from raven_app.dense_fusion import _voxel_thin, read_ply, write_ply

SKY_SIZE = 416                                   # px of the working copy in which the sky is searched
FISHEYE_FOV = 3.5                  # radians across the image width; the same constant is in the patch
PATCH_MARK = b'LC360-FISHEYE-3.5'  # string the patched DensifyPointCloud carries
MAX_THETA = 1.5                    # rays farther from the axis are masked: the rim is blurred and flared
QUALITY = {'draft': 1024, 'balanced': 1664, 'high': 2496, 'full': 3328}   # fisheye image width
DENSIFY_PRESETS = {'draft': (6, 1), 'balanced': (6, 1), 'high': (8, 2), 'full': (8, 2)}  # (neighbors, geometric_iters)
MODES = ('fused', 'photo')
MESH_LIDAR_VIEWS = 8               # photos kept per LiDAR point that fills a gap of the mesh
CACHE_SIGNATURE_FILE = '.cache_signature.json'
_PINHOLE_MAX_R2 = 25.0             # tan^2(78.7 deg): pinhole rays never exceed this


# --- COLMAP cameras -------------------------------------------------------------------------------
def is_fisheye_model(model: str) -> bool:
    """True for COLMAP fisheye camera models; False for rectilinear pinhole models."""
    return str(model).upper().endswith('FISHEYE')


def _radial_fisheye(u, v, coeffs):
    r2 = u * u + v * v
    d, p = np.zeros_like(r2), r2
    for k in coeffs:
        d, p = d + k * p, p * r2
    return d


def _pinhole_monotone_r2_limit(coeffs) -> float:
    """Largest r^2 <= _PINHOLE_MAX_R2 before radial distortion folds back (d/dr [r*(1+rad)] <= 0.05 or 1+rad <= 0.1)."""
    coeffs = tuple(float(c) for c in coeffs)
    if not any(coeffs):
        return _PINHOLE_MAX_R2
    r2 = np.linspace(0.0, _PINHOLE_MAX_R2, 2501)
    f = np.ones_like(r2)
    df = np.ones_like(r2)
    p = r2
    for idx, k in enumerate(coeffs, 1):
        f = f + k * p
        df = df + (2 * idx + 1) * k * p
        p = p * r2
    bad = np.flatnonzero((f <= 0.1) | (df <= 0.05))
    return float(r2[bad[0]]) if len(bad) else _PINHOLE_MAX_R2


def project_rays(model, params, d):
    """Pixels (COLMAP convention, first pixel centre at 0.5) of unit rays `d` (N,3), and which are valid."""
    p = list(params)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    rho = np.hypot(x, y)
    theta = np.arctan2(rho, z)
    fisheye = is_fisheye_model(model)
    if fisheye:
        s = np.where(rho > 1e-9, theta / np.maximum(rho, 1e-9), 1.0)
        u, v, valid = x * s, y * s, np.ones(len(d), bool)
    else:
        valid = z > 0.05
        zz = np.where(valid, z, 1.0)
        u, v = x / zz, y / zz
    r2 = u * u + v * v
    if model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE'):
        fx = fy = p[0]
        cx, cy, rest = p[1], p[2], p[3:]
        if not fisheye:
            valid = valid & (r2 <= _pinhole_monotone_r2_limit(rest))
        rad = _radial_fisheye(u, v, rest)
        du, dv = u * rad, v * rad
    else:
        fx, fy, cx, cy = p[:4]
        rest = p[4:]
        if model in ('PINHOLE',):
            valid = valid & (r2 <= _PINHOLE_MAX_R2)
            du = dv = 0.0
        elif model == 'OPENCV_FISHEYE':
            rad = _radial_fisheye(u, v, rest)
            du, dv = u * rad, v * rad
        elif model in ('OPENCV', 'THIN_PRISM_FISHEYE'):
            k1, k2, p1, p2, *more = rest
            k3, k4, sx, sy = more if more else (0.0, 0.0, 0.0, 0.0)
            radial_coeffs = (k1, k2, k3, k4)
            if not fisheye:
                valid = valid & (r2 <= _pinhole_monotone_r2_limit(radial_coeffs))
            rad = _radial_fisheye(u, v, radial_coeffs)
            du = u * rad + 2 * p1 * u * v + p2 * (r2 + 2 * u * u) + sx * r2
            dv = v * rad + 2 * p2 * u * v + p1 * (r2 + 2 * v * v) + sy * r2
        elif model == 'FULL_OPENCV':
            k1, k2, p1, p2, k3, k4, k5, k6 = (list(rest) + [0.0] * 8)[:8]
            num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
            safe_den = np.where(np.abs(den) > 0.1, den, 1.0)
            rad = num / safe_den - 1.0
            valid = valid & (r2 <= _PINHOLE_MAX_R2) & (den > 0.1) & (num / safe_den > 0.1)
            du = u * rad + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
            dv = v * rad + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
        else:
            raise ValueError(f'camera model {model} is not supported for dense photogrammetry')
    return np.column_stack([fx * (u + du) + cx, fy * (v + dv) + cy]), valid


def pinhole_output_size(w: int, h: int, max_size: int) -> tuple[int, int]:
    """Aspect-preserving even output size (width, height) with longest side <= max_size."""
    longest = max(int(w), int(h), 1)
    scale = min(1.0, float(max_size) / longest)
    out_w = max(2, int(round(w * scale / 2.0)) * 2)
    out_h = max(2, int(round(h * scale / 2.0)) * 2)
    return out_w, out_h


def pinhole_intrinsics(model, w, h, params, out_w, out_h):
    """Ideal undistorted pinhole (fx, fy, cx, cy) in 0-based pixel coordinates for output (out_w, out_h)."""
    p = list(params)
    if model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL'):
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
    else:
        fx, fy, cx, cy = (float(v) for v in p[:4])
    sx, sy = out_w / float(w), out_h / float(h)
    return fx * sx, fy * sy, cx * sx - 0.5, cy * sy - 0.5


def camera_specs_for(cameras, size, *, preserve_pinhole=True):
    """Per-camera OpenMVS preparation spec: fisheye -> square SPHERICAL, pinhole -> aspect-preserving PINHOLE."""
    specs = {}
    for cid, (model, w, h, params) in cameras.items():
        if preserve_pinhole and not is_fisheye_model(model):
            out_w, out_h = pinhole_output_size(w, h, size)
            fx, fy, cx, cy = pinhole_intrinsics(model, w, h, params, out_w, out_h)
            specs[cid] = {'kind': 'pinhole', 'width': out_w, 'height': out_h,
                          'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}
        else:
            f, c = size / FISHEYE_FOV, (size - 1) / 2
            specs[cid] = {'kind': 'fisheye', 'width': size, 'height': size,
                          'fx': f, 'fy': f, 'cx': c, 'cy': c}
    return specs


def pinhole_rays(out_w, out_h, fx, fy, cx, cy):
    """Unit rays (out_h*out_w, 3) and off-axis angle of every pixel of an ideal pinhole image."""
    u = (np.arange(out_w, dtype=np.float64) - cx) / fx
    v = (np.arange(out_h, dtype=np.float64) - cy) / fy
    uu, vv = np.meshgrid(u, v)
    inv = 1.0 / np.sqrt(uu * uu + vv * vv + 1.0)
    rays = np.column_stack([(uu * inv).ravel(), (vv * inv).ravel(), inv.ravel()])
    theta = np.arccos(np.clip(inv, -1.0, 1.0))
    return rays, theta


def pinhole_project(X, fx, fy, cx, cy):
    """Pixels (0-based pixel centres) and front-of-camera mask of camera-frame points."""
    z = X[:, 2]
    front = z > 1e-6
    zz = np.where(front, z, 1.0)
    px = np.column_stack([fx * (X[:, 0] / zz) + cx, fy * (X[:, 1] / zz) + cy])
    return px, front


def build_pinhole_remap(model, w, h, params, spec):
    """(map_x, map_y, inside) undistorting a pinhole photo to its ideal OpenMVS PINHOLE camera."""
    out_w, out_h = spec['width'], spec['height']
    rays, _ = pinhole_rays(out_w, out_h, spec['fx'], spec['fy'], spec['cx'], spec['cy'])
    px, valid = project_rays(model, params, rays)
    px -= 0.5
    inside = valid & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] <= w - 1) & (px[:, 1] <= h - 1)
    return (px[:, 0].reshape(out_h, out_w).astype(np.float32),
            px[:, 1].reshape(out_h, out_w).astype(np.float32),
            inside.reshape(out_h, out_w))


def equidistant_rays(size):
    """Unit rays (size*size,3) and angle to the axis of every pixel of the square fisheye image."""
    c = (np.arange(size) - (size - 1) / 2) * FISHEYE_FOV / size
    u, v = np.meshgrid(c, c)
    theta = np.hypot(u, v)
    s = np.sinc(theta / math.pi)            # sin(theta)/theta
    return np.column_stack([(u * s).ravel(), (v * s).ravel(), np.cos(theta).ravel()]), theta


def equidistant_project(X, size):
    """Pixels (integer pixel centres) and angle to the axis of camera-frame points."""
    rho = np.hypot(X[:, 0], X[:, 1])
    theta = np.arctan2(rho, X[:, 2])
    k = theta / np.maximum(rho, 1e-12) * (size / FISHEYE_FOV)
    return X[:, :2] * k[:, None] + (size - 1) / 2, theta


def _rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_colmap_text(sparse):
    """({camera id: (model, w, h, params)}, [(name, camera id, R world->camera, centre)]) of a text model."""
    sparse = Path(sparse)
    if not (sparse / 'images.txt').is_file():
        raise FileNotFoundError(f'{sparse} has no images.txt')
    cameras, images = {}, []
    for line in (sparse / 'cameras.txt').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            t = line.split()
            cameras[int(t[0])] = (t[1], int(t[2]), int(t[3]), [float(a) for a in t[4:]])
    lines = [l for l in (sparse / 'images.txt').read_text(encoding='utf-8').splitlines() if not l.startswith('#')]
    for line in lines[0::2]:
        t = line.split(maxsplit=9)
        if len(t) < 10:
            continue
        R = _rotation([float(a) for a in t[1:5]])
        images.append((t[9].strip(), int(t[8]), R, -(R.T * np.array([float(a) for a in t[5:8]])).sum(axis=1)))
    return cameras, images


# --- images ---------------------------------------------------------------------------------------
def stereographic_rays(size):
    """Same as equidistant_rays for a stereographic fisheye that reaches MAX_THETA at the image border."""
    c = (np.arange(size) - (size - 1) / 2) / stereographic_focal(size)
    u, v = np.meshgrid(c, c)
    r = np.hypot(u, v)
    theta = 2 * np.arctan(r / 2)
    s = np.where(r > 1e-9, np.sin(theta) / np.maximum(r, 1e-9), 1.0)
    return np.column_stack([(u * s).ravel(), (v * s).ravel(), np.cos(theta).ravel()]), theta


def stereographic_focal(size):
    return size / (4 * math.tan(MAX_THETA / 2))


def build_remap(model, w, h, params, size, rays_of=equidistant_rays):
    """(map_x, map_y, inside) resampling a photo to the ideal fisheye; `inside` is where it has pixels."""
    rays, theta = rays_of(size)
    px, valid = project_rays(model, params, rays)
    px -= 0.5
    inside = valid & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] <= w - 1) & (px[:, 1] <= h - 1)
    inside = inside.reshape(size, size) & (theta <= MAX_THETA)
    return (px[:, 0].reshape(size, size).astype(np.float32), px[:, 1].reshape(size, size).astype(np.float32), inside)


def _read_image(path, flag):
    import cv2
    data = cv2.imdecode(np.fromfile(str(path), np.uint8), flag)      # cv2.imread fails on accented paths
    if data is None:
        raise ValueError(f'cannot read {path}')
    return data


def _write_image(path, image, *args):
    import cv2
    ok, data = cv2.imencode(Path(path).suffix, image, list(args))
    if not ok:
        raise ValueError(f'cannot encode {path}')
    data.tofile(str(path))


def _write_image_safe(path, image, *args):
    """Write an image atomically via temp file + os.replace so existing hardlinks elsewhere are never mutated."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{threading.get_ident()}.tmp{path.suffix}')
    try:
        _write_image(tmp, image, *args)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def find_mask(colmap_dir, name):
    for candidate in (colmap_dir / 'masks' / f'{name}.png', colmap_dir / 'masks' / Path(name).with_suffix('.png')):
        if candidate.is_file():
            return candidate
    return None


def _precompute_pinhole_sky_spec(spec):
    sw, sh = pinhole_output_size(spec['width'], spec['height'], SKY_SIZE)
    sx, sy = sw / float(spec['width']), sh / float(spec['height'])
    fx_s, fy_s = spec['fx'] * sx, spec['fy'] * sy
    cx_s, cy_s = (spec['cx'] + 0.5) * sx - 0.5, (spec['cy'] + 0.5) * sy - 0.5
    srays, _ = pinhole_rays(sw, sh, fx_s, fy_s, cx_s, cy_s)
    return sw, sh, fx_s, fy_s, cx_s, cy_s, srays


def sky_lidar_support(R, C, surface, rays, theta, *, spec=None, valid_mask=None, precomputed_pinhole=None):
    """Pure-LiDAR geometric sky check at `(sh, sw)` before decoding any image.

    Returns ``None`` when no open sky patch exists far from LiDAR returns, or
    ``(hit, up, far, inside, sw, sh, valid_bool)`` for :func:`sky_mask`.
    ``valid_mask`` may be passed either at ``(sh, sw)`` or at full photo resolution.
    """
    import cv2
    if not len(surface):
        return None
    d = surface - C
    Xc = d[:, 0:1] * R[:, 0] + d[:, 1:2] * R[:, 1] + d[:, 2:3] * R[:, 2]
    is_pinhole = spec is not None and spec.get('kind') == 'pinhole'
    if is_pinhole:
        sw, sh, fx_s, fy_s, cx_s, cy_s, srays = (
            precomputed_pinhole if precomputed_pinhole is not None else _precompute_pinhole_sky_spec(spec)
        )
        px, front = pinhole_project(Xc, fx_s, fy_s, cx_s, cy_s)
        q = np.rint(px).astype(np.int64)
        ok = front & (q[:, 0] >= 0) & (q[:, 0] < sw) & (q[:, 1] >= 0) & (q[:, 1] < sh)
        inside = np.ones((sh, sw), bool)
    else:
        sw = sh = SKY_SIZE
        px, angle = equidistant_project(Xc, SKY_SIZE)
        q = np.rint(px).astype(np.int64)
        sky_max_theta = (FISHEYE_FOV / 2.0) if valid_mask is not None else MAX_THETA
        ok = (angle < sky_max_theta + 0.1) & (q >= 0).all(axis=1) & (q < SKY_SIZE).all(axis=1)
        srays = rays
        inside = theta < sky_max_theta
    valid_bool = None
    if valid_mask is not None:
        valid_bool = np.asarray(valid_mask, dtype=bool)
        if valid_bool.shape == (sh, sw):
            valid_small = valid_bool
        else:
            valid_small = cv2.resize(valid_bool.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        inside = inside & valid_small
    hit = np.zeros((sh, sw), np.uint8)
    hit[q[ok, 1], q[ok, 0]] = 1
    hit = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    up = (srays[:, 0] * R[0, 2] + srays[:, 1] * R[1, 2] + srays[:, 2] * R[2, 2]).reshape(sh, sw)
    far = inside & (up > 0.25) & (cv2.dilate(hit, np.ones((15, 15), np.uint8)) == 0)
    if not ok.any() or far.sum() < 50:
        return None
    return hit, up, far, inside, sw, sh, valid_bool


def sky_mask(photo, R, C, surface, rays, theta, *, spec=None, valid_mask=None,
             precomputed_pinhole=None, lidar_support=None):
    """Sky pixels of a fisheye or pinhole photo (h,w,3): bright, colourless or blue, above the horizon and where no
    LiDAR return lies, connected to a patch far from every return. Left in, it fills the gaps of rooflines and
    bleeds into walls.

    For fisheye (`spec is None` or `spec['kind'] == 'fisheye'`), `rays`, `theta` are equidistant_rays(SKY_SIZE).
    For pinhole (`spec['kind'] == 'pinhole'`), `rays` and `theta` are ignored and computed from `spec`.
    When `valid_mask` (bool (h,w)) is provided, pixels outside it (e.g. BORDER_REPLICATE edges) are excluded from
    both seed statistics and the returned mask.
    `surface` are LiDAR points with z up."""
    import cv2
    ph, pw = photo.shape[:2]
    none = np.zeros((ph, pw), bool)
    if lidar_support is None:
        if valid_mask is not None and np.asarray(valid_mask).shape != (ph, pw):
            raise ValueError(f'valid_mask shape {np.asarray(valid_mask).shape} does not match photo shape {(ph, pw)}')
        lidar_support = sky_lidar_support(
            R, C, surface, rays, theta,
            spec=spec, valid_mask=valid_mask, precomputed_pinhole=precomputed_pinhole,
        )
    if lidar_support is None:
        return none
    hit, up, far, inside, sw, sh, valid_bool = lidar_support
    small = cv2.resize(photo, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.int16)
    bright = 0.6 * np.median(small.max(axis=2)[far])

    def skyish(image):
        b, g, r = (image[..., k].astype(np.int16) for k in range(3))
        return (np.maximum(np.maximum(b, g), r) > bright) & (b >= r - 8) & (b >= g - 12)

    luma, looks = small.astype(np.float32).mean(axis=2), skyish(small)
    smooth = np.hypot(cv2.Sobel(luma, cv2.CV_32F, 1, 0, scale=0.25), cv2.Sobel(luma, cv2.CV_32F, 0, 1, scale=0.25)) < 12

    def connected(allowed, seeds):
        count, label = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
        use = np.zeros(count, bool)
        use[np.unique(label[seeds & allowed])] = True
        return use[label] & allowed

    above = inside & (up > 0.05) & looks
    sky = connected(above & (hit == 0), far & smooth)
    if not sky.any():
        return none
    # stray returns (reflections in glass) also lie in front of the sky: next to it, smooth blue is sky
    blue = above & smooth & (small[..., 0] > small[..., 2] + 30)
    sky = connected(sky | (blue & (cv2.dilate(sky.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)), sky)
    # one coarse pixel wider, then cut at the real edge of the roof
    wide = cv2.dilate(sky.astype(np.uint8), np.ones((3, 3), np.uint8))
    mask = (cv2.resize(wide, (pw, ph), interpolation=cv2.INTER_NEAREST) > 0) & skyish(photo)
    if valid_bool is not None and valid_bool.shape == (ph, pw):
        mask &= valid_bool
    return mask


def build_inverse_sky_remap(model, w, h, params, spec):
    """Precompute `(mx, my, ok)` mapping a coarse original-image grid `(gw, gh)` into prepared coordinates.

    Shared across all photos of a camera so inverse lens unprojection (e.g. 30-iter THIN_PRISM_FISHEYE)
    runs once per camera_id instead of once per image. Returns `None` if unsupported."""
    pw, ph = int(spec['width']), int(spec['height'])
    gw = min(w, max(64, pw))
    gh = min(h, max(64, ph))
    gx = (np.arange(gw, dtype=np.float64) + 0.5) * (w / gw)
    gy = (np.arange(gh, dtype=np.float64) + 0.5) * (h / gh)
    xx, yy = np.meshgrid(gx, gy)
    if spec['kind'] == 'pinhole':
        p = list(params)
        if model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL'):
            fx = fy = float(p[0])
            cx, cy, rest = float(p[1]), float(p[2]), p[3:]
            k1 = float(rest[0]) if len(rest) >= 1 else 0.0
            k2 = float(rest[1]) if len(rest) >= 2 else 0.0
            p1 = p2 = k3 = k4 = k5 = k6 = 0.0
        else:
            fx, fy, cx, cy, rest = float(p[0]), float(p[1]), float(p[2]), float(p[3]), p[4:]
            vals = [float(v) for v in rest] + [0.0] * 8
            if model == 'PINHOLE':
                k1 = k2 = p1 = p2 = k3 = k4 = k5 = k6 = 0.0
            elif model == 'FULL_OPENCV':
                k1, k2, p1, p2, k3, k4, k5, k6 = vals[:8]
            else:
                k1, k2, p1, p2 = vals[:4]
                k3 = k4 = k5 = k6 = 0.0
        ud = (xx.ravel() - cx) / fx
        vd = (yy.ravel() - cy) / fy
        u, v = ud.copy(), vd.copy()
        if any((k1, k2, p1, p2, k3, k4, k5, k6)):
            for _ in range(6):
                r2 = np.minimum(u * u + v * v, _PINHOLE_MAX_R2)
                num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
                scale = np.where(den > 0.1, num / np.where(den > 0.1, den, 1.0), 1.0)
                scale = np.maximum(scale, 0.1)
                tx = 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
                ty = 2.0 * p2 * u * v + p1 * (r2 + 2.0 * v * v)
                u = (ud - tx) / scale
                v = (vd - ty) / scale
        rays = np.column_stack([u, v, np.ones_like(u)])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        px, front = pinhole_project(rays, spec['fx'], spec['fy'], spec['cx'], spec['cy'])
        mx = px[:, 0].reshape(gh, gw).astype(np.float32)
        my = px[:, 1].reshape(gh, gw).astype(np.float32)
        ok = front.reshape(gh, gw)
        return mx, my, ok, (gw, gh), (pw, ph)

    from raven_app import photo_alignment as pa
    from raven_app import photo_refine as pr
    tp = pr.thin_prism_params(model, params)
    if tp is None and model in ('SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE'):
        p = [float(v) for v in params]
        k1 = p[3] if len(p) >= 4 else 0.0
        k2 = p[4] if len(p) >= 5 else 0.0
        tp = np.array([p[0], p[0], p[1], p[2], k1, k2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    if tp is None:
        return None
    rays, ok = pa._unproject(tp, np.column_stack([xx.ravel(), yy.ravel()]))
    px, _ = equidistant_project(rays, pw)
    mx = px[:, 0].reshape(gh, gw).astype(np.float32)
    my = px[:, 1].reshape(gh, gw).astype(np.float32)
    return mx, my, ok.reshape(gh, gw), (gw, gh), (pw, ph)


def _sky_mask_original_coords(sky_prepared, model, w, h, params, spec, *, inv_remap=None):
    """Map a prepared (fisheye or pinhole) sky mask back to the original photo's pixel grid."""
    import cv2
    if not sky_prepared.any():
        return np.zeros((h, w), bool)
    remap_data = inv_remap if inv_remap is not None else build_inverse_sky_remap(model, w, h, params, spec)
    if remap_data is None:
        return np.zeros((h, w), bool)
    mx, my, ok_grid, (gw, gh), _ = remap_data
    sampled = cv2.remap(sky_prepared.astype(np.uint8) * 255, mx, my, cv2.INTER_NEAREST, borderValue=0) > 127
    sampled &= ok_grid
    if (gw, gh) != (w, h):
        sampled = cv2.resize(sampled.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return sampled


def prepare_images(colmap_dir, cameras, images, size, work, threads=8, log=print, *, rays_of=equidistant_rays,
                   focal=None, names=None, mask_dir='masks', mask_name='{}.mask.png', shutter=None, surface=None,
                   preserve_pinhole=False, camera_specs=None, export_sky_masks_dir=None, combine_sky_into_masks=False):
    """Write work/images/NNNNN.jpg + work/masks/NNNNN.mask.png (255 = use, 0 = ignore).

    With `preserve_pinhole=True`, rectilinear pinhole cameras (PINHOLE, OPENCV, SIMPLE_RADIAL, ...) stay
    undistorted pinhole images instead of being squashed into a fisheye frame.
    With `surface` (LiDAR points) the sky is masked too (equidistant fisheye and pinhole photos), and `shutter`
    (photo_refine) also removes the rolling shutter, for a scene at those points.
    When `export_sky_masks_dir` is given, per-photo sky masks (255=keep, 0=sky) are also written in original photo
    coordinates so downstream 3DGS/photogrammetry exports can reuse them.
    Returns the visibility masks for lidar_views."""
    import cv2
    from raven_app import photo_refine
    names = names or [f'{i:05d}' for i in range(len(images))]
    (work / 'images').mkdir(parents=True, exist_ok=True)
    (work / mask_dir).mkdir(parents=True, exist_ok=True)
    used_cids = {i[1] for i in images}
    specs = camera_specs if camera_specs is not None else camera_specs_for(
        {cid: cameras[cid] for cid in used_cids}, size, preserve_pinhole=preserve_pinhole)
    maps = {}
    shrink = {}
    for cid in used_cids:
        spec = specs[cid]
        if spec['kind'] == 'pinhole':
            maps[cid] = build_pinhole_remap(*cameras[cid], spec)
            shrink[cid] = min(1.0, spec['width'] / float(cameras[cid][1]))
        else:
            maps[cid] = build_remap(*cameras[cid], size, rays_of)
            # photos finer than the working size are shrunk first, or the resampling would skip pixels
            shrink[cid] = min(1.0, (focal or size / FISHEYE_FOV) / cameras[cid][3][0])
    sky_rays = equidistant_rays(SKY_SIZE) if surface is not None and rays_of is equidistant_rays else None
    sky_surface = surface
    if sky_surface is not None and len(sky_surface) > 500_000:
        sky_surface = sky_surface[_voxel_thin(sky_surface, 0.15)]
    fisheye_sky_theta_ok = (rays_of(size)[1] <= (FISHEYE_FOV / 2.0)) if sky_rays is not None else None
    pinhole_sky_specs = {}
    inv_sky_remaps = {}
    for cid in used_cids:
        spec = specs[cid]
        if sky_rays is not None and spec['kind'] == 'pinhole':
            pinhole_sky_specs[cid] = _precompute_pinhole_sky_spec(spec)
        if sky_rays is not None and (export_sky_masks_dir is not None or combine_sky_into_masks):
            _, cam_w, cam_h, cam_params = cameras[cid]
            inv_sky_remaps[cid] = build_inverse_sky_remap(cameras[cid][0], cam_w, cam_h, cam_params, spec)

    skies = np.zeros(len(images))
    sky_out_root = Path(export_sky_masks_dir) if export_sky_masks_dir else None

    def one(index):
        name, cid, _, _ = images[index]
        spec = specs[cid]
        mx, my, inside = maps[cid]
        if shutter is not None and shutter[index] is not None and spec['kind'] == 'fisheye':
            mx, my, inside = photo_refine.shutter_maps(cameras[cid], size, rays_of, maps[cid], shutter[index],
                                                       photo_refine.inverse_range(surface, *images[index][2:]))
        photo, s = _read_image(colmap_dir / 'images' / name, cv2.IMREAD_COLOR), shrink[cid]
        h, w = photo.shape[:2]
        if (w, h) != (cameras[cid][1], cameras[cid][2]):
            raise ValueError(f'{name} is {w}x{h} but its camera is {cameras[cid][1]}x{cameras[cid][2]}')
        sx = sy = 1.0
        if s < 0.9:
            small = cv2.resize(photo, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            sx, sy, photo = small.shape[1] / w, small.shape[0] / h, small
        out = cv2.remap(photo, (mx + 0.5) * sx - 0.5, (my + 0.5) * sy - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        keep = inside
        mask_path = find_mask(colmap_dir, name)
        orig_mask = None
        if mask_path is not None:
            orig_mask = _read_image(mask_path, cv2.IMREAD_GRAYSCALE)
            if orig_mask.shape != (h, w):
                orig_mask = cv2.resize(orig_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            keep = keep & (cv2.remap(orig_mask, mx, my, cv2.INTER_NEAREST, borderValue=0) > 127)
        if sky_rays is not None:
            if spec['kind'] == 'fisheye' and fisheye_sky_theta_ok is not None:
                # Detect sky out to full FOV (FISHEYE_FOV/2) rather than stopping at MAX_THETA=1.5 rad
                # so exported 3DGS sky_masks/masks do not leave an unmasked bright ring near the lens rim.
                sky_valid = (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1) & fisheye_sky_theta_ok
            else:
                sky_valid = inside
            sky = sky_mask(out, *images[index][2:], sky_surface, *sky_rays, spec=spec,
                           valid_mask=sky_valid, precomputed_pinhole=pinhole_sky_specs.get(cid)) & sky_valid
            keep = keep & ~sky
            skies[index] = (sky & inside).sum() / max(1, inside.sum())
            if sky_out_root is not None or combine_sky_into_masks:
                orig_sky = _sky_mask_original_coords(sky, *cameras[cid], spec, inv_remap=inv_sky_remaps.get(cid))
                if sky_out_root is not None:
                    dst_sky = sky_out_root / f'{name}.png'
                    dst_sky.parent.mkdir(parents=True, exist_ok=True)
                    _write_image(dst_sky, ((~orig_sky).astype(np.uint8) * 255), cv2.IMWRITE_PNG_COMPRESSION, 1)
                if combine_sky_into_masks and orig_sky.any():
                    dst_mask = mask_path if mask_path is not None else (colmap_dir / 'masks' / f'{name}.png')
                    dst_mask.parent.mkdir(parents=True, exist_ok=True)
                    base_keep = (orig_mask > 127) if orig_mask is not None else np.ones((h, w), bool)
                    # Atomic replace breaks any hardlink to output_dir/masks/ or photo_alignment/masks/
                    _write_image_safe(dst_mask, ((base_keep & ~orig_sky).astype(np.uint8) * 255),
                                      cv2.IMWRITE_PNG_COMPRESSION, 1)
        # the matching window must not straddle a person and the wall behind it
        keep = cv2.erode(keep.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0)
        out[~inside] = 0
        _write_image(work / 'images' / f'{names[index]}.jpg', out, cv2.IMWRITE_JPEG_QUALITY, 96)
        _write_image(work / mask_dir / mask_name.format(names[index]), keep * 255, cv2.IMWRITE_PNG_COMPRESSION, 1)
        if spec['kind'] == 'pinhole':
            vw, vh = pinhole_output_size(spec['width'], spec['height'], VIS_SIZE)
            return cv2.resize(keep, (vw, vh), interpolation=cv2.INTER_AREA) > 0
        return cv2.resize(keep, (VIS_SIZE, VIS_SIZE), interpolation=cv2.INTER_AREA) > 0

    with ThreadPoolExecutor(threads) as pool:
        masks = list(pool.map(one, range(len(images))))
    n_pinhole = sum(1 for _, cid, _, _ in images if specs[cid]['kind'] == 'pinhole')
    n_fisheye = len(images) - n_pinhole
    if n_pinhole and n_fisheye:
        summary = f'[+] {n_fisheye} fisheye ({size}x{size} px) + {n_pinhole} pinhole (up to {size} px) photos prepared'
    elif n_pinhole:
        summary = f'[+] {n_pinhole} pinhole photos prepared (up to {size} px)'
    else:
        summary = f'[+] {len(images)} fisheye photos prepared at {size}x{size} px (one resampling, no pinhole faces)'
    log(summary + (f'; {100 * skies.mean():.0f} % of them is sky, left out' if skies.any() else ''))
    return masks


# --- LiDAR seed -----------------------------------------------------------------------------------
VIS_SIZE = 512


def find_lidar_seed(colmap_dir):
    """The export's LiDAR cloud; the LiDAR-only copy when the seed was densified."""
    sparse = colmap_dir / 'sparse' / '0'
    return next((p for p in (sparse / 'points3D_lidar_only.ply', sparse / 'points3D.ply', colmap_dir / 'points3D.ply')
                 if p.is_file()), None)


def _build_spatial_grid(pts32: np.ndarray, cell_size: float):
    """Build a sorted-slice 3D spatial grid mapping (cx, cy, cz) -> (start, end) in sorted_idx."""
    if not len(pts32):
        return np.empty(0, dtype=np.int64), {}, float(cell_size)
    cell = float(cell_size)
    cc = np.floor(pts32 / cell).astype(np.int32)
    sorted_idx = np.lexsort((cc[:, 2], cc[:, 1], cc[:, 0]))
    sc = cc[sorted_idx]
    change = np.empty(len(sc), dtype=bool)
    change[0] = True
    change[1:] = (sc[1:, 0] != sc[:-1, 0]) | (sc[1:, 1] != sc[:-1, 1]) | (sc[1:, 2] != sc[:-1, 2])
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(sc)
    ukeys = sc[starts]
    grid = {
        (int(ukeys[k, 0]), int(ukeys[k, 1]), int(ukeys[k, 2])): (int(starts[k]), int(ends[k]))
        for k in range(len(starts))
    }
    return sorted_idx, grid, cell


def _rotate_cam_f32(d: np.ndarray, R32: np.ndarray) -> np.ndarray:
    """Element-wise R @ d in float32 (matches d @ R.T, safe inside threads without OpenBLAS)."""
    X = np.empty_like(d)
    X[:, 0] = d[:, 0] * R32[0, 0] + d[:, 1] * R32[0, 1] + d[:, 2] * R32[0, 2]
    X[:, 1] = d[:, 0] * R32[1, 0] + d[:, 1] * R32[1, 1] + d[:, 2] * R32[1, 2]
    X[:, 2] = d[:, 0] * R32[2, 0] + d[:, 1] * R32[2, 1] + d[:, 2] * R32[2, 2]
    return X


def lidar_views(xyz, images, masks, occluder_xyz=None, max_views=24, max_range=60.0, tol=0.03, log=print,
                *, camera_specs=None, zbuffers=None, return_zbuffers=False):
    """Which photos see each LiDAR point: in the mask and not behind the cloud's own z-buffer.

    Returns (N, max_views) image indices, -1 padded, nearest photos first. `occluder_xyz` is a denser cloud
    for the z-buffer than the points themselves. Pass `return_zbuffers=True` to also return the per-image
    z-buffers so a subsequent call (e.g. gap points for meshing) can reuse them via `zbuffers=`."""
    import cv2

    xyz32 = np.asarray(xyz, dtype=np.float32)
    n = len(xyz32)
    n_imgs = len(images)
    if n_imgs == 0:
        empty = np.full((n, max_views), -1, np.int32)
        return (empty, []) if return_zbuffers else empty

    # Precompute per-image float32 parameters
    img_params = []
    for index, (_, cid, R, C) in enumerate(images):
        spec = camera_specs.get(cid) if camera_specs else None
        is_pinhole = spec is not None and spec.get('kind') == 'pinhole'
        mh, mw = masks[index].shape[:2]
        if is_pinhole:
            sx, sy = mw / float(spec['width']), mh / float(spec['height'])
            pin = (spec['fx'] * sx, spec['fy'] * sy, (spec['cx'] + 0.5) * sx - 0.5, (spec['cy'] + 0.5) * sy - 0.5)
        else:
            pin = None
        img_params.append((
            np.asarray(R, dtype=np.float32),
            np.asarray(C, dtype=np.float32),
            mh, mw, is_pinhole, pin,
        ))

    max_range_f = float(max_range)
    min_r2 = 0.04
    max_r2 = max_range_f * max_range_f
    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    n_workers = min(12, os.cpu_count() or 1, max(1, n_imgs))

    # Phase A: z-buffers per image (skipped when caller supplies cached zbuffers)
    if zbuffers is None:
        occ32 = xyz32 if occluder_xyz is None else np.asarray(occluder_xyz, dtype=np.float32)
        occ_cell = max(10.0, max_range_f / 3.0)
        r_cells = int(math.ceil(max_range_f / occ_cell))
        occ_sorted, occ_grid, _ = _build_spatial_grid(occ32, occ_cell)

        def build_zbuffer(index):
            R32, C32, mh, mw, is_pinhole, pin = img_params[index]
            z = np.full(mh * mw, np.inf, np.float32)
            if occ_grid:
                cx, cy, cz = (int(v) for v in np.floor(C32 / occ_cell))
                slices = []
                for dx in range(-r_cells, r_cells + 1):
                    for dy in range(-r_cells, r_cells + 1):
                        for dz in range(-r_cells, r_cells + 1):
                            sl = occ_grid.get((cx + dx, cy + dy, cz + dz))
                            if sl is not None:
                                slices.append(sl)
                if slices:
                    cand = (
                        np.concatenate([occ_sorted[s:e] for s, e in slices])
                        if len(slices) > 1
                        else occ_sorted[slices[0][0]:slices[0][1]]
                    )
                    d = occ32[cand] - C32
                    rng2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
                    in_r = (rng2 > min_r2) & (rng2 < max_r2)
                    if in_r.any():
                        d = d[in_r]
                        rng = np.sqrt(rng2[in_r])
                        X = _rotate_cam_f32(d, R32)
                        # MAX_THETA = 1.5 rad < pi/2, so both pinhole and fisheye require X[:, 2] > 0
                        front = X[:, 2] > 0.0
                        if front.any():
                            X, rng = X[front], rng[front]
                            if is_pinhole:
                                fx_v, fy_v, cx_v, cy_v = pin
                                px, ok_p = pinhole_project(X, fx_v, fy_v, cx_v, cy_v)
                                ok = ok_p
                            else:
                                px, theta = equidistant_project(X, mw)
                                ok = theta < MAX_THETA
                            if ok.any():
                                q = np.rint(px[ok]).astype(np.int32)
                                rng_ok = rng[ok]
                                inside = (q[:, 0] >= 0) & (q[:, 0] < mw) & (q[:, 1] >= 0) & (q[:, 1] < mh)
                                if inside.any():
                                    qi = q[inside]
                                    np.minimum.at(z, qi[:, 1] * mw + qi[:, 0], rng_ok[inside])
            # 3x3 minimum closes the holes between points
            padded = np.pad(z.reshape(mh, mw), 1, constant_values=np.inf)
            return cv2.erode(padded, erode_kernel)[1:-1, 1:-1]

        if n_imgs > 1 and n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                zbuffers = list(pool.map(build_zbuffer, range(n_imgs)))
        else:
            zbuffers = [build_zbuffer(i) for i in range(n_imgs)]

    if n == 0:
        empty = np.full((0, max_views), -1, np.int32)
        return (empty, zbuffers) if return_zbuffers else empty

    # Phase B: partition xyz into spatial chunks with tight AABBs and process in parallel
    best_i = np.full((n, max_views), -1, np.int32)
    chunk_cell = max(10.0, max_range_f / 3.0)
    xyz_sorted, xyz_grid, _ = _build_spatial_grid(xyz32, chunk_cell)
    target_chunk = 300_000
    chunks = []
    cur_slices = []
    cur_count = 0
    for sl in xyz_grid.values():
        cur_slices.append(sl)
        cur_count += sl[1] - sl[0]
        if cur_count >= target_chunk:
            chunks.append(cur_slices)
            cur_slices = []
            cur_count = 0
    if cur_slices:
        chunks.append(cur_slices)

    cam_centers = np.stack([p[1] for p in img_params], axis=0)
    tol_scale = np.float32(1.0 + tol)
    tol_bias = np.float32(0.05)

    def process_chunk(slices):
        c_idx = (
            np.concatenate([xyz_sorted[s:e] for s, e in slices])
            if len(slices) > 1
            else xyz_sorted[slices[0][0]:slices[0][1]]
        )
        c_pts = xyz32[c_idx]
        lo = c_pts.min(axis=0) - max_range_f
        hi = c_pts.max(axis=0) + max_range_f
        in_box = (
            (cam_centers[:, 0] >= lo[0]) & (cam_centers[:, 0] <= hi[0])
            & (cam_centers[:, 1] >= lo[1]) & (cam_centers[:, 1] <= hi[1])
            & (cam_centers[:, 2] >= lo[2]) & (cam_centers[:, 2] <= hi[2])
        )
        cand_imgs = np.flatnonzero(in_box)
        m = len(c_idx)
        c_best_d = np.full((m, max_views), np.inf, np.float32)
        c_best_i = np.full((m, max_views), -1, np.int32)
        for index in cand_imgs:
            R32, C32, mh, mw, is_pinhole, pin = img_params[index]
            d = c_pts - C32
            rng2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
            sel = np.flatnonzero((rng2 > min_r2) & (rng2 < max_r2))
            if not len(sel):
                continue
            X = _rotate_cam_f32(d[sel], R32)
            front = X[:, 2] > 0.0
            if not front.any():
                continue
            sel, X = sel[front], X[front]
            rng = np.sqrt(rng2[sel])
            if is_pinhole:
                fx_v, fy_v, cx_v, cy_v = pin
                px, ok_p = pinhole_project(X, fx_v, fy_v, cx_v, cy_v)
                ok = ok_p
            else:
                px, theta = equidistant_project(X, mw)
                ok = theta < MAX_THETA
            if not ok.any():
                continue
            sel, rng = sel[ok], rng[ok]
            q = np.rint(px[ok]).astype(np.int32)
            inside = (q[:, 0] >= 0) & (q[:, 0] < mw) & (q[:, 1] >= 0) & (q[:, 1] < mh)
            if not inside.any():
                continue
            sel, rng, q = sel[inside], rng[inside], q[inside]
            vis = masks[index][q[:, 1], q[:, 0]] & (rng <= zbuffers[index][q[:, 1], q[:, 0]] * tol_scale + tol_bias)
            if not vis.any():
                continue
            sel, rng = sel[vis], rng[vis]
            worst = c_best_d[sel].argmax(axis=1)
            better = rng < c_best_d[sel, worst]
            if better.any():
                sel, worst, rng = sel[better], worst[better], rng[better]
                c_best_d[sel, worst] = rng
                c_best_i[sel, worst] = index
        order = np.argsort(c_best_d, axis=1)
        best_i[c_idx] = np.take_along_axis(c_best_i, order, axis=1)

    chunk_workers = min(12, os.cpu_count() or 1, max(1, len(chunks)))
    if len(chunks) > 1 and chunk_workers > 1:
        with ThreadPoolExecutor(max_workers=chunk_workers) as pool:
            list(pool.map(process_chunk, chunks))
    else:
        for ch in chunks:
            process_chunk(ch)
    return (best_i, zbuffers) if return_zbuffers else best_i


def stack_views(*views):
    """Padded view arrays of several clouds, one under the other."""
    width = max(v.shape[1] for v in views)
    return np.vstack([np.pad(v, ((0, 0), (0, width - v.shape[1])), constant_values=-1) for v in views])


# --- OpenMVS scene --------------------------------------------------------------------------------
def write_mvs(path, size, images, xyz, rgb, views, *, camera_specs=None):
    """OpenMVS interface file (version 8): one platform per camera geometry (SPHERICAL fisheye and/or PINHOLE)."""
    def text(s):
        b = s.encode('utf-8')
        return struct.pack('<Q', len(b)) + b

    def doubles(a):
        return np.asarray(a, '<f8').tobytes()

    f_fish, c_fish = size / FISHEYE_FOV, (size - 1) / 2
    default_spec = {'kind': 'fisheye', 'width': size, 'height': size,
                    'fx': f_fish, 'fy': f_fish, 'cx': c_fish, 'cy': c_fish}
    # Group images into OpenMVS platforms by distinct camera geometry (SPHERICAL fisheye shares one platform)
    platforms = []      # list of (key, spec, [image_indices])
    key_to_plat = {}
    img_plat_pose = []  # (plat_id, pose_id) per image
    for idx, (_, cid, _, _) in enumerate(images):
        spec = (camera_specs.get(cid) if camera_specs else None) or default_spec
        key = (spec['kind'], int(spec['width']), int(spec['height']),
               round(float(spec['fx']), 6), round(float(spec['fy']), 6),
               round(float(spec['cx']), 6), round(float(spec['cy']), 6))
        if key not in key_to_plat:
            key_to_plat[key] = len(platforms)
            platforms.append((key, spec, []))
        plat_id = key_to_plat[key]
        pose_id = len(platforms[plat_id][2])
        platforms[plat_id][2].append(idx)
        img_plat_pose.append((plat_id, pose_id))

    count = (views >= 0).sum(axis=1)
    order = np.argsort(count, kind='stable')                  # equal view counts are written as one block
    order = order[count[order] >= 2]
    with open(path, 'wb') as out:
        out.write(b'MVSI' + struct.pack('<II', 8, 0))
        out.write(struct.pack('<Q', len(platforms)))
        for plat_idx, (_, spec, indices) in enumerate(platforms):
            is_fish = spec['kind'] == 'fisheye'
            plat_name = 'rig' if len(platforms) == 1 else (f'rig_{plat_idx}' if is_fish else f'pinhole_{plat_idx}')
            cam_name = 'fisheye' if is_fish else f'pinhole_{plat_idx}'
            K = [[spec['fx'], 0.0, spec['cx']], [0.0, spec['fy'], spec['cy']], [0.0, 0.0, 1.0]]
            model_code = 2 if is_fish else 0                  # 2 = SPHERICAL (fisheye), 0 = PINHOLE
            out.write(text(plat_name) + struct.pack('<Q', 1))
            out.write(text(cam_name) + text('') + struct.pack('<II', int(spec['width']), int(spec['height'])))
            out.write(doubles(K) + doubles(np.eye(3)) + doubles(np.zeros(3)))
            out.write(struct.pack('<B', model_code))
            out.write(struct.pack('<Q', len(indices)))
            for img_idx in indices:
                _, _, R, C = images[img_idx]
                out.write(doubles(R) + doubles(C))
        out.write(struct.pack('<Q', len(images)))
        for i, (plat_id, pose_id) in enumerate(img_plat_pose):
            out.write(text(f'images/{i:05d}.jpg') + text(f'masks/{i:05d}.mask.png')
                      + struct.pack('<IIII', plat_id, 0, pose_id, i))
            out.write(struct.pack('<fff', 0, 0, 0) + struct.pack('<Q', 0))
        out.write(struct.pack('<B', 0))
        out.write(struct.pack('<Q', len(order)))
        for n in np.unique(count[order]):
            rows = order[count[order] == n]
            block = np.zeros(len(rows), np.dtype([('X', '<f4', 3), ('n', '<u8'),
                                                  ('v', np.dtype([('i', '<u4'), ('c', '<f4')]), int(n))]))
            block['X'], block['n'] = xyz[rows], n
            block['v']['i'], block['v']['c'] = views[rows, :n], 1.0
            out.write(block.tobytes())
        out.write(struct.pack('<Q', 0))
        out.write(struct.pack('<Q', len(order)) + np.ascontiguousarray(rgb[order][:, ::-1], np.uint8).tobytes())
        out.write(struct.pack('<QQQ', 0, 0, 0))
        out.write(doubles(np.eye(4)) + doubles(np.eye(3)) + doubles(np.zeros(6)))
    return len(order)


def check_binary(binary, name='DensifyPointCloud'):
    """The path, if it is the patched program; a stock one would misread the fisheye scene."""
    binary = Path(binary) if binary else None
    if binary is None or not binary.is_file():
        where = f' at {binary}.' if binary else '; set its path in Settings.'
        raise FileNotFoundError(f'{name} (OpenMVS, fisheye build) was not found{where} '
                                'The portable release has it in openmvs; third_party/openmvs/README.md explains how to build it.')
    if PATCH_MARK not in binary.read_bytes():
        raise RuntimeError(f'{binary} is not the fisheye build of OpenMVS (third_party/openmvs/README.md).')
    return binary


_DMAP_ESTIMATED_RE = re.compile(r'Depth-map for image\s+(\d+)\b.*estimated', re.IGNORECASE)
_MVS_MILESTONES = {
    'ReconstructMesh': (
        ('Delaunay tetrahedralization completed', 'ReconstructMesh: tetrahedralization complete (1/4)'),
        ('Delaunay tetrahedras weighting completed', 'ReconstructMesh: weighting complete (2/4)'),
        ('Delaunay tetrahedras graph-cut completed', 'ReconstructMesh: graph-cut complete (3/4)'),
        ('Mesh reconstruction completed', 'ReconstructMesh: surface complete (4/4)'),
    ),
    'TextureMesh': (
        ('face-view data listed', 'TextureMesh: visibility listed (1/4)'),
        ('view labeling optimized', 'TextureMesh: view labeling complete (2/4)'),
        ('Assigning the best view to each face completed', 'TextureMesh: views assigned (3/4)'),
        ('Mesh texturing completed', 'TextureMesh: texture atlas complete (4/4)'),
    ),
}


def run_openmvs_monitored(cmd, work, *, program_name, total_images=0, geometric_iters=2, log=print, poll_s=0.5):
    """Run an OpenMVS executable hidden while tailing its `<program_name>-*.log` file to emit live progress lines."""
    from raven_app.subprocess_utils import hidden_window_options
    work = Path(work)
    before_logs = set(work.glob(f'{program_name}*.log'))
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **hidden_window_options(),
    )
    active_log = None
    offset = 0
    partial = ''
    seen_imgs: set[int] = set()
    current_pass = 1
    total_passes = 1 + max(0, int(geometric_iters or 0))
    pass_done = 0
    last_reported = 0
    last_report_time = time.monotonic()
    reported_milestones: set[str] = set()
    fusing_logged = False

    def drain(*, flush_partial=False):
        nonlocal active_log, offset, partial, current_pass, pass_done, last_reported, last_report_time, fusing_logged
        if active_log is None:
            new_logs = sorted(set(work.glob(f'{program_name}*.log')) - before_logs,
                              key=lambda p: p.stat().st_mtime)
            if new_logs:
                active_log = new_logs[-1]
        if active_log is None or not active_log.is_file():
            return
        try:
            with active_log.open('r', encoding='utf-8', errors='replace') as fh:
                fh.seek(offset)
                chunk = fh.read()
                offset = fh.tell()
        except OSError:
            return
        if not chunk and not (flush_partial and partial):
            return
        text = partial + chunk
        if flush_partial:
            lines = text.splitlines()
            partial = ''
        else:
            nl = text.rfind('\n')
            if nl < 0:
                partial = text
                return
            lines = text[:nl + 1].splitlines()
            partial = text[nl + 1:]
        for raw_line in lines:
            if program_name == 'DensifyPointCloud':
                m = _DMAP_ESTIMATED_RE.search(raw_line)
                if m:
                    img_id = int(m.group(1))
                    if img_id in seen_imgs:
                        if total_images > 0 and pass_done > last_reported:
                            log(f'[OpenMVS] Densify depth maps (pass {current_pass}/{total_passes}): {pass_done}/{total_images}')
                        current_pass = min(total_passes, current_pass + 1)
                        seen_imgs.clear()
                        pass_done = 0
                        last_reported = 0
                    seen_imgs.add(img_id)
                    pass_done += 1
                    now = time.monotonic()
                    step = max(1, total_images // 20) if total_images else 10
                    if total_images > 0 and (pass_done == total_images or pass_done - last_reported >= step
                                             or (now - last_report_time >= 5.0 and pass_done > last_reported)):
                        log(f'[OpenMVS] Densify depth maps (pass {current_pass}/{total_passes}): {pass_done}/{total_images}')
                        last_reported = pass_done
                        last_report_time = now
                elif not fusing_logged and any(needle in raw_line for needle in (
                    'Confidence-maps adjusted', 'Depth-maps dense fused', 'Fusing depth-maps', 'Filtering depth-maps',
                )):
                    fusing_logged = True
                    log('[OpenMVS] Densify: fusing depth maps')
            else:
                for needle, msg in _MVS_MILESTONES.get(program_name, ()):
                    if needle in raw_line and needle not in reported_milestones:
                        reported_milestones.add(needle)
                        log(f'[OpenMVS] {msg}')

    try:
        while process.poll() is None:
            drain()
            time.sleep(poll_s)
        drain(flush_partial=True)
    finally:
        if process.poll() is None:
            process.terminate()
    return process.returncode


def run_openmvs(binary, work, size, *, neighbors=8, min_views=3, geometric_iters=2, total_images=0, log=print):
    cmd = [str(binary), '-w', str(work), '-i', 'scene.mvs', '-o', 'dense.mvs',
           '--gpu-device', '-1',
           '--ignore-mask-label', '0', '--resolution-level', '0', '--max-resolution', str(size),
           '--min-resolution', '320', '--number-views', str(neighbors), '--number-views-fuse', str(min_views),
           '--geometric-iters', str(geometric_iters), '--estimate-roi', '0', '--crop-to-roi', '0', '--tower-mode', '0',
           '--remove-dmaps', '0', '-v', '2']
    log('[*] OpenMVS: ' + ' '.join(cmd))
    code = run_openmvs_monitored(cmd, work, program_name='DensifyPointCloud',
                                 total_images=total_images, geometric_iters=geometric_iters, log=log)
    output = work / 'dense.ply'
    if code != 0 or not output.is_file():
        logs = sorted(work.glob('DensifyPointCloud*.log'))
        raise RuntimeError(f'OpenMVS exited with code {code}' + (f'; see {logs[-1]}' if logs else ''))
    return output


# --- fusion and accuracy --------------------------------------------------------------------------
def accuracy_vs_lidar(lidar_xyz, dense_xyz, *, sample=200_000, radius=0.10, seed=0):
    """Point-to-plane distance of photo points to the LiDAR, where it has a surface within `radius`."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    tree = cKDTree(lidar_xyz)
    pts = dense_xyz[rng.choice(len(dense_xyz), min(sample, len(dense_xyz)), replace=False)]
    d, idx = tree.query(pts, k=12, distance_upper_bound=radius, workers=-1)
    ok = np.isfinite(d).all(axis=1)
    if not ok.any():
        return {'compared': 0}
    nb = lidar_xyz[idx[ok]]
    mean = nb.mean(axis=1)
    q = nb - mean[:, None]
    cov = np.einsum('nki,nkj->nij', q, q) / q.shape[1]
    w, v = np.linalg.eigh(cov)
    flat = w[:, 0] < 0.05 * w[:, 1]
    dist = np.abs(((pts[ok] - mean) * v[:, :, 0]).sum(axis=1))[flat]
    if not len(dist):
        return {'compared': 0}
    return {'compared': int(len(dist)), 'near_lidar_share': float(ok.mean()),
            'median_m': float(np.median(dist)), 'p90_m': float(np.percentile(dist, 90)),
            'within_1cm': float((dist < 0.01).mean()), 'within_2cm': float((dist < 0.02).mean()),
            'within_5cm': float((dist < 0.05).mean())}


def fuse_with_lidar(lidar_xyz, dense_xyz, *, gap_factor=1.5, min_gap_m=0.03,
                    sparse_spacing_m=0.05, query_voxel_m=0.01):
    """Indices of the LiDAR points to add to the photo points: those not covered by a dense photo surface.

    The photo cloud is the sharper one, so it wins within `min_gap_m` of a dense photo patch; where the photo
    cloud thins out (`spacing > sparse_spacing_m`) or has gaps, the exclusion radius tightens to half
    `min_gap_m` instead of expanding, so sparse rims and isolated photo points never carve holes in the LiDAR
    cloud."""
    from scipy.spatial import cKDTree
    if not len(lidar_xyz):
        return np.zeros(0, np.int64)
    if not len(dense_xyz):
        return np.arange(len(lidar_xyz), dtype=np.int64)
    photo = dense_xyz[_voxel_thin(dense_xyz, query_voxel_m)]
    tree = cKDTree(photo)
    k = min(5, len(photo))
    spacing = (tree.query(photo, k=k, workers=-1)[0].reshape(len(photo), -1)[:, -1]
               if k > 1 else np.full(len(photo), np.inf))
    gap, nearest = tree.query(lidar_xyz, k=1, workers=-1)
    # Dense photo surfaces suppress overlapping LiDAR points up to min_gap_m (avoiding double walls);
    # sparse rims / isolated photo points only suppress within half that so they never punch holes.
    cover_radius = np.where(spacing[nearest] <= sparse_spacing_m, float(min_gap_m), 0.5 * float(min_gap_m))
    return np.flatnonzero(gap > cover_radius)


def read_dense_ply(path):
    """(xyz, rgb, views) of OpenMVS's dense.ply; views is (N, V) photo indices, -1 padded, or None.

    Its vertices carry lists (the photos that see each point), so the rows have no fixed size."""
    from raven_app.dense_fusion import _PLY_TYPES
    data = Path(path).read_bytes()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    count, scalars, lists, inside = 0, [], [], False
    for line in data[:end].decode('ascii', 'replace').splitlines():
        t = line.split()
        if t[:1] == ['element']:
            inside = t[1] == 'vertex'
            count = int(t[2]) if inside else count
        elif t[:1] == ['property'] and inside:
            if t[1] == 'list':
                lists.append((t[4], np.dtype(_PLY_TYPES[t[2]]), np.dtype(_PLY_TYPES[t[3]])))
            elif lists:
                raise ValueError(f'{path}: scalar after a list is not supported')
            else:
                scalars.append((t[2], _PLY_TYPES[t[1]]))
    head = np.dtype(scalars)
    starts = np.empty((len(lists) + 1, count), np.int64)     # of the scalars, then of each list's values
    if lists:
        sizes = [(n.itemsize, v.itemsize) for _, n, v in lists]
        pos, whole, step = end, int.from_bytes, head.itemsize
        for i in range(count):
            starts[0, i] = pos
            pos += step
            for k, (n_size, v_size) in enumerate(sizes, 1):
                n = data[pos] if n_size == 1 else whole(data[pos:pos + n_size], 'little')
                pos += n_size
                starts[k, i] = pos
                pos += n * v_size
    else:
        starts[0] = end + head.itemsize * np.arange(count)
    raw = np.frombuffer(data, np.uint8)

    def gather(offsets, size):
        rows = np.empty((len(offsets), size), np.uint8)
        for c in range(0, len(offsets), 1_000_000):
            rows[c:c + 1_000_000] = raw[offsets[c:c + 1_000_000, None] + np.arange(size)]
        return rows

    rows = gather(starts[0], head.itemsize).view(head)[:, 0] if count else np.empty(0, head)
    xyz = np.column_stack([rows[a] for a in 'xyz']).astype(np.float64)
    rgb = np.column_stack([rows[a] for a in ('red', 'green', 'blue')]) if 'red' in head.names else None
    views = None
    for k, (name, n_type, v_type) in enumerate(lists, 1):
        if name == 'view_indices' and count:
            n = gather(starts[k] - n_type.itemsize, n_type.itemsize).view(n_type)[:, 0].astype(np.int64)
            views = np.full((count, max(1, int(n.max()))), -1, np.int32)
            for m in np.unique(n[n > 0]):
                at = np.flatnonzero(n == m)
                views[at, :m] = gather(starts[k][at], m * v_type.itemsize).view(v_type)
    return xyz, rgb, views


def _work_cache_signature(colmap_dir, quality, use_lidar, seed_voxel_m, specs, images, has_shutter):
    h = hashlib.sha1()
    h.update(json.dumps({
        'quality': quality, 'use_lidar': bool(use_lidar), 'seed_voxel_m': float(seed_voxel_m),
        'has_shutter': bool(has_shutter),
        'specs': {str(k): v for k, v in sorted(specs.items())},
    }, sort_keys=True).encode('utf-8'))
    for name, cid, R, C in images:
        h.update(name.encode('utf-8'))
        h.update(np.round(np.r_[cid, np.ravel(R), np.ravel(C)], 6).tobytes())
        mask_path = find_mask(colmap_dir, name)
        if mask_path is not None:
            st = mask_path.stat()
            h.update(f'{st.st_size}:{st.st_mtime_ns}'.encode('ascii'))
    return h.hexdigest()


def _load_cached_masks(work, images, specs):
    import cv2
    masks = []
    for idx, (_, cid, _, _) in enumerate(images):
        img_path = work / 'images' / f'{idx:05d}.jpg'
        mask_path = work / 'masks' / f'{idx:05d}.mask.png'
        if not img_path.is_file() or not mask_path.is_file():
            return None
        keep = _read_image(mask_path, cv2.IMREAD_GRAYSCALE) > 127
        spec = specs[cid]
        if spec['kind'] == 'pinhole':
            vw, vh = pinhole_output_size(spec['width'], spec['height'], VIS_SIZE)
            masks.append(cv2.resize(keep.astype(np.uint8), (vw, vh), interpolation=cv2.INTER_AREA) > 0)
        else:
            masks.append(cv2.resize(keep.astype(np.uint8), (VIS_SIZE, VIS_SIZE), interpolation=cv2.INTER_AREA) > 0)
    return masks


# --- OpenMVS .dmap decoding and export ------------------------------------------------------------
_DMAP_HAS_DEPTH = 1 << 0
_DMAP_HAS_NORMAL = 1 << 1
_DMAP_HAS_CONF = 1 << 2
_DMAP_HAS_VIEWS = 1 << 3
_DMAP_SPHERICAL = 1 << 5


def decode_dmap_normals(normal_oct: np.ndarray) -> np.ndarray:
    """Decode OpenMVS octahedral int16 normal-map `(H,W,2)` to unit float32 vectors `(H,W,3)`."""
    invalid = (normal_oct[..., 0] == -32768) & (normal_oct[..., 1] == -32768)
    p = np.clip(normal_oct.astype(np.float32) / 32767.0, -1.0, 1.0)
    x, y = p[..., 0], p[..., 1]
    z = 1.0 - np.abs(x) - np.abs(y)
    folded = z < 0.0
    xf = np.where(folded, np.copysign(1.0 - np.abs(y), x), x)
    yf = np.where(folded, np.copysign(1.0 - np.abs(x), y), y)
    n = np.stack([xf, yf, z], axis=-1)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 1e-8)
    n[invalid] = 0.0
    return n


def read_dmap(path) -> dict | None:
    """Parse an OpenMVS `.dmap` (`D2` or `DR`) binary depth/normal/confidence file."""
    path = Path(path)
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) < 64:
        return None
    file_type = raw[:2].decode('ascii', errors='ignore')
    if file_type not in ('D2', 'DR'):
        return None
    content_type = raw[2]
    depth_exp = struct.unpack_from('<b', raw, 3)[0]
    has_depth = bool(content_type & _DMAP_HAS_DEPTH)
    has_normal = bool(content_type & _DMAP_HAS_NORMAL)
    has_conf = bool(content_type & _DMAP_HAS_CONF)
    has_views = bool(content_type & _DMAP_HAS_VIEWS)
    spherical = bool(content_type & _DMAP_SPHERICAL)
    pos = 4
    image_width, image_height, depth_width, depth_height = struct.unpack_from('<4I', raw, pos)
    pos += 16
    if not has_depth or depth_width <= 0 or depth_height <= 0 or image_width < depth_width or image_height < depth_height:
        return None
    depth_min, depth_max, conf_scale = struct.unpack_from('<3f', raw, pos)
    pos += 12
    file_name_size = struct.unpack_from('<H', raw, pos)[0]
    pos += 2
    file_name = raw[pos:pos + file_name_size].decode('utf-8', errors='replace')
    pos += file_name_size
    view_ids_size = struct.unpack_from('<I', raw, pos)[0]
    pos += 4
    view_ids = np.frombuffer(raw, dtype='<u4', count=view_ids_size, offset=pos).copy()
    pos += 4 * int(view_ids_size)
    K = np.frombuffer(raw, dtype='<f8', count=9, offset=pos).reshape(3, 3).copy()
    pos += 72
    R = np.frombuffer(raw, dtype='<f8', count=9, offset=pos).reshape(3, 3).copy()
    pos += 72
    C = np.frombuffer(raw, dtype='<f8', count=3, offset=pos).copy()
    pos += 24
    map_size = int(depth_width) * int(depth_height)
    if file_type == 'D2':
        depth_raw = np.frombuffer(raw, dtype='<f2', count=map_size, offset=pos).reshape(depth_height, depth_width)
        pos += 2 * map_size
        depth_map = np.ldexp(depth_raw.astype(np.float32), int(depth_exp))
    else:
        depth_map = np.frombuffer(raw, dtype='<f4', count=map_size, offset=pos).reshape(depth_height, depth_width).copy()
        pos += 4 * map_size
    normal_map = None
    if has_normal:
        if file_type == 'D2':
            normal_oct = np.frombuffer(raw, dtype='<i2', count=2 * map_size, offset=pos).reshape(depth_height, depth_width, 2)
            pos += 4 * map_size
            normal_map = decode_dmap_normals(normal_oct)
        else:
            normal_map = np.frombuffer(raw, dtype='<f4', count=3 * map_size, offset=pos).reshape(depth_height, depth_width, 3).copy()
            pos += 12 * map_size
    conf_map = None
    if has_conf:
        if file_type == 'D2':
            conf_u8 = np.frombuffer(raw, dtype=np.uint8, count=map_size, offset=pos).reshape(depth_height, depth_width)
            conf_map = conf_u8.astype(np.float32) * (float(conf_scale) / 255.0)
        else:
            conf_map = np.frombuffer(raw, dtype='<f4', count=map_size, offset=pos).reshape(depth_height, depth_width).copy()
    return {
        'file_type': file_type,
        'spherical': spherical,
        'has_normal': has_normal,
        'has_conf': has_conf,
        'has_views': has_views,
        'image_width': int(image_width),
        'image_height': int(image_height),
        'depth_width': int(depth_width),
        'depth_height': int(depth_height),
        'depth_min': float(depth_min),
        'depth_max': float(depth_max),
        'file_name': file_name,
        'view_ids': view_ids,
        'K': K,
        'R': R,
        'C': C,
        'depth_map': depth_map,
        'normal_map': normal_map,
        'confidence_map': conf_map,
    }


def _find_dmap_for_index(work: Path, index: int) -> Path | None:
    for pat in (f'depth{index:04d}.geo.dmap', f'depth{index:04d}.dmap',
                f'depth{index:05d}.geo.dmap', f'depth{index:05d}.dmap'):
        p = work / pat
        if p.is_file():
            return p
    return None


def export_dmap_outputs(work, colmap_dir, cameras, images, specs, *, out_dir=None, inv_remaps=None,
                        export_depths=True, export_normals=True, threads=8, log=print):
    """Decode OpenMVS `.dmap` depth/normal maps from `work/` into `<out_dir>/depths/` and `normals/`.

    Maps are unwarped back into original image pixel coordinates `(w, h)`:
    - Depths: 16-bit PNG in millimetres (`0` = invalid / sky / background), plus `depth_metadata.json`.
    - Normals: 8-bit PNG RGB `(n + 1) * 127.5` in camera coordinates (`x` right, `y` down, `z` forward,
      pointing towards the camera), matching `mesh_normals.py`. Existing external normal maps are preserved.
    """
    import cv2
    work, colmap_dir = Path(work), Path(colmap_dir)
    dest_root = Path(out_dir) if out_dir else (colmap_dir / 'dense_openmvs')
    if not export_depths and not export_normals:
        return {'depths': 0, 'normals': 0}

    depths_dir = dest_root / 'depths'
    normals_dir = dest_root / 'normals'
    if export_depths:
        depths_dir.mkdir(parents=True, exist_ok=True)
    if export_normals:
        normals_dir.mkdir(parents=True, exist_ok=True)

    remaps = dict(inv_remaps) if inv_remaps else {}
    for _, cid, _, _ in images:
        if cid not in remaps:
            model, w, h, params = cameras[cid]
            remaps[cid] = build_inverse_sky_remap(model, w, h, params, specs[cid])

    def export_one(index):
        name, cid, _, _ = images[index]
        dmap_path = _find_dmap_for_index(work, index)
        if dmap_path is None:
            return 0, 0
        parsed = read_dmap(dmap_path)
        if parsed is None:
            return 0, 0
        remap_data = remaps.get(cid)
        if remap_data is None:
            return 0, 0
        mx, my, ok_grid, (gw, gh), (pw, ph) = remap_data
        _, w, h, _ = cameras[cid]
        dw, dh = parsed['depth_width'], parsed['depth_height']
        if (dw, dh) != (pw, ph):
            sx, sy = dw / float(pw), dh / float(ph)
            mx_d = ((mx + 0.5) * sx - 0.5).astype(np.float32)
            my_d = ((my + 0.5) * sy - 0.5).astype(np.float32)
        else:
            mx_d, my_d = mx, my

        wrote_d = wrote_n = 0
        if export_depths:
            depth = parsed['depth_map']
            d_orig = cv2.remap(depth, mx_d, my_d, cv2.INTER_NEAREST, borderValue=0.0)
            d_orig = np.where(ok_grid & np.isfinite(d_orig) & (d_orig > 0.0), d_orig, 0.0)
            if (gw, gh) != (w, h):
                d_orig = cv2.resize(d_orig, (w, h), interpolation=cv2.INTER_NEAREST)
            mm = np.clip(np.rint(d_orig * 1000.0), 0.0, 65535.0).astype(np.uint16)
            out_d = (depths_dir / name).with_suffix('.png')
            out_d.parent.mkdir(parents=True, exist_ok=True)
            _write_image(out_d, mm, cv2.IMWRITE_PNG_COMPRESSION, 1)
            wrote_d = 1

        if export_normals and parsed.get('normal_map') is not None:
            out_n = (normals_dir / name).with_suffix('.png')
            if not out_n.is_file():
                nmap = parsed['normal_map']
                n_orig = cv2.remap(nmap, mx_d, my_d, cv2.INTER_NEAREST, borderValue=0.0)
                length = np.linalg.norm(n_orig, axis=2)
                valid_n = ok_grid & np.isfinite(length) & (length > 0.5)
                if valid_n.any():
                    # Camera frame: x right, y down, z forward; surface normal towards camera has n_z < 0
                    cy0, cy1 = gh // 4, max(gh // 4 + 1, (3 * gh) // 4)
                    cx0, cx1 = gw // 4, max(gw // 4 + 1, (3 * gw) // 4)
                    center_valid = valid_n[cy0:cy1, cx0:cx1]
                    nz_sample = n_orig[cy0:cy1, cx0:cx1, 2][center_valid] if center_valid.any() else n_orig[..., 2][valid_n]
                    if len(nz_sample) and float(np.median(nz_sample)) > 0.05:
                        n_orig = -n_orig
                n_unit = np.divide(n_orig, np.maximum(length, 1e-6)[..., None],
                                   out=np.zeros_like(n_orig), where=valid_n[..., None])
                rgb = np.where(valid_n[..., None], np.clip(np.rint((n_unit + 1.0) * 127.5), 0.0, 255.0), 0.0).astype(np.uint8)
                bgr = rgb[..., ::-1]
                if (gw, gh) != (w, h):
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_NEAREST)
                out_n.parent.mkdir(parents=True, exist_ok=True)
                _write_image(out_n, bgr, cv2.IMWRITE_PNG_COMPRESSION, 1)
                wrote_n = 1
        return wrote_d, wrote_n

    with ThreadPoolExecutor(max_workers=min(threads, max(1, os.cpu_count() or 4))) as pool:
        results = list(pool.map(export_one, range(len(images))))
    n_depths = sum(r[0] for r in results)
    n_normals = sum(r[1] for r in results)
    if export_depths and n_depths > 0:
        cam_depth_types = {
            str(cid): ('range' if specs[cid]['kind'] == 'fisheye' else 'z')
            for cid in sorted({i[1] for i in images})
        }
        (depths_dir / 'depth_metadata.json').write_text(json.dumps({
            'source': 'openmvs_dmap',
            'unit': 'millimeter',
            'scale_to_meters': 0.001,
            'invalid_value': 0,
            'dtype': 'uint16',
            'camera_depth_type': cam_depth_types,
            'count': n_depths,
        }, indent=2) + '\n', encoding='utf-8')
    log(f'[+] Exported OpenMVS maps: {n_depths} depth map(s), {n_normals} normal map(s)')
    return {
        'depths': n_depths,
        'normals': n_normals,
        'depths_dir': str(depths_dir) if export_depths else None,
        'normals_dir': str(normals_dir) if export_normals else None,
    }


def densify_openmvs(colmap_dir, binary, *, out_dir=None, quality='balanced', mode='fused', use_lidar=True,
                    refine=True, run_dir=None, mesh=None, normals=None, seed_voxel_m=0.06, keep_work=False,
                    reuse_dmaps=True, export_sky_masks=False, combine_sky_into_masks=False,
                    export_depths=False, export_normals=False, include_images=None,
                    optimize_glb=False, log=print):
    """Dense photogrammetry of a 3DGS export. Never changes the export's own files. Returns the report.

    Fisheye cameras stay single equidistant fisheyes (OpenMVS SPHERICAL); rectilinear auxiliary cameras
    (OPENCV, PINHOLE, ...) stay aspect-preserving undistorted PINHOLE cameras.

    `refine` first aligns the photos to a fraction of a pixel and removes their rolling shutter (photo_refine);
    it reads the feature tracks and the trajectory of the run in `run_dir` (the export's parent folder).

    `mesh` ('glb', 'obj', or 'ply' for a surface without texture) also meshes the cloud (openmvs_mesh); a mesh
    that fails is reported and leaves the clouds in place. Normal maps of the photos smooth it (mesh_normals):
    `normals` is their folder, by default <colmap_dir>/normals when it exists; False uses none.

    `reuse_dmaps=True` reuses cached prepared images, masks and `depth*.dmap` / `*.geo.dmap` files from `work/`
    when a prior run (kept via `keep_work=True` or interrupted) matches the exact inputs and poses.
    `export_sky_masks=True` writes per-photo sky masks (255=keep, 0=sky) in original image coordinates under
    `<out>/sky_masks` so downstream 3DGS / photogrammetry workflows can reuse them.

    use_lidar=False still needs the LiDAR poses but gives OpenMVS only a coarse seed (0.5 m), enough to
    choose the neighbour photos: the depths then come from the photos alone.
    """
    if quality not in QUALITY:
        raise ValueError(f'quality must be one of {", ".join(QUALITY)}')
    if mode not in MODES:
        raise ValueError(f'mode must be one of {", ".join(MODES)}')
    binary = check_binary(binary)
    if mesh:
        from raven_app import openmvs_mesh
        openmvs_mesh.check_programs(binary, mesh)            # before the long run, not after it
    colmap_dir = Path(colmap_dir)
    out = Path(out_dir) if out_dir else colmap_dir / 'dense_openmvs'
    work = out / 'work'
    size, timing, t0 = QUALITY[quality], {}, time.time()

    def lap(name):
        nonlocal t0
        timing[name], t0 = round(time.time() - t0, 1), time.time()

    cameras, images = read_colmap_text(colmap_dir / 'sparse' / '0')
    images = [i for i in images if (colmap_dir / 'images' / i[0]).is_file()]
    if include_images is not None:
        from raven_app.camera_selector import normalize_image_name
        allowed = {normalize_image_name(n) for n in include_images}
        before = len(images)
        images = [i for i in images if normalize_image_name(i[0]) in allowed]
        log(f'[*] Image coverage filter: using {len(images)} of {before} photo(s) for OpenMVS dense reconstruction')
    if len(images) < 3:
        raise ValueError(f'{colmap_dir}: {len(images)} registered photos; dense photogrammetry needs at least 3')
    smooth = None
    explicit_normals = normals not in (None, False)
    if mesh and normals is not False:
        from raven_app import mesh_normals
        maps = mesh_normals.find_normals(colmap_dir, images, normals)
        if maps is None and explicit_normals:
            raise FileNotFoundError(f'{normals} has no normal maps of the photos of {colmap_dir}')
        if maps is not None:
            def smooth(vertices, faces):
                return mesh_normals.smooth_by_normals(vertices, faces, cameras, images, masks, maps, log=log)
    seed = find_lidar_seed(colmap_dir)
    if seed is None:
        raise FileNotFoundError(f'{colmap_dir} has no LiDAR seed (points3D.ply)')
    lidar_xyz, lidar_rgb = read_ply(seed)
    if lidar_rgb is None:
        lidar_rgb = np.full((len(lidar_xyz), 3), 128, np.uint8)
    occluder = lidar_xyz[_voxel_thin(lidar_xyz, 0.04)]
    shutter = alignment = None
    from raven_app.workflow import read_export_report
    exported = read_export_report(colmap_dir)
    if exported.get('pose_source') == 'aligned':   # its photos are adjusted and still already
        alignment = exported.get('photo_alignment')
    elif refine:
        from raven_app.photo_refine import refine_photos
        cameras, images, shutter, alignment = refine_photos(colmap_dir, cameras, images, run_dir=run_dir,
                                                            lidar_xyz=lidar_xyz, log=log)
        lap('photo_alignment')

    used_cids = {i[1] for i in images}
    specs = camera_specs_for({cid: cameras[cid] for cid in used_cids}, size, preserve_pinhole=True)
    has_pinhole = any(s['kind'] == 'pinhole' for s in specs.values())
    cache_sig = _work_cache_signature(colmap_dir, quality, use_lidar, seed_voxel_m, specs, images, shutter is not None)
    reused_dmaps = 0
    reused_dense_ply = False
    dmaps_complete = False
    seeded = 0
    masks = None
    if reuse_dmaps and (work / CACHE_SIGNATURE_FILE).is_file():
        try:
            saved = json.loads((work / CACHE_SIGNATURE_FILE).read_text(encoding='utf-8'))
            sky_ok = (not combine_sky_into_masks or bool(saved.get('sky_masks_combined'))) and (
                not export_sky_masks or ((out / 'sky_masks').is_dir() and any((out / 'sky_masks').rglob('*.png')))
            )
            if saved.get('signature') == cache_sig and sky_ok:
                cached_masks = _load_cached_masks(work, images, specs)
                dmaps = list(work.glob('depth*.dmap'))
                if cached_masks is not None and dmaps:
                    masks = cached_masks
                    reused_dmaps = len(dmaps)
                    dmaps_complete = bool(saved.get('dmaps_complete')) and len(dmaps) >= len(images)
                    reused_dense_ply = (
                        bool(saved.get('dense_complete'))
                        and (work / 'dense.ply').is_file()
                        and (work / 'scene.mvs').is_file()
                    )
                    if reused_dense_ply:
                        seeded = int(saved.get('seed_points', 0))
                        log(f'[+] Reusing cached OpenMVS dense cloud, prepared photos and {reused_dmaps} depth map(s) from {work}')
                    else:
                        log(f'[+] Reusing prepared photos, masks and {reused_dmaps} cached OpenMVS depth map(s) from {work}')
        except (OSError, ValueError):
            masks = None

    if masks is None:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        # depth 4 + normal 12 + confidence 4 + views 4 bytes per pixel, and the photos themselves
        need = sum(specs[i[1]]['width'] * specs[i[1]]['height'] for i in images) * 26
        free = shutil.disk_usage(work).free
        if need > free:
            raise RuntimeError(f'dense photogrammetry at {quality} quality needs about {need / 1e9:.0f} GB of disk and '
                               f'{free / 1e9:.0f} GB are free in {out}; choose a lower quality or free some space')
        sky_dir = (out / 'sky_masks') if export_sky_masks else None
        masks = prepare_images(colmap_dir, cameras, images, size, work, log=log, shutter=shutter, surface=occluder,
                               preserve_pinhole=True, camera_specs=specs, export_sky_masks_dir=sky_dir,
                               combine_sky_into_masks=combine_sky_into_masks)
        if combine_sky_into_masks:
            cache_sig = _work_cache_signature(colmap_dir, quality, use_lidar, seed_voxel_m, specs, images, shutter is not None)
        (work / CACHE_SIGNATURE_FILE).write_text(json.dumps({
            'signature': cache_sig, 'dmaps_complete': False, 'dense_complete': False,
            'sky_masks_combined': bool(combine_sky_into_masks),
        }), encoding='utf-8')
    lap('images')

    cached_zbuffers = None
    if reused_dense_ply:
        lap('lidar_guidance')
        dense_xyz, dense_rgb, dense_views = read_dense_ply(work / 'dense.ply')
        lap('openmvs')
    else:
        pick = _voxel_thin(lidar_xyz, seed_voxel_m if use_lidar else 0.5)
        if mesh:
            views, cached_zbuffers = lidar_views(
                lidar_xyz[pick], images, masks, occluder, log=log,
                camera_specs=specs if has_pinhole else None,
                return_zbuffers=True,
            )
        else:
            views = lidar_views(lidar_xyz[pick], images, masks, occluder, log=log,
                                camera_specs=specs if has_pinhole else None)
        if has_pinhole:
            seeded = write_mvs(work / 'scene.mvs', size, images, lidar_xyz[pick], lidar_rgb[pick], views,
                               camera_specs=specs)
        else:
            seeded = write_mvs(work / 'scene.mvs', size, images, lidar_xyz[pick], lidar_rgb[pick], views)
        log(f'[+] LiDAR guidance: {seeded:,} points seen by 2 or more photos')
        if not seeded:
            raise RuntimeError('no LiDAR point is seen by two photos; check the poses and masks of the export')
        lap('lidar_guidance')
        preset_neighbors, preset_geom_iters = DENSIFY_PRESETS[quality]
        if not use_lidar and quality == 'balanced':
            preset_neighbors, preset_geom_iters = 8, 2
        dense_out = run_openmvs(
            binary, work, size,
            neighbors=preset_neighbors,
            geometric_iters=0 if dmaps_complete else preset_geom_iters,
            total_images=len(images), log=log,
        )
        dense_xyz, dense_rgb, dense_views = read_dense_ply(dense_out)
        lap('openmvs')
        if work.is_dir():
            (work / CACHE_SIGNATURE_FILE).write_text(json.dumps({
                'signature': cache_sig,
                'dmaps_complete': True,
                'dense_complete': (work / 'dense.ply').is_file(),
                'seed_points': int(seeded),
                'sky_masks_combined': bool(combine_sky_into_masks),
            }), encoding='utf-8')
    exported_dmaps = None
    if export_depths or export_normals:
        try:
            exported_dmaps = export_dmap_outputs(
                work, colmap_dir, cameras, images, specs, out_dir=out,
                export_depths=export_depths, export_normals=export_normals, log=log,
            )
            lap('export_dmaps')
        except Exception as exc:
            exported_dmaps = {'error': str(exc)}
            log(f'[!] OpenMVS depth/normal export notice: {exc}')
    if not len(dense_xyz):
        raise RuntimeError('OpenMVS reconstructed no point')
    if dense_rgb is None:
        dense_rgb = np.full((len(dense_xyz), 3), 128, np.uint8)
    write_ply(out / 'dense_photo.ply', dense_xyz, dense_rgb)
    report = {'engine': 'OpenMVS (fisheye build)', 'quality': quality, 'image_width': size, 'mode': mode,
              'lidar_guided': bool(use_lidar), 'photos': len(images),
              'fisheye_photos': sum(1 for _, cid, _, _ in images if specs[cid]['kind'] == 'fisheye'),
              'pinhole_photos': sum(1 for _, cid, _, _ in images if specs[cid]['kind'] == 'pinhole'),
              'reused_dmaps': reused_dmaps,
              'seed_points': seeded,
              'lidar_points': int(len(lidar_xyz)), 'photo_points': int(len(dense_xyz)),
              'photo_cloud': str(out / 'dense_photo.ply'), 'photo_alignment': alignment or {'status': 'off'},
              'accuracy_vs_lidar': accuracy_vs_lidar(lidar_xyz, dense_xyz)}
    if exported_dmaps is not None:
        report['exported_dmaps'] = exported_dmaps
    keep = fuse_with_lidar(lidar_xyz, dense_xyz) if mode == 'fused' else np.zeros(0, np.int64)
    if mode == 'fused':
        write_ply(out / 'dense_fused.ply', np.vstack([dense_xyz, lidar_xyz[keep]]),
                  np.vstack([dense_rgb, lidar_rgb[keep]]))
        report.update(lidar_points_added=int(len(keep)), fused_cloud=str(out / 'dense_fused.ply'))
    lap('fusion')
    report['seconds'] = timing
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if mesh:
        if smooth is None and normals is None:
            from raven_app import mesh_normals
            maps = mesh_normals.find_normals(colmap_dir, images, None)
            if maps is not None:
                def smooth(vertices, faces):
                    return mesh_normals.smooth_by_normals(vertices, faces, cameras, images, masks, maps, log=log)
        try:
            gap_views = lidar_views(lidar_xyz[keep], images, masks, occluder, max_views=MESH_LIDAR_VIEWS, log=log,
                                    camera_specs=specs if has_pinhole else None, zbuffers=cached_zbuffers)
            cached_zbuffers = None
            report['mesh'] = openmvs_mesh.build_mesh(
                binary, work, out, size, images, np.vstack([dense_xyz, lidar_xyz[keep]]),
                np.vstack([dense_rgb, lidar_rgb[keep]]), stack_views(dense_views, gap_views), fmt=mesh,
                lidar_xyz=lidar_xyz, smooth=smooth, camera_specs=specs if has_pinhole else None,
                optimize_glb=optimize_glb, log=log)
        except Exception as exc:
            report['mesh'] = {'error': str(exc)}
            log(f'[!] The mesh was not built: {exc}')
        lap('mesh')
        (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    acc = report['accuracy_vs_lidar']
    log(f"[+] Dense photogrammetry: {len(dense_xyz):,} photo points"
        + (f", {report['lidar_points_added']:,} of the {len(lidar_xyz):,} LiDAR points added where the photos have none" if mode == 'fused' else '')
        + (f"; median {acc['median_m'] * 100:.1f} cm from the LiDAR surface" if acc.get('compared') else '')
        + f". Saved in {out}")
    if report.get('mesh', {}).get('faces'):
        log(f"[+] Mesh: {report['mesh']['faces']:,} triangles, {report['mesh']['area_m2']:,.0f} m2")
    return report


def mesh_from_dense_cloud(
    colmap_dir,
    binary,
    *,
    out_dir=None,
    quality='balanced',
    mesh='glb',
    normals=None,
    run_dir=None,
    keep_work=False,
    optimize_glb=False,
    log=print,
):
    """Build a surface/textured mesh directly from an existing dense cloud without re-running DensifyPointCloud.

    Reuses `dense_fused.ply` (or `dense_photo.ply`) from a prior run or `.lc360` archive, prepares only the
    undistorted/fisheye working images and point visibility, and invokes `ReconstructMesh` + `TextureMesh`.
    """
    if quality not in QUALITY:
        raise ValueError(f'quality must be one of {", ".join(QUALITY)}')
    binary = check_binary(binary)
    from raven_app import openmvs_mesh
    openmvs_mesh.check_programs(binary, mesh)

    colmap_dir = Path(colmap_dir)
    out = Path(out_dir) if out_dir else colmap_dir / 'dense_openmvs'
    dense_cloud = out / 'dense_fused.ply'
    if not dense_cloud.is_file():
        dense_cloud = out / 'dense_photo.ply'
    if not dense_cloud.is_file():
        raise FileNotFoundError(f'{out} has no existing dense_fused.ply or dense_photo.ply to mesh')

    work = out / 'work'
    size, timing, t0 = QUALITY[quality], {}, time.time()

    def lap(name):
        nonlocal t0
        timing[name], t0 = round(time.time() - t0, 1), time.time()

    cameras, images = read_colmap_text(colmap_dir / 'sparse' / '0')
    images = [i for i in images if (colmap_dir / 'images' / i[0]).is_file()]
    if len(images) < 3:
        raise ValueError(f'{colmap_dir}: {len(images)} registered photos; meshing needs at least 3')

    fused_xyz, fused_rgb = read_ply(dense_cloud)
    if not len(fused_xyz):
        raise RuntimeError(f'{dense_cloud} contains no points')
    if fused_rgb is None:
        fused_rgb = np.full((len(fused_xyz), 3), 128, np.uint8)

    seed = find_lidar_seed(colmap_dir)
    if seed is not None:
        lidar_xyz, _ = read_ply(seed)
    else:
        lidar_xyz = fused_xyz
    occluder = lidar_xyz[_voxel_thin(lidar_xyz, 0.04)] if len(lidar_xyz) else fused_xyz[_voxel_thin(fused_xyz, 0.04)]

    shutter = None
    from raven_app.workflow import read_export_report
    exported = read_export_report(colmap_dir)
    if exported.get('pose_source') != 'aligned' and run_dir is not None:
        from raven_app.photo_refine import refine_photos
        try:
            cameras, images, shutter, _ = refine_photos(
                colmap_dir, cameras, images, run_dir=run_dir, lidar_xyz=lidar_xyz, log=log
            )
        except Exception:
            shutter = None

    used_cids = {i[1] for i in images}
    specs = camera_specs_for({cid: cameras[cid] for cid in used_cids}, size, preserve_pinhole=True)
    has_pinhole = any(s['kind'] == 'pinhole' for s in specs.values())

    masks = None
    if work.is_dir():
        try:
            cached_masks = _load_cached_masks(work, images, specs)
            if cached_masks is not None:
                masks = cached_masks
                log(f'[+] Reusing prepared OpenMVS images & masks from {work} for meshing')
        except (OSError, ValueError):
            masks = None

    if masks is None:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        masks = prepare_images(
            colmap_dir, cameras, images, size, work, log=log, shutter=shutter, surface=occluder,
            preserve_pinhole=True, camera_specs=specs,
        )
    lap('images')

    smooth = None
    if normals is not False:
        from raven_app import mesh_normals
        maps = mesh_normals.find_normals(colmap_dir, images, normals)
        if maps is not None:
            def smooth(vertices, faces):
                return mesh_normals.smooth_by_normals(vertices, faces, cameras, images, masks, maps, log=log)

    log(f'[*] Computing camera visibility for {len(fused_xyz):,} cached dense points (skipping DensifyPointCloud)...')
    fused_views = lidar_views(
        fused_xyz, images, masks, occluder, max_views=MESH_LIDAR_VIEWS, log=log,
        camera_specs=specs if has_pinhole else None,
    )
    lap('visibility')

    report_path = out / 'report.json'
    report = {}
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            report = {}
    if not isinstance(report, dict):
        report = {}
    report.setdefault('engine', 'OpenMVS (fisheye build)')
    report.setdefault('quality', quality)
    report.setdefault('image_width', size)
    report.setdefault('mode', 'fused' if dense_cloud.name == 'dense_fused.ply' else 'photo')
    report.setdefault('fused_cloud', str(dense_cloud))
    report['reused_dense_cloud'] = True

    try:
        report['mesh'] = openmvs_mesh.build_mesh(
            binary, work, out, size, images, fused_xyz, fused_rgb, fused_views, fmt=mesh,
            lidar_xyz=lidar_xyz, smooth=smooth, camera_specs=specs if has_pinhole else None,
            optimize_glb=optimize_glb, log=log,
        )
    except Exception as exc:
        report['mesh'] = {'error': str(exc)}
        log(f'[!] The mesh was not built: {exc}')
    lap('mesh')
    prev_seconds = report.get('seconds') if isinstance(report.get('seconds'), dict) else {}
    prev_seconds.update({f'mesh_only_{k}': v for k, v in timing.items()})
    report['seconds'] = prev_seconds
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    if report.get('mesh', {}).get('faces'):
        log(f"[+] Mesh (from cached dense cloud): {report['mesh']['faces']:,} triangles, {report['mesh']['area_m2']:,.0f} m2")
    return report
