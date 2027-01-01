"""Sub-pixel agreement of the fisheye photos for dense photogrammetry: rolling shutter, lens, lever arm, poses.

A phone-like sensor reads its rows one after the other. While one walks, the top and the bottom of a fisheye
photo are then taken from slightly different poses, several pixels apart when the rig turns, and no single pose
per photo can agree with the neighbours. Dense matching turns that into bumpy walls and missing points.

`refine_photos` adjusts, against the run's SfM feature tracks and the LiDAR surface:

    each frame's pose     a small shift and turn, held to the export's pose
    each lens             its turn and lever arm on the rig and its intrinsics, held to the calibration
    the rolling shutter   how late each row (and column) is read; the motion comes from the SLAM trajectory

Part of the tracks never enters the adjustment. The result is used only when those fit better with it, and it is
never written over the originals: `openmvs_dense` resamples its own photos with it (`shutter_maps`), and
`photo_alignment` the photos of the point cloud colours and of the 3DGS export (`lens_shutter_maps`).
Cameras other than fisheyes keep their poses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from raven_app import pose_ba
from raven_app.dense_fusion import _voxel_thin

REFERENCE_FOCAL = 945.0                            # px, the focal length the pixel limits below are meant for
ROUNDS = [20.0] * 2 + [12.0] * 3 + [8.0] * 3 + [5.0] * 6    # px, tracks farther off are dropped, round by round
HUBER_PX = 2.0
FRAME_TURN, FRAME_SHIFT = np.radians(0.5), 0.03    # how far (1 sigma, rad and m) a frame leaves its pose
LENS_TURN, LENS_LEVER = np.radians(1.0), 0.02      # and a lens its mount
INTRINSIC_PX, INTRINSIC_K = 8.0, 5e-3              # and its focal length and centre, and its distortion
READOUT_S = 0.05                                   # sigma of the readout time, around none
LIDAR_SIGMA, LIDAR_RADIUS, LIDAR_FLAT, LIDAR_OFF = 0.015, 0.25, 0.012, 0.12
HOLDOUT = 10                                       # one track in 10 only judges the result
MIN_RANGE, MAX_RANGE = 0.3, 60.0
MAX_READOUT_S, MAX_LEVER_M, MAX_SHIFT_M = 0.12, 0.10, 0.15      # beyond these the adjustment is not believed
MAX_MEDIAN_SHIFT_M, MAX_OUTLIER_FRAME_SHARE, MAX_FRAME_TURN_DEG = 0.06, 0.10, 5.0
SPEED_STEP_S = 0.06
LENS_SIZE = 20                                     # parameters of a lens: turn 3, lever 3, intrinsics 12, readout 2
K_SCALE = np.array([1.0] * 4 + [1e-3] * 8)         # pixels, then distortion in thousandths
SHUTTER_STEP = 8                                   # px of the resampled photo per node of the shutter's map


def _skew(v):
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3)


def _exp(w):
    """Rotation matrices of rotation vectors (N,3)."""
    th2 = (w * w).sum(1)
    th = np.sqrt(th2)
    small = th < 1e-6
    a = np.where(small, 1 - th2 / 6, np.sin(th) / np.where(small, 1, th))
    b = np.where(small, 0.5 - th2 / 24, (1 - np.cos(th)) / np.where(small, 1, th2))
    S = _skew(w)
    return np.eye(3) + a[:, None, None] * S + b[:, None, None] * np.einsum('nij,njk->nik', S, S)


def _apply(M, v):
    return np.einsum('nij,nj->ni', M, v)


def project_thin_prism(Xc, K, jacobian=False):
    """Pixels of camera points (N,3) under THIN_PRISM_FISHEYE parameters (N,12); with `jacobian`, also the
    derivatives by the point (N,2,3) and by the parameters (N,2,12)."""
    x, y, z = Xc.T
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx, sy = K.T
    rho = np.maximum(np.hypot(x, y), 1e-7)
    th = np.arctan2(rho, z)
    s = th / rho
    u, v = x * s, y * s
    r2 = u * u + v * v
    rad = r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
    ud = u * (1 + rad) + 2 * p1 * u * v + p2 * (r2 + 2 * u * u) + sx * r2
    vd = v * (1 + rad) + 2 * p2 * u * v + p1 * (r2 + 2 * v * v) + sy * r2
    px = np.stack([fx * ud + cx, fy * vd + cy], 1)
    if not jacobian:
        return px
    d2 = rho * rho + z * z
    a = z / (rho * rho * d2) - th / rho ** 3         # ds/dx = a x, ds/dy = a y, ds/dz = -1 / d2
    du = np.stack([s + a * x * x, a * x * y, -x / d2], 1)
    dv = np.stack([a * x * y, s + a * y * y, -y / d2], 1)
    rd = k1 + r2 * (2 * k2 + r2 * (3 * k3 + r2 * 4 * k4))
    uu = 1 + rad + 2 * u * u * rd + 2 * p1 * v + 6 * p2 * u + 2 * sx * u
    uv = 2 * u * v * rd + 2 * p1 * u + 2 * p2 * v + 2 * sx * v
    vu = 2 * u * v * rd + 2 * p2 * v + 2 * p1 * u + 2 * sy * u
    vv = 1 + rad + 2 * v * v * rd + 2 * p2 * u + 6 * p1 * v + 2 * sy * v
    Jx = np.stack([fx[:, None] * (uu[:, None] * du + uv[:, None] * dv),
                   fy[:, None] * (vu[:, None] * du + vv[:, None] * dv)], 1)
    o, i = np.zeros_like(x), np.ones_like(x)
    r4 = r2 * r2
    Jk = np.stack([np.stack([ud, o, i, o, fx * u * r2, fx * u * r4, fx * 2 * u * v, fx * (r2 + 2 * u * u),
                             fx * u * r2 * r4, fx * u * r4 * r4, fx * r2, o], 1),
                   np.stack([o, vd, o, i, fy * v * r2, fy * v * r4, fy * (r2 + 2 * v * v), fy * 2 * u * v,
                             fy * v * r2 * r4, fy * v * r4 * r4, o, fy * r2], 1)], 1)
    return px, Jx, Jk


def thin_prism_params(model, params):
    """THIN_PRISM_FISHEYE parameters of a fisheye camera, or None for another model."""
    p = [float(a) for a in params]
    if model == 'THIN_PRISM_FISHEYE':
        return np.array(p)
    if model == 'OPENCV_FISHEYE':
        return np.array(p[:6] + [0.0, 0.0] + p[6:8] + [0.0, 0.0])
    return None


def photo_motion(run_dir, colmap_dir, names, centres, when=None):
    """Angular (rad/s, world axes) and linear (m/s) velocity of each photo's camera, and which photos have one.

    `when`: {name: seconds after the trajectory's start}; without it, the run's photo times and the export's report
    give them. None when the run keeps no photo times or trajectory, or when the trajectory is in another frame."""
    from raven_app.project import find_trajectory
    try:
        if when is None:
            times = json.loads((Path(run_dir) / 'images' / 'frames.json').read_text(encoding='utf-8'))['timestamps']
            report = json.loads((Path(colmap_dir) / 'colmap_export_report.json').read_text(encoding='utf-8'))
            when = {n: float(times[n]) - float(report['dt_sync_seconds']) for n in names if n in times}
        rows = np.loadtxt(find_trajectory(Path(run_dir)), ndmin=2)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if len(rows) < 10 or rows.shape[1] < 8:
        return None
    t = rows[:, 0] - rows[0, 0]
    keep = np.r_[True, np.diff(t) > 0]
    t, rows = t[keep], rows[keep]
    h = SPEED_STEP_S
    when = np.array([when.get(n, np.nan) for n in names], float)
    known = np.isfinite(when) & (when >= t[0] - 1) & (when <= t[-1] + 1)
    if known.sum() < 3:
        return None
    when = np.clip(np.where(known, when, t[0]), t[0] + h, t[-1] - h)
    turn = Slerp(t, Rot.from_quat(rows[:, 4:8]))

    def at(q):
        return np.stack([np.interp(q, t, rows[:, k]) for k in (1, 2, 3)], 1)

    arm = centres - at(when)
    if np.median(np.linalg.norm(arm[known], axis=1)) > 1.0:
        return None                        # not the map these poses are in
    w = (turn(when + h) * turn(when - h).inv()).as_rotvec() / (2 * h)
    v = (at(when + h) - at(when - h)) / (2 * h) + np.cross(w, arm)
    w[~known], v[~known] = 0, 0
    return w, v, known


class _Adjustment:
    """Bundle adjustment of the observations (photo, point, pixel), in numpy."""

    def __init__(self, R, C, lens, frame, K, size, w, v, obs_image, obs_point, obs_xy, unit, shutter):
        self.R, self.C, self.lens, self.frame, self.K = R, C, lens, frame, K
        self.w, self.v, self.oi, self.op, self.xy = w, v, obs_image, obs_point, obs_xy
        self.n_frames, self.n_lenses, self.n_points = int(frame.max()) + 1, len(K), int(obs_point.max()) + 1
        self.unit, self.huber = unit, HUBER_PX * unit
        count = np.bincount(frame, minlength=self.n_frames)
        self.pivot = np.stack([np.bincount(frame, C[:, k], self.n_frames) for k in range(3)], 1) / np.maximum(count, 1)[:, None]
        self.s = (obs_xy - size[lens[obs_image]] / 2) / size[lens[obs_image]][:, 1:2]      # image heights from the centre
        self.df, self.dl = np.zeros((self.n_frames, 6)), np.zeros((self.n_lenses, LENS_SIZE))
        self.frame_prior = np.r_[[FRAME_TURN ** -2] * 3, [FRAME_SHIFT ** -2] * 3]
        self.lens_prior = np.r_[[LENS_TURN ** -2] * 3, [LENS_LEVER ** -2] * 3, [(INTRINSIC_PX * unit) ** -2] * 4,
                                (INTRINSIC_K / K_SCALE[4:]) ** -2, [READOUT_S ** -2 if shutter else 1e18] * 2]

    def poses(self):
        """Rotation and centre of every photo at its centre row."""
        D = _exp(self.df[:, :3])[self.frame]
        f, l = self.frame, self.lens
        q = _apply(D, self.C - self.pivot[f])
        M = np.einsum('nij,njk,nlk->nil', _exp(self.dl[:, :3])[l], self.R, D)
        centre = self.pivot[f] + self.df[f, 3:] + q + np.einsum('nji,nj->ni', self.R, self.dl[l, 3:6])
        return M, centre, q

    def intrinsics(self):
        return self.K + self.dl[:, 6:18] * K_SCALE

    def _camera_points(self, X, a):
        M, centre, q = self.poses()
        i = self.oi[a]
        tau = (self.dl[self.lens[i], 18:] * self.s[a]).sum(1)
        E = _exp(-self.w[i] * tau[:, None])
        y = _apply(E, X - centre[i] - self.v[i] * tau[:, None])
        return _apply(M[i], y), y, E, M[i], q[i], centre[i] + self.v[i] * tau[:, None]

    def errors(self, X, a):
        Xc = self._camera_points(X[self.op[a]], a)[0]
        with np.errstate(invalid='ignore'):
            return np.linalg.norm(project_thin_prism(Xc, self.intrinsics()[self.lens[self.oi[a]]]) - self.xy[a], axis=1)

    def triangulate(self, a):
        """Points (NaN where the rays do not cross well) of the observations `a`."""
        _, _, E, M, _, centre = self._camera_points(np.zeros((len(a), 3)), a)
        K, l = self.intrinsics(), self.lens[self.oi[a]]
        b = np.full((len(a), 3), np.nan)
        for k in range(self.n_lenses):
            m = l == k
            if m.any():
                b[m] = pose_ba.unproject_thin_prism(self.xy[a[m]], K[k])
        d = np.einsum('nji,nj->ni', E, np.einsum('nji,nj->ni', M, b))
        good = np.isfinite(d).all(1)
        P = np.eye(3) - d[good][:, :, None] * d[good][:, None, :]
        A = pose_ba._scatter(self.op[a][good], P, self.n_points)
        g = pose_ba._scatter(self.op[a][good], _apply(P, centre[good]), self.n_points)
        ok = np.linalg.det(A) > 1e-6
        X = np.full((self.n_points, 3), np.nan)
        X[ok] = np.linalg.solve(A[ok], g[ok][:, :, None])[:, :, 0]
        return X

    def prune(self, X, a, limit):
        centre = self.poses()[1]
        rng = np.linalg.norm(X[self.op[a]] - centre[self.oi[a]], axis=1)
        e = self.errors(X, a)
        a = a[np.isfinite(e) & (e < limit * self.unit) & (rng > MIN_RANGE) & (rng < MAX_RANGE)]
        return a[np.bincount(self.op[a], minlength=self.n_points)[self.op[a]] >= 2]

    def step(self, X, a, planes):
        """One Gauss-Newton step, with the points eliminated."""
        nf, nl, n = self.n_frames * 6, self.n_lenses * LENS_SIZE, self.n_points
        Hff, gf = np.zeros((self.n_frames, 6, 6)), np.zeros((self.n_frames, 6))
        Hfl = np.zeros((self.n_frames, 6, nl))
        Hll, gl = np.zeros((nl, nl)), np.zeros(nl)
        Hpp, gp = np.zeros((n, 3, 3)), np.zeros((n, 3))
        El = np.zeros((n, nl, 3))
        blocks, rows, cols = [], [], []
        K = self.intrinsics()
        for a in np.array_split(a, max(1, len(a) // 60_000)):
            i = self.oi[a]
            l, f, p = self.lens[i], self.frame[i], self.op[a]
            Xc, y, E, M, q, _ = self._camera_points(X[p], a)
            px, Jx, Jk = project_thin_prism(Xc, K[l], jacobian=True)
            r = px - self.xy[a]
            e = np.linalg.norm(r, axis=1)
            w = np.where(e < self.huber, 1.0, self.huber / np.maximum(e, 1e-12))
            ME = np.einsum('nij,njk->nik', M, E)
            chain = np.einsum('nij,njk->nik', Jx, ME)                  # by a move of the point
            JM = np.einsum('nij,njk->nik', Jx, M)
            turn = np.einsum('nij,njk->nik', JM, _skew(y) + np.einsum('nij,njk->nik', E, _skew(q)))
            Jf = np.concatenate([turn, -chain], 2)
            dtau = np.einsum('nij,nj->ni', JM, -np.cross(self.w[i], y) - _apply(E, self.v[i]))
            Jl = np.concatenate([-np.einsum('nij,njk->nik', Jx, _skew(Xc)),
                                 -np.einsum('nij,nkj->nik', chain, self.R[i]), Jk * K_SCALE,
                                 dtau[:, :, None] * self.s[a][:, None, :]], 2)
            wJf, wJl, wJp = Jf * w[:, None, None], Jl * w[:, None, None], chain * w[:, None, None]
            Hff += pose_ba._scatter(f, np.einsum('nki,nkj->nij', wJf, Jf), self.n_frames)
            gf += pose_ba._scatter(f, np.einsum('nki,nk->ni', wJf, r), self.n_frames)
            Hpp += pose_ba._scatter(p, np.einsum('nki,nkj->nij', wJp, chain), n)
            gp += pose_ba._scatter(p, np.einsum('nki,nk->ni', wJp, r), n)
            for k in range(self.n_lenses):
                m = l == k
                if not m.any():
                    continue
                at = slice(k * LENS_SIZE, (k + 1) * LENS_SIZE)
                Hll[at, at] += np.einsum('nki,nkj->ij', wJl[m], Jl[m])
                gl[at] += np.einsum('nki,nk->i', wJl[m], r[m])
                Hfl[:, :, at] += pose_ba._scatter(f[m], np.einsum('nki,nkj->nij', wJf[m], Jl[m]), self.n_frames)
                El[:, at] += pose_ba._scatter(p[m], np.einsum('nki,nkj->nij', wJl[m], chain[m]), n)
            blocks.append(np.einsum('nki,nkj->nij', wJf, chain))
            rows.append(f)
            cols.append(p)
        if planes is not None:
            normal, point, ok = planes
            ok = ok & np.isfinite(X).all(1)
            off = np.where(ok, np.einsum('ni,ni->n', np.where(ok[:, None], X - point, 0), normal), 0)
            w = ok * np.minimum(1.0, 2 * LIDAR_SIGMA / np.maximum(np.abs(off), 1e-9)) / LIDAR_SIGMA ** 2
            Hpp += w[:, None, None] * normal[:, :, None] * normal[:, None, :]
            gp += (w * off)[:, None] * normal
        Hff += np.diag(self.frame_prior)
        gf += self.frame_prior * self.df
        Hll[np.diag_indices(nl)] += np.tile(self.lens_prior, self.n_lenses)
        gl += (self.lens_prior * self.dl).ravel()
        Hi = np.linalg.inv(Hpp + 1e-3 * np.eye(3))
        blocks, rows, cols = np.concatenate(blocks), np.concatenate(rows), np.concatenate(cols)
        order = np.argsort(rows, kind='stable')
        start = np.r_[0, np.cumsum(np.bincount(rows, minlength=self.n_frames))]
        Ef = sparse.bsr_matrix((blocks[order], cols[order], start), shape=(nf, 3 * n)).tocsr()
        inverse = sparse.bsr_matrix((Hi, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n)).tocsr()
        ElT = El.transpose(0, 2, 1).reshape(3 * n, nl)                 # (points, lens)
        S = np.zeros((nf + nl, nf + nl))
        EfC = Ef @ inverse
        S[:nf, :nf] = -(EfC @ Ef.T).toarray()
        for k in range(self.n_frames):
            S[6 * k:6 * k + 6, 6 * k:6 * k + 6] += Hff[k]
        S[:nf, nf:] = Hfl.reshape(nf, nl) - EfC @ ElT
        S[nf:, :nf] = S[:nf, nf:].T
        CE = inverse @ ElT
        S[nf:, nf:] = Hll - ElT.T @ CE
        g = np.r_[gf.ravel() - EfC @ gp.ravel(), gl - CE.T @ gp.ravel()]
        x = -np.linalg.solve(S + 1e-6 * np.diag(np.diag(S)), g)
        dp = -_apply(Hi, gp + (Ef.T @ x[:nf] + ElT @ x[nf:]).reshape(n, 3))
        dp[np.linalg.norm(dp, axis=1) > 1.0] = np.nan
        self.df += x[:nf].reshape(-1, 6)
        self.dl += x[nf:].reshape(-1, LENS_SIZE)
        return X + dp


def _lidar_planes(tree, lidar, X, *, off_limit=LIDAR_OFF):
    """Local LiDAR plane (normal, point, usable) of each track point."""
    finite = np.isfinite(X).all(1)
    far, index = np.full(len(X), np.inf), np.zeros((len(X), 12), int)
    if finite.any():
        d, index[finite] = tree.query(X[finite], k=12, workers=-1)
        far[finite] = d[:, -1]
    q = lidar[index]
    centre = q.mean(1)
    u = q - centre[:, None]
    spread, axes = np.linalg.eigh(np.einsum('nki,nkj->nij', u, u) / 12)
    spread, normal = np.sqrt(np.maximum(spread, 0)), axes[:, :, 0]
    off = np.einsum('ni,ni->n', np.where(finite[:, None], X, 0) - centre, normal)
    ok = finite & (far < LIDAR_RADIUS) & (spread[:, 0] < LIDAR_FLAT) & (spread[:, 1] > 0.02) & (np.abs(off) < off_limit)
    return normal, centre, ok


def _tracks(run_dir):
    for folder in ('sparse/0', 'sparse'):
        path = Path(run_dir) / folder / 'images.bin'
        if path.is_file():
            return pose_ba.read_colmap_observations(path)
    return {}


def refine_photos(colmap_dir, cameras, images, *, run_dir=None, lidar_xyz=None, when=None, log=print):
    """Adjust cameras and poses of a 3DGS export (as `read_colmap_text` gives them) for dense matching.

    Returns (cameras, images, shutter, report). `shutter` is None, or for each photo (readout (2,) in seconds
    over the image height, angular velocity, velocity), both velocities in camera axes. `when` as for
    `photo_motion`; without a `colmap_dir` the photos are the run's own, not turned upright. When nothing can be
    adjusted or the held-out tracks do not fit better, the inputs come back with shutter None."""
    try:
        colmap_dir = Path(colmap_dir) if colmap_dir else None
        return _refine(colmap_dir, cameras, images, Path(run_dir) if run_dir else colmap_dir.parent, lidar_xyz, when, log)
    except Exception as exc:               # an optional improvement: the export's own poses always work
        log(f'[!] Photo alignment failed, the poses of the export are used: {exc}')
        return cameras, images, None, {'status': 'failed', 'reason': str(exc)}


def _refine(colmap_dir, cameras, images, run_dir, lidar_xyz, when, log):
    def skip(reason):
        log(f'[*] Photo alignment skipped: {reason}')
        return cameras, images, None, {'status': 'skipped', 'reason': reason}

    tracks = _tracks(run_dir)
    lens_ids = sorted(c for c in {i[1] for i in images} if thin_prism_params(cameras[c][0], cameras[c][3]) is not None)
    rig = [k for k, i in enumerate(images) if i[1] in lens_ids]
    if not any(images[k][0] in tracks for k in rig):
        return skip('the run keeps no feature tracks of these photos')
    upright = colmap_dir / 'upright_rotation.json' if colmap_dir else None
    turned = json.loads(upright.read_text(encoding='utf-8')).get('camera_ids', []) if upright and upright.is_file() else []
    names = [images[k][0] for k in rig]
    R, C = np.array([images[k][2] for k in rig]), np.array([images[k][3] for k in rig])
    lens = np.array([lens_ids.index(images[k][1]) for k in rig])
    keys, frame = np.unique([pose_ba._frame_key(n) for n in names], return_inverse=True)
    K = np.array([thin_prism_params(cameras[c][0], cameras[c][3]) for c in lens_ids])
    size = np.array([cameras[c][1:3] for c in lens_ids], float)
    oi, op, xy = [], [], []
    for k, name in enumerate(names):
        if name in tracks:
            p, ids = tracks[name]
            oi.append(np.full(len(ids), k))
            op.append(ids)
            xy.append(size[lens[k]] - p if lens_ids[lens[k]] in turned else p)
    oi, op, xy = np.concatenate(oi), np.concatenate(op), np.concatenate(xy)
    kept, op = np.unique(op, return_inverse=True)
    judge = kept[op] % HOLDOUT == 0
    if len(oi) < 2000 or (~judge).sum() < 1000:
        return skip(f'only {len(oi)} track observations')
    motion = photo_motion(run_dir, colmap_dir, names, C, when)
    if motion is None:
        log('[*] No photo times or trajectory: the lens and the poses are adjusted without the rolling shutter')
    w, v = motion[:2] if motion else (np.zeros_like(C), np.zeros_like(C))
    unit = float(np.median(K[:, 0])) / REFERENCE_FOCAL
    ba = _Adjustment(R, C, lens, frame, K, size, w, v, oi, op, xy, unit, motion is not None)

    def fit(a):
        """Re-triangulate the observations `a` and measure them (NaN behind or beyond the range)."""
        X = ba.triangulate(a)
        e = ba.errors(X, a)
        rng = np.linalg.norm(X[op[a]] - ba.poses()[1][oi[a]], axis=1)
        e[(rng < MIN_RANGE) | (rng > MAX_RANGE)] = np.nan
        return X, e

    test = np.flatnonzero(judge)
    before = fit(test)[1]
    a = np.flatnonzero(~judge)
    X, e = fit(a)
    start = float(np.nanmedian(e))
    a = ba.prune(X, a, 40.0)
    if len(a) < 1000:
        return skip('too few feature tracks agree with the poses of the export')
    tree = lidar = None
    if lidar_xyz is not None and len(lidar_xyz) > 1000:
        lidar = np.asarray(lidar_xyz, float)
        lidar = lidar[_voxel_thin(lidar, 0.02)]
        tree = cKDTree(lidar)
    log(f'[*] Photo alignment: {len(a):,} observations of {len(names)} fisheye photos, median {start:.2f} px')
    planes = None
    for turn, limit in enumerate(ROUNDS):
        if tree is not None and turn % 3 == 0:
            planes = _lidar_planes(tree, lidar, X)
        X = ba.step(X, a, planes)
        a = ba.prune(X, a, limit)
    raw_shift = np.linalg.norm(ba.df[:, 3:], axis=1)
    raw_turn_deg = np.degrees(np.linalg.norm(ba.df[:, :3], axis=1))
    outlier = (raw_shift > MAX_SHIFT_M) | (raw_turn_deg > MAX_FRAME_TURN_DEG)
    frames_ok = (not outlier.any()) if len(raw_shift) < 10 else (
        float(np.median(raw_shift)) < MAX_MEDIAN_SHIFT_M and float(outlier.mean()) <= MAX_OUTLIER_FRAME_SHARE
    )
    reverted = 0
    if frames_ok and outlier.any():
        # Weakly constrained frames keep their LiDAR pose rather than rejecting the whole rig & rolling shutter
        ba.df[outlier] = 0.0
        reverted = int(outlier.sum())
    after = fit(test)[1]
    both = np.isfinite(before) & np.isfinite(after)
    old = float(np.median(before[both])) if both.any() else float('nan')
    new = float(np.median(after[both])) if both.any() else float('nan')
    final_train_err = fit(a)[1] if reverted else ba.errors(X, a)
    final_median_px = float(np.nanmedian(final_train_err)) if np.isfinite(final_train_err).any() else float('nan')
    M, centre, _ = ba.poses()
    shift = np.linalg.norm(ba.df[:, 3:], axis=1)
    report = {'observations': int(len(a)), 'held_out_px_before': round(old, 3), 'held_out_px': round(new, 3),
              'median_px_before': round(start, 3), 'median_px': round(final_median_px, 3),
              'rolling_shutter': motion is not None,
              'frame_shift_cm': {'median': round(float(np.median(shift)) * 100, 2),
                                 'max': round(float(shift.max()) * 100, 2),
                                 'max_raw': round(float(raw_shift.max()) * 100, 2),
                                 'reverted_frames': reverted},
              'lenses': [{'camera_id': int(c), 'readout_ms': round(float(ba.dl[k, 19]) * 1000, 2),
                          'readout_across_ms': round(float(ba.dl[k, 18]) * 1000, 2),
                          'lever_cm': [round(float(x) * 100, 2) for x in ba.dl[k, 3:6]],
                          'turn_deg': [round(float(x), 3) for x in np.degrees(ba.dl[k, :3])],
                          'focal_px': [round(float(x), 2) for x in ba.intrinsics()[k, :2]]}
                         for k, c in enumerate(lens_ids)]}
    sane = (np.isfinite(new) and np.abs(ba.dl[:, 18:]).max() < MAX_READOUT_S
            and np.linalg.norm(ba.dl[:, 3:6], axis=1).max() < MAX_LEVER_M
            and frames_ok and shift.max() <= MAX_SHIFT_M)
    if not sane or new > 0.97 * old:
        report.update(status='rejected', reason=f'held-out tracks: {old:.2f} px before, {new:.2f} px after'
                      if sane else 'the adjustment moved farther than a rig can')
        log(f"[*] Photo alignment not used ({report['reason']})")
        return cameras, images, None, report
    report['status'] = 'accepted'
    new_cameras, new_images, shutter = dict(cameras), list(images), [None] * len(images)
    for k, c in enumerate(lens_ids):
        new_cameras[c] = ('THIN_PRISM_FISHEYE', cameras[c][1], cameras[c][2], [float(x) for x in ba.intrinsics()[k]])
    for j, k in enumerate(rig):
        new_images[k] = (names[j], images[k][1], M[j], centre[j])
        if motion is not None and motion[2][j]:
            shutter[k] = (ba.dl[lens[j], 18:].copy(), _apply(M[j:j + 1], w[j:j + 1])[0], _apply(M[j:j + 1], v[j:j + 1])[0])
    log(f'[+] Photo alignment: tracks kept out of it fit to {new:.2f} px (were {old:.2f})'
        + (', rolling shutter ' + ' / '.join(f"{abs(x['readout_ms']):.1f}" for x in report['lenses']) + ' ms' if motion else '')
        + (f' ({reverted} outlier frame(s) kept at LiDAR pose)' if reverted else ''))
    return new_cameras, new_images, shutter if motion is not None else None, report


# --- resampling -----------------------------------------------------------------------------------
def inverse_range(points, R, C, size=256):
    """1 / distance of the surface along each ray of the ideal fisheye (size, size), from a point cloud."""
    from scipy.ndimage import distance_transform_edt
    from raven_app.openmvs_dense import MAX_THETA, equidistant_project
    if not len(points):
        return np.zeros((size, size), np.float32)
    C32 = np.asarray(C, np.float32)
    d = np.asarray(points, np.float32) - C32
    rng2 = (d * d).sum(axis=1)
    in_range = (rng2 > (MIN_RANGE * MIN_RANGE)) & (rng2 < (MAX_RANGE * MAX_RANGE))
    if not in_range.any():
        return np.zeros((size, size), np.float32)
    d = d[in_range]
    rng = np.sqrt(rng2[in_range])
    R32 = np.asarray(R, np.float32)
    # Element-wise 3x3 rotation R @ d (matches d @ R.T, thread-safe without OpenBLAS)
    X = np.empty_like(d)
    X[:, 0] = d[:, 0] * R32[0, 0] + d[:, 1] * R32[0, 1] + d[:, 2] * R32[0, 2]
    X[:, 1] = d[:, 0] * R32[1, 0] + d[:, 1] * R32[1, 1] + d[:, 2] * R32[1, 2]
    X[:, 2] = d[:, 0] * R32[2, 0] + d[:, 1] * R32[2, 1] + d[:, 2] * R32[2, 2]
    px, theta = equidistant_project(X, size)
    q = np.rint(px).astype(np.int64)
    ok = (theta < MAX_THETA + 0.1) & (q[:, 0] >= 0) & (q[:, 0] < size) & (q[:, 1] >= 0) & (q[:, 1] < size)
    inv = np.zeros(size * size, np.float32)
    np.maximum.at(inv, q[ok, 1] * size + q[ok, 0], (1.0 / rng[ok]).astype(np.float32))
    inv = inv.reshape(size, size)
    if not (inv > 0).any():
        return inv
    nearest = distance_transform_edt(inv == 0, return_distances=False, return_indices=True)
    return inv[tuple(nearest)]


def shutter_maps(camera, size, rays_of, base, motion, inverse):
    """(map_x, map_y, inside) like `openmvs_dense.build_remap`, of a photo read while it moves.

    `base` is build_remap's own result, `motion` the photo's entry of the shutter, `inverse` its inverse_range.
    The shutter moves pixels smoothly, so it is computed on a coarse grid."""
    import cv2
    from raven_app.openmvs_dense import MAX_THETA, equidistant_project, project_rays
    model, w, h, params = camera
    readout, omega, speed = motion
    rays, theta = rays_of(max(8, size // SHUTTER_STEP))
    low = len(theta)
    n = inverse.shape[0]
    near = equidistant_project(rays, n)[0].astype(np.float32).reshape(low, low, 2)
    inv = cv2.remap(cv2.medianBlur(inverse, 5), near[..., 0], near[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE).ravel()
    first, _ = project_rays(model, params, rays)
    px = first
    for _ in range(3):
        tau = (readout[0] * (px[:, 0] - w / 2) + readout[1] * (px[:, 1] - h / 2)) / h
        d = rays - speed * (tau * inv)[:, None]
        turn = np.cross(omega, d)
        d = d - turn * tau[:, None] + 0.5 * np.cross(omega, turn) * (tau * tau)[:, None]
        px, _ = project_rays(model, params, d / np.sqrt((d * d).sum(axis=1))[:, None])
    move = cv2.resize((px - first).astype(np.float32).reshape(low, low, 2), (size, size), interpolation=cv2.INTER_LINEAR)
    mx, my, inside = base[0] + move[..., 0], base[1] + move[..., 1], base[2]
    return mx, my, inside & (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1)


# --- auxiliary pinhole/rectilinear bundle adjustment against aligned rig + LiDAR ---------------
AUX_MODELS = frozenset({'PINHOLE', 'SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'OPENCV', 'FULL_OPENCV'})
AUX_ROUNDS = [25.0, 20.0, 15.0, 12.0, 8.0, 6.0, 5.0, 4.0, 4.0, 4.0]
AUX_LIDAR_OFF_EARLY = 0.25
AUX_LIDAR_OFF_LATE = 0.15
AUX_PRIOR_TURN_RAD = np.radians(4.0)
AUX_PRIOR_SHIFT_XY_M = 0.06
AUX_PRIOR_SHIFT_Z_M = 0.25
AUX_SEQ_TURN_RAD = np.radians(0.6)
AUX_SEQ_SHIFT_M = 0.05
AUX_SEQ_MAX_STEP_M = 2.5
AUX_MAX_SHIFT_M = 0.50
AUX_MAX_TURN_DEG = 10.0


def _aux_unpack_params(model: str, params):
    """Return (fx, fy, cx, cy, radial_num, radial_den, p1, p2, r2_limit) for supported rectilinear models."""
    from raven_app.openmvs_dense import _PINHOLE_MAX_R2, _pinhole_monotone_r2_limit

    m = str(model).upper()
    p = [float(v) for v in params]
    if m == 'SIMPLE_PINHOLE':
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        return fx, fy, cx, cy, (), (), 0.0, 0.0, _PINHOLE_MAX_R2
    if m == 'PINHOLE':
        return p[0], p[1], p[2], p[3], (), (), 0.0, 0.0, _PINHOLE_MAX_R2
    if m in ('SIMPLE_RADIAL', 'RADIAL'):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        rad = tuple(p[3:5])
        return fx, fy, cx, cy, rad, (), 0.0, 0.0, _pinhole_monotone_r2_limit(rad)
    if m == 'OPENCV':
        fx, fy, cx, cy = p[:4]
        vals = (p[4:] + [0.0] * 4)[:4]
        rad = (vals[0], vals[1])
        return fx, fy, cx, cy, rad, (), vals[2], vals[3], _pinhole_monotone_r2_limit(rad)
    if m == 'FULL_OPENCV':
        fx, fy, cx, cy = p[:4]
        vals = (p[4:] + [0.0] * 8)[:8]
        return fx, fy, cx, cy, (vals[0], vals[1], vals[4]), (vals[5], vals[6], vals[7]), vals[2], vals[3], _PINHOLE_MAX_R2
    raise ValueError(f'Unsupported auxiliary camera model: {model}')


def _project_aux(Xc, model: str, params, jacobian=False):
    """Project 3D camera-frame points (N,3) under a rectilinear COLMAP camera model."""
    fx, fy, cx, cy, r_num, r_den, p1, p2, r2_limit = _aux_unpack_params(model, params)
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    valid = np.isfinite(Xc).all(axis=1) & (z > 1e-4)
    inv_z = np.where(valid, 1.0 / np.maximum(z, 1e-4), 0.0)
    u = np.where(valid, x * inv_z, 0.0)
    v = np.where(valid, y * inv_z, 0.0)
    r2 = u * u + v * v

    num = np.ones_like(r2)
    dnum = np.zeros_like(r2)
    p_pow = r2
    p_prev = np.ones_like(r2)
    for idx, k in enumerate(r_num, 1):
        num = num + k * p_pow
        dnum = dnum + idx * k * p_prev
        p_prev = p_pow
        p_pow = p_pow * r2

    if r_den:
        den = np.ones_like(r2)
        dden = np.zeros_like(r2)
        p_pow = r2
        p_prev = np.ones_like(r2)
        for idx, k in enumerate(r_den, 1):
            den = den + k * p_pow
            dden = dden + idx * k * p_prev
            p_prev = p_pow
            p_pow = p_pow * r2
        safe_den = np.where(np.abs(den) > 0.1, den, 1.0)
        rad = num / safe_den
        valid = valid & (r2 <= r2_limit) & (den > 0.1) & (rad > 0.1)
        drad = (dnum * safe_den - num * dden) / (safe_den * safe_den)
    else:
        rad = num
        drad = dnum
        valid = valid & (r2 <= r2_limit) & (rad > 0.1)

    ud = u * rad + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
    vd = v * rad + 2.0 * p2 * u * v + p1 * (r2 + 2.0 * v * v)
    px = np.column_stack([fx * ud + cx, fy * vd + cy])
    if not jacobian:
        return px, valid

    du_u = rad + 2.0 * u * u * drad + 2.0 * p1 * v + 6.0 * p2 * u
    du_v = 2.0 * u * v * drad + 2.0 * p1 * u + 2.0 * p2 * v
    dv_u = 2.0 * u * v * drad + 2.0 * p2 * v + 2.0 * p1 * u
    dv_v = rad + 2.0 * v * v * drad + 2.0 * p2 * u + 6.0 * p1 * v
    zeros = np.zeros_like(u)
    ones = np.ones_like(u)
    du_dXc = inv_z[:, None] * np.column_stack([ones, zeros, -u])
    dv_dXc = inv_z[:, None] * np.column_stack([zeros, ones, -v])
    Jx = np.stack([
        fx * (du_u[:, None] * du_dXc + du_v[:, None] * dv_dXc),
        fy * (dv_u[:, None] * du_dXc + dv_v[:, None] * dv_dXc),
    ], axis=1)
    return px, Jx, valid


def _unproject_aux(xy, model: str, params):
    """Unit camera-frame bearing vectors (N,3) of pixels under a rectilinear COLMAP camera model."""
    fx, fy, cx, cy, r_num, r_den, p1, p2, r2_limit = _aux_unpack_params(model, params)
    ud = (xy[:, 0] - cx) / fx
    vd = (xy[:, 1] - cy) / fy
    u, v = ud.copy(), vd.copy()
    if r_num or r_den or p1 != 0.0 or p2 != 0.0:
        for _ in range(8):
            r2 = np.minimum(u * u + v * v, r2_limit)
            num = np.ones_like(r2)
            p_pow = r2
            for k in r_num:
                num = num + k * p_pow
                p_pow = p_pow * r2
            den = np.ones_like(r2)
            p_pow = r2
            for k in r_den:
                den = den + k * p_pow
                p_pow = p_pow * r2
            scale = np.maximum(np.where(np.abs(den) > 0.1, num / np.where(np.abs(den) > 0.1, den, 1.0), 1.0), 0.1)
            tx = 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
            ty = 2.0 * p2 * u * v + p1 * (r2 + 2.0 * v * v)
            u = (ud - tx) / scale
            v = (vd - ty) / scale
    rays = np.column_stack([u, v, np.ones_like(u)])
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / np.maximum(norms, 1e-12)


def _triangulate_rays(op, obs_dirs, obs_centres, n_points):
    """Linear ray-intersection triangulation returning (n_points, 3) world coordinates (NaN where ill-conditioned)."""
    good = np.isfinite(obs_dirs).all(axis=1)
    P = np.eye(3)[None, :, :] - obs_dirs[good][:, :, None] * obs_dirs[good][:, None, :]
    A = pose_ba._scatter(op[good], P, n_points)
    g = pose_ba._scatter(op[good], _apply(P, obs_centres[good]), n_points)
    ok = np.linalg.det(A) > 1e-6
    X = np.full((n_points, 3), np.nan)
    if ok.any():
        X[ok] = np.linalg.solve(A[ok], g[ok][:, :, None])[:, :, 0]
    return X


def refine_auxiliary_cameras(cameras, images, *, run_dir, lidar_xyz, log=print):
    """Bundle-adjust auxiliary rectilinear camera poses against the LiDAR surface and aligned primary rig tracks.

    Auxiliary cameras (`cam2`, etc.) initially inherit global Sim(3) SfM poses that can bow several centimetres off
    the true metric LiDAR surface or diverge from the locally aligned fisheye rig (`cam0`/`cam1`). This solver keeps
    all primary fisheye poses fixed, triangulates shared and internal SfM tracks from the auxiliary photos, gates any
    cross-camera primary observations by reprojection consistency (dropping mis-registered SfM frames), and jointly
    optimizes the auxiliary poses and 3D points with LiDAR surface-plane constraints and smooth trajectory priors.

    Returns ``(new_images, report)``. If rejected or skipped, ``new_images`` equals ``images``.
    """
    from scipy import sparse as sp
    from scipy.sparse.linalg import spsolve

    def skip(reason):
        log(f'[*] Auxiliary alignment skipped: {reason}')
        return list(images), {'status': 'skipped', 'reason': reason}

    run_dir = Path(run_dir)
    tracks = _tracks(run_dir)
    if not tracks:
        return skip('the run has no SfM feature tracks')

    aux_indices = [
        k for k, (name, cid, _, _) in enumerate(images)
        if not name.replace('\\', '/').startswith(('cam0/', 'cam1/'))
        and str(cameras[cid][0]).upper() in AUX_MODELS
    ]
    if len(aux_indices) < 3:
        return skip('fewer than 3 rectilinear auxiliary photos in the export')

    fix_indices = [
        k for k, (name, cid, _, _) in enumerate(images)
        if name.replace('\\', '/').startswith(('cam0/', 'cam1/'))
        and thin_prism_params(cameras[cid][0], cameras[cid][3]) is not None
    ]

    # Gather auxiliary observations (raw point3D ids)
    aux_oi, aux_pid, aux_xy = [], [], []
    aux_names = []
    for j, img_idx in enumerate(aux_indices):
        name = images[img_idx][0].replace('\\', '/')
        aux_names.append(name)
        obs = tracks.get(name)
        if obs is not None and len(obs[1]) > 0:
            xy_i, pid_i = obs
            aux_oi.append(np.full(len(pid_i), j, dtype=np.int64))
            aux_pid.append(pid_i.astype(np.int64))
            aux_xy.append(xy_i.astype(np.float64))
    if not aux_oi:
        return skip('no SfM tracks match the auxiliary photos')

    raw_oi = np.concatenate(aux_oi)
    raw_pid = np.concatenate(aux_pid)
    raw_xy = np.concatenate(aux_xy)
    uniq_pid, inv_pid, counts = np.unique(raw_pid, return_inverse=True, return_counts=True)
    # Keep points observed by at least 2 auxiliary photos so initial triangulation does not depend on unverified SfM rig poses
    multi = counts[inv_pid] >= 2
    if multi.sum() < 100:
        return skip(f'only {int(multi.sum())} multi-view auxiliary track observations')
    raw_oi, raw_pid, raw_xy = raw_oi[multi], raw_pid[multi], raw_xy[multi]
    kept_pids, op_aux = np.unique(raw_pid, return_inverse=True)
    n_aux = len(aux_indices)
    n_points = len(kept_pids)
    pid_to_compact = {int(pid): idx for idx, pid in enumerate(kept_pids)}

    # Gather fixed primary camera observations referencing those same 3D points
    fix_oi, fix_op, fix_xy = [], [], []
    for j, img_idx in enumerate(fix_indices):
        name = images[img_idx][0].replace('\\', '/')
        obs = tracks.get(name)
        if obs is None or len(obs[1]) == 0:
            continue
        xy_i, pid_i = obs
        mapped = np.array([pid_to_compact.get(int(p), -1) for p in pid_i], dtype=np.int64)
        hit = mapped >= 0
        if hit.any():
            fix_oi.append(np.full(int(hit.sum()), j, dtype=np.int64))
            fix_op.append(mapped[hit])
            fix_xy.append(xy_i[hit].astype(np.float64))
    has_fix = bool(fix_oi)
    if has_fix:
        oi_fix_all = np.concatenate(fix_oi)
        op_fix_all = np.concatenate(fix_op)
        xy_fix_all = np.concatenate(fix_xy)
    else:
        oi_fix_all = np.zeros(0, np.int64)
        op_fix_all = np.zeros(0, np.int64)
        xy_fix_all = np.zeros((0, 2), np.float64)

    R0_aux = np.array([images[k][2] for k in aux_indices], dtype=np.float64)
    C0_aux = np.array([images[k][3] for k in aux_indices], dtype=np.float64)
    aux_cids = [images[k][1] for k in aux_indices]
    aux_cams = {cid: cameras[cid] for cid in set(aux_cids)}
    aux_cam_by_img = np.array(aux_cids, dtype=np.int64)
    unit_aux = float(np.median([_aux_unpack_params(c[0], c[3])[0] for c in aux_cams.values()])) / REFERENCE_FOCAL
    aux_px_scale = max(1.0, 0.5 * unit_aux)

    if fix_indices:
        R_fix = np.array([images[k][2] for k in fix_indices], dtype=np.float64)
        C_fix = np.array([images[k][3] for k in fix_indices], dtype=np.float64)
        K_fix = np.array([thin_prism_params(cameras[images[k][1]][0], cameras[images[k][1]][3])
                          for k in fix_indices], dtype=np.float64)
        unit_fix = float(np.median(K_fix[:, 0])) / REFERENCE_FOCAL
    else:
        R_fix = np.zeros((0, 3, 3), dtype=np.float64)
        C_fix = np.zeros((0, 3), dtype=np.float64)
        K_fix = np.zeros((0, 12), dtype=np.float64)
        unit_fix = 1.0

    # Precompute camera-frame bearings for triangulation (fixed across pose updates)
    b_aux = np.full((len(raw_oi), 3), np.nan, dtype=np.float64)
    for cid, (model, _, _, params) in aux_cams.items():
        mask = aux_cam_by_img[raw_oi] == cid
        if mask.any():
            b_aux[mask] = _unproject_aux(raw_xy[mask], model, params)

    judge = (kept_pids[op_aux] % HOLDOUT) == 0
    if int((~judge).sum()) < 50 or int(judge.sum()) < 10:
        return skip(f'insufficient held-out/train auxiliary observations ({int(judge.sum())}/{int((~judge).sum())})')

    R_cur = R0_aux.copy()
    C_cur = C0_aux.copy()

    def eval_aux(sel, R_m, C_m, X_pts):
        Xc = np.einsum('nij,nj->ni', R_m[raw_oi[sel]], X_pts[op_aux[sel]] - C_m[raw_oi[sel]])
        err = np.full(len(sel), np.nan, dtype=np.float64)
        for cid, (model, _, _, params) in aux_cams.items():
            m = aux_cam_by_img[raw_oi[sel]] == cid
            if not m.any():
                continue
            px, ok = _project_aux(Xc[m], model, params, jacobian=False)
            d = np.linalg.norm(px - raw_xy[sel[m]], axis=1)
            rng = np.linalg.norm(Xc[m], axis=1)
            ok = ok & (rng > MIN_RANGE) & (rng < MAX_RANGE)
            err[m] = np.where(ok, d, np.nan)
        return err

    def triangulate_subset(sel, R_m, C_m):
        dirs = np.einsum('nji,nj->ni', R_m[raw_oi[sel]], b_aux[sel])
        return _triangulate_rays(op_aux[sel], dirs, C_m[raw_oi[sel]], n_points)

    tree = lidar = None
    if lidar_xyz is not None and len(lidar_xyz) > 1000:
        lidar = np.asarray(lidar_xyz, dtype=np.float64)
        lidar = lidar[_voxel_thin(lidar, 0.02)]
        tree = cKDTree(lidar)

    test_sel = np.flatnonzero(judge)
    X_test_before = triangulate_subset(test_sel, R_cur, C_cur)
    e_test_before = eval_aux(test_sel, R_cur, C_cur, X_test_before)
    before_px = float(np.nanmedian(e_test_before)) if np.isfinite(e_test_before).any() else float('nan')

    def measure_lidar_gap(X_pts, sel_mask):
        if tree is None:
            return None, None
        pts_used = np.unique(op_aux[sel_mask])
        pts_sub = X_pts[pts_used]
        n_pts, c_pts, ok_pts = _lidar_planes(tree, lidar, pts_sub, off_limit=AUX_LIDAR_OFF_EARLY)
        if not ok_pts.any():
            return None, None
        gaps = np.abs(np.einsum('ni,ni->n', pts_sub[ok_pts] - c_pts[ok_pts], n_pts[ok_pts])) * 100.0
        return round(float(np.median(gaps)), 2), round(float(np.percentile(gaps, 90)), 2)

    lidar_med_before, lidar_p90_before = measure_lidar_gap(X_test_before, test_sel)

    # Prune training aux observations initially
    a = np.flatnonzero(~judge)
    X = triangulate_subset(a, R_cur, C_cur)
    e_init = eval_aux(a, R_cur, C_cur, X)
    a = a[np.isfinite(e_init) & (e_init < 40.0 * aux_px_scale)]
    a = a[np.bincount(op_aux[a], minlength=n_points)[op_aux[a]] >= 2]
    if len(a) < 50:
        return skip('too few auxiliary feature tracks agree with initial poses')

    # Gate fixed cam0/cam1 observations against aux-triangulated X (drops mis-registered SfM frames)
    a_fix = np.zeros(0, dtype=np.int64)
    if has_fix and len(oi_fix_all):
        Xc_f = np.einsum('nij,nj->ni', R_fix[oi_fix_all], X[op_fix_all] - C_fix[oi_fix_all])
        with np.errstate(invalid='ignore'):
            px_f = project_thin_prism(Xc_f, K_fix[oi_fix_all])
        ef = np.linalg.norm(px_f - xy_fix_all, axis=1)
        rng_f = np.linalg.norm(Xc_f, axis=1)
        a_fix = np.flatnonzero(
            np.isfinite(ef) & np.isfinite(X[op_fix_all]).all(axis=1)
            & (ef < 25.0 * unit_fix) & (rng_f > MIN_RANGE) & (rng_f < MAX_RANGE)
        )

    # Sequential smoothness edges connecting adjacent frames of the same auxiliary camera
    seq_edges = []
    cam_groups = {}
    for j, name in enumerate(aux_names):
        cam_key = name.split('/', 1)[0]
        cam_groups.setdefault(cam_key, []).append((name, j))
    for cam_key, items in cam_groups.items():
        items.sort(key=lambda item: item[0])
        for (_, j0), (_, j1) in zip(items[:-1], items[1:]):
            if np.linalg.norm(C0_aux[j1] - C0_aux[j0]) <= AUX_SEQ_MAX_STEP_M:
                seq_edges.append((j0, j1))
    if seq_edges:
        seq_edges_arr = np.asarray(seq_edges, dtype=np.int64)
        w_seq = np.r_[[AUX_SEQ_TURN_RAD ** -2] * 3, [AUX_SEQ_SHIFT_M ** -2] * 3]
        rows_seq, cols_seq, vals_seq = [], [], []
        for idx_k in range(6):
            j0 = 6 * seq_edges_arr[:, 0] + idx_k
            j1 = 6 * seq_edges_arr[:, 1] + idx_k
            wk = np.full(len(seq_edges_arr), w_seq[idx_k], dtype=np.float64)
            rows_seq.extend([j0, j1, j0, j1])
            cols_seq.extend([j0, j1, j1, j0])
            vals_seq.extend([wk, wk, -wk, -wk])
        H_seq = sp.coo_matrix(
            (np.concatenate(vals_seq), (np.concatenate(rows_seq), np.concatenate(cols_seq))),
            shape=(6 * n_aux, 6 * n_aux),
        ).tocsc()
    else:
        seq_edges_arr = np.zeros((0, 2), dtype=np.int64)
        H_seq = sp.csc_matrix((6 * n_aux, 6 * n_aux), dtype=np.float64)

    prior_diag = np.r_[
        [AUX_PRIOR_TURN_RAD ** -2] * 3,
        [AUX_PRIOR_SHIFT_XY_M ** -2] * 2,
        [AUX_PRIOR_SHIFT_Z_M ** -2],
    ]
    huber_aux = HUBER_PX * aux_px_scale
    huber_fix = HUBER_PX * unit_fix
    planes = None

    log(f'[*] Auxiliary camera alignment: {len(a):,} obs across {n_aux} photos, '
        f'{len(a_fix):,} rig anchor obs, before={before_px:.2f} px'
        + (f', LiDAR med={lidar_med_before:.2f} cm (p90={lidar_p90_before:.2f} cm)'
           if lidar_med_before is not None else ''))

    for it, limit in enumerate(AUX_ROUNDS):
        if tree is not None and it % 2 == 0:
            off_lim = AUX_LIDAR_OFF_EARLY if it < 4 else AUX_LIDAR_OFF_LATE
            planes = _lidar_planes(tree, lidar, X, off_limit=off_lim)

        Hff = np.zeros((n_aux, 6, 6), dtype=np.float64)
        gf = np.zeros((n_aux, 6), dtype=np.float64)
        Hpp = np.zeros((n_points, 3, 3), dtype=np.float64)
        gp = np.zeros((n_points, 3), dtype=np.float64)
        blocks, rows_ef, cols_ef = [], [], []

        for chunk in np.array_split(a, max(1, len(a) // 60_000)):
            f = raw_oi[chunk]
            p = op_aux[chunk]
            Xc = np.einsum('nij,nj->ni', R_cur[f], X[p] - C_cur[f])
            cids_c = aux_cam_by_img[f]
            px = np.zeros((len(chunk), 2), dtype=np.float64)
            Jx = np.zeros((len(chunk), 2, 3), dtype=np.float64)
            ok = np.zeros(len(chunk), dtype=bool)
            for cid, (model, _, _, params) in aux_cams.items():
                m = cids_c == cid
                if m.any():
                    px[m], Jx[m], ok[m] = _project_aux(Xc[m], model, params, jacobian=True)
            ok = ok & np.isfinite(X[p]).all(axis=1)
            if not ok.any():
                continue
            f, p, Xc, px, Jx, r_obs = f[ok], p[ok], Xc[ok], px[ok], Jx[ok], raw_xy[chunk[ok]]
            r = px - r_obs
            e = np.linalg.norm(r, axis=1)
            w = np.where(e < huber_aux, 1.0, huber_aux / np.maximum(e, 1e-12))
            Jp = np.einsum('nij,njk->nik', Jx, R_cur[f])
            Jf = np.concatenate([-np.einsum('nij,njk->nik', Jx, _skew(Xc)), -Jp], axis=2)
            wJf = Jf * w[:, None, None]
            wJp = Jp * w[:, None, None]
            Hff += pose_ba._scatter(f, np.einsum('nki,nkj->nij', wJf, Jf), n_aux)
            gf += pose_ba._scatter(f, np.einsum('nki,nk->ni', wJf, r), n_aux)
            Hpp += pose_ba._scatter(p, np.einsum('nki,nkj->nij', wJp, Jp), n_points)
            gp += pose_ba._scatter(p, np.einsum('nki,nk->ni', wJp, r), n_points)
            blocks.append(np.einsum('nki,nkj->nij', wJf, Jp))
            rows_ef.append(f)
            cols_ef.append(p)

        if not blocks:
            break

        if len(a_fix) > 0:
            i_f = oi_fix_all[a_fix]
            p_f = op_fix_all[a_fix]
            Xc_f = np.einsum('nij,nj->ni', R_fix[i_f], X[p_f] - C_fix[i_f])
            with np.errstate(invalid='ignore'):
                px_f, Jx_f, _ = project_thin_prism(Xc_f, K_fix[i_f], jacobian=True)
            r_f = px_f - xy_fix_all[a_fix]
            e_f = np.linalg.norm(r_f, axis=1)
            ok_f = np.isfinite(e_f) & np.isfinite(Jx_f).all(axis=(1, 2))
            if ok_f.any():
                i_f, p_f, Jx_f, r_f, e_f = i_f[ok_f], p_f[ok_f], Jx_f[ok_f], r_f[ok_f], e_f[ok_f]
                w_f = np.where(e_f < huber_fix, 1.0, huber_fix / np.maximum(e_f, 1e-12))
                Jp_f = np.einsum('nij,njk->nik', Jx_f, R_fix[i_f])
                wJp_f = Jp_f * w_f[:, None, None]
                Hpp += pose_ba._scatter(p_f, np.einsum('nki,nkj->nij', wJp_f, Jp_f), n_points)
                gp += pose_ba._scatter(p_f, np.einsum('nki,nk->ni', wJp_f, r_f), n_points)

        if planes is not None:
            normal, point, ok_pl = planes
            ok_pl = ok_pl & np.isfinite(X).all(axis=1)
            off = np.where(ok_pl, np.einsum('ni,ni->n', np.where(ok_pl[:, None], X - point, 0.0), normal), 0.0)
            w_pl = ok_pl * np.minimum(1.0, 2.0 * LIDAR_SIGMA / np.maximum(np.abs(off), 1e-9)) / (LIDAR_SIGMA ** 2)
            Hpp += w_pl[:, None, None] * normal[:, :, None] * normal[:, None, :]
            gp += (w_pl * off)[:, None] * normal

        df_rot = Rot.from_matrix(np.einsum('nij,nkj->nik', R_cur, R0_aux)).as_rotvec()
        df_pos = C_cur - C0_aux
        df_state = np.hstack([df_rot, df_pos])
        Hff += np.diag(prior_diag)
        gf += prior_diag * df_state

        g_total = gf.ravel() + (H_seq @ df_state.ravel())
        Hi = np.linalg.inv(Hpp + 1e-3 * np.eye(3))
        b_arr = np.concatenate(blocks)
        r_arr = np.concatenate(rows_ef)
        c_arr = np.concatenate(cols_ef)
        order = np.argsort(r_arr, kind='stable')
        start = np.r_[0, np.cumsum(np.bincount(r_arr, minlength=n_aux))]
        Ef = sp.bsr_matrix((b_arr[order], c_arr[order], start), shape=(6 * n_aux, 3 * n_points)).tocsc()
        inv_sp = sp.bsr_matrix((Hi, np.arange(n_points), np.arange(n_points + 1)),
                               shape=(3 * n_points, 3 * n_points)).tocsc()
        Hff_sp = sp.bsr_matrix((Hff, np.arange(n_aux), np.arange(n_aux + 1)),
                               shape=(6 * n_aux, 6 * n_aux)).tocsc()
        EfC = Ef @ inv_sp
        S_mat = (Hff_sp + H_seq - (EfC @ Ef.T)).tocsc()
        diag_s = np.maximum(np.abs(S_mat.diagonal()), 1e-3)
        S_reg = S_mat + sp.diags(1e-4 * diag_s, format='csc')
        rhs = g_total - (EfC @ gp.ravel())
        step_x = -spsolve(S_reg, rhs)
        if not np.all(np.isfinite(step_x)):
            break

        step_f = step_x.reshape(n_aux, 6)
        max_pos_step = float(np.linalg.norm(step_f[:, 3:], axis=1).max())
        max_rot_step = float(np.linalg.norm(step_f[:, :3], axis=1).max())
        damp_scale = min(1.0, 0.25 / max(max_pos_step, 1e-9), 0.15 / max(max_rot_step, 1e-9))
        step_f = step_f * damp_scale
        step_x = step_f.ravel()

        R_cur = np.einsum('nij,njk->nik', _exp(step_f[:, :3]), R_cur)
        C_cur = C_cur + step_f[:, 3:]
        dp = -_apply(Hi, gp + (Ef.T @ step_x).reshape(n_points, 3))
        dp[np.linalg.norm(dp, axis=1) > 1.0] = np.nan
        X = X + dp

        e_cur = eval_aux(a, R_cur, C_cur, X)
        a = a[np.isfinite(e_cur) & (e_cur < limit * aux_px_scale)]
        a = a[np.bincount(op_aux[a], minlength=n_points)[op_aux[a]] >= 2]
        if len(a) < 50:
            break
        if has_fix and len(a_fix) > 0 and it >= 1:
            Xc_f = np.einsum('nij,nj->ni', R_fix[oi_fix_all[a_fix]], X[op_fix_all[a_fix]] - C_fix[oi_fix_all[a_fix]])
            with np.errstate(invalid='ignore'):
                px_f = project_thin_prism(Xc_f, K_fix[oi_fix_all[a_fix]])
            ef = np.linalg.norm(px_f - xy_fix_all[a_fix], axis=1)
            fix_gate = max(6.0, limit) * unit_fix
            a_fix = a_fix[np.isfinite(ef) & (ef < fix_gate)]

    shift = np.linalg.norm(C_cur - C0_aux, axis=1)
    turn_deg = np.degrees(np.linalg.norm(Rot.from_matrix(np.einsum('nij,nkj->nik', R_cur, R0_aux)).as_rotvec(), axis=1))
    outlier = (shift > AUX_MAX_SHIFT_M) | (turn_deg > AUX_MAX_TURN_DEG)
    reverted = 0
    if outlier.any() and float(outlier.mean()) <= 0.15:
        R_cur[outlier] = R0_aux[outlier]
        C_cur[outlier] = C0_aux[outlier]
        reverted = int(outlier.sum())
    shift = np.linalg.norm(C_cur - C0_aux, axis=1)

    X_test_after = triangulate_subset(test_sel, R_cur, C_cur)
    e_test_after = eval_aux(test_sel, R_cur, C_cur, X_test_after)
    both = np.isfinite(e_test_before) & np.isfinite(e_test_after)
    old_px = float(np.median(e_test_before[both])) if both.any() else float(before_px)
    new_px = float(np.median(e_test_after[both])) if both.any() else float('nan')
    lidar_med_after, lidar_p90_after = measure_lidar_gap(X_test_after, test_sel)

    improved_lidar = (
        lidar_med_before is not None and lidar_med_after is not None
        and (lidar_med_after < lidar_med_before * 0.95 or (lidar_med_after <= 1.5 and new_px <= old_px))
    )
    improved_px = np.isfinite(new_px) and (new_px <= max(3.0, 1.8 * old_px))
    sane = np.isfinite(new_px) and (float(np.median(shift)) <= 0.25) and (reverted > 0 or not outlier.any())
    accepted = bool(sane and improved_px and (improved_lidar or (lidar_med_before is None and new_px < 0.97 * old_px)))

    report = {
        'status': 'accepted' if accepted else 'rejected',
        'photos': n_aux,
        'observations': int(len(a)),
        'fixed_anchor_obs': int(len(a_fix)),
        'held_out_px_before': round(old_px, 3) if np.isfinite(old_px) else None,
        'held_out_px': round(new_px, 3) if np.isfinite(new_px) else None,
        'lidar_cm_before': lidar_med_before,
        'lidar_cm_after': lidar_med_after,
        'lidar_p90_cm_before': lidar_p90_before,
        'lidar_p90_cm_after': lidar_p90_after,
        'frame_shift_cm': {
            'median': round(float(np.median(shift)) * 100.0, 2),
            'max': round(float(shift.max()) * 100.0, 2),
            'reverted_frames': reverted,
        },
    }
    if not accepted:
        report['reason'] = (
            f'held-out {old_px:.2f} -> {new_px:.2f} px; '
            f'LiDAR {lidar_med_before} -> {lidar_med_after} cm'
        )
        log(f"[*] Auxiliary alignment rejected ({report['reason']})")
        return list(images), report

    new_images = list(images)
    for j, img_idx in enumerate(aux_indices):
        name, cid, _, _ = images[img_idx]
        new_images[img_idx] = (name, cid, R_cur[j], C_cur[j])
    log(f"[+] Auxiliary alignment accepted: {n_aux} photos adjusted "
        f"(median shift {report['frame_shift_cm']['median']:.2f} cm, max {report['frame_shift_cm']['max']:.2f} cm, "
        f"LiDAR median {lidar_med_before} -> {lidar_med_after} cm, p90 {lidar_p90_before} -> {lidar_p90_after} cm, "
        f"held-out {old_px:.2f} -> {new_px:.2f} px)"
        + (f' [{reverted} frame(s) reverted]' if reverted else ''))
    return new_images, report
