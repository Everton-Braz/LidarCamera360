"""python camera_path.py <keys.json> <out dir>

Camera paths for the footage, 30 fps, in the capture's frame (z up, metres). keys.json:
  {"hfov": 72, "paths": {"a": [[0.0, [ex, ey, ez], [tx, ty, tz]], [3.0, [...], [...]], ...]}}
Each key is time (s), eye, target. Writes <out dir>/path_<name>.npz (eye, target, hfov).
keys.json holds positions from a real capture: keep it in promo/, never in the repository."""
import json
import sys
from pathlib import Path

import numpy as np


def curve(vals, t, T):
    """Catmull-Rom through the keys at their real times (C1)."""
    vals, T = np.asarray(vals, float), np.asarray(T, float)
    m = np.zeros_like(vals)
    m[1:-1] = (vals[2:] - vals[:-2]) / (T[2:] - T[:-2])[:, None]
    i = np.clip(np.searchsorted(T, t, side='right') - 1, 0, len(T) - 2)
    h = (T[i + 1] - T[i])[:, None]
    s = (t - T[i])[:, None] / h
    return ((2 * s**3 - 3 * s**2 + 1) * vals[i] + (s**3 - 2 * s**2 + s) * h * m[i]
            + (-2 * s**3 + 3 * s**2) * vals[i + 1] + (s**3 - s**2) * h * m[i + 1])


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, keys in cfg['paths'].items():
        T = [k[0] for k in keys]
        t = np.arange(round(T[-1] * 30) + 1) / 30
        np.savez(out / f'path_{name}.npz', eye=curve([k[1] for k in keys], t, T),
                 target=curve([k[2] for k in keys], t, T), hfov=np.float64(cfg.get('hfov', 72)))
        print(name, len(t), 'frames')
