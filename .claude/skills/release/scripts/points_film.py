"""python points_film.py <cloud.ply> <path.npz> <out dir> [--stride n] [--size px] [--step n] [--ss n] [--radius m]

Z-buffered point render with torch (CUDA), 1920x1080. The PLY must be binary, x y z float32 + r g b uint8 per vertex,
at most 134 million points after --stride."""
import argparse, os, numpy as np, torch, cv2
ap = argparse.ArgumentParser()
ap.add_argument('ply'); ap.add_argument('path'); ap.add_argument('out')
ap.add_argument('--stride', type=int, default=1); ap.add_argument('--size', type=float, default=2.0)
ap.add_argument('--step', type=int, default=1); ap.add_argument('--ss', type=int, default=2)
ap.add_argument('--radius', type=float, default=0.0, help='point radius in metres, 0 = fixed size')
a = ap.parse_args()
with open(a.ply, 'rb') as f:
    n = 0
    while True:
        l = f.readline()
        if l.startswith(b'element vertex'): n = int(l.split()[-1])
        if l.startswith(b'end_header'): break
        if not l: raise SystemExit('not a PLY file')
    d = np.fromfile(f, dtype=[('p', '<f4', 3), ('c', 'u1', 3)], count=n)[::a.stride]
assert len(d) <= 1 << 27, 'too many points: raise --stride'
dev = 'cuda'
P = torch.from_numpy(np.ascontiguousarray(d['p'])).to(dev); C = torch.from_numpy(np.ascontiguousarray(d['c'])).to(dev)
print(len(P), 'points', flush=True)
z = np.load(a.path); W, H = 1920 * a.ss, 1080 * a.ss
fl = (W / 2) / np.tan(np.radians(float(z['hfov'])) / 2)
os.makedirs(a.out, exist_ok=True)
BG = torch.tensor([13, 17, 23], dtype=torch.uint8, device=dev)  # RGB of the film background
BIG = torch.iinfo(torch.int64).max
for i in range(0, len(z['eye']), a.step):
    e, t = z['eye'][i], z['target'][i]
    fw = (t - e) / np.linalg.norm(t - e); r = np.cross(fw, [0, 0, 1]); r /= np.linalg.norm(r); dn = np.cross(fw, r)
    R = torch.tensor(np.stack([r, dn, fw]), dtype=torch.float32, device=dev)
    buf = torch.full((H * W,), BIG, dtype=torch.int64, device=dev)
    for s in range(0, len(P), 6_000_000):
        X = (P[s:s + 6_000_000] - torch.tensor(e, dtype=torch.float32, device=dev)) @ R.T
        k = torch.arange(s, s + len(X), device=dev)
        m = X[:, 2] > 0.25; X, k = X[m], k[m]
        u = X[:, 0] / X[:, 2] * fl + W / 2; v = X[:, 1] / X[:, 2] * fl + H / 2
        m = (u > -8) & (u < W + 8) & (v > -8) & (v < H + 8); u, v, w, k = u[m], v[m], X[m, 2], k[m]
        # closest point wins: depth in 0.1 mm in the high bits, point index in the low 27
        key = ((w * 1e4).long() << 27) | k
        rad = (a.radius * fl / w).clamp(0.5 * a.ss, 5 * a.ss) if a.radius else torch.full_like(w, a.size * a.ss / 2)
        rm = int(torch.ceil(rad.max()).item()) if len(rad) else 0
        for dy in range(-rm, rm + 1):
            for dx in range(-rm, rm + 1):
                q = dx * dx + dy * dy <= rad * rad
                if not q.any(): continue
                x = (u[q] + dx).long(); y = (v[q] + dy).long(); kk = key[q]
                o = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                buf.scatter_reduce_(0, y[o] * W + x[o], kk[o], 'amin')
    img = BG.repeat(H * W, 1); hit = buf != BIG
    img[hit] = C[buf[hit] & ((1 << 27) - 1)]
    img = img.view(H, W, 3).permute(2, 0, 1)[None].float()
    if a.ss > 1: img = torch.nn.functional.avg_pool2d(img, a.ss)
    im = img[0].permute(1, 2, 0).round().byte().cpu().numpy()[..., ::-1]
    cv2.imwrite(f'{a.out}/{i:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if i % 30 == 0: print(i, flush=True)
