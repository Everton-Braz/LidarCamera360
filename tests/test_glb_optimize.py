import io
import json
import struct

import DracoPy
import numpy as np
from PIL import Image

from raven_app import glb_optimize as go
from raven_app import openmvs_mesh as om


def _make_sample_glb(path, *, size=256):
    # Create a noisy high-frequency texture so JPEG is noticeably larger than WebP and geometry is non-trivial.
    rng = np.random.default_rng(42)
    tex_arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    jpg_buf = io.BytesIO()
    Image.fromarray(tex_arr).save(jpg_buf, format='JPEG', quality=95)
    jpg_bytes = jpg_buf.getvalue()

    grid = np.linspace(-2.0, 2.0, 40, dtype=np.float32)
    gx, gy = np.meshgrid(grid, grid)
    gz = np.sin(gx) * np.cos(gy)
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype('<f4')
    uv = np.column_stack([(gx.ravel() + 2.0) / 4.0, (gy.ravel() + 2.0) / 4.0]).astype('<f4')
    faces = []
    n = 40
    for r in range(n - 1):
        for c in range(n - 1):
            i = r * n + c
            faces.append([i, i + 1, i + n])
            faces.append([i + 1, i + n + 1, i + n])
    idx = np.asarray(faces, dtype='<u4').ravel()

    pts_b = pts.tobytes()
    uv_b = uv.tobytes()
    idx_b = idx.tobytes()
    pad0 = b'\x00' * (-len(jpg_bytes) % 4)
    bin_data = pts_b + uv_b + idx_b + jpg_bytes + pad0

    scene = {
        'asset': {'version': '2.0'},
        'extensionsUsed': ['KHR_materials_unlit'],
        'buffers': [{'byteLength': len(bin_data)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': len(pts_b), 'target': 34962},
            {'buffer': 0, 'byteOffset': len(pts_b), 'byteLength': len(uv_b), 'target': 34962},
            {'buffer': 0, 'byteOffset': len(pts_b) + len(uv_b), 'byteLength': len(idx_b), 'target': 34963},
            {'buffer': 0, 'byteOffset': len(pts_b) + len(uv_b) + len(idx_b), 'byteLength': len(jpg_bytes)},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': len(pts), 'type': 'VEC3',
             'min': pts.min(0).tolist(), 'max': pts.max(0).tolist()},
            {'bufferView': 1, 'componentType': 5126, 'count': len(uv), 'type': 'VEC2'},
            {'bufferView': 2, 'componentType': 5125, 'count': len(idx), 'type': 'SCALAR'},
        ],
        'images': [{'bufferView': 3, 'mimeType': 'image/jpeg'}],
        'textures': [{'source': 0}],
        'materials': [{'doubleSided': True, 'extensions': {'KHR_materials_unlit': {}},
                       'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0}}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'TEXCOORD_0': 1}, 'indices': 2, 'mode': 4, 'material': 0}]}],
        'nodes': [{'mesh': 0, 'matrix': [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]}],
        'scenes': [{'nodes': [0]}],
        'scene': 0,
    }
    head = json.dumps(scene, separators=(',', ':')).encode('utf-8')
    head += b' ' * (-len(head) % 4)
    path.write_bytes(
        struct.pack('<4sII', b'glTF', 2, 28 + len(head) + len(bin_data))
        + struct.pack('<I4s', len(head), b'JSON') + head
        + struct.pack('<I4s', len(bin_data), b'BIN\x00') + bin_data
    )
    return pts, uv, idx


def test_optimize_glb_round_trip(tmp_path):
    src = tmp_path / 'in.glb'
    dst = tmp_path / 'out.glb'
    pts, _, _ = _make_sample_glb(src)

    stats = go.optimize_glb(src, dst, texture_quality=92, log=lambda *_: None)
    assert stats['geometry_codec'] == 'draco'
    assert stats['draco_primitives'] == 1
    assert stats['output_bytes'] < stats['input_bytes']

    scene, bin_bytes = go._read_glb(dst)
    assert 'KHR_draco_mesh_compression' in scene['extensionsRequired']
    assert 'KHR_materials_unlit' in scene['extensionsUsed']
    assert scene['nodes'][0]['matrix'] == [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]

    prim = scene['meshes'][0]['primitives'][0]
    draco_ext = prim['extensions']['KHR_draco_mesh_compression']
    bv = scene['bufferViews'][draco_ext['bufferView']]
    assert 'target' not in bv
    dec = DracoPy.decode(bin_bytes[bv['byteOffset']:bv['byteOffset'] + bv['byteLength']])
    dec_pts = np.asarray(dec.points, dtype=np.float32)
    assert dec_pts.shape == pts.shape
    np.testing.assert_allclose(dec_pts.min(0), pts.min(0), atol=1e-3)
    np.testing.assert_allclose(dec_pts.max(0), pts.max(0), atol=1e-3)
    assert np.asarray(dec.tex_coord).shape == (len(pts), 2)

    img_meta = scene['images'][0]
    if img_meta['mimeType'] == 'image/webp':
        assert 'EXT_texture_webp' in scene['extensionsRequired']
        assert 'source' not in scene['textures'][0]
        assert scene['textures'][0]['extensions']['EXT_texture_webp']['source'] == 0
        img_bv = scene['bufferViews'][img_meta['bufferView']]
        with Image.open(io.BytesIO(bin_bytes[img_bv['byteOffset']:img_bv['byteOffset'] + img_bv['byteLength']])) as im:
            assert im.size == (256, 256)


def test_build_mesh_optimize_glb_nonfatal_on_error(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    out = tmp_path / 'out'
    work.mkdir()
    out.mkdir()
    bin_dir = tmp_path / 'openmvs'
    bin_dir.mkdir()
    for name in ('DensifyPointCloud', 'ReconstructMesh', 'TextureMesh'):
        (bin_dir / f'{name}.exe').write_bytes(b'OpenMVS Fisheye')

    monkeypatch.setattr(om, 'check_programs', lambda b, fmt='glb': (bin_dir / 'ReconstructMesh.exe', bin_dir / 'TextureMesh.exe'))
    monkeypatch.setattr(om, 'MIN_PART', 1)
    monkeypatch.setattr(om, 'MAX_EDGE_M', 10.0)
    monkeypatch.setattr(om.od, 'write_mvs', lambda *a, **kw: 4)
    monkeypatch.setattr(om, 'pack_glb', lambda path: None)

    def fake_step(program, w, args, output, log):
        if program.stem == 'ReconstructMesh':
            verts = np.array([[-1, -1, 2], [1, -1, 2], [1, 1, 2], [-1, 1, 2]], float)
            faces = np.array([[0, 1, 2], [0, 2, 3]])
            om.write_mesh_ply(output, verts, faces)
        else:
            output.write_bytes(b'glb-placeholder')

    monkeypatch.setattr(om, 'run_step', fake_step)
    import raven_app.glb_optimize as glb_opt
    monkeypatch.setattr(glb_opt, 'optimize_glb', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom')))

    images = [('cam0/f0.jpg', 1, np.eye(3), np.zeros(3), (0, 0, 0))]
    report = om.build_mesh(
        bin_dir / 'DensifyPointCloud.exe',
        work,
        out,
        256,
        images,
        np.zeros((4, 3)),
        np.zeros((4, 3), np.uint8),
        np.zeros((4, 2), np.int32),
        fmt='glb',
        optimize_glb=True,
        log=lambda *_: None,
    )
    assert (out / 'mesh_textured.glb').is_file()
    assert report['glb_optimize'] == {'error': 'boom'}


def test_optimize_glb_handles_multi_buffer_data_uri(tmp_path):
    import base64

    src = tmp_path / 'multi.glb'
    dst = tmp_path / 'multi_opt.glb'
    _make_sample_glb(src, size=64)
    scene, bin_bytes = go._read_glb(src)

    # Move the index bufferView (bv 2) into buffer 1 encoded as a base64 data URI, like OpenMVS does.
    idx_bv = scene['bufferViews'][2]
    idx_blob = bin_bytes[idx_bv['byteOffset']:idx_bv['byteOffset'] + idx_bv['byteLength']]
    b64 = base64.b64encode(idx_blob).decode('ascii')
    scene['buffers'].append({'byteLength': len(idx_blob), 'uri': f'data:application/octet-stream;base64,{b64}'})
    idx_bv['buffer'] = 1
    idx_bv['byteOffset'] = 0
    head = json.dumps(scene, separators=(',', ':')).encode('utf-8')
    head += b' ' * (-len(head) % 4)
    padded_bin = bin_bytes + b'\x00' * (-len(bin_bytes) % 4)
    src.write_bytes(
        struct.pack('<4sII', b'glTF', 2, 28 + len(head) + len(padded_bin))
        + struct.pack('<I4s', len(head), b'JSON') + head
        + struct.pack('<I4s', len(padded_bin), b'BIN\x00') + padded_bin
    )

    stats = go.optimize_glb(src, dst, log=lambda *_: None)
    assert stats['geometry_codec'] == 'draco'
    out_scene, _ = go._read_glb(dst)
    assert len(out_scene['buffers']) == 1
    assert 'uri' not in out_scene['buffers'][0]

