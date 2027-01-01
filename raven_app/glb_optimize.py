"""Optimize glTF Binary (.glb) meshes for web and desktop sharing.

Applies lossless-resolution WebP texture re-encoding (``EXT_texture_webp``) and
Draco triangle-mesh compression (``KHR_draco_mesh_compression``) via ``DracoPy``
without altering scene hierarchy, transforms, or ``KHR_materials_unlit`` flags.
"""
from __future__ import annotations

import base64
import io
import json
import os
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

_COMPONENT_DTYPES = {
    5120: np.dtype('<i1'),
    5121: np.dtype('<u1'),
    5122: np.dtype('<i2'),
    5123: np.dtype('<u2'),
    5125: np.dtype('<u4'),
    5126: np.dtype('<f4'),
}
_TYPE_COUNTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
_DRACO_ATTR_TYPES = {0: 'POSITION', 1: 'NORMAL', 3: 'TEXCOORD_0'}


def has_draco() -> bool:
    """Return True when ``DracoPy`` is available to encode triangle meshes."""
    try:
        import DracoPy  # noqa: F401
        return callable(getattr(DracoPy, 'encode', None))
    except Exception:
        return False


def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b'glTF':
        raise ValueError(f'{path} is not a valid glTF 2.0 binary (.glb)')
    version, total_len = struct.unpack_from('<II', data, 4)
    if version != 2 or total_len > len(data):
        raise ValueError(f'{path} has unsupported glTF version {version}')
    json_len, json_tag = struct.unpack_from('<I4s', data, 12)
    if json_tag != b'JSON':
        raise ValueError(f'{path} is missing a JSON chunk')
    scene = json.loads(data[20:20 + json_len].decode('utf-8'))
    bin_off = 20 + json_len
    bin_bytes = b''
    if bin_off + 8 <= len(data):
        bin_len, bin_tag = struct.unpack_from('<I4s', data, bin_off)
        if bin_tag == b'BIN\x00':
            bin_bytes = data[bin_off + 8:bin_off + 8 + bin_len]
    return scene, bin_bytes


def _write_glb_atomic(path: Path, scene: dict, bin_bytes: bytes) -> None:
    padded_bin = bin_bytes + b'\x00' * (-len(bin_bytes) % 4)
    scene['buffers'] = [{'byteLength': len(padded_bin)}] if padded_bin else []

    head = json.dumps(scene, separators=(',', ':')).encode('utf-8')
    head += b' ' * (-len(head) % 4)

    has_bin = bool(padded_bin)
    total_len = 12 + 8 + len(head) + (8 + len(padded_bin) if has_bin else 0)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.glb_opt_', suffix='.glb', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, total_len))
            f.write(struct.pack('<I4s', len(head), b'JSON'))
            f.write(head)
            if has_bin:
                f.write(struct.pack('<I4s', len(padded_bin), b'BIN\x00'))
                f.write(padded_bin)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _load_buffers(scene: dict, glb_path: Path, bin_bytes: bytes) -> dict[int, bytes]:
    buffers: dict[int, bytes] = {}
    for idx, buf in enumerate(scene.get('buffers') or []):
        uri = buf.get('uri')
        if not uri:
            buffers[idx] = bin_bytes if idx == 0 else b''
        elif uri.startswith('data:'):
            _, payload = uri.split(',', 1)
            buffers[idx] = base64.b64decode(payload)
        else:
            buffers[idx] = (glb_path.parent / uri).read_bytes()
    if 0 not in buffers and bin_bytes:
        buffers[0] = bin_bytes
    return buffers


def _read_accessor(scene: dict, buffers: dict[int, bytes], accessor_idx: int) -> np.ndarray:
    acc = scene['accessors'][accessor_idx]
    bv = scene['bufferViews'][acc['bufferView']]
    buf_bytes = buffers[int(bv.get('buffer', 0))]
    dtype = _COMPONENT_DTYPES[acc['componentType']]
    n_comp = _TYPE_COUNTS[acc['type']]
    count = int(acc['count'])
    offset = int(bv.get('byteOffset', 0)) + int(acc.get('byteOffset', 0))
    elem_bytes = dtype.itemsize * n_comp
    stride = int(bv.get('byteStride') or elem_bytes)
    if stride == elem_bytes:
        arr = np.frombuffer(buf_bytes, dtype=dtype, count=count * n_comp, offset=offset)
        arr = arr.reshape(count, n_comp)
    else:
        raw = memoryview(buf_bytes)[offset:offset + stride * count]
        arr = np.ndarray(shape=(count, n_comp), dtype=dtype, buffer=raw, strides=(stride, dtype.itemsize))
    return arr[:, 0] if n_comp == 1 else np.array(arr, copy=True)


def _encode_webp_textures(
    scene: dict,
    bv_blobs: dict[int, bytes],
    *,
    texture_quality: int,
    max_texture_size: int | None,
) -> tuple[bool, int]:
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    images = scene.get('images') or []
    textures = scene.get('textures') or []
    converted_images: set[int] = set()

    jobs = [
        (img_idx, image['bufferView'], bv_blobs[image['bufferView']])
        for img_idx, image in enumerate(images)
        if image.get('bufferView') is not None and image.get('bufferView') in bv_blobs
    ]

    def encode_one(job):
        img_idx, bv_idx, raw = job
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            resized = False
            if max_texture_size and max(w, h) > max_texture_size:
                scale = max_texture_size / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                im = im.resize(new_size, Image.Resampling.LANCZOS)
                resized = True
            if im.mode not in ('RGB', 'RGBA'):
                im = im.convert('RGBA' if 'A' in im.getbands() else 'RGB')
            out_buf = io.BytesIO()
            im.save(out_buf, format='WEBP', quality=int(texture_quality), method=2)
            webp_bytes = out_buf.getvalue()
        return img_idx, bv_idx, raw, webp_bytes, resized

    if len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1, len(jobs))) as pool:
            results = list(pool.map(encode_one, jobs))
    else:
        results = [encode_one(job) for job in jobs]

    for img_idx, bv_idx, raw, webp_bytes, resized in results:
        if resized or len(webp_bytes) < len(raw):
            bv_blobs[bv_idx] = webp_bytes
            images[img_idx]['mimeType'] = 'image/webp'
            converted_images.add(img_idx)

    if converted_images:
        for tex in textures:
            src = tex.get('source')
            if src is None:
                ext_webp = (tex.get('extensions') or {}).get('EXT_texture_webp')
                src = ext_webp.get('source') if isinstance(ext_webp, dict) else None
            if src in converted_images:
                tex.pop('source', None)
                tex.setdefault('extensions', {})['EXT_texture_webp'] = {'source': src}
        used = scene.setdefault('extensionsUsed', [])
        req = scene.setdefault('extensionsRequired', [])
        if 'EXT_texture_webp' not in used:
            used.append('EXT_texture_webp')
        if 'EXT_texture_webp' not in req:
            req.append('EXT_texture_webp')

    return bool(converted_images), len(converted_images)


def _encode_draco_primitives(
    scene: dict,
    buffers: dict[int, bytes],
    bv_blobs: dict[int, bytes],
    *,
    quantization_bits: int,
    tex_coord_quantization_bits: int,
    normal_quantization_bits: int,
    compression_level: int,
) -> int:
    from concurrent.futures import ThreadPoolExecutor
    import DracoPy

    jobs = []
    for mesh in scene.get('meshes') or []:
        for prim in mesh.get('primitives') or []:
            if prim.get('mode', 4) != 4:
                continue
            if 'KHR_draco_mesh_compression' in (prim.get('extensions') or {}):
                continue
            attrs = prim.get('attributes') or {}
            if 'POSITION' not in attrs or 'indices' not in prim:
                continue

            pos_idx = attrs['POSITION']
            idx_idx = prim['indices']
            pts = np.asarray(_read_accessor(scene, buffers, pos_idx), dtype=np.float32)
            indices = np.asarray(_read_accessor(scene, buffers, idx_idx), dtype=np.uint32)
            if len(pts) == 0 or len(indices) < 3 or len(indices) % 3 != 0:
                continue
            faces = indices.reshape(-1, 3)

            uv = None
            uv_idx = attrs.get('TEXCOORD_0')
            if uv_idx is not None:
                uv = np.asarray(_read_accessor(scene, buffers, uv_idx), dtype=np.float64)

            normals = None
            norm_idx = attrs.get('NORMAL')
            if norm_idx is not None:
                normals = np.asarray(_read_accessor(scene, buffers, norm_idx), dtype=np.float64)

            jobs.append((prim, attrs, idx_idx, pts, faces, uv, normals))

    def encode_one(job):
        prim, attrs, idx_idx, pts, faces, uv, normals = job
        blob = DracoPy.encode(
            pts,
            faces=faces,
            quantization_bits=int(quantization_bits),
            compression_level=int(compression_level),
            tex_coord=uv,
            normals=normals,
            tex_coord_quantization_bits=int(tex_coord_quantization_bits) if uv is not None else None,
            normal_quantization_bits=int(normal_quantization_bits) if normals is not None else None,
        )
        dec = DracoPy.decode(blob)
        attr_map: dict[str, int] = {}
        for a in getattr(dec, 'attributes', ()):
            name = _DRACO_ATTR_TYPES.get(a.get('attribute_type'))
            if name in attrs:
                attr_map[name] = int(a['unique_id'])
        if 'POSITION' not in attr_map:
            return None
        return prim, attrs, idx_idx, blob, attr_map, int(len(dec.points)), int(len(dec.faces) * 3)

    if len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1, len(jobs))) as pool:
            results = list(pool.map(encode_one, jobs))
    else:
        results = [encode_one(job) for job in jobs]

    encoded_count = 0
    for result in results:
        if result is None:
            continue
        prim, attrs, idx_idx, blob, attr_map, dec_verts, dec_indices = result
        bv_idx = len(scene.setdefault('bufferViews', []))
        scene['bufferViews'].append({'buffer': 0, 'byteOffset': 0, 'byteLength': len(blob)})
        bv_blobs[bv_idx] = blob

        scene['accessors'][idx_idx].pop('bufferView', None)
        scene['accessors'][idx_idx].pop('byteOffset', None)
        scene['accessors'][idx_idx]['count'] = dec_indices

        for gltf_attr in attr_map:
            acc = scene['accessors'][attrs[gltf_attr]]
            acc.pop('bufferView', None)
            acc.pop('byteOffset', None)
            acc['count'] = dec_verts

        prim.setdefault('extensions', {})['KHR_draco_mesh_compression'] = {
            'bufferView': bv_idx,
            'attributes': attr_map,
        }
        encoded_count += 1

    if encoded_count:
        used = scene.setdefault('extensionsUsed', [])
        req = scene.setdefault('extensionsRequired', [])
        if 'KHR_draco_mesh_compression' not in used:
            used.append('KHR_draco_mesh_compression')
        if 'KHR_draco_mesh_compression' not in req:
            req.append('KHR_draco_mesh_compression')

    return encoded_count


def _compact_buffer_views(scene: dict, bv_blobs: dict[int, bytes]) -> bytes:
    """Drop orphaned bufferViews and pack remaining blobs 4-byte aligned."""
    live: set[int] = set()
    for acc in scene.get('accessors') or []:
        if 'bufferView' in acc:
            live.add(int(acc['bufferView']))
    for img in scene.get('images') or []:
        if 'bufferView' in img:
            live.add(int(img['bufferView']))
    for mesh in scene.get('meshes') or []:
        for prim in mesh.get('primitives') or []:
            draco = (prim.get('extensions') or {}).get('KHR_draco_mesh_compression')
            if isinstance(draco, dict) and 'bufferView' in draco:
                live.add(int(draco['bufferView']))

    old_bvs = scene.get('bufferViews') or []
    remap: dict[int, int] = {}
    new_bvs: list[dict] = []
    out_bin = bytearray()

    for old_idx in sorted(live):
        if old_idx not in bv_blobs:
            continue
        blob = bv_blobs[old_idx]
        pad = (-len(out_bin)) % 4
        if pad:
            out_bin.extend(b'\x00' * pad)
        bv_entry = dict(old_bvs[old_idx])
        bv_entry['buffer'] = 0
        bv_entry['byteOffset'] = len(out_bin)
        bv_entry['byteLength'] = len(blob)
        out_bin.extend(blob)
        remap[old_idx] = len(new_bvs)
        new_bvs.append(bv_entry)

    for acc in scene.get('accessors') or []:
        if 'bufferView' in acc:
            acc['bufferView'] = remap[acc['bufferView']]
    for img in scene.get('images') or []:
        if 'bufferView' in img:
            img['bufferView'] = remap[img['bufferView']]
    for mesh in scene.get('meshes') or []:
        for prim in mesh.get('primitives') or []:
            draco = (prim.get('extensions') or {}).get('KHR_draco_mesh_compression')
            if isinstance(draco, dict) and 'bufferView' in draco:
                draco['bufferView'] = remap[draco['bufferView']]

    scene['bufferViews'] = new_bvs
    return bytes(out_bin)


def optimize_glb(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    *,
    texture_quality: int = 92,
    max_texture_size: int | None = None,
    draco: bool = True,
    quantization_bits: int = 14,
    tex_coord_quantization_bits: int = 12,
    normal_quantization_bits: int = 10,
    compression_level: int = 7,
    log=print,
) -> dict:
    """Optimize a GLB file with Draco geometry compression and WebP textures.

    Preserves full texture pixel dimensions unless ``max_texture_size`` is set.
    """
    src = Path(src_path)
    dst = Path(dst_path) if dst_path is not None else src
    t0 = time.time()
    input_bytes = src.stat().st_size

    scene, bin_bytes = _read_glb(src)
    buffers = _load_buffers(scene, src, bin_bytes)
    bv_blobs: dict[int, bytes] = {}
    for idx, bv in enumerate(scene.get('bufferViews') or []):
        buf_bytes = buffers[int(bv.get('buffer', 0))]
        off = int(bv.get('byteOffset', 0))
        length = int(bv.get('byteLength', 0))
        bv_blobs[idx] = buf_bytes[off:off + length]

    webp_used, images_converted = _encode_webp_textures(
        scene,
        bv_blobs,
        texture_quality=texture_quality,
        max_texture_size=max_texture_size,
    )

    draco_prims = 0
    geometry_codec = 'none'
    if draco:
        if not has_draco():
            log('[!] DracoPy is not installed; skipping Draco geometry compression')
        else:
            draco_prims = _encode_draco_primitives(
                scene,
                buffers,
                bv_blobs,
                quantization_bits=quantization_bits,
                tex_coord_quantization_bits=tex_coord_quantization_bits,
                normal_quantization_bits=normal_quantization_bits,
                compression_level=compression_level,
            )
            if draco_prims:
                geometry_codec = 'draco'

    packed_bin = _compact_buffer_views(scene, bv_blobs)
    _write_glb_atomic(dst, scene, packed_bin)

    output_bytes = dst.stat().st_size
    elapsed = round(time.time() - t0, 2)
    ratio = round(output_bytes / input_bytes, 4) if input_bytes else 1.0
    stats = {
        'input_bytes': int(input_bytes),
        'output_bytes': int(output_bytes),
        'ratio': ratio,
        'geometry_codec': geometry_codec,
        'draco_primitives': int(draco_prims),
        'texture_codec': 'webp' if webp_used else 'unchanged',
        'images_converted': int(images_converted),
        'texture_quality': int(texture_quality),
        'max_texture_size': int(max_texture_size) if max_texture_size else None,
        'seconds': elapsed,
    }
    log(
        f"[+] Optimized GLB: {input_bytes / (1024 * 1024):.1f} MB -> "
        f"{output_bytes / (1024 * 1024):.1f} MB ({ratio * 100:.1f}%, "
        f"geometry={geometry_codec}, textures={stats['texture_codec']} q={texture_quality}) in {elapsed:.1f}s"
    )
    return stats
