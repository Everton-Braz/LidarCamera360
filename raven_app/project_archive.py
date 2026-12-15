"""Single-file `.lc360` project archive container and managed workspace cache.

Like LichtFeld Studio's `.licht` project files, a `.lc360` project file is a single self-contained
ZIP64 archive holding the validated `lc360-project` v1.1 manifest, GUI workspace settings, per-stage
cache fingerprints, canonical deduplicated media (`images/`, `masks/`, `sky_masks/`), core clouds,
active SLAM data, camera poses/calibration, sparse models, dense clouds, and textured meshes.

Native C++ tools (FAST-LIVO2, Spirula, Vulkan colorizer, OpenMVS) operate on real filesystem paths,
so opening a `.lc360` file lazily unpacks it into a managed local cache workspace (reused instantly
when the archive has not changed) and syncs new deliverables back into the single `.lc360` file
atomically on save or run completion.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from raven_app.project_validate import (
    E_JSON,
    E_MISSING_ASSET,
    E_PATH_ESCAPE,
    E_POSES,
    MAX_POSE_FINDINGS,
    PROJECT_FILE,
    Report,
    UnsafePath,
    W_NO_ID,
    _dotted,
    _finding,
    _level1,
    manifest_paths,
    safe_path,
    schema,
)
from raven_app.stage_cache import STAGE_CACHE_FILE, STAGE_CACHE_VERSION

ARCHIVE_EXT = ".lc360"
ARCHIVE_SYNC_MARKER = ".lc360_archive_sync.json"

_UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")

# Already-compressed media/binary formats are stored without re-compression for fast SSD I/O.
# Note: `.ply` clouds compress significantly with Deflate level 1 (~35-55% smaller) and are NOT stored raw.
_STORED_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".glb", ".laz", ".mp4", ".insv",
    ".zip", ".gz", ".zst", ".7z", ".bz2", ".xz",
})


def _compression_for(path: Path | str, *, compress_clouds: bool = True) -> tuple[int, int | None]:
    ext = Path(path).suffix.lower()
    if not compress_clouds and ext == ".ply":
        return zipfile.ZIP_STORED, None
    if ext in _STORED_EXTENSIONS:
        return zipfile.ZIP_STORED, None
    return zipfile.ZIP_DEFLATED, 1


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _safe_archive_rel(rel: str) -> str:
    """Validate an archive-internal relative POSIX path (raises UnsafePath on traversal)."""
    if not isinstance(rel, str) or not rel:
        raise UnsafePath(f"{rel!r} is not a path")
    if rel[0] in "/\\" or re.match(r"^[A-Za-z]:", rel):
        raise UnsafePath(f"{rel!r} is absolute")
    if "\\" in rel:
        raise UnsafePath(f"{rel!r} contains a backslash")
    parts = rel.split("/")
    if ".." in parts:
        raise UnsafePath(f"{rel!r} contains ..")
    return rel


def get_workspace_cache_dir() -> Path:
    """Managed local directory where `.lc360` archives are unpacked while open."""
    override = os.environ.get("LC360_WORKSPACE_CACHE", "").strip()
    if override:
        base = Path(override)
    else:
        local_app = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if local_app:
            base = Path(local_app) / "LidarCamera360" / "workspaces"
        else:
            base = Path.home() / ".cache" / "LidarCamera360" / "workspaces"
    base.mkdir(parents=True, exist_ok=True)
    return base


def workspace_dir_for_archive(archive_path: Path | str) -> Path:
    """Deterministic managed workspace directory for a given `.lc360` archive path."""
    resolved = Path(archive_path).resolve()
    key = hashlib.sha1(os.path.normcase(str(resolved)).encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved.stem).strip("._") or "project"
    return get_workspace_cache_dir() / f"{stem}_{key}"


def default_deliverables_dir_for_archive(archive_path: Path | str) -> Path:
    """Default external deliverables folder placed alongside a `.lc360` project file."""
    resolved = Path(archive_path).resolve()
    return resolved.parent / f"{resolved.stem}_deliverables"


def resolve_deliverables_dir(
    archive_path: Path | str,
    explicit_dir: Path | str | None = None,
    *,
    workspace_state: dict | None = None,
    stage_cache: dict | None = None,
) -> Path:
    """Resolve external deliverables directory (explicit -> saved state -> `<stem>_deliverables`)."""
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(explicit_dir).resolve()
    if isinstance(workspace_state, dict):
        saved = str(workspace_state.get("deliverables_dir") or "").strip()
        if saved:
            return Path(saved).resolve()
    if isinstance(stage_cache, dict):
        meta_dir = str(((stage_cache.get("meta") or {}).get("deliverables_dir")) or "").strip()
        if meta_dir:
            return Path(meta_dir).resolve()
    return default_deliverables_dir_for_archive(archive_path)


def _sync_file(src: Path, dst: Path, *, allow_hardlink: bool = False) -> bool:
    """Copy or hardlink `src` to `dst`, skipping when `dst` already matches size and mtime."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if allow_hardlink and os.path.samefile(src, dst):
                return True
        except OSError:
            pass
        try:
            s_st = src.stat()
            d_st = dst.stat()
            if s_st.st_size == d_st.st_size and s_st.st_mtime_ns == d_st.st_mtime_ns:
                return True
        except OSError:
            pass
        try:
            dst.unlink()
        except OSError:
            pass
    if allow_hardlink:
        try:
            os.link(src, dst)
            return True
        except OSError:
            pass
    shutil.copy2(src, dst)
    return True


def _sync_tree(src_dir: Path, dst_dir: Path, *, allow_hardlink: bool = False, exts: set[str] | None = None) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        if exts is not None and item.suffix.lower() not in exts:
            continue
        rel = item.relative_to(src_dir).as_posix()
        if _sync_file(item, dst_dir / rel, allow_hardlink=allow_hardlink):
            copied.append(rel)
    return copied


def _inspect_external_deliverables_dir(ext_dir: Path) -> dict:
    """Inspect external deliverables directory produced alongside a `.lc360` project."""
    empty = {
        "exists": False,
        "has_ply": False,
        "has_pcd": False,
        "has_colmap": False,
        "has_dense": False,
        "has_mesh": False,
        "has_textured_mesh": False,
        "textured_mesh_ext": None,
        "has_optimized_glb": False,
        "has_georef": False,
        "has_gps": False,
        "dense_quality": None,
    }
    if not ext_dir.is_dir():
        return empty

    has_ply = any(
        f.is_file() and f.suffix.lower() == ".ply" and not f.name.startswith("dense_")
        for f in ext_dir.iterdir()
    )
    has_pcd = any(
        f.is_file() and f.suffix.lower() == ".pcd" and not f.name.startswith("dense_")
        for f in ext_dir.iterdir()
    )
    has_colmap = (
        (ext_dir / "colmap_3dgs" / "sparse" / "0" / "images.txt").is_file()
        and (ext_dir / "colmap_3dgs" / "sparse" / "0" / "cameras.txt").is_file()
    )
    dense_dir = ext_dir / "dense"
    has_dense = (dense_dir / "dense_fused.ply").is_file()
    dense_report = {}
    if (dense_dir / "report.json").is_file():
        try:
            data = json.loads((dense_dir / "report.json").read_text(encoding="utf-8"))
            if isinstance(data, dict):
                dense_report = data
        except (OSError, ValueError):
            dense_report = {}

    mesh_dir = ext_dir / "mesh"
    has_mesh = (mesh_dir / "mesh.ply").is_file()
    textured_ext = None
    for ext in ("glb", "obj"):
        if (mesh_dir / f"mesh_textured.{ext}").is_file():
            textured_ext = ext
            break
    mesh_rep = dense_report.get("mesh") if isinstance(dense_report.get("mesh"), dict) else {}
    has_optimized_glb = bool(
        textured_ext == "glb" and (mesh_rep.get("optimized") or mesh_rep.get("glb_optimized"))
    )
    has_georef = (ext_dir / "georeferenced").is_dir() and any((ext_dir / "georeferenced").rglob("*"))
    has_gps = (ext_dir / "gps").is_dir() and any((ext_dir / "gps").rglob("*"))
    return {
        "exists": True,
        "has_ply": has_ply,
        "has_pcd": has_pcd,
        "has_colmap": has_colmap,
        "has_dense": has_dense,
        "has_mesh": has_mesh,
        "has_textured_mesh": textured_ext is not None,
        "textured_mesh_ext": textured_ext,
        "has_optimized_glb": has_optimized_glb,
        "has_georef": has_georef,
        "has_gps": has_gps,
        "dense_quality": dense_report.get("quality"),
    }


def materialize_project_deliverables(
    workspace_dir: Path | str,
    dest_dir: Path | str,
    *,
    export_ply: bool = True,
    export_pcd: bool = False,
    export_colmap: bool = True,
    process_gps: bool = False,
    densify: str = "off",
    dense_mesh: str | None = None,
    log=print,
) -> dict:
    """Write selected final one-way deliverables from `workspace_dir` to external `dest_dir`."""
    from raven_app.project import find_colored_cloud, find_dense_cloud

    root = Path(workspace_dir).resolve()
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[str]] = {}

    cloud = find_colored_cloud(root)
    deliv_dir = root / "deliverables"

    # 1. Final colored point cloud (.PLY / .PCD)
    if export_ply and cloud is not None and cloud.is_file():
        if cloud.suffix.lower() == ".ply":
            if _sync_file(cloud, dest / cloud.name):
                summary["ply"] = [cloud.name]
        else:
            from raven_app.cloud_export import save_cloud
            from raven_app.cloud_io import load_cloud
            ply_out = dest / f"{cloud.stem}.ply"
            save_cloud(load_cloud(cloud), ply_out, formats="ply", overwrite=True)
            summary["ply"] = [ply_out.name]

    if export_pcd:
        pcd_copied: list[str] = []
        if deliv_dir.is_dir():
            for pcd_file in sorted(deliv_dir.glob("*.pcd")):
                if pcd_file.is_file() and _sync_file(pcd_file, dest / pcd_file.name):
                    pcd_copied.append(pcd_file.name)
        if not pcd_copied and cloud is not None and cloud.is_file():
            from raven_app.cloud_export import save_cloud
            from raven_app.cloud_io import load_cloud
            pcd_out = dest / f"{cloud.stem}.pcd"
            save_cloud(load_cloud(cloud), pcd_out, formats="pcd", overwrite=True)
            pcd_copied.append(pcd_out.name)
        if pcd_copied:
            summary["pcd"] = pcd_copied

    # 2. GPS & georeferenced deliverables
    if process_gps or (deliv_dir / "gps").is_dir():
        gps_copied = _sync_tree(deliv_dir / "gps", dest / "gps")
        if gps_copied:
            summary["gps"] = [f"gps/{rel}" for rel in gps_copied]

    if deliv_dir.is_dir():
        geo_copied: list[str] = []
        seen_geo: set[Path] = set()
        for pattern in ("*.laz", "*.las", "*_georef.*"):
            for geo_file in sorted(deliv_dir.glob(pattern)):
                if geo_file.is_file() and geo_file not in seen_geo:
                    seen_geo.add(geo_file)
                    if _sync_file(geo_file, dest / "georeferenced" / geo_file.name):
                        geo_copied.append(f"georeferenced/{geo_file.name}")
        if geo_copied:
            summary["georeferenced"] = geo_copied

    # 3. Metric-scaled 3DGS / COLMAP dataset ready for external trainers (LichtFeld Studio, Postshot, etc.)
    colmap_src = root / "colmap_3dgs"
    if export_colmap and (colmap_src / "sparse" / "0" / "images.txt").is_file():
        colmap_dest = dest / "colmap_3dgs"
        colmap_files: list[str] = []
        for sub_dir, dst_sub in (
            (colmap_src / "sparse" / "0", colmap_dest / "sparse" / "0"),
            (colmap_src / "sparse", colmap_dest / "sparse"),
        ):
            if sub_dir.is_dir():
                for fname in ("cameras.txt", "images.txt", "points3D.txt", "cameras.bin", "images.bin", "points3D.bin"):
                    src_f = sub_dir / fname
                    if src_f.is_file() and _sync_file(src_f, dst_sub / fname):
                        colmap_files.append(f"colmap_3dgs/{dst_sub.relative_to(colmap_dest).as_posix()}/{fname}")

        imgs_src = (colmap_src / "images") if (colmap_src / "images").is_dir() else (root / "images")
        for rel in _sync_tree(imgs_src, colmap_dest / "images", allow_hardlink=True, exts={".jpg", ".jpeg", ".png"}):
            colmap_files.append(f"colmap_3dgs/images/{rel}")

        masks_src = (colmap_src / "masks") if (colmap_src / "masks").is_dir() else (root / "masks")
        if masks_src.is_dir():
            for rel in _sync_tree(masks_src, colmap_dest / "masks", allow_hardlink=True, exts={".png"}):
                colmap_files.append(f"colmap_3dgs/masks/{rel}")

        seed_src = (colmap_src / "points3D.ply") if (colmap_src / "points3D.ply").is_file() else (
            cloud if (cloud is not None and cloud.suffix.lower() == ".ply") else None
        )
        if seed_src is not None and seed_src.is_file():
            for rel_seed in ("points3D.ply", "sparse/0/points3D.ply"):
                if _sync_file(seed_src, colmap_dest / rel_seed, allow_hardlink=True):
                    colmap_files.append(f"colmap_3dgs/{rel_seed}")

        for rep_name in ("colmap_export_report.json", "export_report.json"):
            if (colmap_src / rep_name).is_file() and _sync_file(colmap_src / rep_name, colmap_dest / rep_name):
                colmap_files.append(f"colmap_3dgs/{rep_name}")
                break

        if densify == "roma" and (colmap_src / "densify").is_dir():
            for rel in _sync_tree(colmap_src / "densify", colmap_dest / "densify"):
                colmap_files.append(f"colmap_3dgs/densify/{rel}")

        if colmap_files:
            summary["colmap_3dgs"] = colmap_files

    # 4. OpenMVS dense cloud & final baked mesh deliverables
    dense_src_dir = colmap_src / "dense_openmvs"
    if densify in ("openmvs", "roma") or dense_mesh:
        if dense_src_dir.is_dir():
            dense_files: list[str] = []
            dense_fused = find_dense_cloud(root) or (dense_src_dir / "dense_fused.ply")
            if dense_fused is not None and dense_fused.is_file():
                if _sync_file(dense_fused, dest / "dense" / "dense_fused.ply"):
                    dense_files.append("dense/dense_fused.ply")
            if (dense_src_dir / "report.json").is_file():
                if _sync_file(dense_src_dir / "report.json", dest / "dense" / "report.json"):
                    dense_files.append("dense/report.json")
            if dense_files:
                summary["dense"] = dense_files

            mesh_files: list[str] = []
            if (dense_src_dir / "mesh.ply").is_file() and (dense_mesh == "ply" or dense_mesh is None):
                if _sync_file(dense_src_dir / "mesh.ply", dest / "mesh" / "mesh.ply"):
                    mesh_files.append("mesh/mesh.ply")
            elif (dense_src_dir / "mesh.ply").is_file():
                if _sync_file(dense_src_dir / "mesh.ply", dest / "mesh" / "mesh.ply"):
                    mesh_files.append("mesh/mesh.ply")

            for ext in ("glb", "obj"):
                tm = dense_src_dir / f"mesh_textured.{ext}"
                if tm.is_file():
                    if _sync_file(tm, dest / "mesh" / tm.name):
                        mesh_files.append(f"mesh/{tm.name}")
                    if ext == "obj":
                        for companion in sorted(tm.parent.iterdir()):
                            if (
                                companion.is_file()
                                and companion != tm
                                and companion.stem.startswith(tm.stem)
                                and companion.suffix.lower() in {".mtl", ".png", ".jpg", ".jpeg"}
                            ):
                                if _sync_file(companion, dest / "mesh" / companion.name):
                                    mesh_files.append(f"mesh/{companion.name}")
            if mesh_files:
                summary["mesh"] = mesh_files

    # Record deliverables location inside workspace stage_cache.json
    stage_cache_path = root / STAGE_CACHE_FILE
    try:
        cache_doc = json.loads(stage_cache_path.read_text(encoding="utf-8")) if stage_cache_path.is_file() else {}
        if not isinstance(cache_doc, dict):
            cache_doc = {}
    except (OSError, ValueError):
        cache_doc = {}
    cache_doc.setdefault("version", STAGE_CACHE_VERSION)
    cache_doc.setdefault("stages", {})
    meta = cache_doc.setdefault("meta", {})
    meta["deliverables_dir"] = str(dest)
    meta["exported_deliverables"] = summary
    tmp_cache = stage_cache_path.with_name(f".{stage_cache_path.name}.{os.getpid()}.tmp")
    try:
        tmp_cache.write_text(json.dumps(cache_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_cache, stage_cache_path)
    finally:
        tmp_cache.unlink(missing_ok=True)

    log(f"[+] Deliverables materialized in: {dest}")
    return {"deliverables_dir": str(dest), "files": summary}


def is_lc360_archive(path: Path | str | None) -> bool:
    """True when `path` is a single-file `.lc360` ZIP archive containing project/workspace metadata."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file():
        return False
    try:
        if not zipfile.is_zipfile(p):
            return False
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
            return bool(names & {PROJECT_FILE, "workspace.json", STAGE_CACHE_FILE})
    except (OSError, zipfile.BadZipFile):
        return False


def _read_zip_json(zf: zipfile.ZipFile, member: str) -> dict:
    try:
        data = json.loads(zf.read(member).decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except (KeyError, OSError, ValueError, UnicodeDecodeError):
        return {}


def inspect_lc360_archive(archive_path: Path | str) -> dict:
    """Read manifest, workspace state, stage cache, size stats, and artifact readiness without unpacking."""
    p = Path(archive_path).resolve()
    if not p.is_file() or not zipfile.is_zipfile(p):
        raise ValueError(f"Not a valid .lc360 archive file: {p}")

    with zipfile.ZipFile(p, "r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos if not info.is_dir()]
        name_set = set(names)
        manifest = _read_zip_json(zf, PROJECT_FILE) if PROJECT_FILE in name_set else {}
        workspace_doc = _read_zip_json(zf, "workspace.json") if "workspace.json" in name_set else {}
        stage_cache = _read_zip_json(zf, STAGE_CACHE_FILE) if STAGE_CACHE_FILE in name_set else {}
        dense_report = (
            _read_zip_json(zf, "cloud/dense_report.json")
            if "cloud/dense_report.json" in name_set
            else {}
        )
        total_uncompressed = sum(info.file_size for info in infos)
        total_compressed = sum(info.compress_size for info in infos)

    assets = manifest.get("assets") or {}
    img_exts = (".jpg", ".jpeg", ".png")
    img_count = sum(
        1 for n in names
        if n.startswith("images/") and Path(n).suffix.lower() in img_exts
    )
    mask_count = sum(
        1 for n in names
        if n.startswith("masks/") and n.lower().endswith(".png")
    )
    has_ply = any(
        n.startswith("cloud/") and n.lower().endswith(".ply") and not Path(n).name.startswith("dense_")
        for n in names
    )
    has_pcd = any(
        n.startswith("cloud/") and n.lower().endswith(".pcd") and not Path(n).name.startswith("dense_")
        for n in names
    )
    has_colored_cloud = has_ply or has_pcd or bool(assets.get("cloud") in name_set)
    has_poses = "cameras/poses.json" in name_set
    has_colmap = (
        "cameras/colmap_sparse/images.txt" in name_set
        and "cameras/colmap_sparse/cameras.txt" in name_set
    )
    has_dense = "cloud/dense_fused.ply" in name_set or bool(assets.get("dense_cloud") in name_set)
    has_mesh = "mesh/mesh.ply" in name_set or bool(assets.get("mesh") in name_set)
    textured_ext = None
    for ext in ("glb", "obj"):
        if f"mesh/mesh_textured.{ext}" in name_set:
            textured_ext = ext
            break
    mesh_rep = dense_report.get("mesh") if isinstance(dense_report.get("mesh"), dict) else {}
    stages = stage_cache.get("stages") or {}
    ws_ui = workspace_doc.get("ui_state") if isinstance(workspace_doc.get("ui_state"), dict) else {}
    ext_dir = resolve_deliverables_dir(p, workspace_state=ws_ui, stage_cache=stage_cache)
    ext_info = _inspect_external_deliverables_dir(ext_dir)

    has_optimized_glb = bool(
        mesh_rep.get("optimized")
        or mesh_rep.get("glb_optimized")
        or ((stages.get("mesh_openmvs") or {}).get("meta") or {}).get("optimized")
        or ext_info.get("has_optimized_glb")
    )
    has_traj = "trajectory/trajectory.txt" in name_set or any(
        n.startswith("slam/result/") and n.lower().endswith(".txt") for n in names
    )
    has_slam = (
        ("slam/pcd/all_raw_points.pcd" in name_set and has_traj)
        or (has_traj and has_colored_cloud)
    )
    has_sfm = (
        "sfm_sparse/points3D.bin" in name_set
        or "cameras/colmap_to_lidar_alignment.json" in name_set
        or has_poses
    )
    has_sync = bool(
        (stages.get("sync") or {}).get("status") == "completed"
        or PROJECT_FILE in name_set
        or "cameras/colmap_to_lidar_alignment.json" in name_set
    )
    can_incremental = bool(has_colored_cloud and (has_colmap or (has_poses and img_count >= 2)))
    final_textured_ext = textured_ext or ext_info.get("textured_mesh_ext")

    artifacts = {
        "exists": True,
        "is_archive": True,
        "has_thumbnail": "thumbnail.png" in name_set,
        "has_frames": img_count >= 2,
        "image_count": img_count,
        "has_sync": has_sync,
        "has_slam": has_slam,
        "has_sfm": has_sfm,
        "has_masks": mask_count >= 2,
        "mask_count": mask_count,
        "has_colored_ply": has_ply,
        "has_colored_pcd": bool(has_pcd or ext_info.get("has_pcd")),
        "has_colored_cloud": has_colored_cloud,
        "has_poses": has_poses,
        "has_colmap": has_colmap,
        "has_dense_cloud": has_dense,
        "dense_quality": dense_report.get("quality") or ext_info.get("dense_quality"),
        "has_mesh": bool(has_mesh or ext_info.get("has_mesh")),
        "has_textured_mesh": final_textured_ext is not None,
        "textured_mesh_ext": final_textured_ext,
        "has_optimized_glb": has_optimized_glb,
        "has_trajectory": has_traj,
        "has_gps": any(n.startswith("gps/") for n in names) or bool(ext_info.get("has_gps")),
        "can_run_incremental_deliverables": can_incremental,
        "deliverables_dir": str(ext_dir),
        "deliverables_dir_exists": bool(ext_info.get("exists")),
        "external_deliverables": ext_info,
    }

    return {
        "path": str(p),
        "file_bytes": p.stat().st_size,
        "file_count": len(names),
        "uncompressed_bytes": total_uncompressed,
        "compressed_bytes": total_compressed,
        "manifest": manifest,
        "workspace_state": ws_ui,
        "stage_cache": stage_cache,
        "artifacts": artifacts,
    }


def validate_lc360_archive(archive_path: Path | str, manifest: dict | None = None) -> Report:
    """Validate a single-file `.lc360` ZIP archive against the lc360-project v1 schema & structure."""
    import jsonschema

    p = Path(archive_path)
    try:
        zf = zipfile.ZipFile(p, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        return Report(0, [_finding(E_JSON, PROJECT_FILE, f"cannot open archive: {exc}")])

    with zf:
        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        name_set = set(names)
        if manifest is None:
            if PROJECT_FILE not in name_set:
                return Report(0, [_finding(E_JSON, PROJECT_FILE, "missing inside .lc360 archive")])
            try:
                manifest = json.loads(zf.read(PROJECT_FILE).decode("utf-8"))
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                return Report(0, [_finding(E_JSON, PROJECT_FILE, str(exc))])

        level1 = _level1(manifest)
        if level1:
            return Report(0, level1)

        findings = []
        poses_member: str | None = None
        for where, rel in manifest_paths(manifest):
            try:
                clean_rel = _safe_archive_rel(rel)
            except UnsafePath as exc:
                findings.append(_finding(E_PATH_ESCAPE, where, str(exc)))
                continue
            prefix = clean_rel.rstrip("/") + "/"
            exists = clean_rel in name_set or any(n.startswith(prefix) for n in names)
            if not exists:
                findings.append(_finding(E_MISSING_ASSET, where, rel))
            elif where == "assets.camera_poses" and clean_rel in name_set:
                poses_member = clean_rel

        if poses_member is not None:
            try:
                poses = json.loads(zf.read(poses_member).decode("utf-8"))
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                findings.append(_finding(E_POSES, "assets.camera_poses", f"cannot read: {exc}"))
            else:
                validator = jsonschema.Draft202012Validator(schema("lc360-camera-poses-1.0"))
                errors = sorted(validator.iter_errors(poses), key=lambda e: _dotted(e.absolute_path))
                findings += [
                    _finding(E_POSES, f"assets.camera_poses:{_dotted(e.absolute_path)}", e.message)
                    for e in errors[:MAX_POSE_FINDINGS]
                ]
                if len(errors) > MAX_POSE_FINDINGS:
                    findings.append(
                        _finding(E_POSES, "assets.camera_poses", f"{len(errors) - MAX_POSE_FINDINGS} more not shown")
                    )
                images_rel = (manifest.get("assets") or {}).get("images")
                if images_rel is not None and not errors:
                    try:
                        _safe_archive_rel(images_rel)
                        for im in poses.get("images", []):
                            try:
                                _safe_archive_rel(im["image"])
                            except UnsafePath:
                                findings.append(
                                    _finding(
                                        E_POSES,
                                        "assets.camera_poses:images",
                                        f"{im['image']!r} is not under assets.images",
                                    )
                                )
                                if len(findings) >= MAX_POSE_FINDINGS:
                                    break
                    except UnsafePath:
                        pass

        if "id" not in manifest:
            findings.append(_finding(W_NO_ID, "id"))
        return Report(1 if any(f.is_error for f in findings) else 2, findings)


def create_empty_lc360_archive(dest_archive: Path | str, workspace_state: dict) -> Path:
    """Create a brand-new single-file `.lc360` project archive before the first run."""
    dest = Path(dest_archive).resolve()
    if dest.suffix.lower() != ARCHIVE_EXT:
        dest = dest.with_suffix(ARCHIVE_EXT)
    dest.parent.mkdir(parents=True, exist_ok=True)

    ws_payload = {
        "schema": "lc360-workspace",
        "version": "1.0",
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ui_state": dict(workspace_state or {}),
    }
    cache_payload = {
        "version": STAGE_CACHE_VERSION,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stages": {},
    }

    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
            zf.writestr("workspace.json", json.dumps(ws_payload, indent=2, ensure_ascii=False))
            zf.writestr(STAGE_CACHE_FILE, json.dumps(cache_payload, indent=2, ensure_ascii=False))
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _choose_canonical_media(root: Path, src_assets: dict) -> tuple[Path | None, Path | None, bool]:
    """Return `(images_dir, masks_dir, used_aligned)` picking ONE canonical set without duplicates."""
    aligned_dir = root / "photo_alignment"
    if (aligned_dir / "alignment.json").is_file() and (aligned_dir / "images").is_dir():
        has_aligned_imgs = any(
            p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for p in (aligned_dir / "images").rglob("*")
        )
        if has_aligned_imgs:
            aligned_masks = aligned_dir / "masks" if (aligned_dir / "masks").is_dir() else None
            if aligned_masks is None and (root / "masks").is_dir():
                aligned_masks = root / "masks"
            return aligned_dir / "images", aligned_masks, True

    images_src = None
    if (root / "images").is_dir() and any(
        p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in (root / "images").rglob("*")
    ):
        images_src = root / "images"
    elif src_assets.get("images") and (root / src_assets["images"]).is_dir():
        images_src = root / src_assets["images"]

    masks_src = None
    if (root / "masks").is_dir() and any(p.is_file() for p in (root / "masks").rglob("*.png")):
        masks_src = root / "masks"
    elif src_assets.get("masks") and (root / src_assets["masks"]).is_dir():
        masks_src = root / src_assets["masks"]

    return images_src, masks_src, False


def _generate_thumbnail_png(
    images_dir: Path | None,
    *,
    existing_thumb: Path | None = None,
    max_width: int = 512,
) -> bytes | None:
    """Return PNG bytes for an embedded preview thumbnail (`thumbnail.png`), or None if unavailable."""
    if existing_thumb is not None and existing_thumb.is_file():
        try:
            data = existing_thumb.read_bytes()
            if data:
                return data
        except OSError:
            pass
    if images_dir is None or not images_dir.is_dir():
        return None
    try:
        candidates = sorted(
            p for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not candidates:
            return None
        sample = candidates[len(candidates) // 2]
        import cv2
        img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        if w > max_width:
            scale = float(max_width) / float(w)
            img = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            return bytes(buf)
    except Exception:
        return None
    return None


def read_lc360_thumbnail(archive_path: Path | str) -> bytes | None:
    """Read embedded `thumbnail.png` bytes directly from a `.lc360` archive without unpacking."""
    p = Path(archive_path)
    if not p.is_file():
        return None
    try:
        with zipfile.ZipFile(p, "r") as zf:
            if "thumbnail.png" in set(zf.namelist()):
                return zf.read("thumbnail.png")
    except (OSError, KeyError, zipfile.BadZipFile):
        return None
    return None


def pack_lc360_archive(
    workspace_dir: Path | str,
    dest_archive: Path | str,
    *,
    workspace_state: dict | None = None,
    include_images: bool = True,
    include_masks: bool = True,
    include_dense: bool = True,
    include_mesh: bool = False,
    include_deliverable_bakes: bool = False,
    include_slam: bool = True,
    include_sfm: bool = True,
    compress_clouds: bool = True,
    log=print,
) -> Path:
    """Pack a workspace directory (or legacy `.lc360` folder) into a single `.lc360` ZIP64 file.

    Stores reusable canonical project state (manifest, UI state, stage cache, thumbnail,
    deduplicated images/masks, active SLAM, SfM sparse, camera poses/calibration, canonical
    colored cloud, and optional dense cloud cache) while keeping one-way final bakes (`.pcd`,
    georeferenced `.las/.laz`, baked `.glb/.obj` meshes, external `colmap_3dgs/`) outside the
    project file unless explicitly opted in.
    """
    from raven_app.project import (
        SCHEMA,
        VERSION,
        WORKSPACE_FILE,
        active_slam_dir,
        find_colored_cloud,
        find_dense_cloud,
        find_trajectory,
        load_workspace_state,
    )

    root = Path(workspace_dir).resolve()
    dest = Path(dest_archive).resolve()
    if dest.suffix.lower() != ARCHIVE_EXT:
        dest = dest.with_suffix(ARCHIVE_EXT)
    if dest.is_dir():
        raise ValueError(f"Destination {dest} is an existing directory; choose a .lc360 file path")
    dest.parent.mkdir(parents=True, exist_ok=True)

    manifest_path = root / PROJECT_FILE
    src_manifest: dict = {}
    if manifest_path.is_file():
        try:
            src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            src_manifest = {}
    src_assets = dict(src_manifest.get("assets") or {})

    ws_state = dict(workspace_state) if workspace_state is not None else load_workspace_state(root)
    ws_state.pop("output_dir", None)
    ws_payload = {
        "schema": "lc360-workspace",
        "version": "1.0",
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ui_state": ws_state,
    }

    stage_cache_path = root / STAGE_CACHE_FILE
    if stage_cache_path.is_file():
        try:
            stage_cache_doc = json.loads(stage_cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stage_cache_doc = {"version": STAGE_CACHE_VERSION, "stages": {}}
    else:
        stage_cache_doc = {"version": STAGE_CACHE_VERSION, "stages": {}}

    written_members: set[str] = set()
    new_assets: dict[str, str] = {}

    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:

            def add_file(src: Path | None, arcname: str) -> bool:
                if src is None or not src.is_file():
                    return False
                arcname = _safe_archive_rel(arcname.replace("\\", "/"))
                if arcname in written_members:
                    return True
                comp, level = _compression_for(src, compress_clouds=compress_clouds)
                if level is not None:
                    zf.write(src, arcname, compress_type=comp, compresslevel=level)
                else:
                    zf.write(src, arcname, compress_type=comp)
                written_members.add(arcname)
                return True

            def add_bytes(data: bytes, arcname: str) -> None:
                arcname = _safe_archive_rel(arcname.replace("\\", "/"))
                comp, level = _compression_for(arcname, compress_clouds=compress_clouds)
                if level is not None:
                    zf.writestr(arcname, data, compress_type=comp, compresslevel=level)
                else:
                    zf.writestr(arcname, data, compress_type=comp)
                written_members.add(arcname)

            def add_tree(src_dir: Path | None, arc_prefix: str, *, exts: set[str] | None = None) -> bool:
                if src_dir is None or not src_dir.is_dir():
                    return False
                added_any = False
                for item in sorted(src_dir.rglob("*")):
                    if not item.is_file():
                        continue
                    if exts is not None and item.suffix.lower() not in exts:
                        continue
                    rel = item.relative_to(src_dir).as_posix()
                    if add_file(item, f"{arc_prefix}/{rel}"):
                        added_any = True
                return added_any

            # 1. Canonical colored cloud & compact GPS tracks (final bakes opt-in only)
            cloud = find_colored_cloud(root)
            if cloud is not None and add_file(cloud, f"cloud/{cloud.name}"):
                new_assets["cloud"] = f"cloud/{cloud.name}"
            deliv_dir = root / "deliverables"
            if deliv_dir.is_dir():
                if include_deliverable_bakes:
                    for pcd_file in sorted(deliv_dir.glob("*.pcd")):
                        if pcd_file.is_file():
                            add_file(pcd_file, f"cloud/{pcd_file.name}")
                    for geo_ext in ("*.laz", "*.las"):
                        for geo_file in sorted(deliv_dir.glob(geo_ext)):
                            if geo_file.is_file():
                                add_file(geo_file, f"georef/{geo_file.name}")
                    for geo_extra in sorted(deliv_dir.glob("*_georef.*")):
                        if geo_extra.is_file():
                            add_file(geo_extra, f"georef/{geo_extra.name}")
                if (deliv_dir / "gps").is_dir():
                    add_tree(deliv_dir / "gps", "gps")
            elif (root / "gps").is_dir():
                add_tree(root / "gps", "gps")

            # Compact stage caches: dynamic_filter, photometric calibration, mask settings
            if (root / "dynamic_filter").is_dir():
                add_tree(root / "dynamic_filter", "dynamic_filter")
            if (root / "photometric").is_dir():
                add_tree(root / "photometric", "photometric", exts={".json"})
            if (root / "mask_settings.json").is_file():
                add_file(root / "mask_settings.json", "masks/mask_settings.json")

            # 2. Trajectory & active SLAM (for re-colorization / dynamic filter without re-running SLAM)
            traj = find_trajectory(root)
            if traj is not None and add_file(traj, "trajectory/trajectory.txt"):
                new_assets["trajectory"] = "trajectory/trajectory.txt"

            if include_slam:
                slam = active_slam_dir(root)
                if slam is not None and slam.is_dir():
                    add_file(slam / "pcd" / "all_raw_points.pcd", "slam/pcd/all_raw_points.pcd")
                    if (slam / "result").is_dir():
                        for txt in sorted((slam / "result").glob("*.txt")):
                            add_file(txt, f"slam/result/{txt.name}")
                    for meta_name in (
                        "input_config.json",
                        "run.json",
                        "workflow_config.json",
                        "gravity_level.json",
                        "scan_ranges.csv",
                    ):
                        add_file(slam / meta_name, f"slam/{meta_name}")

            # 3. Camera poses, calibration, alignment, selection, and compact COLMAP sparse metadata
            poses_src = (
                (root / src_assets["camera_poses"])
                if src_assets.get("camera_poses") and (root / src_assets["camera_poses"]).is_file()
                else (root / "cameras" / "poses.json")
            )
            if add_file(poses_src, "cameras/poses.json"):
                new_assets["camera_poses"] = "cameras/poses.json"

            calib_src = None
            for cand in (
                (root / src_assets["calibration"]) if src_assets.get("calibration") else None,
                root / "rig_calibration.json",
                root / "rig_profile_adapted.json",
                root / "cameras" / "rig_calibration.json",
            ):
                if cand is not None and cand.is_file():
                    calib_src = cand
                    break
            if add_file(calib_src, "cameras/rig_calibration.json"):
                new_assets["calibration"] = "cameras/rig_calibration.json"

            for opt_src, arc in (
                (root / "colmap_to_lidar_alignment.json", "cameras/colmap_to_lidar_alignment.json"),
                (root / "camera_selection.json", "cameras/camera_selection.json"),
                (root / "third_camera_calibrated.json", "cameras/third_camera_calibrated.json"),
                (root / "calibration" / "auxiliary_pose_support.json", "cameras/auxiliary_pose_support.json"),
                (root / "photo_alignment" / "alignment.json", "cameras/alignment.json"),
            ):
                add_file(opt_src, arc)

            colmap_sparse = root / "colmap_3dgs" / "sparse" / "0"
            if not (colmap_sparse / "images.txt").is_file():
                for alt in (
                    (root / src_assets["colmap"]) if src_assets.get("colmap") else None,
                    root / "cameras" / "colmap_sparse",
                ):
                    if alt is not None and (alt / "images.txt").is_file():
                        colmap_sparse = alt
                        break
            if (colmap_sparse / "images.txt").is_file():
                p3d_bin = colmap_sparse / "points3D.bin"
                has_points3d_bin = p3d_bin.is_file() and p3d_bin.stat().st_size >= 8
                colmap_files = ("cameras.txt", "images.txt", "cameras.bin", "images.bin", "points3D.bin")
                if not has_points3d_bin:
                    colmap_files = colmap_files + ("points3D.txt",)
                for fname in colmap_files:
                    add_file(colmap_sparse / fname, f"cameras/colmap_sparse/{fname}")
                for rep_name in ("colmap_export_report.json", "export_report.json"):
                    if (root / "colmap_3dgs" / rep_name).is_file():
                        add_file(root / "colmap_3dgs" / rep_name, f"cameras/colmap_sparse/{rep_name}")
                        break
                new_assets["colmap"] = "cameras/colmap_sparse"

            if include_sfm:
                sfm_sparse = root / "sparse" / "0"
                if (sfm_sparse / "points3D.bin").is_file():
                    for fname in ("cameras.bin", "images.bin", "points3D.bin"):
                        add_file(sfm_sparse / fname, f"sfm_sparse/{fname}")

            # 4. Dense cloud & Mesh (OpenMVS)
            dense_dir = root / "colmap_3dgs" / "dense_openmvs"
            if include_dense:
                dense_fused = find_dense_cloud(root)
                if dense_fused is not None and add_file(dense_fused, "cloud/dense_fused.ply"):
                    new_assets["dense_cloud"] = "cloud/dense_fused.ply"
                else:
                    for dp in (
                        (root / src_assets["dense_photo_cloud"]) if src_assets.get("dense_photo_cloud") else None,
                        dense_dir / "dense_photo.ply",
                        root / "cloud" / "dense_photo.ply",
                    ):
                        if dp is not None and dp.is_file():
                            if add_file(dp, "cloud/dense_photo.ply"):
                                new_assets["dense_photo_cloud"] = "cloud/dense_photo.ply"
                            break
                for rep in (dense_dir / "report.json", root / "cloud" / "dense_report.json"):
                    if rep.is_file():
                        add_file(rep, "cloud/dense_report.json")
                        break

            if include_mesh:
                for mesh_ply in (
                    (root / src_assets["mesh"]) if src_assets.get("mesh") else None,
                    dense_dir / "mesh.ply",
                    root / "mesh" / "mesh.ply",
                ):
                    if mesh_ply is not None and mesh_ply.is_file():
                        if add_file(mesh_ply, "mesh/mesh.ply"):
                            new_assets["mesh"] = "mesh/mesh.ply"
                        break
                tm = None
                if src_assets.get("textured_mesh") and (root / src_assets["textured_mesh"]).is_file():
                    tm = root / src_assets["textured_mesh"]
                else:
                    for ext in ("glb", "obj"):
                        for cand in (dense_dir / f"mesh_textured.{ext}", root / "mesh" / f"mesh_textured.{ext}"):
                            if cand.is_file():
                                tm = cand
                                break
                        if tm is not None:
                            break
                if tm is not None and add_file(tm, f"mesh/{tm.name}"):
                    new_assets["textured_mesh"] = f"mesh/{tm.name}"
                    if tm.suffix.lower() == ".obj":
                        for companion in sorted(tm.parent.iterdir()):
                            if (
                                companion.is_file()
                                and companion != tm
                                and companion.stem.startswith(tm.stem)
                                and companion.suffix.lower() in {".mtl", ".png", ".jpg", ".jpeg"}
                            ):
                                add_file(companion, f"mesh/{companion.name}")

            # 5. Single canonical images & masks store (NEVER duplicated!)
            images_src, masks_src, used_aligned = _choose_canonical_media(root, src_assets)
            if include_images and images_src is not None:
                if add_tree(images_src, "images"):
                    new_assets["images"] = "images"
                # Ensure frames.json is preserved even when aligned images were chosen
                if "images/frames.json" not in written_members:
                    add_file(root / "images" / "frames.json", "images/frames.json")
                if used_aligned:
                    stage_cache_doc.setdefault("meta", {})["canonical_images"] = "photo_alignment"
            if include_masks and masks_src is not None:
                if add_tree(masks_src, "masks"):
                    new_assets["masks"] = "masks"
                if "masks/manifest.json" not in written_members:
                    add_file(root / "masks" / "manifest.json", "masks/manifest.json")

            # Sky masks
            sky_src = None
            for cand in (
                (root / src_assets["sky_masks"]) if src_assets.get("sky_masks") else None,
                dense_dir / "sky_masks",
                root / "sky_masks",
            ):
                if cand is not None and cand.is_dir() and any(cand.rglob("*.png")):
                    sky_src = cand
                    break
            if include_masks and sky_src is not None:
                if add_tree(sky_src, "sky_masks"):
                    new_assets["sky_masks"] = "sky_masks"

            # 6. Rig profile & CRS
            new_capture = dict(src_manifest.get("capture") or {})
            rig_rel = new_capture.get("rig_profile")
            if rig_rel and (root / rig_rel).is_file():
                rig_src = root / rig_rel
                add_file(rig_src, f"rig_profile/{rig_src.name}")
                new_capture["rig_profile"] = f"rig_profile/{rig_src.name}"
            else:
                new_capture.pop("rig_profile", None)

            crs_out = None
            if "crs" in src_manifest and isinstance(src_manifest["crs"], dict):
                crs_out = dict(src_manifest["crs"])
                tf_rel = crs_out.get("transform")
                if tf_rel and (root / tf_rel).is_file():
                    tf_src = root / tf_rel
                    add_file(tf_src, f"crs/{tf_src.name}")
                    crs_out["transform"] = f"crs/{tf_src.name}"

            # 7. Workspace state, stage cache & preview thumbnail
            add_bytes(json.dumps(ws_payload, indent=2, ensure_ascii=False).encode("utf-8"), WORKSPACE_FILE)
            add_bytes(json.dumps(stage_cache_doc, indent=2, ensure_ascii=False).encode("utf-8"), STAGE_CACHE_FILE)
            thumb_bytes = _generate_thumbnail_png(images_src, existing_thumb=root / "thumbnail.png")
            if thumb_bytes:
                add_bytes(thumb_bytes, "thumbnail.png")

            # 8. Validated project.json (when a colored cloud exists)
            if "cloud" in new_assets:
                old_id = src_manifest.get("id")
                new_manifest: dict[str, Any] = {
                    "schema": SCHEMA,
                    "version": VERSION,
                    "id": old_id if isinstance(old_id, str) and _UUID4.match(old_id) else str(uuid.uuid4()),
                    "created_by": src_manifest.get("created_by") or {"app": "LidarCamera360", "version": "dev"},
                    "units": src_manifest.get("units", "m"),
                    "frame": src_manifest.get("frame") or {"name": "lidar_slam_world", "up": "+Z"},
                    "capture": new_capture,
                    "assets": new_assets,
                    "dt_sync_seconds": float(src_manifest.get("dt_sync_seconds", 0.0)),
                    "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "runs": list(src_manifest.get("runs", [])),
                }
                if crs_out is not None:
                    new_manifest["crs"] = crs_out
                add_bytes(json.dumps(new_manifest, indent=2, ensure_ascii=False).encode("utf-8"), PROJECT_FILE)

        # Validate archive if it contains project.json
        if PROJECT_FILE in written_members:
            report = validate_lc360_archive(tmp)
            if not report.ok:
                from raven_app.project import ManifestError
                raise ManifestError(report.errors)

        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)

    size_mb = dest.stat().st_size / 1e6
    log(f"[+] Single-file .lc360 project saved: {dest} ({size_mb:.1f} MB)")
    return dest


def _extract_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info, "r") as src, dest_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def _materialize_colmap_links(workspace: Path) -> None:
    """Create zero-copy hardlinks for `colmap_3dgs/images`, `masks`, and `points3D.ply`."""
    colmap_dir = workspace / "colmap_3dgs"
    sparse_0 = colmap_dir / "sparse" / "0"
    images_txt = sparse_0 / "images.txt"
    if not images_txt.is_file():
        return

    images_src = workspace / "images"
    masks_src = workspace / "masks"
    if images_src.is_dir():
        rows = [
            line for line in images_txt.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        # Every image line has at least 10 tokens (ID QW QX QY QZ TX TY TZ CAM NAME).
        for line in rows:
            parts = line.split(maxsplit=9)
            if len(parts) < 10:
                continue
            try:
                int(parts[0])
                int(parts[8])
            except ValueError:
                continue
            rel_name = parts[9].strip().replace("\\", "/")
            try:
                src_img = safe_path(images_src, rel_name)
                dst_img = safe_path(colmap_dir / "images", rel_name)
            except UnsafePath:
                continue
            if src_img.is_file():
                _link_or_copy(src_img, dst_img)
            if masks_src.is_dir():
                for mask_rel in (f"{rel_name}.png", Path(rel_name).with_suffix(".png").as_posix()):
                    try:
                        src_mask = safe_path(masks_src, mask_rel)
                        dst_mask = safe_path(colmap_dir / "masks", mask_rel)
                    except UnsafePath:
                        continue
                    if src_mask.is_file():
                        _link_or_copy(src_mask, dst_mask)
                        break

    # Hardlink colored cloud as points3D.ply seed if missing
    from raven_app.project import find_colored_cloud
    cloud = find_colored_cloud(workspace)
    if cloud is not None and cloud.suffix.lower() == ".ply":
        for dst in (colmap_dir / "points3D.ply", sparse_0 / "points3D.ply"):
            if not dst.is_file():
                _link_or_copy(cloud, dst)

    # Ensure points3D.txt exists (skipped in archive when points3D.bin is present)
    points3d_txt = sparse_0 / "points3D.txt"
    if not points3d_txt.is_file():
        points3d_txt.write_text(
            "# 3D point list with one line of data per point:\n"
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
            "# Number of points: 0, mean track length: 0\n",
            encoding="utf-8",
        )

    # Compatibility hardlinks under colmap_3dgs/sparse/
    for fname in ("cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "points3D.txt"):
        src = sparse_0 / fname
        if src.is_file():
            dst = colmap_dir / "sparse" / fname
            if not dst.is_file():
                _link_or_copy(src, dst)


def _materialize_photo_alignment_links(workspace: Path) -> None:
    """Hardlink canonical aligned images/masks into `photo_alignment/` so photo_alignment reuses them directly."""
    align_path = workspace / "photo_alignment" / "alignment.json"
    if not align_path.is_file():
        return
    try:
        cache_doc = json.loads((workspace / STAGE_CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache_doc = {}
    if (cache_doc.get("meta") or {}).get("canonical_images") != "photo_alignment":
        return

    images_src = workspace / "images"
    if images_src.is_dir():
        for item in images_src.rglob("*"):
            if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rel = item.relative_to(images_src)
                _link_or_copy(item, workspace / "photo_alignment" / "images" / rel)

    masks_src = workspace / "masks"
    if masks_src.is_dir():
        for item in masks_src.rglob("*.png"):
            if item.is_file():
                rel = item.relative_to(masks_src)
                _link_or_copy(item, workspace / "photo_alignment" / "masks" / rel)

    try:
        align_doc = json.loads(align_path.read_text(encoding="utf-8"))
        if isinstance(align_doc, dict) and not align_doc.get("archived_canonical"):
            align_doc["archived_canonical"] = True
            align_path.write_text(json.dumps(align_doc), encoding="utf-8")
    except (OSError, ValueError):
        pass


def _swap_workspace_dir(stage: Path, target: Path) -> None:
    """Replace `target` with `stage` safely on Windows even when an old directory exists."""
    old_dir: Path | None = None
    if target.exists():
        old_dir = target.with_name(f".{target.name}.old-{os.getpid()}")
        suffix = 1
        while old_dir.exists():
            old_dir = target.with_name(f".{target.name}.old-{os.getpid()}-{suffix}")
            suffix += 1
        try:
            os.replace(target, old_dir)
        except OSError:
            shutil.rmtree(target, ignore_errors=True)
            old_dir = None
    try:
        os.replace(stage, target)
    except Exception:
        if old_dir is not None and old_dir.exists() and not target.exists():
            try:
                os.replace(old_dir, target)
            except OSError:
                pass
        raise
    if old_dir is not None and old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)


def is_workspace_synced_to_archive(workspace_dir: Path | str, archive_path: Path | str) -> bool:
    """Return True when `workspace_dir` has a sync marker matching `archive_path`'s current size & mtime."""
    root = Path(workspace_dir).resolve()
    archive = Path(archive_path).resolve()
    marker = root / ARCHIVE_SYNC_MARKER
    if not archive.is_file() or not marker.is_file():
        return False
    try:
        st = archive.stat()
        saved = json.loads(marker.read_text(encoding="utf-8"))
        return saved == {
            "archive_path": str(archive),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    except (OSError, ValueError):
        return False


def write_archive_sync_marker(workspace_dir: Path | str, archive_path: Path | str) -> None:
    """Record that `workspace_dir` matches the current size & mtime of `archive_path`."""
    root = Path(workspace_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    packed = Path(archive_path).resolve()
    st = packed.stat()
    marker = root / ARCHIVE_SYNC_MARKER
    marker.write_text(
        json.dumps({
            "archive_path": str(packed),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }, indent=2),
        encoding="utf-8",
    )


def open_lc360_workspace(
    archive_path: Path | str,
    *,
    work_dir: Path | str | None = None,
    force_refresh: bool = False,
) -> Path:
    """Unpack a `.lc360` single-file archive into a managed cache workspace (reused if unchanged)."""
    archive = Path(archive_path).resolve()
    if not is_lc360_archive(archive):
        raise ValueError(f"Not a valid .lc360 project archive: {archive}")

    target = Path(work_dir).resolve() if work_dir is not None else workspace_dir_for_archive(archive)
    st = archive.stat()
    expected_sync = {
        "archive_path": str(archive),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }
    marker = target / ARCHIVE_SYNC_MARKER
    if not force_refresh and marker.is_file():
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved == expected_sync:
                return target
        except (OSError, ValueError):
            pass

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.unpack-", dir=str(target.parent)))
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _safe_archive_rel(info.filename.replace("\\", "/"))
                # Map canonical archive paths to standard workspace paths
                if rel.startswith("cloud/"):
                    fname = rel[len("cloud/"):]
                    if fname in ("dense_fused.ply", "dense_photo.ply"):
                        dst = safe_path(stage, f"colmap_3dgs/dense_openmvs/{fname}")
                    elif fname == "dense_report.json":
                        dst = safe_path(stage, "colmap_3dgs/dense_openmvs/report.json")
                    else:
                        dst = safe_path(stage, f"deliverables/{fname}")
                elif rel.startswith("mesh/"):
                    fname = rel[len("mesh/"):]
                    dst = safe_path(stage, f"colmap_3dgs/dense_openmvs/{fname}")
                elif rel.startswith("sky_masks/"):
                    fname = rel[len("sky_masks/"):]
                    dst = safe_path(stage, f"colmap_3dgs/dense_openmvs/sky_masks/{fname}")
                elif rel.startswith("slam/"):
                    fname = rel[len("slam/"):]
                    dst = safe_path(stage, f"slam_cached/{fname}")
                elif rel.startswith("sfm_sparse/"):
                    fname = rel[len("sfm_sparse/"):]
                    dst = safe_path(stage, f"sparse/0/{fname}")
                elif rel.startswith("cameras/colmap_sparse/"):
                    fname = rel[len("cameras/colmap_sparse/"):]
                    if fname in ("colmap_export_report.json", "export_report.json"):
                        dst = safe_path(stage, "colmap_3dgs/colmap_export_report.json")
                    else:
                        dst = safe_path(stage, f"colmap_3dgs/sparse/0/{fname}")
                elif rel.startswith("gps/"):
                    fname = rel[len("gps/"):]
                    dst = safe_path(stage, f"deliverables/gps/{fname}")
                elif rel.startswith("georef/"):
                    fname = rel[len("georef/"):]
                    dst = safe_path(stage, f"deliverables/{fname}")
                elif rel == "masks/mask_settings.json":
                    dst = safe_path(stage, "mask_settings.json")
                elif rel == "cameras/rig_calibration.json":
                    dst = safe_path(stage, "rig_calibration.json")
                elif rel == "cameras/colmap_to_lidar_alignment.json":
                    dst = safe_path(stage, "colmap_to_lidar_alignment.json")
                elif rel == "cameras/camera_selection.json":
                    dst = safe_path(stage, "camera_selection.json")
                elif rel == "cameras/third_camera_calibrated.json":
                    dst = safe_path(stage, "third_camera_calibrated.json")
                elif rel == "cameras/auxiliary_pose_support.json":
                    dst = safe_path(stage, "calibration/auxiliary_pose_support.json")
                elif rel == "cameras/alignment.json":
                    dst = safe_path(stage, "photo_alignment/alignment.json")
                else:
                    dst = safe_path(stage, rel)
                _extract_member(zf, info, dst)

        if (stage / "slam_cached").is_dir():
            (stage / "active_slam.json").write_text(
                json.dumps({"relative_directory": "slam_cached", "refinement_status": "cached_from_archive"}, indent=2),
                encoding="utf-8",
            )

        _materialize_colmap_links(stage)
        _materialize_photo_alignment_links(stage)

        # Refresh project.json in the workspace so asset paths resolve to the unpacked workspace layout
        if (stage / PROJECT_FILE).is_file():
            try:
                old_manifest = json.loads((stage / PROJECT_FILE).read_text(encoding="utf-8"))
                from raven_app.project import find_colored_cloud, write_project
                if find_colored_cloud(stage) is not None:
                    cap = old_manifest.get("capture") or {}
                    write_project(
                        stage,
                        dt_sync=float(old_manifest.get("dt_sync_seconds", 0.0)),
                        scanner=str(cap.get("scanner") or ""),
                        rig_profile=str(cap.get("rig_profile") or ""),
                        insv=str(cap.get("insv") or ""),
                        app_version=str((old_manifest.get("created_by") or {}).get("version") or "dev"),
                    )
            except Exception:
                pass

        (stage / ARCHIVE_SYNC_MARKER).write_text(json.dumps(expected_sync, indent=2), encoding="utf-8")
        _swap_workspace_dir(stage, target)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return target


def sync_workspace_to_archive(
    workspace_dir: Path | str,
    archive_path: Path | str,
    *,
    workspace_state: dict | None = None,
    log=print,
) -> Path:
    """Save an updated workspace back into its single-file `.lc360` archive and refresh sync marker."""
    root = Path(workspace_dir).resolve()
    archive = Path(archive_path).resolve()
    packed = pack_lc360_archive(root, archive, workspace_state=workspace_state, log=log)
    write_archive_sync_marker(root, packed)
    return packed


def clean_workspace_cache(exclude: Path | str | None = None) -> dict:
    """Remove unpacked temporary `.lc360` cache workspaces (never touches `.lc360` files)."""
    cache_root = get_workspace_cache_dir()
    keep = Path(exclude).resolve() if exclude else None
    removed, reclaimed = [], 0
    for item in sorted(cache_root.iterdir()):
        if keep is not None and item.resolve() == keep:
            continue
        size = 0
        if item.is_dir():
            for f in item.rglob("*"):
                if f.is_file():
                    try:
                        size += f.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(item, ignore_errors=True)
        elif item.is_file():
            try:
                size = item.stat().st_size
            except OSError:
                pass
            item.unlink(missing_ok=True)
        removed.append(item.name)
        reclaimed += size
    return {"removed": removed, "reclaimed_bytes": reclaimed}


def _copy_zip_entry(
    src_zf: zipfile.ZipFile,
    dst_zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    compress_type: int | None = None,
) -> None:
    """Stream one ZIP member sequentially from `src_zf` into `dst_zf` without buffering whole files."""
    dst_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
    dst_info.compress_type = compress_type if compress_type is not None else info.compress_type
    dst_info.external_attr = info.external_attr
    with src_zf.open(info, "r") as src, dst_zf.open(dst_info, "w", force_zip64=True) as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def update_lc360_metadata(
    archive_path: Path | str,
    *,
    workspace_state: dict | None = None,
    manifest_updates: dict | None = None,
    stage_cache_doc: dict | None = None,
    workspace_dir: Path | str | None = None,
) -> tuple[Path, bool]:
    """Update lightweight JSON metadata inside `.lc360` without re-packing heavy binary assets.

    Returns ``(archive_path, changed)``. When nothing changed, the `.lc360` file is untouched.
    """
    from raven_app.project import WORKSPACE_FILE

    archive = Path(archive_path).resolve()
    if not archive.is_file() or not is_lc360_archive(archive):
        raise ValueError(f"Not a valid .lc360 project archive: {archive}")

    with zipfile.ZipFile(archive, "r") as src_zf:
        names = set(src_zf.namelist())
        existing_ws_doc = _read_zip_json(src_zf, WORKSPACE_FILE) if WORKSPACE_FILE in names else {}
        existing_manifest = _read_zip_json(src_zf, PROJECT_FILE) if PROJECT_FILE in names else {}
        existing_cache = _read_zip_json(src_zf, STAGE_CACHE_FILE) if STAGE_CACHE_FILE in names else {}

        new_ws_doc: dict | None = None
        if workspace_state is not None:
            clean_ui = dict(workspace_state)
            clean_ui.pop("output_dir", None)
            if existing_ws_doc.get("ui_state") != clean_ui:
                new_ws_doc = {
                    "schema": "lc360-workspace",
                    "version": "1.0",
                    "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "ui_state": clean_ui,
                }

        new_manifest: dict | None = None
        if manifest_updates and existing_manifest:
            candidate = json.loads(json.dumps(existing_manifest))
            if "dt_sync_seconds" in manifest_updates and manifest_updates["dt_sync_seconds"] is not None:
                candidate["dt_sync_seconds"] = float(manifest_updates["dt_sync_seconds"])
            if isinstance(manifest_updates.get("capture"), dict):
                cap = dict(candidate.get("capture") or {})
                for k, v in manifest_updates["capture"].items():
                    if k == "rig_profile":
                        continue
                    if v not in ("", None):
                        cap[k] = v
                candidate["capture"] = cap
            # Compare without updated_utc so identical metadata stays a no-op
            cmp_old = {k: v for k, v in existing_manifest.items() if k != "updated_utc"}
            cmp_new = {k: v for k, v in candidate.items() if k != "updated_utc"}
            if cmp_old != cmp_new:
                candidate["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                new_manifest = candidate

        new_cache: dict | None = None
        if stage_cache_doc is not None and stage_cache_doc != existing_cache:
            new_cache = dict(stage_cache_doc)

        if new_ws_doc is None and new_manifest is None and new_cache is None:
            return archive, False

        replacements: dict[str, bytes] = {}
        if new_ws_doc is not None:
            replacements[WORKSPACE_FILE] = json.dumps(new_ws_doc, indent=2, ensure_ascii=False).encode("utf-8")
        if new_manifest is not None:
            replacements[PROJECT_FILE] = json.dumps(new_manifest, indent=2, ensure_ascii=False).encode("utf-8")
        if new_cache is not None:
            replacements[STAGE_CACHE_FILE] = json.dumps(new_cache, indent=2, ensure_ascii=False).encode("utf-8")

        tmp = archive.with_name(f".{archive.name}.{os.getpid()}.meta.tmp")
        try:
            with zipfile.ZipFile(
                tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            ) as dst_zf:
                written: set[str] = set()
                for info in src_zf.infolist():
                    if info.is_dir():
                        continue
                    rel = info.filename
                    if rel in replacements:
                        dst_zf.writestr(rel, replacements[rel], compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
                        written.add(rel)
                    else:
                        _copy_zip_entry(src_zf, dst_zf, info)
                        written.add(rel)
                for rel, data in replacements.items():
                    if rel not in written:
                        dst_zf.writestr(rel, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)

            if PROJECT_FILE in replacements:
                report = validate_lc360_archive(tmp)
                if not report.ok:
                    from raven_app.project import ManifestError
                    raise ManifestError(report.errors)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    try:
        os.replace(tmp, archive)
    finally:
        tmp.unlink(missing_ok=True)

    if workspace_dir is not None and Path(workspace_dir).is_dir():
        write_archive_sync_marker(workspace_dir, archive)
    return archive, True


_ARCHIVE_CATEGORY_REMOVABLE = {
    "redundant_bakes": True,
    "mesh": True,
    "dense": True,
    "slam": True,
    "sfm": True,
    "masks": True,
    "images": True,
    "cloud": False,
    "metadata": False,
    "other": False,
}


def _classify_archive_member(name: str) -> str:
    """Map an archive member path to its storage accounting category."""
    norm = name.replace("\\", "/")
    if norm in ("images/frames.json", "masks/mask_settings.json", "masks/manifest.json"):
        return "metadata"
    if norm.startswith("images/"):
        return "images"
    if norm.startswith(("masks/", "sky_masks/")):
        return "masks"
    if norm.startswith("slam/"):
        return "slam"
    if norm.startswith("sfm_sparse/"):
        return "sfm"
    if norm in ("cloud/dense_fused.ply", "cloud/dense_photo.ply", "cloud/dense_report.json"):
        return "dense"
    if norm.startswith("mesh/"):
        return "mesh"
    if norm.startswith("georef/") or (norm.startswith("cloud/") and norm.lower().endswith(".pcd")):
        return "redundant_bakes"
    if norm.startswith("cloud/"):
        return "cloud"
    if (
        norm in (PROJECT_FILE, "workspace.json", STAGE_CACHE_FILE, "thumbnail.png")
        or norm.startswith(("cameras/", "trajectory/", "gps/", "crs/", "rig_profile/", "dynamic_filter/", "photometric/"))
    ):
        return "metadata"
    return "other"


def project_storage_stats(archive_path: Path | str) -> dict:
    """Return per-category byte accounting and compression statistics for a `.lc360` archive."""
    p = Path(archive_path).resolve()
    if not p.is_file() or not zipfile.is_zipfile(p):
        raise ValueError(f"Not a valid .lc360 archive file: {p}")

    categories: dict[str, dict[str, Any]] = {
        cat: {"file_count": 0, "uncompressed_bytes": 0, "compressed_bytes": 0, "removable": removable}
        for cat, removable in _ARCHIVE_CATEGORY_REMOVABLE.items()
    }
    total_files = 0
    total_uncompressed = 0
    total_compressed = 0
    stored_ply_bytes = 0

    with zipfile.ZipFile(p, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_files += 1
            total_uncompressed += int(info.file_size)
            total_compressed += int(info.compress_size)
            cat = _classify_archive_member(info.filename)
            bucket = categories[cat]
            bucket["file_count"] += 1
            bucket["uncompressed_bytes"] += int(info.file_size)
            bucket["compressed_bytes"] += int(info.compress_size)
            if info.filename.lower().endswith(".ply") and info.compress_type == zipfile.ZIP_STORED:
                stored_ply_bytes += int(info.compress_size)

    return {
        "path": str(p),
        "file_bytes": p.stat().st_size,
        "total_files": total_files,
        "total_uncompressed_bytes": total_uncompressed,
        "total_compressed_bytes": total_compressed,
        "stored_ply_bytes": stored_ply_bytes,
        "categories": categories,
    }


def plan_reduce_lc360_size(archive_path: Path | str) -> dict:
    """Inspect a `.lc360` archive and estimate space savings per cleanup option without modifying it."""
    stats = project_storage_stats(archive_path)
    cats = stats["categories"]
    stored_ply = int(stats["stored_ply_bytes"])
    # Binary PLY files compressed with Deflate level 1 typically shrink ~30-50%; use a conservative 35% estimate.
    est_ply_recompress_savings = int(round(stored_ply * 0.35))
    options = {
        "drop_redundant_bakes": {
            "bytes": cats["redundant_bakes"]["compressed_bytes"],
            "files": cats["redundant_bakes"]["file_count"],
            "recommended": True,
        },
        "drop_mesh": {
            "bytes": cats["mesh"]["compressed_bytes"],
            "files": cats["mesh"]["file_count"],
            "recommended": True,
        },
        "recompress_clouds": {
            "bytes": est_ply_recompress_savings,
            "files": 1 if stored_ply > 0 else 0,
            "recommended": stored_ply > 0,
        },
        "drop_dense": {
            "bytes": cats["dense"]["compressed_bytes"],
            "files": cats["dense"]["file_count"],
            "recommended": False,
        },
        "drop_slam": {
            "bytes": cats["slam"]["compressed_bytes"],
            "files": cats["slam"]["file_count"],
            "recommended": False,
        },
        "drop_sfm": {
            "bytes": cats["sfm"]["compressed_bytes"],
            "files": cats["sfm"]["file_count"],
            "recommended": False,
        },
        "drop_masks": {
            "bytes": cats["masks"]["compressed_bytes"],
            "files": cats["masks"]["file_count"],
            "recommended": False,
        },
        "drop_images": {
            "bytes": cats["images"]["compressed_bytes"],
            "files": cats["images"]["file_count"],
            "recommended": False,
        },
    }
    recommended_savings = sum(opt["bytes"] for opt in options.values() if opt["recommended"])
    return {
        "path": stats["path"],
        "file_bytes": stats["file_bytes"],
        "stats": stats,
        "options": options,
        "recommended_savings_bytes": recommended_savings,
        "projected_recommended_bytes": max(0, stats["file_bytes"] - recommended_savings),
    }


def reduce_lc360_size(
    archive_path: Path | str,
    *,
    dest_archive: Path | str | None = None,
    drop_redundant_bakes: bool = True,
    drop_mesh: bool = True,
    drop_dense: bool = False,
    drop_slam: bool = False,
    drop_sfm: bool = False,
    drop_masks: bool = False,
    drop_images: bool = False,
    recompress_clouds: bool = True,
    log=print,
) -> dict:
    """Compact/strip selected heavy caches or bakes from a `.lc360` archive atomically."""
    src = Path(archive_path).resolve()
    if not src.is_file() or not is_lc360_archive(src):
        raise ValueError(f"Not a valid .lc360 project archive: {src}")

    target = Path(dest_archive).resolve() if dest_archive is not None else src
    if target.suffix.lower() != ARCHIVE_EXT:
        target = target.with_suffix(ARCHIVE_EXT)
    target.parent.mkdir(parents=True, exist_ok=True)
    before_bytes = src.stat().st_size

    drop_cats: set[str] = set()
    if drop_redundant_bakes:
        drop_cats.add("redundant_bakes")
    if drop_mesh:
        drop_cats.add("mesh")
    if drop_dense:
        drop_cats.add("dense")
    if drop_slam:
        drop_cats.add("slam")
    if drop_sfm:
        drop_cats.add("sfm")
    if drop_masks:
        drop_cats.add("masks")
    if drop_images:
        drop_cats.add("images")

    removed_files: list[str] = []
    kept_names: set[str] = set()

    tmp = target.with_name(f".{target.name}.{os.getpid()}.compact.tmp")
    try:
        with zipfile.ZipFile(src, "r") as src_zf:
            src_names = set(src_zf.namelist())
            manifest = _read_zip_json(src_zf, PROJECT_FILE) if PROJECT_FILE in src_names else {}
            stage_cache = _read_zip_json(src_zf, STAGE_CACHE_FILE) if STAGE_CACHE_FILE in src_names else {}

            with zipfile.ZipFile(
                tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            ) as dst_zf:
                for info in src_zf.infolist():
                    if info.is_dir():
                        continue
                    rel = info.filename
                    if rel in (PROJECT_FILE, STAGE_CACHE_FILE):
                        continue
                    cat = _classify_archive_member(rel)
                    if cat in drop_cats:
                        removed_files.append(rel)
                        continue
                    force_comp = None
                    if recompress_clouds and rel.lower().endswith(".ply") and info.compress_type == zipfile.ZIP_STORED:
                        force_comp = zipfile.ZIP_DEFLATED
                    _copy_zip_entry(src_zf, dst_zf, info, compress_type=force_comp)
                    kept_names.add(rel)

                if stage_cache:
                    stages = stage_cache.get("stages")
                    if isinstance(stages, dict):
                        stage_drop_map = {
                            "dense": ("dense_openmvs", "mesh_openmvs"),
                            "mesh": ("mesh_openmvs",),
                            "slam": ("slam",),
                            "sfm": ("sfm",),
                            "masks": ("masks",),
                            "images": ("frames",),
                        }
                        for dcat in drop_cats:
                            for skey in stage_drop_map.get(dcat, ()):
                                stages.pop(skey, None)
                    dst_zf.writestr(
                        STAGE_CACHE_FILE,
                        json.dumps(stage_cache, indent=2, ensure_ascii=False).encode("utf-8"),
                        compress_type=zipfile.ZIP_DEFLATED,
                        compresslevel=1,
                    )
                    kept_names.add(STAGE_CACHE_FILE)

                if manifest:
                    assets = dict(manifest.get("assets") or {})
                    if "dense" in drop_cats:
                        assets.pop("dense_cloud", None)
                        assets.pop("dense_photo_cloud", None)
                    if "mesh" in drop_cats:
                        assets.pop("mesh", None)
                        assets.pop("textured_mesh", None)
                    if "images" in drop_cats:
                        assets.pop("images", None)
                    if "masks" in drop_cats:
                        assets.pop("masks", None)
                        assets.pop("sky_masks", None)
                    # Prune any dangling asset pointer whose target was removed
                    for akey in list(assets.keys()):
                        arel = str(assets[akey] or "").rstrip("/")
                        if not arel:
                            assets.pop(akey, None)
                            continue
                        prefix = arel + "/"
                        if arel not in kept_names and not any(k.startswith(prefix) for k in kept_names):
                            assets.pop(akey, None)
                    manifest["assets"] = assets
                    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    dst_zf.writestr(
                        PROJECT_FILE,
                        json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"),
                        compress_type=zipfile.ZIP_DEFLATED,
                        compresslevel=1,
                    )
                    kept_names.add(PROJECT_FILE)

        if PROJECT_FILE in kept_names:
            report = validate_lc360_archive(tmp)
            if not report.ok:
                from raven_app.project import ManifestError
                raise ManifestError(report.errors)

        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)

    # Clear stale sync marker when compacted in place so cached workspace refreshes cleanly on next open
    if target == src:
        ws_cache = workspace_dir_for_archive(src)
        marker = ws_cache / ARCHIVE_SYNC_MARKER
        if marker.is_file():
            marker.unlink(missing_ok=True)

    after_bytes = target.stat().st_size
    freed_bytes = max(0, before_bytes - after_bytes)
    log(
        f"[+] Compacted .lc360 archive: {target.name} "
        f"({before_bytes / 1e6:.1f} MB -> {after_bytes / 1e6:.1f} MB, freed {freed_bytes / 1e6:.1f} MB)"
    )
    return {
        "path": str(target),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "freed_bytes": freed_bytes,
        "removed_files": removed_files,
        "dropped_categories": sorted(drop_cats),
    }
