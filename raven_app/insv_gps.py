"""Read native INSV GPS trailers without decoding video or requiring ExifTool.

53-byte GPS layout verified against ExifTool's QuickTimeStream.pl ProcessINSV.
GPS UTC is not a video presentation timestamp. Repeated fixes must not be
interpreted as a timed trajectory, and altitude datum is not declared here.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

from raven_app.insv_telemetry import trailer_record

MAGIC = b"8db42d694ccc418790edff439fe026bf"
GPS_SIDECAR_SUFFIX = ".gps.json"
GPS_RECORD = struct.Struct("<IIHcdcdcddd")
FIELDS = ("record_index", "timestamp_utc", "timestamp_epoch", "latitude_deg",
          "longitude_deg", "altitude_m", "speed_mps", "track_deg", "status",
          "valid", "unknown_uint32", "source_insv")


def gps_blocks(path):
    """Yield bounded GPS payloads from the trailer's variable-sized directory."""
    path = Path(path)
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        if size < 78:
            raise ValueError("INSV file is too short for a trailer")
        stream.seek(size - 72)
        header = stream.read(72)
        if header[-32:] != MAGIC:
            raise ValueError("Missing INSV trailer magic; unsupported or truncated file")
        length = struct.unpack_from("<I", header, 32)[0]
        if not 78 <= length <= size:
            raise ValueError("Invalid INSV trailer length")
        start, end = size - length, size - 72
        stream.seek(end - 6)
        fmt, kind, count = struct.unpack("<BBI", stream.read(6))
        if kind == 0 and fmt == 0:
            if count % 10 or count > length - 78:
                raise ValueError("Malformed INSV trailer directory")
            stream.seek(end - 6 - count)
            directory = stream.read(count)
            seen = set()
            for kind, fmt, count, offset in struct.iter_unpack("<BBII", directory):
                if not kind or not count:
                    continue
                if offset + count + 6 > length - 72:
                    raise ValueError("INSV directory entry lies outside trailer")
                if kind != 7:
                    continue
                if fmt != 0:
                    raise ValueError(f"Unsupported INSV GPS format {fmt}")
                if (offset, count) in seen:
                    continue
                seen.add((offset, count))
                stream.seek(start + offset)
                payload = stream.read(count)
                if stream.read(6) != struct.pack("<BBI", fmt, kind, count):
                    raise ValueError("INSV GPS directory/footer mismatch")
                yield payload
        else:
            # Older captures can have sequential records without a directory.
            while end > start:
                if end - start < 6:
                    raise ValueError("Truncated INSV record footer")
                stream.seek(end - 6)
                fmt, kind, count = struct.unpack("<BBI", stream.read(6))
                begin = end - 6 - count
                if begin < start:
                    raise ValueError("INSV record lies outside trailer")
                if kind == 7:
                    if fmt != 0:
                        raise ValueError(f"Unsupported INSV GPS format {fmt}")
                    stream.seek(begin)
                    yield stream.read(count)
                end = begin


def extract_gps(path):
    path = Path(path).resolve()
    rows = []
    for payload in gps_blocks(path):
        if len(payload) % GPS_RECORD.size:
            raise ValueError("Unsupported/truncated GPS payload: expected 53-byte records")
        for epoch, unknown, ms, status, lat, ns, lon, ew, speed, track, altitude in GPS_RECORD.iter_unpack(payload):
            lat = -abs(lat) if ns == b"S" else lat
            lon = -abs(lon) if ew in (b"W", b"O") else lon
            valid = (status == b"A" and ns in (b"N", b"S") and
                     ew in (b"E", b"W", b"O") and epoch > 0 and ms < 1000 and
                     all(math.isfinite(v) for v in (lat, lon, altitude, speed, track)) and
                     -90 <= lat <= 90 and -180 <= lon <= 180)
            stamp = epoch + ms / 1000
            utc = datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            rows.append(dict(zip(FIELDS, (len(rows), utc, stamp, lat, lon, altitude,
                                         speed, track, status.hex() if not status.isalpha() else status.decode("ascii", "replace"),
                                         valid, unknown, str(path)))))
    valid = [r for r in rows if r["valid"]]
    unique = {}
    for row in valid:
        key = tuple(row[k] for k in ("timestamp_epoch", "latitude_deg", "longitude_deg", "altitude_m"))
        unique.setdefault(key, row)
    fixes = sorted(unique.values(), key=lambda r: r["timestamp_epoch"])
    positions = {(r["latitude_deg"], r["longitude_deg"], r["altitude_m"]) for r in fixes}
    times = {r["timestamp_epoch"] for r in fixes}
    timed_positions = len(times) >= 3 and len(positions) >= 3
    report = {
        "source_insv": str(path), "gps_records": len(rows),
        "valid_records": len(valid), "invalid_records": len(rows) - len(valid),
        "unique_fixes": len(fixes), "duplicate_valid_records": len(valid) - len(fixes),
        "unique_timestamps": len(times), "unique_positions": len(positions),
        "gps_time_span_seconds": max(times) - min(times) if times else 0,
        "horizontal_crs": "EPSG:4326", "altitude_datum": "unspecified; retained as recorded",
        "video_time_mapping": "unverified; GPS UTC must be synchronized to video timestamps",
        "has_candidate_trajectory": timed_positions,
        "georeferencing_status": ("requires_time_sync_and_alignment_validation" if timed_positions else
                                  "location_anchor_only" if fixes else "no_valid_gps"),
        "reason": ("Validate timing, spatial extent and fit residuals before transforming geometry." if timed_positions else
                   "GPS does not supply a moving timed trajectory; heading/scale cannot be solved from these fixes." if fixes else
                   "No valid GPS fixes were decoded."),
    }
    if fixes:
        report["first_fix"] = {k: fixes[0][k] for k in ("timestamp_utc", "latitude_deg", "longitude_deg", "altitude_m")}
    return rows, fixes, report


def _info_fields(payload, wanted):
    """Integer fields of the trailer's info record (protobuf); whatever was read before damage is kept."""
    def varint(i):
        value = shift = 0
        while True:
            byte = payload[i]
            i += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value, i
    found, i = {}, 0
    try:
        while i < len(payload):
            key, i = varint(i)
            field, wire = key >> 3, key & 7
            if wire == 0:
                value, i = varint(i)
                if field in wanted:
                    found[field] = value
            elif wire == 2:
                size, i = varint(i)
                i += size
            elif wire in (1, 5):
                i += 8 if wire == 1 else 4
            else:
                break
    except IndexError:
        pass
    return found


def capture_clock(path):
    """(camera epoch at which the recording was created, seconds captured); None for what the INSV does not say."""
    try:
        info = trailer_record(path, 1)
        fields = _info_fields(info, (10, 36, 93)) if info else {}
        stamps = trailer_record(path, 6)  # a timelapse plays faster than it was captured
    except (OSError, ValueError):
        return None, None
    span = fields[93] / 1000.0 if fields.get(93) else float(fields.get(10, 0))
    if stamps and len(stamps) >= 16 and len(stamps) % 8 == 0:
        first, last = struct.unpack('<Q', stamps[:8])[0], struct.unpack('<Q', stamps[-8:])[0]
        span = (last - first) / 1e6
    return (fields[36] / 1000.0 if fields.get(36) else None), (span if span > 0 else None)


def drop_stale_start(fixes, created_epoch, span_s):
    """Fixes without the ones the app kept from before this recording.

    The first fix marks the start of the capture, so a leftover one shifts every later fix in time. The
    GPS and camera clocks can disagree by tens of seconds, hence both signs are needed: a fix from before
    the recording was created, in a track that lasts longer than the recording itself.
    """
    if created_epoch is None or span_s is None:
        return fixes
    while (len(fixes) > 1 and fixes[0]['timestamp_epoch'] < created_epoch - 1.0
           and fixes[-1]['timestamp_epoch'] - fixes[0]['timestamp_epoch'] > span_s + 2.0):
        fixes = fixes[1:]
    return fixes


def capture_fixes(path):
    """Fixes of the capture itself, oldest first, from an INSV that still has its trailer."""
    return drop_stale_start(extract_gps(path)[1], *capture_clock(path))


def export_gps(path, output, formats=None):
    """Export selected metadata formats; never infer a cloud transform or clock offset."""
    selected = set(('csv', 'gpx') if formats is None else formats)
    if not selected or not selected <= {'csv', 'gpx', 'geojson'}:
        raise ValueError('Select one or more GPS formats: csv, gpx, geojson')
    rows, fixes, report = extract_gps(path)
    return write_gps_files(path, rows, fixes, report, output, selected)


def write_gps_files(path, rows, fixes, report, output, selected, fields=FIELDS, source_key="source_insv",
                    time_mapping="GPS UTC; video mapping unverified"):
    """Write the CSV / GPX / GeoJSON exports of already decoded fixes (shared with the scanner GPS)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for filename, records in ((("gps_raw.csv", rows), ("gps.csv", fixes)) if 'csv' in selected else ()):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        files[filename] = str((output / filename).resolve())
    namespace = "http://www.topografix.com/GPX/1/1"
    ET.register_namespace("", namespace)
    def tag(name):
        return f"{{{namespace}}}{name}"
    root = ET.Element(tag("gpx"), version="1.1", creator="LidarCamera360")
    if fixes:
        track = ET.SubElement(root, tag("trk"))
        ET.SubElement(track, tag("name")).text = Path(path).name
        segment = ET.SubElement(track, tag("trkseg"))
        for row in fixes:
            point = ET.SubElement(segment, tag("trkpt"), lat=str(row["latitude_deg"]), lon=str(row["longitude_deg"]))
            ET.SubElement(point, tag("ele")).text = str(row["altitude_m"])
            ET.SubElement(point, tag("time")).text = row["timestamp_utc"]
    if 'gpx' in selected:
        ET.ElementTree(root).write(output / "gps.gpx", encoding="utf-8", xml_declaration=True)
        files['gps.gpx'] = str((output / 'gps.gpx').resolve())
    if 'geojson' in selected:
        # RFC 7946 positions are longitude/latitude. Unknown GPS height datum is
        # a property, not an asserted WGS84 ellipsoidal third ordinate.
        features = [
            {'type': 'Feature', 'geometry': {'type': 'Point',
                'coordinates': [r['longitude_deg'], r['latitude_deg']]},
             'properties': {'kind': 'gps_fix', 'timestamp_utc': r['timestamp_utc'],
                'timestamp_epoch': r['timestamp_epoch'], 'altitude_m': r['altitude_m'],
                'altitude_datum': 'unspecified', source_key: str(Path(path).resolve()),
                **({'fix_quality': r['fix_quality']} if r.get('fix_quality') is not None else {})}}
            for r in fixes]
        segments, segment = [], []
        previous = None
        for r in fixes:
            if previous is not None and (r['timestamp_epoch'] - previous['timestamp_epoch'] > 10 or
                    abs(r['longitude_deg'] - previous['longitude_deg']) > 180):
                if len(segment) >= 2:
                    segments.append(segment)
                segment = []
            segment.append([r['longitude_deg'], r['latitude_deg']])
            previous = r
        if len(segment) >= 2:
            segments.append(segment)
        for segment in segments:
            features.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': segment},
                             'properties': {'kind': 'gps_track', 'max_gap_seconds': 10,
                                            'time_mapping': time_mapping}})
        (output / 'gps.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': features},
            indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        files['gps.geojson'] = str((output / 'gps.geojson').resolve())
    report['selected_formats'] = sorted(selected)
    report['output_files'] = files
    (output / "gps_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def read_gps_sidecar(video: str | Path):
    """(fixes, capture_origin_s) kept beside a trimmed video, or None if it has none."""
    sidecar = Path(str(video) + GPS_SIDECAR_SUFFIX)
    if not sidecar.is_file():
        return None
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    return data["fixes"], float(data["capture_origin_s"])


def write_gps_sidecar(source_video: str | Path, output_video: str | Path, start_sec: float) -> Path | None:
    """Keep a video's GPS with a trimmed copy whose t=0 is `start_sec` into the source.

    Trimming drops the INSV trailer. A source without GPS is ordinary, so it just leaves no sidecar.
    """
    try:
        fixes, origin = read_gps_sidecar(source_video) or (capture_fixes(source_video), 0.0)
    except (OSError, ValueError):
        return None
    if not fixes:
        return None
    sidecar = Path(str(output_video) + GPS_SIDECAR_SUFFIX)
    sidecar.write_text(json.dumps({"fixes": fixes, "capture_origin_s": origin + float(start_sec)}), encoding="utf-8")
    return sidecar
