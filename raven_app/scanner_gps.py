"""GPS / RTK recorded by the scanner itself (3DMakerPro Raven Max: GPS_*.bag and RTK_*.bin).

Two sources are read:

* ``GPS_*.bag`` (ROS1): messages found by *type*, not topic name: ``sensor_msgs/NavSatFix``,
  ``gps_common/GPSFix``, ``nmea_msgs/Sentence`` and ``std_msgs/String`` carrying NMEA.
* ``RTK_*.bin`` / ``.nmea`` / ``.txt``: plain NMEA text (GGA + RMC), checksum verified.  The GGA
  quality is kept: 4 = RTK fixed, 5 = RTK float, 1 = autonomous, 2 = DGPS.

An empty bag or a receiver without fix is an ordinary result (``status == 'no_valid_gps'`` with counts and
a reason), never an exception, so a workflow keeps running.

Time.  Fix times must land on the SLAM trajectory clock, which is the LiDAR bag's header clock.
``timestamp_epoch`` of a fix is on the GPS source's own clock and ``utc_minus_trajectory_clock_s`` (``D``)
converts: ``t_trajectory = timestamp_epoch - D``.

* Bag: ``timestamp_epoch`` is the message's *record* time (host clock); ``D`` is the LiDAR bag's
  record-minus-header offset (``bag_io.bag_clock_offset``, IMU topic, else cloud).
* NMEA file: it has no host time, but its epochs (one per GGA/RMC pair, fix or not) are uniform and span the
  LiDAR bag, so epoch ``k`` of ``n`` is first placed at ``start + k * span / (n - 1)``; ``D`` is the median of
  (UTC - that estimate) over the valid fixes, which are then placed by their own UTC.  This is an assumption
  (the receiver was recording for the whole LiDAR bag) and is recorded in the report.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

KNOTS_TO_MPS = 0.514444
NMEA_SUFFIXES = ('.bin', '.nmea', '.txt', '.log', '.rtk')
RTK_QUALITIES = (4, 5)
# Best first: RTK fixed, RTK float, PPS, DGPS, autonomous, then estimated / manual / simulated.
_QUALITY_RANK = {4: 6, 5: 5, 3: 4, 2: 3, 1: 2}


def quality_rank(quality) -> int:
    return _QUALITY_RANK.get(int(quality or 0), 1 if quality else 0)


FIX_FIELDS = ('record_index', 'timestamp_utc', 'timestamp_epoch', 'latitude_deg', 'longitude_deg',
              'altitude_m', 'speed_mps', 'track_deg', 'fix_quality', 'num_sats', 'hdop', 'source_gps')
_NAVSAT_QUALITY = {0: 1, 1: 2, 2: 2}      # NavSatFix status: fix, SBAS fix, GBAS fix -> GGA quality


# -- discovery -------------------------------------------------------------------------------------
def find_adjacent_gps_files(bag_path) -> List[Path]:
    """GPS candidates next to a LiDAR bag by the IMAGE-bag naming rules: GPS_xxx.bag, RTK_xxx.bin, then
    any ``*gps*`` / ``*rtk*`` file of a known suffix.  The GPS bag comes first; the list may be empty."""
    if not bag_path:
        return []
    bag = Path(bag_path).resolve()
    parent = bag.parent
    if not parent.is_dir():
        return []
    name = bag.name
    suffix_of = None
    for prefix in ('LIDAR_', 'PCL_'):
        if name.startswith(prefix):
            suffix_of = name[len(prefix):]
    found: List[Path] = []

    def add(path):
        if path.is_file() and path.resolve() != bag and path not in found:
            found.append(path)

    if suffix_of is not None:
        stem = Path(suffix_of).stem
        add(parent / ('GPS_' + suffix_of))
        for ext in NMEA_SUFFIXES:
            add(parent / ('RTK_' + stem + ext))
            add(parent / ('GPS_' + stem + ext))
    elif 'lidar' in name.lower():
        stem = Path(re.sub(r'lidar', 'gps', name, flags=re.IGNORECASE)).stem
        for ext in ('.bag',) + NMEA_SUFFIXES:
            add(parent / (stem + ext))
    for pattern in ('GPS_*.bag', 'RTK_*.*', 'GPS_*.*'):
        for path in sorted(parent.glob(pattern)):
            if path.suffix.lower() == '.bag' or path.suffix.lower() in NMEA_SUFFIXES:
                add(path)
    found.sort(key=lambda p: (p.suffix.lower() != '.bag', ))   # stable: bag first
    return found


def find_adjacent_gps_file(bag_path) -> Optional[Path]:
    files = find_adjacent_gps_files(bag_path)
    return files[0] if files else None


def gps_source_signature(paths: Sequence) -> str:
    """Cheap identity of the GPS inputs (path, size, mtime): a cache must not outlive a changed source."""
    parts = []
    for path in paths or ():
        try:
            stat = Path(path).stat()
            parts.append(f'{Path(path).resolve()}|{stat.st_size}|{stat.st_mtime_ns}')
        except OSError:
            parts.append(f'{path}|missing')
    return ';'.join(parts)


# -- NMEA ------------------------------------------------------------------------------------------
def nmea_checksum_ok(sentence: str) -> bool:
    """True when ``$...*HH`` carries the XOR checksum of its body."""
    sentence = sentence.strip()
    if not sentence.startswith(('$', '!')) or '*' not in sentence:
        return False
    body, _, given = sentence[1:].rpartition('*')
    try:
        expected = int(given[:2], 16)
    except ValueError:
        return False
    check = 0
    for char in body:
        check ^= ord(char)
    return check == expected


def _coordinate(value: str, hemisphere: str) -> Optional[float]:
    if not value or not hemisphere:
        return None
    match = re.fullmatch(r'(\d{2,3})(\d{2}\.\d+|\d{2})', value)
    if not match:
        return None
    degrees = float(match.group(1)) + float(match.group(2)) / 60.0
    return -degrees if hemisphere.upper() in ('S', 'W') else degrees


def _number(value: str) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clock(value: str) -> Optional[float]:
    match = re.fullmatch(r'(\d{2})(\d{2})(\d{2}(?:\.\d+)?)', value or '')
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3)) if match else None


def parse_nmea_sentence(sentence: str) -> Optional[Dict[str, Any]]:
    """Fields of a GGA or RMC sentence (any talker), None for other sentences."""
    body = sentence.strip()[1:].split('*')[0]
    fields = body.split(',')
    kind = fields[0][-3:] if fields and len(fields[0]) >= 5 else ''
    if kind == 'GGA' and len(fields) >= 10:
        quality = _number(fields[6])
        return {'type': 'GGA', 'time_s': _clock(fields[1]), 'lat': _coordinate(fields[2], fields[3]),
                'lon': _coordinate(fields[4], fields[5]), 'quality': int(quality) if quality is not None else 0,
                'num_sats': int(_number(fields[7]) or 0), 'hdop': _number(fields[8]), 'alt': _number(fields[9])}
    if kind == 'RMC' and len(fields) >= 10:
        date = fields[9]
        return {'type': 'RMC', 'time_s': _clock(fields[1]), 'valid': fields[2] == 'A',
                'lat': _coordinate(fields[3], fields[4]), 'lon': _coordinate(fields[5], fields[6]),
                'speed_mps': (_number(fields[7]) or 0.0) * KNOTS_TO_MPS, 'track_deg': _number(fields[8]) or 0.0,
                'date': date if re.fullmatch(r'\d{6}', date or '') else None}
    return None


class _EpochBuilder:
    """Groups GGA/RMC sentences into epochs: a repeated sentence type starts the next epoch."""

    def __init__(self):
        self.epochs: List[Dict[str, Any]] = []
        self.counts = {'sentences': 0, 'bad_checksum': 0, 'gga': 0, 'rmc': 0}

    def add(self, text: str, host_time: Optional[float] = None) -> None:
        text = text.strip()
        if not text.startswith('$'):
            return
        self.counts['sentences'] += 1
        if not nmea_checksum_ok(text):
            self.counts['bad_checksum'] += 1
            return
        parsed = parse_nmea_sentence(text)
        if parsed is None:
            return
        key = parsed['type']
        self.counts[key.lower()] += 1
        if not self.epochs or key in self.epochs[-1]:
            self.epochs.append({})
        self.epochs[-1][key] = parsed
        if host_time is not None:
            self.epochs[-1].setdefault('host_time', host_time)


def _epoch_fix(epoch: Dict[str, Any], date: Optional[str], fallback_date: Optional[datetime]) -> Optional[Dict[str, Any]]:
    """A fix from one epoch (needs a GGA with quality > 0 and a position), or None."""
    gga, rmc = epoch.get('GGA'), epoch.get('RMC')
    if gga is None or gga['quality'] <= 0 or gga['lat'] is None or gga['lon'] is None:
        return None
    if not (-90 <= gga['lat'] <= 90 and -180 <= gga['lon'] <= 180):
        return None
    seconds = gga['time_s'] if gga['time_s'] is not None else (rmc or {}).get('time_s')
    utc = None
    if seconds is not None:
        if date:
            day = datetime(2000 + int(date[4:6]), int(date[2:4]), int(date[0:2]), tzinfo=timezone.utc)
        elif fallback_date is not None:
            day = fallback_date.replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            day = None
        if day is not None:
            utc = day.timestamp() + seconds
    return {'utc': utc, 'latitude_deg': gga['lat'], 'longitude_deg': gga['lon'],
            'altitude_m': gga['alt'] if gga['alt'] is not None else 0.0, 'fix_quality': gga['quality'],
            'num_sats': gga['num_sats'], 'hdop': gga['hdop'],
            'speed_mps': (rmc or {}).get('speed_mps', 0.0), 'track_deg': (rmc or {}).get('track_deg', 0.0)}


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _finish_fix(fix: Dict[str, Any], epoch: float, index: int, source: str) -> Dict[str, Any]:
    fix = dict(fix)
    fix.pop('utc', None)
    fix.update(record_index=index, timestamp_epoch=float(epoch), timestamp_utc=_iso(epoch), source_gps=source)
    return fix


# -- readers ---------------------------------------------------------------------------------------
def _read_nmea_epochs(builder: _EpochBuilder, fallback_date: Optional[datetime]):
    """(epoch dicts, [(epoch index, fix with 'utc')]) with the date of each fix from the latest RMC."""
    fixes, date = [], None
    for index, epoch in enumerate(builder.epochs):
        rmc = epoch.get('RMC')
        if rmc and rmc.get('date'):
            date = rmc['date']
        fix = _epoch_fix(epoch, date, fallback_date)
        if fix is not None and fix['utc'] is not None:
            fixes.append((index, fix))
    return fixes


def _summary(builder: _EpochBuilder, extra: Dict[str, Any]) -> Dict[str, Any]:
    qualities: Dict[str, int] = {}
    for epoch in builder.epochs:
        gga = epoch.get('GGA')
        if gga:
            qualities[str(gga['quality'])] = qualities.get(str(gga['quality']), 0) + 1
    return {**builder.counts, 'epochs': len(builder.epochs), 'epochs_by_quality': qualities, **extra}


def _read_nmea_file(path: Path, lidar_span, fallback_date) -> Dict[str, Any]:
    builder = _EpochBuilder()
    with path.open('r', encoding='ascii', errors='replace') as stream:
        for line in stream:
            builder.add(line)
    placed = _read_nmea_epochs(builder, fallback_date)
    n = len(builder.epochs)
    counts = _summary(builder, {})
    fixes: List[Dict[str, Any]] = []
    timing: Dict[str, Any] = {'kind': 'nmea_epoch_index', 'utc_minus_trajectory_clock_s': None}
    if lidar_span is not None and n >= 2 and placed:
        start, end = lidar_span
        step = (end - start) / (n - 1)
        deltas = [fix['utc'] - (start + index * step) for index, fix in placed]
        timing.update(utc_minus_trajectory_clock_s=float(np.median(deltas)),
                      assumption=('the file has no host time: its epochs, with or without fix, are taken to '
                                  'be uniform over the LiDAR bag; valid fixes are placed by their UTC at the '
                                  'median offset from that estimate'),
                      residual_s=float(np.std(deltas)), lidar_span_s=float(end - start))
    elif lidar_span is None:
        timing['assumption'] = 'no LiDAR bag given; the fixes cannot be placed on the trajectory clock'
    for k, (index, fix) in enumerate(placed):
        fixes.append(_finish_fix(fix, fix['utc'], k, path.name))
    return {'fixes': fixes, 'counts': counts, 'timing': timing}


_NMEA_MESSAGE_TYPES = ('nmea_msgs/msg/Sentence', 'std_msgs/msg/String')


def _read_bag(path: Path, lidar_offset: Optional[float], fallback_date) -> Dict[str, Any]:
    from rosbags.highlevel import AnyReader
    from raven_app.bag_io import stamp
    builder = _EpochBuilder()
    raw_fixes: List[Dict[str, Any]] = []
    messages, types = 0, {}
    try:
        with AnyReader([path]) as reader:
            wanted = [c for c in reader.connections
                      if c.msgtype.endswith(('/NavSatFix', '/GPSFix')) or c.msgtype in _NMEA_MESSAGE_TYPES]
            types = {c.topic: c.msgtype for c in wanted}
            for c, ts, raw in reader.messages(connections=wanted):
                messages += 1
                msg = reader.deserialize(raw, c.msgtype)
                record_time = ts * 1e-9
                if c.msgtype.endswith('/NavSatFix') or c.msgtype.endswith('/GPSFix'):
                    status = int(msg.status.status)
                    lat, lon = float(msg.latitude), float(msg.longitude)
                    alt = float(msg.altitude)
                    if status < 0 or not (math.isfinite(lat) and math.isfinite(lon)) or (lat == 0 and lon == 0):
                        raw_fixes.append(None)
                        continue
                    header = stamp(msg) if hasattr(msg, 'header') else 0.0
                    fix = {'latitude_deg': lat, 'longitude_deg': lon,
                           'altitude_m': alt if math.isfinite(alt) else 0.0,
                           'fix_quality': _NAVSAT_QUALITY.get(status, 1),
                           'num_sats': int(getattr(msg.status, 'satellites_used', 0) or 0), 'hdop': None,
                           'speed_mps': float(getattr(msg, 'speed', 0.0) or 0.0),
                           'track_deg': float(getattr(msg, 'track', 0.0) or 0.0),
                           'record_time': record_time,
                           'header_time': header if 1e9 < header < 4e9 else None}
                    raw_fixes.append(fix)
                else:
                    text = getattr(msg, 'sentence', None) or getattr(msg, 'data', '')
                    builder.add(str(text), host_time=record_time)
    except Exception as exc:   # damaged bag: reported, never raised
        return {'fixes': [], 'counts': {'messages': messages, 'error': str(exc)},
                'timing': {'kind': 'bag_record_time', 'utc_minus_trajectory_clock_s': None}}
    day = fallback_date
    fixes = []
    for fix in raw_fixes:
        if fix is None:
            continue
        fixes.append(fix)
    for index, fix in _read_nmea_epochs(builder, fallback_date):
        host = builder.epochs[index].get('host_time')
        if host is not None:
            fix['record_time'] = host
            fix['header_time'] = fix['utc']
            fixes.append(fix)
    fixes.sort(key=lambda f: f['record_time'])
    out = []
    for k, fix in enumerate(fixes):
        item = _finish_fix(fix, fix['record_time'], k, path.name)
        item.pop('record_time', None)
        item.pop('header_time', None)
        if fix.get('header_time') is not None:
            item['timestamp_utc'] = _iso(fix['header_time'])
        out.append(item)
    counts = _summary(builder, {'messages': messages, 'topics': types,
                                'navsat_messages': len(raw_fixes), 'navsat_without_fix': raw_fixes.count(None)})
    timing = {'kind': 'bag_record_time', 'utc_minus_trajectory_clock_s': lidar_offset,
              'assumption': 'GPS and LiDAR bags were recorded on the same host: record time minus the LiDAR '
                            'bag record-minus-header offset'}
    return {'fixes': out, 'counts': counts, 'timing': timing}


def read_scanner_gps(path, lidar_bag=None) -> Dict[str, Any]:
    """Read a GPS bag or an NMEA file.

    Returns a report: ``status`` ('ok' or 'no_valid_gps'), ``reason``, ``kind`` ('bag'/'nmea'), ``counts``,
    ``fixes`` (dicts with ``timestamp_epoch``, ``timestamp_utc``, ``latitude_deg``, ``longitude_deg``,
    ``altitude_m``, ``speed_mps``, ``track_deg``, ``fix_quality``...), ``best_quality``, ``rtk`` (any RTK
    fixed/float fix) and ``timing`` (see the module docstring).  Never raises for an empty or fix-less file.
    """
    path = Path(path)
    report: Dict[str, Any] = {'status': 'no_valid_gps', 'source_gps': str(path.resolve()) if path.exists() else str(path),
                              'kind': 'bag' if path.suffix.lower() == '.bag' else 'nmea', 'fixes': [],
                              'counts': {}, 'best_quality': 0, 'rtk': False, 'reason': ''}
    if not path.is_file():
        report['reason'] = f'GPS file not found: {path}'
        return report
    lidar_offset, lidar_span = None, None
    fallback_date = None
    if lidar_bag and Path(lidar_bag).is_file():
        from raven_app.bag_io import bag_clock_offset
        clock = bag_clock_offset(lidar_bag)
        if clock is not None:
            lidar_offset = clock['offset_s']
            lidar_span = (clock['start_record_s'] - lidar_offset, clock['end_record_s'] - lidar_offset)
            fallback_date = datetime.fromtimestamp(clock['start_record_s'], timezone.utc)
    try:
        result = (_read_bag(path, lidar_offset, fallback_date) if report['kind'] == 'bag'
                  else _read_nmea_file(path, lidar_span, fallback_date))
    except OSError as exc:
        report['reason'] = f'GPS file unreadable: {exc}'
        return report
    fixes = result['fixes']
    report.update(counts=result['counts'], timing=result['timing'], fixes=fixes)
    if fixes:
        report.update(status='ok', best_quality=max((f['fix_quality'] for f in fixes), key=quality_rank),
                      rtk=any(f['fix_quality'] in RTK_QUALITIES for f in fixes),
                      reason='')
    else:
        counts = result['counts']
        if report['kind'] == 'bag' and not counts.get('messages'):
            report['reason'] = 'The GPS bag holds no GPS or NMEA messages (empty recording).'
        elif counts.get('error'):
            report['reason'] = f"The GPS bag could not be read ({counts['error']})."
        else:
            report['reason'] = (f"{counts.get('epochs', 0)} GPS epochs were recorded but none has a fix "
                                f"(GGA quality 0: the receiver never acquired a position).")
    return report


def scanner_gps_info(report: Dict[str, Any], target_crs: Optional[str] = None) -> Dict[str, Any]:
    """The ``calculate_insv_gps`` structure for a ``read_scanner_gps`` report (``records`` empty if no fix).

    Extra keys: ``source_gps``, ``source_kind`` ('scanner_bag'/'scanner_nmea'), ``best_quality``, ``rtk``,
    ``utc_minus_trajectory_clock_s``, ``timing`` and, without fixes, ``status``/``reason``.
    """
    from raven_app.georeference import build_gps_info
    meta = {'source_gps': report['source_gps'], 'source_kind': f"scanner_{report['kind']}",
            'best_quality': report['best_quality'], 'rtk': report['rtk'], 'status': report['status'],
            'reason': report['reason'], 'counts': report['counts'], 'timing': report.get('timing') or {},
            'utc_minus_trajectory_clock_s': (report.get('timing') or {}).get('utc_minus_trajectory_clock_s')}
    if not report['fixes']:
        return {'records': [], 'total_fixes': 0, **meta}
    info = build_gps_info(report['fixes'], source_name=Path(report['source_gps']).name, target_crs=target_crs)
    info.update(meta)
    return info


def scanner_gps_timing(gps_info: Dict[str, Any], trajectory_t0: float) -> Dict[str, Optional[float]]:
    """``dt_sync`` and ``capture_origin_s`` for ``true_north`` so scanner fixes land on the trajectory.

    ``true_north._timed_fixes`` places a fix at ``epoch - min(epoch) - capture_origin_s - dt_sync`` seconds
    after the first pose; with ``t_trajectory = epoch - D`` that needs
    ``capture_origin_s = D + t0 - min(epoch)`` and ``dt_sync = 0``.  Without ``D`` both are None (the
    fixes are then paired assuming both recordings started together).
    """
    offset = gps_info.get('utc_minus_trajectory_clock_s')
    records = gps_info.get('records') or []
    if offset is None or not records:
        return {'dt_sync': None, 'capture_origin_s': None}
    first = min(float(r['timestamp_epoch']) for r in records)
    return {'dt_sync': 0.0, 'capture_origin_s': float(offset) + float(trajectory_t0) - first}


def export_scanner_gps(report: Dict[str, Any], output, formats=('geojson', 'gpx', 'csv')) -> Dict[str, Any]:
    """CSV / GPX / GeoJSON of a scanner GPS report in ``output`` plus ``gps_report.json`` (as the INSV export)."""
    import json
    from raven_app.insv_gps import write_gps_files
    selected = set(formats)
    if not selected or not selected <= {'csv', 'gpx', 'geojson'}:
        raise ValueError('Select one or more GPS formats: csv, gpx, geojson')
    fixes = report['fixes']
    times = {f['timestamp_epoch'] for f in fixes}
    positions = {(f['latitude_deg'], f['longitude_deg']) for f in fixes}
    summary = {
        'source_gps': report['source_gps'], 'source_kind': f"scanner_{report['kind']}",
        'status': 'complete' if fixes else 'no_valid_gps', 'reason': report['reason'],
        'counts': report['counts'], 'gps_records': len(fixes), 'valid_records': len(fixes),
        'unique_fixes': len(fixes), 'unique_timestamps': len(times), 'unique_positions': len(positions),
        'best_quality': report['best_quality'], 'rtk': report['rtk'], 'timing': report.get('timing'),
        'horizontal_crs': 'EPSG:4326', 'altitude_datum': 'unspecified; retained as recorded',
        'georeferencing_status': ('requires_time_sync_and_alignment_validation'
                                  if len(times) >= 3 and len(positions) >= 3 else
                                  'location_anchor_only' if fixes else 'no_valid_gps'),
        'geometry_transformed': False}
    output = Path(output)
    if fixes:
        result = write_gps_files(report['source_gps'], fixes, fixes, summary, output, selected, fields=FIX_FIELDS,
                                 source_key='source_gps', time_mapping='scanner clock; mapped to the LiDAR clock')
        return result
    output.mkdir(parents=True, exist_ok=True)
    summary.update(selected_formats=sorted(selected), output_files={})
    (output / 'gps_report.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                                            encoding='utf-8')
    return summary


# -- source choice ---------------------------------------------------------------------------------
def choose_gps_source(scanner_info: Optional[Dict[str, Any]], insv_info: Optional[Dict[str, Any]]):
    """('scanner_rtk' | 'insv' | 'scanner', info) by priority: scanner RTK fixes (quality 4/5), then the
    INSV GPS, then other scanner fixes; (None, None) when nobody has a fix."""
    if scanner_info and scanner_info.get('records') and scanner_info.get('rtk'):
        return 'scanner_rtk', _rtk_only(scanner_info)
    if insv_info and insv_info.get('records'):
        return 'insv', insv_info
    if scanner_info and scanner_info.get('records'):
        return 'scanner', scanner_info
    return None, None


def _rtk_only(info: Dict[str, Any]) -> Dict[str, Any]:
    """Scanner info restricted to its RTK fixed/float fixes (they are the ones worth anchoring to)."""
    records = [r for r in info['records'] if r.get('fix_quality') in RTK_QUALITIES]
    if len(records) == len(info['records']):
        return info
    from raven_app.georeference import build_gps_info
    fixes = [{'timestamp_epoch': r['timestamp_epoch'], 'timestamp_utc': r['datetime_utc'],
              'latitude_deg': r['latitude'], 'longitude_deg': r['longitude'], 'altitude_m': r['altitude_m'],
              'speed_mps': r['speed_mps'], 'track_deg': r['track_deg'], 'fix_quality': r['fix_quality']}
             for r in records]
    rebuilt = build_gps_info(fixes, source_name=records[0]['source'])
    rebuilt.update({k: v for k, v in info.items() if k not in rebuilt and k != 'records'})
    return rebuilt
