"""python finish_film.py <silent.mp4> <music.wav> <out.mp4, e.g. release_v0.5.0_pt.mp4>

Adds the music at -16 LUFS, makes the phone copy (<out>_phone.mp4, 1280x720) and checks the result: size, frame rate,
frame count, length, loudness, black frames. Writes <out>_sheet.jpg, one frame per second: look at all of them.
"""
import json
import re
import subprocess
import sys
from pathlib import Path


def ff(*args):
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise SystemExit(r.stderr.decode('utf-8', 'replace')[-2000:])
    return r.stdout.decode('utf-8', 'replace'), r.stderr.decode('utf-8', 'replace')


def info(p):
    s = json.loads(ff('ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                      'stream=width,height,r_frame_rate,nb_read_packets,duration', '-of', 'json', p)[0])['streams'][0]
    return s['width'], s['height'], s['r_frame_rate'], int(s['nb_read_packets']), float(s['duration'])


if len(sys.argv) != 4:
    raise SystemExit(__doc__)
silent, music, out = sys.argv[1:]
phone, sheet = (str(Path(out).with_suffix('')) + s for s in ('_phone.mp4', '_sheet.jpg'))
fast = ['-movflags', '+faststart']
ff('ffmpeg', '-y', '-i', silent, '-i', music, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
   '-af', 'loudnorm=I=-16:TP=-1.5:LRA=7', '-ar', '48000', '-c:a', 'aac', '-b:a', '192k', *fast, out)
ff('ffmpeg', '-y', '-i', out, '-vf', 'scale=1280:720:flags=lanczos', '-c:v', 'libx264', '-preset', 'slow',
   '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'copy', *fast, phone)
w, h, rate, frames, length = info(out)
rows = -(-int(length + 1) // 8)
ff('ffmpeg', '-y', '-i', out, '-vf', f'fps=1,scale=480:-2,tile=8x{rows}', '-frames:v', '1', '-update', '1',
   '-q:v', '3', sheet)
log = ff('ffmpeg', '-hide_banner', '-nostats', '-i', out, '-vf', 'blackdetect=d=0.5:pix_th=0.06',
         '-af', 'ebur128=peak=true', '-f', 'null', '-')[1]
lufs = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', log)[-1])
peak = float(re.findall(r'Peak:\s+(-?[\d.]+) dBFS', log)[-1])
black = re.findall(r'black_start:([\d.]+) black_end:([\d.]+)', log)
source = info(silent)
problems = [text for wrong, text in (
    ((w, h, rate) != (1920, 1080, '30/1'), f'{w}x{h} {rate}'),
    (frames != source[3], f'{frames} frames, the silent render has {source[3]}'),
    (not -17.5 <= lufs <= -14, f'{lufs} LUFS'),
    (peak > -1, f'peak {peak} dBFS'),
    (black, f'black at {black}')) if wrong]
print(f'{out}: {w}x{h} {rate}, {frames} frames, {length:.2f} s, {lufs} LUFS, peak {peak} dBFS, '
      f'{Path(out).stat().st_size / 1e6:.0f} MB')
print(f'{phone}: {Path(phone).stat().st_size / 1e6:.0f} MB; contact sheet: {sheet}')
print('CHECK:', '; '.join(problems) if problems else 'ok')
sys.exit(bool(problems))
