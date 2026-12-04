# Release film

1920x1080, 30 fps, 45–60 s, no narration, text on screen in English and Portuguese, synthesized music. Made with
[fframes](https://fframes.studio) (Rust + SVG, MIT) in `promo/<v>/film/`, from real footage only.

Commands run in `promo/<v>/film/`; `$S` and `<v>` are as in [SKILL.md](../SKILL.md).

Order of work: storyboard → footage → scenes → music → render → finish → watch. About half a day when the footage exists.

## 1. Storyboard

Write it first, as a table in `film/README.md`: scene, start–end, what is seen, text EN, text PT, source of each number.

- One idea per scene, 5–9 s: a hook with the headline (0–6 s), 3–5 features by importance, an end card (4 s or more: logo,
  version, GitHub link, "free for Windows").
- Order features by what the viewer can *see*: before/after, the same camera path over LiDAR → dense → mesh, then the UI.
- Every number on screen comes from a run on a real dataset and is written the same in the release notes. Compare like
  with like (same walk, same steps) and say so in the caption.
- Headline ≤ 2 lines, caption ≤ 2 short lines, at least 26 px on screen; people watch muted on a phone.
- Show the dataset credit on the first footage scene and the first scene of each new dataset.

Show the storyboard to the user before rendering footage. It is cheap to change here and expensive later.

## 2. Footage

Everything is read from the project's outputs and written to `promo/<v>/film/`; never into a dataset folder.

**Camera paths.** One `keys.json` (time, eye, target, in the capture's frame, metres) for all clips, so that the cloud, the
mesh and the textured mesh can be cut on the same frame:

```bash
python $S/camera_path.py footage_src/keys.json footage_src          # path_<name>.npz, 30 fps
```

Keep the path inside the mapped walk, about 1 m above the ground, slow (≤ 1.2 m/s), hfov 60–75. Render 3 drafts first
(start, middle, end) and look for holes, black strips at the frame edges and floating blobs; move the path, not the crop.

**Point clouds** (torch, CUDA) and **meshes** (Blender 5.3, about 0.3 s a frame):

```bash
python $S/points_film.py <cloud.ply> footage_src/path_b.npz frames/b_lidar --radius 0.02
python $S/points_film.py <dense.ply> footage_src/path_b.npz frames/b_dense --size 2
"/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -P $S/mesh_film.py -- <mesh.glb> footage_src/path_b.npz <abs path>/frames/b_tex tex 0 271 1
```

`clay` instead of `tex` shows the bare geometry. Drafts: add `0 271 90` (step) and a scale of 25. Use absolute Windows
paths with Blender. 3DGS fly-throughs and before/after pairs come from the user, or from held-out photos of a training
run (photos left out of the training, same step count on both sides).

**Encode** each folder to a clip cut to the length of its scene (add `-start_number` when it starts later):

```bash
ffmpeg -framerate 30 -i frames/b_tex/%05d.jpg -c:v libx264 -crf 15 -preset medium -pix_fmt yuv420p -g 15 -color_range tv -vf "scale=in_range=pc:out_range=tv" footage/b_tex.mp4
```

**Privacy pass.** Look at every clip for faces, plates and shop signs. Faces and plates must be gone (mask them in the
capture, move the camera, or choose another clip). Frames stay local; only the finished film is shown.

## 3. fframes project

Copy `src/`, `media/` and `Cargo.toml` of the previous film (not `target/`, `frames/`, `footage/` or the videos) and
change the scenes. `src/lib.rs` has the scenes and helpers (texts as EN/PT pairs, decimal comma in PT,
fade, wipe, counters); `src/main.rs` adds `--lang en|pt` and reads `footage/` at run time, so a scene without its clip
still renders on the plain backdrop.

Environment (PowerShell). `CARGO_TARGET_DIR` points at an earlier film to reuse the compiled Skia (first build ~20 min):

```powershell
$env:FFMPEG_DIR="$env:USERPROFILE\tools\<ffmpeg 9.0 shared build>"
$env:LIBCLANG_PATH="C:\Program Files\LLVM\bin"
$env:PATH="$env:FFMPEG_DIR\bin;$env:PATH"
$env:CARGO_TARGET_DIR="..\..\<previous version>\film\target"
cmd /c "cargo run --offline --release -- inspect 2>&1"
```

| Command | Use |
|---|---|
| `timeline`, `inspect` | scene times; layout problems |
| `frame 10.5s -o <dir>` (with `--lang pt` first) | one still |
| `strip` | contact sheet |
| `preview` | window for the user |
| `--lang en render -o silent_en.mp4`, `--lang pt render -o silent_pt.mp4` | final, ~20 s each on the GPU |

- The video codecs stay off on Windows (see `Cargo.toml`); fframes uses the FFmpeg above.
- New machine: `cargo install --locked cargo-fframes`, LLVM (`winget install LLVM.LLVM`), an FFmpeg 9.0 **shared** build.
  Agent skill: `npx skills add https://fframes.studio`. Ask before installing any of it.
- `Cargo.lock`: make it with `cargo generate-lockfile --offline`, then pin
  `cargo update --offline -p <crate> --precise 1.4.0` for `fframes-media`, `fframes-media-dir-macro` and `svgr-macro`.
  Newer ones pull a second `usvgr` and the build fails with E0308 (`cargo tree --offline -i usvgr` must show one).

Traps:

- A glyph missing from the embedded fonts (for example "→") draws nothing: use words.
- `start_from` delays a clip, it does not seek, and short clips loop: cut the footage to the scene.
- A caption must be true on every frame it covers: switch it with the picture, not with the scene.
- Portuguese is longer: check every text box in both languages.
- A thin vertical line at a wipe is the wipe edge, not a defect.
- Long Rust sources do not survive a Bash heredoc on Windows: write files with the Write tool.

## 4. Music

Original, made by code, so there is no licence to clear. Give it the times of the storyboard:

```bash
python $S/make_music.py footage/music.wav --duration 55 --full 12.1 --drive 24.1 --lift 43.4 --end 50.6 --seed 5 --key 2
```

It prints where the bars land. If a cut is more than 0.3 s from its bar, move `--bar` or the scene. New seed and key for
each release.

## 5. Finish and check

```bash
python $S/finish_film.py silent_en.mp4 footage/music.wav release_<v>.mp4
python $S/finish_film.py silent_pt.mp4 footage/music.wav release_<v>_pt.mp4
```

Adds the music at about -16 LUFS, makes the phone copy (1280x720, ~15 MB) and checks size, 30 fps, frame count, loudness
(-17.5 to -14 LUFS, peak under -1 dBFS) and black gaps. Then, by eye:

1. Open both `_sheet.jpg`: spelling, cut-off text, empty frames, wrong numbers, credit present.
2. Watch both films once with sound, at full size and on the phone copy.
3. Compare each number with `docs/releases/<v>.md`.
4. `python $S/check_release.py <v>` reads the film's texts too.
5. Send the user the phone copies with a list of what to look at (faces, permission to show the dataset, claims).

Keep `footage_src/` and `footage/`; `frames/` can be deleted when the user says so (1 GB or more).
