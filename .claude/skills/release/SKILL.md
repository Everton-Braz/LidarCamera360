---
name: release
description: 'Ship a LidarCamera360 release end to end and make its video: real-dataset tests, version and notes, build, package, smoke tests, checksums, GitHub release with binaries, then the promo kit (UI captures, banners, fframes release film EN/PT with footage and music) and the copy for LinkedIn, Facebook and X. Use when the user says "release", "lançar", "publicar versão", "gerar binário", "vídeo do release", "fazer o vídeo", "film", "banner", "post do release", or names a version like v0.5.0.'
---

# Release LidarCamera360

Work in this order. Each phase ends with something the user can check.

| Phase | Ends with |
|---|---|
| 1. Ready? | tests pass, the user's datasets pass, notes written |
| 2. Binaries | zip + portable exe in `dist/`, smoke-tested, SHA-256 in the notes |
| 3. Promo kit | film EN and PT, banners, posts, all viewed |
| 4. Publish | **only after an explicit yes** |
| 5. Posting | the user posts, Claude drafts |

The video can be made alone (phase 3 only): go straight to [references/film.md](references/film.md).

`<v>` below is the version with the v, for example `v0.5.0`. Commands are Bash (Git Bash), from the repository root, after
`S=$(git rev-parse --show-toplevel)/.claude/skills/release/scripts`.

## Rules

- **Ask first, every time:** push, tag push, GitHub release, any post, installing a tool, deleting anything that is
  not a temporary file of this work. "Prepare the release" is not a yes to publish. A yes covers one step.
- **The app is free and stands alone.** No text, image, video or post may mention any other product. The only names that
  appear are the credits: what is bundled (OpenMVS, AGPL-3.0) and the author of a dataset shown.
- **Nothing private goes out:** personal paths, e-mail, capture coordinates, people's faces, plates, names of clients
  or places without permission. This skill is in a public repository, so that applies to these files too.
- **Claim only what was measured on a real dataset.** Say in the notes what was not tested.
- **The user's data is read-only.** Never write into a dataset folder: the geotag step writes into photos, so test on a
  copy. Never recursive-delete a folder that may hold junctions to the originals.
- Slow work (build, package, full tests) runs in the background, with a word to the user about what is running.

## 1. Ready?

1. **Real datasets.** Ask which ones the user wants to pass before this release and keep a list in
   `promo/<v>/tests.md` (local): dataset, what was run, result, who looked at it. Run the packaged exe, not only the
   source. Do not go on to publish while one is open. If a test leads to a code fix, phases 1 and 2 start again, and
   the film's numbers are checked against the new run.
2. `git log <previous tag>..dev --oneline`: every change a user can notice is in `CHANGELOG.md`.
3. Version in `raven_app/__init__.py`, `native/CMakeLists.txt`, `native/main.cpp` (twice), `README.md` (badge, what's
   new, download links), `CHANGELOG.md`.
4. Notes in `docs/releases/<v>.md`: English, short sections, "Known limitations", "Binaries" with an empty SHA-256 block.
5. Tests, one process per file (about 5 min):

   ```bash
   build/portable-env/Scripts/python.exe $S/run_tests.py build/release-<v>/tests
   ```

   `tests/test_standalone.py` crashes when run whole, so it is skipped. Report failures as they are.
6. Commit to `dev` when the user agrees. Work in the main checkout, never in somebody else's worktree.

## 2. Binaries

Close the app first. Nothing below touches `dist/` until `pack_release.py`.

```bash
cmake --build build/native --config Release --target fastlivo2 --parallel 8   # version comes from native/main.cpp
D=build/release-<v>; mkdir -p $D
build/portable-env/Scripts/python.exe tools/package_app.py --dist-root $D > $D/onedir.log 2>&1
build/portable-env/Scripts/python.exe tools/package_app.py --dist-root $D --onefile > $D/onefile.log 2>&1
```

- Needs `VCPKG_ROOT`. First-time setup: `docs/BUILD.md` and `tools/build_windows.ps1`.
- OpenMVS is bundled when `openmvs/` is staged (`python tools/stage_openmvs.py <build folder>`). That also writes
  `dist/OpenMVS-fisheye-source.zip`, which **must be in the same release**: the AGPL requires the source of the binary.
  Use only the pinned commit (`third_party/openmvs/README.md`).

Smoke tests, on both packages:

```bash
for e in $D/LidarCamera360/LidarCamera360.exe $D/LidarCamera360_portable.exe; do
  build/portable-env/Scripts/python.exe tests/smoke_packaged.py --exe $e && $e --version
done
env -i SYSTEMROOT="$SYSTEMROOT" PATH=/c/Windows/System32:/c/Windows <bundled fastlivo2.exe> --version   # no dev DLLs on PATH
```

Then run the main workflow of the release with the packaged exe, writing to a new output folder.

```bash
python $S/pack_release.py <v> $D      # zip, dist/, SHA-256 lines; older files in dist/ are renamed, not deleted
```

Paste the three SHA-256 lines into `docs/releases/<v>.md`, commit, then:

```bash
python $S/check_release.py <v>        # read-only: versions, notes, checksums, git, private information
```

It searches the texts for paths, e-mails and coordinates, and for the words in `promo/private_words.txt` (local, one
per line: people, clients, places, any other name to keep out). Every `FIX` line is fixed or explained to the user.

## 3. Promo kit (`promo/<v>/`, not committed)

| Asset | How | Output |
|---|---|---|
| UI captures | `py -3.11 promo/tools/capture_ui.py promo/<v>/captures --theme dark` (PyQt6 + qfluentwidgets) | `dark_0N_<page>.png`, 3200x2000 |
| Studio running | `build/portable-env/Scripts/python.exe promo/tools/record_studio.py <out> -- workflow …` | live and timelapse mp4 |
| Banners | `python promo/tools/make_banner.py --version <v> --config promo/<v>/banner.json` | 1920x1080, 1200x675, 1080x1350 |
| Film | [references/film.md](references/film.md) | `film/release_<v>.mp4`, `_pt`, and a `_phone` copy of each |
| Posts | [references/post-templates.md](references/post-templates.md) | `posts.md` |

- Captures grab the screen: keep the window in front while they run. The settings page shows a personal path: never
  publish that capture. A new option that is off by default needs its own small capture script next to the images,
  which opens the real window, ticks it and scrolls to it. No mockups.
- `banner.json`: headline of 2 lines (≤ 24 characters each), subline, ≤ 6 chips, `ui` + `ui_crop` +
  `ui_crop_portrait`, optional `hero` (a real render, 1920x1080), footer. Look at the three sizes.
- Start asking for footage and permission to show a dataset on day one; it is what takes longest.
- Send the user the film and the banners to look at before phase 4.

## 4. Publish

Ask: "Publish <v> on GitHub now?" and wait for the yes. Then, from a clean `dev`:

```bash
git checkout main && git merge --ff-only dev
git tag -a <v> -m "LidarCamera360 <v>"
git push origin main dev <v>
gh release create <v> dist/LidarCamera360-<v>-windows-x64.zip dist/LidarCamera360_portable.exe dist/OpenMVS-fisheye-source.zip --title "LidarCamera360 <v>" --notes-file docs/releases/<v>.md
git checkout dev
```

If `main` does not fast-forward, stop and show why; never force. Afterwards check `gh release view <v>`: three files,
notes rendered, tag on `main`; download the portable exe and compare its SHA-256. A published file is never swapped
under the same version: a bad build gets a new patch version.

## 5. Posting

[references/social-platforms.md](references/social-platforms.md) has limits and clicks. Order on the same morning:
GitHub release live → X (hook with the film, link in the first reply) → LinkedIn → Facebook. The X hook is at most 280
characters, counted. The user posts; sending one for them needs a yes for that post. Put the links under "Published" in
`posts.md` and answer the comments of the first hour.
