# SVDL scripts: Python and OpenCV steps for surgical video de-identification

<!-- After the first push to GitHub, replace OWNER/REPO in both badges (see "Badges" below). -->
[![tests](https://github.com/OWNER/REPO/actions/workflows/tests.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/ZENODO_DOI.svg)](https://doi.org/ZENODO_DOI)

Minimal scripts for the traditional (manual-tier) workflow described in *De-identifying Robotic Surgery Video for Research: A Practitioner Case Study*, which proposes the Surgical Video De-identification Lifecycle (SVDL). The scripts:

- make **review aids**: a contact sheet and a mask preview;
- **join** the parts of a split recording;
- **mask** fixed on-screen identifier regions;
- **remove** time ranges such as out-of-body footage, faces, or segments in which an identifier cannot be masked;
- **batch** several recordings from one settings file.

**The scripts do not find identifiers.** A person reviews each recording and decides what to mask and what to remove. Re-encoding, cropping and metadata stripping are done afterwards in HandBrake, and every output is reviewed by people before release.

## Where the scripts fit in SVDL

| SVDL phase | What people do | What the scripts do |
|---|---|---|
| 1. Govern | Choose the HIPAA route, roles, code scheme, key decision and retention period | Nothing. The `code` you give must contain no patient, surgeon, date or case information |
| 2. Identify | Review each recording for overlays, out-of-body footage, faces and other identifiers | `sheet`: thumbnails every N seconds with timestamps. `frame`: one frame for reading coordinates |
| 3. Redact | Decide the masks and removal ranges, then check that each mask covers every position the overlay takes | `preview`: draws the planned masks as outlines. `run`: joins, masks and removes, then writes a coded file and a processing record without input names. After that: HandBrake (re-encode, crop, strip metadata) |
| 4. Verify | Two reviews before release, one by a surgeon and one by an independent reviewer, each logged | Nothing. `review_log_template.csv` is a starting point for the log |
| 5. Release / 6. Retain | Access control, agreements, retention and disposal | Nothing |

## Requirements

- Python 3.9 or later.
- `pip install -r requirements.txt` (OpenCV and numpy)

## Quick demo (synthetic video, about a minute)

```
python3 demo/make_demo.py
```

The demo builds a two-part synthetic recording, with a white box standing in for a burned-in name and a green segment standing in for out-of-body footage. It then writes `demo_output/sheet_01.png`, `demo_output/preview.png` and `demo_output/out/SVDL-DEMO-01.mp4`, with the box masked and the green segment removed.

## Use

```
python3 svdl_redact.py sheet   settings.json review/sheet --every 30   # find segments to remove
python3 svdl_redact.py frame   source/part1.mp4 00:05:00 review/frame.png
python3 svdl_redact.py preview settings.json 00:05:00 review/preview.png   # check the masks
python3 svdl_redact.py run     settings.json                              # one recording or a batch
```

Images from `sheet`, `frame` and `preview` may show identifiers. Keep them with the originals, never with de-identified files.

### Settings

One recording (see `example_settings.json`):

| Key | Meaning |
|---|---|
| `inputs` | Parts of one recording, in playback order (paths relative to the settings file) |
| `code` | Output name: 1–64 letters, digits, `-` or `_`. Must contain no patient, surgeon, date or case information |
| `masks` | Opaque boxes `[x, y, width, height]` in source pixels |
| `remove` | Time ranges to remove, on the joined timeline: seconds or `"HH:MM:SS"` |
| `width` | Optional output width (height follows the aspect ratio) |
| `output_dir` | Output folder (default: next to the settings file) |

Batch (see `example_batch.json`): put `masks`, `width` or `output_dir` at the top level as shared defaults, and list the recordings under `jobs`. A job's own keys override the defaults. Each job needs its own `code`, and duplicate codes are refused.

### Checks and warnings

- An existing output is never overwritten.
- A mask wholly outside the frame stops the run. A mask that runs past the edge is clipped, with a warning.
- Parts of different sizes are resized to match the first part. Parts at different frame rates are written at the first part's rate. Both cases give a warning.
- A removal range that starts after the end of the recording gives a warning.
- `run` reports progress unless `--quiet` is given. It also writes `<code>.record.json`: the number of parts, the masks, the removed ranges and the frame counts. The record contains no input file names or paths. The settings file does list the input paths, so keep it with the originals.

## Limitations

- The scripts apply human decisions; they do not detect identifiers, faces or out-of-body footage. Missed identifiers are caught, if at all, by the human reviews in SVDL Verify.
- Masks are static. An overlay that moves needs a mask covering every position it takes, or removal of the segment.
- OpenCV writes video only (no audio) and does not copy container metadata. It is not a metadata-stripping tool: use HandBrake, or an equivalent tool, and confirm that the exported file has no embedded metadata.
- Timing works at the frame level, so a removal boundary falls on the nearest frame.
- The scripts were tested on synthetic video only. No accuracy on clinical video is claimed.

## Tests

```
python3 -m unittest discover -s tests -v
```

The 23 tests build synthetic videos and check the following:
- parts are joined and listed ranges removed (including one that spans the join);
- masks are black and the rest of the frame is kept;
- batch defaults are applied and duplicate codes are refused;
- out-of-frame masks fail, masks past the edge are clipped, and parts of different sizes are resized;
- the contact sheet and preview are correct;
- source names never reach the record, and existing outputs are not overwritten;
- the demo runs end to end.

GitHub Actions runs them on Linux, macOS and Windows with Python 3.9 and 3.12.

## Badges

After the repository is on GitHub, replace `OWNER/REPO` in the tests badge with your GitHub user name and repository name. After Zenodo assigns the DOI, replace `ZENODO_DOI` in the DOI badge, for example `10.5281/zenodo.1234567`.

## Licence and citation

MIT (see `LICENSE`). Cite the archived version through `CITATION.cff`.
