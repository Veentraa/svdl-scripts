#!/usr/bin/env python3
"""SVDL scripts: Python and OpenCV steps of a traditional (manual-tier) de-identification workflow
for surgical video, as described in "De-identifying Robotic Surgery Video for Research:
A Practitioner Case Study".

The workflow:
  1. A person reviews the recording (a contact sheet helps) and notes (a) the on-screen regions that
     show identifiers and (b) the time ranges to remove: out-of-body footage, faces, and any segment
     in which an identifier cannot be masked.
  2. The planned masks are checked on a preview frame.
  3. `run` joins the parts of a split recording, paints static opaque masks over the noted regions,
     removes the noted time ranges and writes one compressed video under a code name.
  4. HandBrake then re-encodes the video (H.264), crops identifier regions and strips embedded
     metadata.
  5. The result is reviewed by people before release.

The script does not find identifiers; it applies the decisions a person has made.

Commands
  sheet    contact sheet: thumbnails every N seconds with timestamps, to help find segments to remove
  preview  one frame with the planned masks drawn as outlines, to check coordinates before running
  frame    save one frame as PNG, to read mask coordinates
  run      join, mask and remove segments, for one recording or a batch of recordings

Images made by sheet, preview and frame may show identifiers: keep them with the originals.

Requirements: Python 3.10+, opencv-python (or opencv-python-headless) and numpy. Licence: MIT.
"""

import argparse
import datetime
import json
import math
import os
import re
import sys

try:
    import cv2
    import numpy as np
except ImportError:  # reported when a command runs
    cv2 = None
    np = None

__version__ = "1.0.0"

CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
JOB_KEYS = {"inputs", "code", "masks", "remove", "width", "output_dir"}


class SVDLError(Exception):
    pass


def warn(msg):
    print("warning: " + msg, file=sys.stderr)


def need_cv2():
    if cv2 is None:
        raise SVDLError("OpenCV is not installed: pip install -r requirements.txt")


# ------------------------------------------------------------------ time helpers
def parse_time(value):
    """Seconds as a number, or "HH:MM:SS(.fff)" / "MM:SS(.fff)"."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
    else:
        parts = str(value).strip().split(":")
        if not 1 <= len(parts) <= 3:
            raise SVDLError("bad time value: %r" % (value,))
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            raise SVDLError("bad time value: %r" % (value,))
        seconds = 0.0
        for n in nums:
            seconds = seconds * 60 + n
    if seconds < 0 or math.isnan(seconds) or math.isinf(seconds):
        raise SVDLError("bad time value: %r" % (value,))
    return seconds


def format_time(seconds):
    s = int(round(seconds))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def merge_ranges(ranges):
    """Sort and merge overlapping [start, end] ranges in seconds."""
    out = []
    for start, end in sorted(ranges):
        if end <= start:
            raise SVDLError("range ends before it starts: %s-%s" % (start, end))
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def in_ranges(t, ranges):
    for a, b in ranges:
        if a <= t < b:
            return True
    return False


# ------------------------------------------------------------------ video helpers
def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SVDLError("cannot open an input video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or w <= 0 or h <= 0:
        cap.release()
        raise SVDLError("cannot read frame rate or size of an input video")
    return cap, fps, w, h


def describe_parts(inputs):
    """Frame rate, size, frame count, duration and start time of each part on the joined timeline."""
    parts, start = [], 0.0
    for p in inputs:
        cap, fps, w, h = open_video(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        dur = n / fps if n > 0 else 0.0
        parts.append({"path": p, "fps": fps, "w": w, "h": h, "frames": n, "duration": dur, "start": start})
        start += dur
    first = parts[0]
    for i, part in enumerate(parts[1:], start=2):
        if (part["w"], part["h"]) != (first["w"], first["h"]):
            warn("part %d is %dx%d, part 1 is %dx%d: it will be resized to match"
                 % (i, part["w"], part["h"], first["w"], first["h"]))
        if abs(part["fps"] - first["fps"]) > 0.01:
            warn("part %d runs at %.3f fps, part 1 at %.3f fps: the output uses %.3f fps"
                 % (i, part["fps"], first["fps"], first["fps"]))
    return parts


def frame_at(parts, t):
    """Read the frame at time t (seconds) on the joined timeline, resized to part 1's size."""
    for part in parts:
        if t < part["start"] + part["duration"] or part is parts[-1]:
            cap, _, w, h = open_video(part["path"])
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - part["start"]) * 1000.0)
                ok, frame = cap.read()
            finally:
                cap.release()
            if not ok:
                raise SVDLError("no frame at %s" % format_time(t))
            if (w, h) != (parts[0]["w"], parts[0]["h"]):
                frame = cv2.resize(frame, (parts[0]["w"], parts[0]["h"]), interpolation=cv2.INTER_AREA)
            return frame
    raise SVDLError("no frame at %s" % format_time(t))


def check_masks(masks, w, h):
    """Clip masks to the frame; warn about clipped masks and fail on masks wholly outside it."""
    out = []
    for i, (x, y, mw, mh) in enumerate(masks, start=1):
        x2, y2 = min(x + mw, w), min(y + mh, h)
        if x >= w or y >= h:
            raise SVDLError("mask %d %r lies outside the %dx%d frame" % (i, [x, y, mw, mh], w, h))
        if (x2, y2) != (x + mw, y + mh):
            warn("mask %d extends past the %dx%d frame and was clipped" % (i, w, h))
        out.append([x, y, x2 - x, y2 - y])
    return out


# ------------------------------------------------------------------ settings
def _job(cfg, base, where):
    inputs = [p if os.path.isabs(p) else os.path.join(base, p) for p in cfg.get("inputs") or []]
    if not inputs:
        raise SVDLError("%s: 'inputs' must list at least one video file" % where)
    for p in inputs:
        if not os.path.isfile(p):
            raise SVDLError("%s: an input file does not exist (check 'inputs')" % where)

    code = str(cfg.get("code", ""))
    if not CODE_RE.match(code):
        raise SVDLError("%s: 'code' must be 1-64 letters, digits, '-' or '_', and must not "
                        "contain patient, surgeon, date or case information" % where)

    masks = []
    for m in cfg.get("masks", []):
        try:
            x, y, w, h = (int(v) for v in m)
        except (TypeError, ValueError):
            raise SVDLError("%s: bad mask %r (x, y, width, height)" % (where, m))
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise SVDLError("%s: bad mask %r (x, y, width, height)" % (where, m))
        masks.append([x, y, w, h])

    remove = merge_ranges([[parse_time(a), parse_time(b)] for a, b in cfg.get("remove", [])])

    out_dir = cfg.get("output_dir", ".")
    out_dir = out_dir if os.path.isabs(out_dir) else os.path.join(base, out_dir)
    width = int(cfg["width"]) if cfg.get("width") else None
    if width is not None and width < 2:
        raise SVDLError("%s: 'width' is too small" % where)
    return {"inputs": inputs, "code": code, "masks": masks, "remove": remove,
            "width": width, "output_dir": out_dir}


def load_jobs(path):
    """One recording, or a batch: {"jobs": [...]} with shared defaults at the top level."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    if "jobs" not in cfg:
        return [_job(cfg, base, "settings")]
    defaults = {k: v for k, v in cfg.items() if k in JOB_KEYS}
    jobs, codes = [], set()
    for i, j in enumerate(cfg["jobs"], start=1):
        merged = dict(defaults)
        merged.update(j)
        job = _job(merged, base, "job %d" % i)
        if job["code"] in codes:
            raise SVDLError("job %d: code %s is used twice" % (i, job["code"]))
        codes.add(job["code"])
        jobs.append(job)
    if not jobs:
        raise SVDLError("settings: 'jobs' is empty")
    return jobs


# ------------------------------------------------------------------ run
def run_job(job, quiet=False):
    need_cv2()
    os.makedirs(job["output_dir"], exist_ok=True)
    out_path = os.path.join(job["output_dir"], job["code"] + ".mp4")
    if os.path.exists(out_path):
        raise SVDLError("output already exists: %s.mp4 (move it or choose another code)" % job["code"])

    parts = describe_parts(job["inputs"])
    fps, w0, h0 = parts[0]["fps"], parts[0]["w"], parts[0]["h"]
    masks = check_masks(job["masks"], w0, h0)
    total = parts[-1]["start"] + parts[-1]["duration"]
    for a, b in job["remove"]:
        if total > 0 and a >= total:
            warn("removal range %s-%s starts after the end of the recording (%s)"
                 % (format_time(a), format_time(b), format_time(total)))

    if job["width"] and job["width"] < w0:
        out_w = job["width"] // 2 * 2
        out_h = max(2, int(round(h0 * out_w / float(w0))) // 2 * 2)
    else:
        out_w, out_h = w0, h0

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise SVDLError("cannot create the output video")

    expected = sum(p["frames"] for p in parts) or 1
    step = max(1, expected // 20)
    frames_in = frames_out = 0
    offset = 0.0
    try:
        for part in parts:
            cap, part_fps, w, h = open_video(part["path"])
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = offset + n / part_fps
                n += 1
                frames_in += 1
                if not quiet and frames_in % step == 0:
                    print("  %s: %3d%%" % (job["code"], min(100, 100 * frames_in // expected)),
                          file=sys.stderr)
                if in_ranges(t, job["remove"]):
                    continue
                if (w, h) != (w0, h0):
                    frame = cv2.resize(frame, (w0, h0), interpolation=cv2.INTER_AREA)
                for x, y, mw, mh in masks:
                    cv2.rectangle(frame, (x, y), (x + mw - 1, y + mh - 1), (0, 0, 0), thickness=-1)
                if (out_w, out_h) != (w0, h0):
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                frames_out += 1
            cap.release()
            offset += n / part_fps
    finally:
        writer.release()

    if frames_out == 0:
        os.remove(out_path)
        raise SVDLError("no frames left after removing the listed segments")

    record = {
        "tool": "svdl_redact.py " + __version__,
        "processed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code": job["code"],
        "parts_joined": len(parts),
        "masks_xywh": masks,
        "removed_seconds": job["remove"],
        "frames_in": frames_in,
        "frames_out": frames_out,
        "duration_in_seconds": round(offset, 2),
        "duration_out_seconds": round(frames_out / fps, 2),
        "output_size": [out_w, out_h],
        "next_steps": "HandBrake: re-encode (H.264), crop identifier regions, strip metadata; "
                      "then human review before release",
    }
    with open(os.path.join(job["output_dir"], job["code"] + ".record.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return out_path, record


def run(settings_path, quiet=False):
    """Process every recording in a settings file. Returns a list of (output path, record)."""
    return [run_job(job, quiet) for job in load_jobs(settings_path)]


# ------------------------------------------------------------------ review aids
def _label(img, text, x, y, scale=0.5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def preview(settings_path, at, out_png, job_index=1):
    """Draw the planned masks of one job as outlines on the frame at time `at`."""
    need_cv2()
    jobs = load_jobs(settings_path)
    if not 1 <= job_index <= len(jobs):
        raise SVDLError("job %d does not exist (the settings list %d)" % (job_index, len(jobs)))
    job = jobs[job_index - 1]
    parts = describe_parts(job["inputs"])
    frame = frame_at(parts, parse_time(at))
    masks = check_masks(job["masks"], parts[0]["w"], parts[0]["h"])
    for i, (x, y, w, h) in enumerate(masks, start=1):
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 2)
        # label just outside the box, so it never hides what the mask will cover
        _label(frame, "mask %d" % i, x, y + h + 18 if y + h + 18 < frame.shape[0] else max(16, y - 4))
    _label(frame, "%s  %s  (outlines only: nothing is masked yet)" % (job["code"], format_time(parse_time(at))), 6, 22)
    if not cv2.imwrite(out_png, frame):
        raise SVDLError("cannot write the PNG")
    return len(masks)


def contact_sheet(source, out_prefix, every=30.0, columns=6, rows=8, thumb_width=240):
    """Thumbnails every `every` seconds on the joined timeline, `columns` x `rows` per page.

    `source` is a settings file (its first job's inputs are joined) or a single video file.
    Returns the list of PNG files written.
    """
    need_cv2()
    if every <= 0:
        raise SVDLError("'every' must be more than 0 seconds")
    if str(source).lower().endswith(".json"):
        inputs = load_jobs(source)[0]["inputs"]
    else:
        if not os.path.isfile(source):
            raise SVDLError("the video file does not exist")
        inputs = [source]
    parts = describe_parts(inputs)
    total = parts[-1]["start"] + parts[-1]["duration"]
    if total <= 0:
        raise SVDLError("cannot read the duration of the recording")
    w0, h0 = parts[0]["w"], parts[0]["h"]
    tw = thumb_width
    th = max(2, int(round(h0 * tw / float(w0))))
    times = [i * every for i in range(int(total // every) + 1) if i * every < total]
    per_page = columns * rows
    pages = []
    for p in range(0, len(times), per_page):
        chunk = times[p:p + per_page]
        n_rows = (len(chunk) + columns - 1) // columns
        sheet = np.zeros((n_rows * (th + 4) + 4, columns * (tw + 4) + 4, 3), np.uint8)
        for i, t in enumerate(chunk):
            try:
                img = cv2.resize(frame_at(parts, t), (tw, th), interpolation=cv2.INTER_AREA)
            except SVDLError:
                img = np.zeros((th, tw, 3), np.uint8)
            _label(img, format_time(t), 4, th - 6, 0.45)
            r, c = divmod(i, columns)
            y, x = 4 + r * (th + 4), 4 + c * (tw + 4)
            sheet[y:y + th, x:x + tw] = img
        name = "%s_%02d.png" % (out_prefix, len(pages) + 1)
        if not cv2.imwrite(name, sheet):
            raise SVDLError("cannot write %s" % name)
        pages.append(name)
    return pages


def save_frame(video, at, out_png):
    need_cv2()
    parts = describe_parts([video])
    frame = frame_at(parts, parse_time(at))
    if not cv2.imwrite(out_png, frame):
        raise SVDLError("cannot write the PNG")
    return parts[0]["w"], parts[0]["h"]


# ------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="SVDL Python/OpenCV steps: review aids, join, mask, remove segments")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="join parts, apply masks, remove listed time ranges (one or many recordings)")
    p_run.add_argument("settings", help="JSON settings file (see example_settings.json, example_batch.json)")
    p_run.add_argument("--quiet", action="store_true", help="no progress output")

    p_shk = sub.add_parser("sheet", help="contact sheet of thumbnails every N seconds")
    p_shk.add_argument("source", help="settings file (parts are joined) or one video file")
    p_shk.add_argument("out_prefix", help="output name prefix; pages are <prefix>_01.png, _02.png ...")
    p_shk.add_argument("--every", type=float, default=30.0, help="seconds between thumbnails (default 30)")
    p_shk.add_argument("--columns", type=int, default=6)
    p_shk.add_argument("--rows", type=int, default=8)

    p_prv = sub.add_parser("preview", help="draw the planned masks as outlines on one frame")
    p_prv.add_argument("settings")
    p_prv.add_argument("time", help="seconds or HH:MM:SS on the joined timeline")
    p_prv.add_argument("png")
    p_prv.add_argument("--job", type=int, default=1, help="which job in a batch file (default 1)")

    p_frm = sub.add_parser("frame", help="save one frame as PNG to read mask coordinates")
    p_frm.add_argument("video")
    p_frm.add_argument("time", help="seconds or HH:MM:SS")
    p_frm.add_argument("png")

    args = ap.parse_args(argv)
    note = "It may show identifiers: keep it with the originals."
    try:
        if args.cmd == "run":
            for out_path, r in run(args.settings, args.quiet):
                print("wrote %s: %d parts joined, %d of %d frames kept, %.1f s" % (
                    os.path.basename(out_path), r["parts_joined"], r["frames_out"], r["frames_in"],
                    r["duration_out_seconds"]))
            print("Next: HandBrake (re-encode, crop, strip metadata), then human review.")
            return 0
        if args.cmd == "sheet":
            if args.columns < 1 or args.rows < 1:
                raise SVDLError("--columns and --rows must be at least 1")
            pages = contact_sheet(args.source, args.out_prefix, args.every, args.columns, args.rows)
            print("wrote %d contact sheet page(s). %s" % (len(pages), note))
            return 0
        if args.cmd == "preview":
            n = preview(args.settings, args.time, args.png, args.job)
            print("drew %d mask outline(s). %s" % (n, note))
            return 0
        if args.cmd == "frame":
            w, h = save_frame(args.video, args.time, args.png)
            print("saved frame (%d x %d). %s" % (w, h, note))
            return 0
        ap.print_help()
        return 2
    except SVDLError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
