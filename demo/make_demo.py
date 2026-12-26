#!/usr/bin/env python3
"""One-command demonstration on synthetic video (no clinical data).

    python3 demo/make_demo.py [output_folder]

Builds a two-part synthetic "recording" (grey test pattern, a white box standing in for a burned-in
overlay, and a green segment standing in for out-of-body footage), writes a settings file, and runs
the whole workflow: contact sheet, mask preview, then run. Default output folder: demo_output/.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import svdl_redact as S  # noqa: E402

W, H, FPS, SECONDS = 640, 360, 25, 20
OVERLAY = [20, 20, 220, 40]             # where a burned-in name would sit
OUT_OF_BODY = (14.0, 17.0)              # seconds on the joined timeline (part 1 is 0-20 s, part 2 20-40 s)


def make_part(path, shade, start_seconds):
    import cv2
    import numpy as np
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(FPS * SECONDS):
        t = start_seconds + i / float(FPS)
        if OUT_OF_BODY[0] <= t < OUT_OF_BODY[1]:
            f = np.full((H, W, 3), (40, 160, 40), np.uint8)           # "out-of-body" stand-in
            cv2.putText(f, "OUT OF BODY (synthetic)", (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
        else:
            f = np.full((H, W, 3), shade, np.uint8)
            cx = int((t * 40) % (W - 80))
            cv2.circle(f, (cx + 40, 220), 35, (60, 60, 200), -1)       # moving "instrument"
        x, y, w, h = OVERLAY
        cv2.rectangle(f, (x, y), (x + w, y + h), (255, 255, 255), -1)
        cv2.putText(f, "SYNTHETIC NAME", (x + 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        writer.write(f)
    writer.release()


def main(out_dir=None):
    S.need_cv2()
    out_dir = os.path.abspath(out_dir or "demo_output")
    os.makedirs(os.path.join(out_dir, "source"), exist_ok=True)
    make_part(os.path.join(out_dir, "source", "part1.mp4"), 90, 0)
    make_part(os.path.join(out_dir, "source", "part2.mp4"), 130, SECONDS)
    settings = {
        "inputs": ["source/part1.mp4", "source/part2.mp4"],
        "code": "SVDL-DEMO-01",
        "masks": [OVERLAY],
        "remove": [list(OUT_OF_BODY)],
        "output_dir": "out",
    }
    path = os.path.join(out_dir, "settings.json")
    with open(path, "w") as fh:
        json.dump(settings, fh, indent=2)

    pages = S.contact_sheet(path, os.path.join(out_dir, "sheet"), every=2, columns=5, rows=4)
    S.preview(path, 5, os.path.join(out_dir, "preview.png"))
    (out_path, record), = S.run(path, quiet=True)
    print("Demo folder: %s" % out_dir)
    print("  contact sheet: %s" % ", ".join(os.path.basename(p) for p in pages))
    print("  mask preview:  preview.png")
    print("  output:        out/%s (%d of %d frames kept, %.1f s)" % (
        os.path.basename(out_path), record["frames_out"], record["frames_in"], record["duration_out_seconds"]))
    print("Next steps in a real project: HandBrake (re-encode, crop, strip metadata), then human review.")
    return out_path, record


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
