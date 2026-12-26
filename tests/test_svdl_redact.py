"""Tests for svdl_redact.py on synthetic video only (no clinical data).

Run from the svdl_reference folder:  python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import svdl_redact as S  # noqa: E402

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

W, H, FPS, SECONDS = 320, 240, 25, 4
BOX = (10, 10, 80, 30)          # synthetic "overlay" where a burned-in name would sit


def make_part(path, shade, size=(W, H)):
    """Synthetic part: grey background of a given shade, a white overlay box, a moving square."""
    w, h = size
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for i in range(FPS * SECONDS):
        f = np.full((h, w, 3), shade, np.uint8)
        x, y, bw, bh = BOX
        f[y:y + bh, x:x + bw] = 255
        f[150:190, (i * 3) % 260:(i * 3) % 260 + 40] = (0, 0, 200)
        writer.write(f)
    writer.release()


def count_frames(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh)


class TestHelpers(unittest.TestCase):
    def test_parse_time(self):
        self.assertEqual(S.parse_time(12), 12.0)
        self.assertEqual(S.parse_time("1:30"), 90.0)
        self.assertEqual(S.parse_time("01:02:03.5"), 3723.5)
        for bad in ("abc", -1, "1:2:3:4", "nan"):
            with self.assertRaises(S.SVDLError):
                S.parse_time(bad)

    def test_format_time(self):
        self.assertEqual(S.format_time(3723.4), "1:02:03")

    def test_merge_ranges(self):
        self.assertEqual(S.merge_ranges([[5, 7], [1, 2], [6, 9]]), [[1, 2], [5, 9]])
        with self.assertRaises(S.SVDLError):
            S.merge_ranges([[3, 2]])

    def test_in_ranges(self):
        self.assertTrue(S.in_ranges(1.5, [[1, 2]]))
        self.assertFalse(S.in_ranges(2.0, [[1, 2]]))

    def test_code_rule(self):
        self.assertTrue(S.CODE_RE.match("SVDL-0001"))
        self.assertFalse(S.CODE_RE.match("bad name.mp4"))
        self.assertFalse(S.CODE_RE.match("../escape"))


@unittest.skipIf(cv2 is None, "OpenCV/numpy not installed")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="svdl_test_")
        cls.part1 = os.path.join(cls.tmp, "SYNTHETIC_SOURCE_part1.mp4")
        cls.part2 = os.path.join(cls.tmp, "SYNTHETIC_SOURCE_part2.mp4")
        make_part(cls.part1, 60)
        make_part(cls.part2, 120)
        cls.base = {
            "inputs": [os.path.basename(cls.part1), os.path.basename(cls.part2)],
            "code": "SVDL-TEST-01",
            "masks": [list(BOX)],
            # first second of part 1 (e.g. out-of-body) and 0.5 s spanning the join (e.g. a face)
            "remove": [[0, 1], ["0:03.8", "0:04.3"]],
            "output_dir": "out",
        }
        cls.settings = os.path.join(cls.tmp, "settings.json")
        write_json(cls.settings, cls.base)
        (cls.out_path, cls.record), = S.run(cls.settings, quiet=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def settings_file(self, name, **changes):
        cfg = dict(self.base)
        cfg.update(changes)
        p = os.path.join(self.tmp, name)
        write_json(p, cfg)
        return p

    # ---- run
    def test_named_by_code(self):
        self.assertEqual(os.path.basename(self.out_path), "SVDL-TEST-01.mp4")

    def test_parts_joined_and_segments_removed(self):
        total = 2 * FPS * SECONDS                       # 200 frames
        removed = FPS * 1 + 13                          # 25 + 13 frames in 3.80-4.30 s at 25 fps = 38
        self.assertEqual(self.record["frames_in"], total)
        self.assertEqual(self.record["frames_out"], total - removed)
        self.assertEqual(count_frames(self.out_path), total - removed)

    def test_mask_is_black_and_rest_kept(self):
        cap = cv2.VideoCapture(self.out_path)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        x, y, w, h = BOX
        self.assertLess(int(frame[y + 3:y + h - 3, x + 3:x + w - 3].max()), 30)   # was white (255)
        self.assertGreater(int(frame[100:140, 150:200].mean()), 40)

    def test_record_has_no_input_names(self):
        with open(os.path.join(self.tmp, "out", "SVDL-TEST-01.record.json")) as fh:
            text = fh.read()
        self.assertNotIn("SYNTHETIC_SOURCE", text)
        self.assertNotIn(self.tmp, text)

    def test_refuses_to_overwrite(self):
        with self.assertRaises(S.SVDLError):
            S.run(self.settings, quiet=True)

    def test_width_option(self):
        p = self.settings_file("width.json", code="SVDL-TEST-02", width=160)
        (_, rec), = S.run(p, quiet=True)
        self.assertEqual(rec["output_size"], [160, 120])

    # ---- batch
    def test_batch_with_shared_defaults(self):
        batch = {"masks": [list(BOX)], "output_dir": "batch_out",
                 "jobs": [{"inputs": [os.path.basename(self.part1)], "code": "SVDL-B-01"},
                          {"inputs": [os.path.basename(self.part2)], "code": "SVDL-B-02", "remove": [[0, 2]]}]}
        p = os.path.join(self.tmp, "batch.json")
        write_json(p, batch)
        results = S.run(p, quiet=True)
        self.assertEqual([os.path.basename(o) for o, _ in results], ["SVDL-B-01.mp4", "SVDL-B-02.mp4"])
        self.assertEqual(results[0][1]["frames_out"], FPS * SECONDS)
        self.assertEqual(results[1][1]["frames_out"], FPS * SECONDS - 2 * FPS)
        self.assertEqual(results[1][1]["masks_xywh"], [list(BOX)])

    def test_batch_rejects_duplicate_codes(self):
        batch = {"jobs": [{"inputs": [os.path.basename(self.part1)], "code": "SAME"},
                          {"inputs": [os.path.basename(self.part2)], "code": "SAME"}]}
        p = os.path.join(self.tmp, "dup.json")
        write_json(p, batch)
        with self.assertRaises(S.SVDLError):
            S.load_jobs(p)

    # ---- warnings and checks
    def test_mask_outside_frame_fails(self):
        p = self.settings_file("outside.json", code="SVDL-TEST-03", masks=[[400, 10, 20, 20]])
        with self.assertRaises(S.SVDLError):
            S.run(p, quiet=True)

    def test_mask_past_edge_is_clipped_with_warning(self):
        p = self.settings_file("clip.json", code="SVDL-TEST-04", masks=[[300, 0, 100, 20]])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            (_, rec), = S.run(p, quiet=True)
        self.assertEqual(rec["masks_xywh"], [[300, 0, 20, 20]])
        self.assertIn("clipped", err.getvalue())

    def test_size_mismatch_warns_and_resizes(self):
        odd = os.path.join(self.tmp, "SYNTHETIC_odd_size.mp4")
        make_part(odd, 90, size=(160, 120))
        p = self.settings_file("mismatch.json", code="SVDL-TEST-05",
                               inputs=[os.path.basename(self.part1), os.path.basename(odd)], remove=[])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            (_, rec), = S.run(p, quiet=True)
        self.assertIn("resized", err.getvalue())
        self.assertEqual(rec["output_size"], [W, H])
        self.assertEqual(rec["frames_out"], 2 * FPS * SECONDS)

    def test_progress_output(self):
        p = self.settings_file("progress.json", code="SVDL-TEST-06")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            S.run(p)
        self.assertIn("100%", err.getvalue())

    # ---- review aids
    def test_preview_draws_outlines_without_masking(self):
        png = os.path.join(self.tmp, "preview.png")
        self.assertEqual(S.preview(self.settings, 2.0, png), 1)
        img = cv2.imread(png)
        x, y, w, h = BOX
        self.assertGreater(int(img[y + h // 2, x + w // 2].min()), 200)          # inside still white
        edge = img[y + h // 2, x]                                                # outline is red (BGR)
        self.assertGreater(int(edge[2]), 200)
        self.assertLess(int(edge[0]), 80)

    def test_contact_sheet_pages_and_size(self):
        prefix = os.path.join(self.tmp, "sheet")
        pages = S.contact_sheet(self.settings, prefix, every=1.0, columns=3, rows=2, thumb_width=80)
        # 8 s joined timeline, a thumbnail every second -> 8 thumbnails, 6 per page -> 2 pages
        self.assertEqual([os.path.basename(p) for p in pages], ["sheet_01.png", "sheet_02.png"])
        first = cv2.imread(pages[0])
        self.assertEqual(first.shape[1], 3 * (80 + 4) + 4)
        self.assertEqual(first.shape[0], 2 * (60 + 4) + 4)

    def test_contact_sheet_from_single_video(self):
        pages = S.contact_sheet(self.part1, os.path.join(self.tmp, "single"), every=2.0)
        self.assertEqual(len(pages), 1)

    def test_frame_command(self):
        png = os.path.join(self.tmp, "frame.png")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(S.main(["frame", self.part1, "1.0", png]), 0)
        self.assertEqual(cv2.imread(png).shape, (H, W, 3))

    def test_cli_error_exit_code(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(S.main(["sheet", self.part1, os.path.join(self.tmp, "x"), "--every", "0"]), 2)


@unittest.skipIf(cv2 is None, "OpenCV/numpy not installed")
class TestDemo(unittest.TestCase):
    def test_demo_runs_end_to_end(self):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "demo"))
        import make_demo
        tmp = tempfile.mkdtemp(prefix="svdl_demo_")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out_path, rec = make_demo.main(tmp)
            self.assertTrue(os.path.isfile(out_path))
            # 40 s at 25 fps = 1000 frames; the 3 s "out-of-body" segment (75 frames) is removed
            self.assertEqual(rec["frames_in"], 1000)
            self.assertEqual(rec["frames_out"], 925)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "preview.png")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "sheet_01.png")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
