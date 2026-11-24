"""The data steps' files: attempts of the teacher, split manifests and journals."""
from pathlib import Path
import tempfile
import unittest
from chibi_tts.prepare.dataset import accepted, read_jsonl, split_manifests, teacher_jobs, write_jsonl
from chibi_tts.prepare.dataset import append, recover


class TeacherDataTests(unittest.TestCase):
    def test_a_clip_is_taken_from_the_first_attempt_that_passed(self):
        jobs = teacher_jobs([{"text_id": f"t{n}", "text": "文。", "split": "train"} for n in range(3)], ["v"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "manifest.jsonl", [{**job, "audio": f"wav24/{job['id']}.wav"} for job in jobs])
            write_jsonl(root / "check.jsonl", [{"id": "t0_v", "ok": True}, {"id": "t1_v", "ok": False}, {"id": "t2_v", "ok": False}])
            write_jsonl(root / "retry-1/manifest.jsonl", [{**jobs[1], "audio": "wav24/t1_v.wav"}, {**jobs[2], "audio": "wav24/t2_v.wav"}])
            write_jsonl(root / "retry-1/check.jsonl", [{"id": "t1_v", "ok": True}, {"id": "t2_v", "ok": False}])
            chosen, rejected = accepted(root, ["retry-1"])
            self.assertEqual(chosen["t0_v"]["audio"], "wav24/t0_v.wav")
            self.assertEqual(chosen["t1_v"]["audio"], "retry-1/wav24/t1_v.wav")
            self.assertEqual([row["id"] for row in rejected], ["t2_v"])
            write_jsonl(root / "retry-1/check.jsonl", [{"id": "t1_v", "ok": True}])
            with self.assertRaisesRegex(ValueError, "not been checked"):
                accepted(root, ["retry-1"])

    def test_the_split_manifests_point_at_the_clips_from_their_own_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("teacher/wav24/a.wav", "base/replay/wav24/b.wav"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(name.encode())
            rows = [{"id": "a", "split": "train", "audio": str(root / "teacher/wav24/a.wav")},
                    {"id": "b", "split": "test", "audio": str(root / "base/replay/wav24/b.wav")}]
            paths = split_manifests(rows, root / "work/data")
            for split, name in (("train", "teacher/wav24/a.wav"), ("test", "base/replay/wav24/b.wav")):
                (row,) = read_jsonl(paths[split])
                self.assertEqual((paths[split].parent / row["audio"]).read_bytes(), name.encode())
            self.assertEqual(read_jsonl(paths["validation"]), [])


class JournalTests(unittest.TestCase):
    def test_a_journal_drops_a_last_line_written_only_in_part(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal.jsonl"
            with journal.open("a", encoding="utf-8") as stream:
                append(stream, {"id": 1}, sync=False)
                append(stream, {"id": 2})
                stream.write('{"id": 3, "torn":')
            self.assertEqual([r["id"] for r in recover(journal)], [1, 2])
            self.assertTrue(journal.read_text().endswith("\n"))
