"""The teacher and its check, with a stand-in for speech.cpp and irodori-cpu."""
import os
from pathlib import Path
import stat
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch
import numpy as np
from chibi_tts.prepare.dataset import read_jsonl, teacher_jobs
from conftest import Reader


# Both commands: each writes its arguments to <name>.args beside itself.
FAKE_SPEECH = textwrap.dedent('''\
    #!{python}
    import base64, json, sys
    from pathlib import Path
    import numpy as np
    Path(sys.argv[0] + ".args").write_text(json.dumps(sys.argv[1:]))
    if sys.argv[1] == "voice":
        open(sys.argv[-1], "wb").write(b"voice")
        sys.exit(0)
    if sys.argv[1] == "pull":
        print("/models/" + sys.argv[2] + ".gguf")
        sys.exit(0)
    model = sys.argv[2]
    rate = 48000
    print(json.dumps({{"type": "ready", "model": {{"sample_rate": rate}}}}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        if message["type"] == "synthesize":
            wave = (0.5 * np.sin(np.arange(rate // 2) * 2 * np.pi * 200 / rate) * 32767).astype("<i2").tobytes()
            for seq, part in enumerate((wave[:rate // 2], wave[rate // 2:])):
                print(json.dumps({{"type": "chunk", "id": message["id"], "seq": seq, "pcm": base64.b64encode(part).decode()}}), flush=True)
            print(json.dumps({{"type": "end", "id": message["id"], "seed": message["seed"], "stop": "complete"}}), flush=True)
''')


class CheckTests(unittest.TestCase):
    def test_missing_phonemes_in_a_row_fail_a_clip_that_the_error_rate_would_pass(self):
        from chibi_tts.prepare.teacher import compare, judge
        from chibi_tts.text import reading as read_phonemes
        reader = Reader()

        def reading(text):
            return read_phonemes(reader, text)

        def judge_text(text, heard):
            return judge(reader, text, heard)
        truth = reading("靴下、片方だけ湿ってる。")
        self.assertEqual(compare(truth, truth), (0.0, 0))
        dropped = truth[2:]                                   # the teacher said 「つした、…」
        per, missing = compare(truth, dropped)
        self.assertLess(per, 0.15)
        self.assertEqual(missing, 2)
        self.assertFalse(judge_text("靴下、片方だけ湿ってる。", dropped)["ok"])
        # One phoneme lost here and there is what the recogniser itself does to a clean clip.
        scattered = truth[:3] + truth[4:10] + truth[11:]
        self.assertEqual(compare(truth, scattered)[1], 1)
        self.assertTrue(judge_text("靴下、片方だけ湿ってる。", scattered)["ok"])
        self.assertFalse(judge_text("靴下、片方だけ湿ってる。", reading("今日は晴れです。"))["ok"])

    def test_the_recogniser_is_heard_by_greedy_decoding(self):
        from chibi_tts.prepare.teacher import hear

        class Recognizer:
            blank, vocabulary = 0, {"<pad>": 0, "k": 1, "U": 2, "a": 3, "|": 4}

            def log_probs(self, wave, rate):
                path = [0, 1, 1, 0, 2, 4, 3, 3, 0, 3]             # k k _ U | a a _ a
                return np.eye(5)[path]
        self.assertEqual(hear(Recognizer(), None, 16000), ["k", "u", "a", "a"])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in ("speech", "irodori-cpu"):
            command = self.bin / name
            command.write_text(FAKE_SPEECH.format(python=sys.executable))
            command.chmod(command.stat().st_mode | stat.S_IEXEC)
        patcher = patch.dict(os.environ, {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.directory.cleanup)

    def test_the_teacher_speaks_every_clip_once(self):
        import soundfile as sf
        from chibi_tts.prepare import teacher
        jobs = teacher_jobs([{"text_id": f"t{n}", "text": "文。", "split": "train"} for n in range(3)], ["v"])
        folder = self.root / "teacher"
        manifest = teacher.speak(jobs[:2], {"v": self.root / "v.gguf"}, folder, log=lambda _: None)
        teacher.speak(jobs, {"v": self.root / "v.gguf"}, folder, log=lambda _: None)        # continues: only the third is new
        rows = read_jsonl(manifest)
        self.assertEqual([row["id"] for row in rows], ["t0_v", "t1_v", "t2_v"])
        wave, rate = sf.read(folder / rows[0]["audio"])
        self.assertEqual((rate, len(wave)), (24000, 12000))                 # two chunks of 0.25 s at 48 kHz, made 24 kHz
        self.assertAlmostEqual(float(np.abs(wave).max()), teacher.PEAK, places=3)
        self.assertEqual(sf.info(folder / "wav48" / "t0_v.wav").samplerate, 48000)

    def test_a_worker_closed_in_the_middle_of_its_answers_stops(self):
        import threading
        from chibi_tts.prepare import teacher
        worker = teacher.Worker([str(self.bin / "speech"), "worker", "model"])
        for n in range(8):                  # more audio than a pipe holds, none of it read, as after Ctrl-C
            worker._send({"type": "synthesize", "id": str(n), "text": "文。", "voice": "v", "seed": n})
        worker.process.stdin.flush()
        closing = threading.Thread(target=worker.close, daemon=True)
        closing.start()
        closing.join(30)
        self.assertFalse(closing.is_alive())
        self.assertEqual(worker.process.returncode, 0)

    def test_a_voice_file_is_made_from_the_recording(self):
        from chibi_tts.prepare import teacher
        teacher.make_voice([self.root / "me.wav"], self.root / "voices" / "me.gguf")
        self.assertEqual((self.root / "voices" / "me.gguf").read_bytes(), b"voice")

    def test_the_cpu_teacher_runs_the_model_it_fetches_and_its_clips_say_which_teacher_made_them(self):
        import json
        from chibi_tts.prepare import teacher
        jobs = teacher_jobs([{"text_id": f"t{n}", "text": "文。", "split": "train"} for n in range(2)], ["v"])
        folder = self.root / "teacher"
        teacher.speak(jobs[:1], {"v": self.root / "v.gguf"}, folder, log=lambda _: None)
        teacher.speak(jobs, {"v": self.root / "v.gguf"}, folder, log=lambda _: None, teacher="irodori-cpu", threads=2,
                      precision="int8")
        arguments = json.loads((self.bin / "irodori-cpu.args").read_text())
        self.assertEqual(arguments[:2], ["worker", f"/models/{teacher.CPU_TEACHER}.gguf"])
        self.assertIn(f"v={self.root / 'v.gguf'}", arguments)
        self.assertEqual(arguments[arguments.index("--threads") + 1], "2")
        self.assertEqual(arguments[arguments.index("--precision") + 1], "int8")
        first, second = read_jsonl(folder / "manifest.jsonl")
        self.assertNotEqual(first["teacher_model"], second["teacher_model"])
        self.assertIn("int8", second["teacher_model"])

    def test_the_cpu_teacher_makes_its_voice_file_from_the_model_it_runs_without_speech_cpp(self):
        import json
        from chibi_tts.prepare import teacher
        (self.bin / "speech").unlink()
        teacher.make_voice([self.root / "me.wav"], self.root / "voices" / "me.gguf", "irodori-cpu")
        self.assertEqual(json.loads((self.bin / "irodori-cpu.args").read_text())[:3], ["voice", "--model", teacher.CPU_TEACHER])
