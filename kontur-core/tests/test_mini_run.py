import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "kontur-core/src")

import mini_run

class TestMiniRun(unittest.TestCase):
	def test_token_count(self):
		self.assertEqual(mini_run.token_count("20M"), 20_000_000)
		self.assertEqual(mini_run.token_count("5m"), 5_000_000)
		self.assertEqual(mini_run.token_count("1e3"), 1000)
		self.assertEqual(mini_run.token_count(50), 50)

	def test_estimate_hours(self):
		self.assertEqual(mini_run.estimate_hours(1740 * 3600, 1740), 1.0)
		self.assertIsNone(mini_run.estimate_hours(1, 0))

	def test_build_commands_buttons_a_e_and_mini_sizes(self):
		with tempfile.TemporaryDirectory() as tmp:
			root = Path("kontur-core").parent.resolve()
			plan = mini_run.build_commands(root, tmp, pretrain_tokens=20_000_000, sft_tokens=5_000_000)
			cmds = plan["commands"]
			self.assertEqual(set(cmds), {"A_data", "B_pretrain", "C_build_sft", "C_train_sft", "D_eval", "E_demo"})
			joined = json.dumps(cmds)
			self.assertIn("kontur_launch.py", joined)
			self.assertIn("build_sft.py", joined)
			self.assertIn("train_sft.py", joined)
			self.assertIn("eval_agent.py", joined)
			self.assertIn("eval_code.py", joined)
			self.assertIn("eval.py", joined)
			self.assertIn("agent.py", joined)
			a = " ".join(str(x) for x in cmds["A_data"])
			b = " ".join(str(x) for x in cmds["B_pretrain"])
			self.assertIn("--data-tokens 20000000", a)
			self.assertIn("--tokens-total 20000000", b)
			self.assertIn("--no-train", a)
			self.assertIn("--no-data", b)
			self.assertIn("kontur-tok.json", joined)
			self.assertIn("agent_eval.json", joined)
			self.assertIn("demo_transcript.json", joined)

	def test_dry_run_does_not_call_runner(self):
		calls = []
		def runner(cmd, cwd=None):
			calls.append(cmd)
		with tempfile.TemporaryDirectory() as tmp:
			res = mini_run.run_mini(".", tmp, pretrain_tokens="20M", sft_tokens="5M", runner=runner, dry_run=True, skip_pip=True)
		self.assertEqual(res["event"], "mini_run_dry_run")
		self.assertEqual(calls, [])
		self.assertEqual(res["estimate"]["pretrain_tokens"], 20_000_000)
		self.assertEqual(res["estimate"]["sft_tokens"], 5_000_000)
		self.assertGreater(res["estimate"]["pretrain_hours_at_1740_tok_s"], 0)

	def test_fake_runner_full_mini_run_order_and_export(self):
		with tempfile.TemporaryDirectory() as tmp:
			calls = []
			def runner(cmd, cwd=None):
				calls.append([str(x) for x in cmd])
				cmd_text = " ".join(str(x) for x in cmd)
				if "kontur_launch.py" in cmd_text and "--no-train" in cmd:
					(Path(tmp) / "kontur-tok.json").write_text("{}", encoding="utf-8")
					(Path(tmp) / "shards").mkdir(exist_ok=True)
					(Path(tmp) / "shards" / "manifest.json").write_text("{}", encoding="utf-8")
					(Path(tmp) / "holdout").mkdir(exist_ok=True)
					(Path(tmp) / "holdout" / "manifest.json").write_text("{}", encoding="utf-8")
					(Path(tmp) / "data_report.json").write_text("{}", encoding="utf-8")
				if "kontur_launch.py" in cmd_text and "--no-data" in cmd:
					ckpt = Path(tmp) / "ckpt"
					ckpt.mkdir(exist_ok=True)
					(ckpt / "ckpt_00000001.pt").write_bytes(b"x")
				if "train_sft.py" in cmd_text:
					ckpt = Path(tmp) / "sft_ckpt"
					ckpt.mkdir(exist_ok=True)
					(ckpt / "ckpt_00000001.pt").write_bytes(b"x")
				if "eval_agent.py" in cmd_text:
					(Path(tmp) / "agent_eval.json").write_text("{}", encoding="utf-8")
				if "eval_code.py" in cmd_text:
					(Path(tmp) / "code_eval.json").write_text("{}", encoding="utf-8")
				if cmd_text.endswith("agent.py") or " agent.py " in cmd_text:
					pass
				if str(Path("kontur-core") / "src" / "agent.py") in cmd_text or "/agent.py" in cmd_text:
					(Path(tmp) / "demo_transcript.json").write_text("[]", encoding="utf-8")
				if cmd_text.endswith("eval.py") or "/eval.py " in cmd_text:
					(Path(tmp) / "eval.json").write_text("{}", encoding="utf-8")
			res = mini_run.run_mini(".", tmp, pretrain_tokens=1000, sft_tokens=500, runner=runner, skip_pip=True)
			names = ["kontur_launch" if any("kontur_launch.py" in x for x in c) else "build_sft" if any("build_sft.py" in x for x in c) else "train_sft" if any("train_sft.py" in x for x in c) else "eval_agent" if any("eval_agent.py" in x for x in c) else "eval_code" if any("eval_code.py" in x for x in c) else "agent" if any(x.endswith("agent.py") for x in c) else "eval" if any(x.endswith("eval.py") for x in c) else "other" for c in calls]
			self.assertEqual(names[0], "kontur_launch")
			self.assertLess(names.index("build_sft"), names.index("train_sft"))
			self.assertLess(names.index("train_sft"), names.index("eval_agent"))
			self.assertTrue(Path(res["export_zip"]).exists())
			export_names = set()
			import zipfile
			with zipfile.ZipFile(res["export_zip"]) as z:
				export_names = set(z.namelist())
			self.assertIn("kontur-tok.json", export_names)
			self.assertIn("pretrain_checkpoint.pt", export_names)
			self.assertIn("sft_checkpoint.pt", export_names)

	def test_unified_notebook_and_runbook(self):
		nb = json.load(open("kontur-core/kontur_any_service.ipynb", encoding="utf-8"))
		src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
		for name in ("ON_COLAB", "ON_KAGGLE", "Button A", "Button B", "Button C", "Button D", "Button E", "Phase 7", "mini_run"):
			self.assertIn(name, src)
		self.assertNotIn("os.environ[\"HF_TOKEN\"] = \"hf_", src)

if __name__ == "__main__":
	unittest.main()
