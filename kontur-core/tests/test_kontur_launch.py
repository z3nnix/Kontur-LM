import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "kontur-core")

import kontur_launch as kl

class TestLauncher(unittest.TestCase):
	def test_truthy(self):
		self.assertTrue(kl._truthy("1"))
		self.assertTrue(kl._truthy("YES"))
		self.assertTrue(kl._truthy("on"))
		self.assertFalse(kl._truthy("0"))
		self.assertFalse(kl._truthy(""))

	def test_repo_root_points_to_repo_root(self):
		root = kl.repo_root()
		self.assertTrue((root / "kontur-core").is_dir(), root)
		self.assertTrue((root / "kontur-core" / "src").is_dir(), root)

	def test_kontur_core_dir(self):
		root = kl.repo_root()
		self.assertEqual(kl.kontur_core_dir().name, "kontur-core")
		self.assertTrue((kl.kontur_core_dir() / "src").is_dir())

	def test_choose_work_dir_explicit(self):
		with tempfile.TemporaryDirectory() as tmp:
			self.assertEqual(kl.choose_work_dir(explicit=tmp), Path(tmp).resolve())

	def test_choose_work_dir_env(self):
		with tempfile.TemporaryDirectory() as tmp:
			old = os.environ.get("KONTUR_HOME")
			os.environ["KONTUR_HOME"] = tmp
			try:
				self.assertEqual(kl.choose_work_dir(service="local"), Path(tmp).resolve())
			finally:
				if old is None:
					os.environ.pop("KONTUR_HOME", None)
				else:
					os.environ["KONTUR_HOME"] = old

	def test_load_dotenv_no_override(self):
		with tempfile.TemporaryDirectory() as tmp:
			path = os.path.join(tmp, ".env")
			with open(path, "w", encoding="utf-8") as f:
				f.write("FOO=from_file\nBAR=2\n# comment\n\nBAZ=\n")
			old_foo = os.environ.get("FOO")
			os.environ["FOO"] = "from_env"
			os.environ.pop("BAR", None)
			try:
				kl.load_dotenv(path)
				self.assertEqual(os.environ["FOO"], "from_env")
				self.assertEqual(os.environ["BAR"], "2")
			finally:
				if old_foo is None:
					os.environ.pop("FOO", None)
				else:
					os.environ["FOO"] = old_foo
				os.environ.pop("BAR", None)
				os.environ.pop("BAZ", None)

	def test_parse_args(self):
		args = kl.parse_args(["--work-dir", "/tmp/x", "--session-hours", "5", "--no-data", "--no-rebuild-tokenizer"])
		self.assertEqual(args.work_dir, "/tmp/x")
		self.assertEqual(args.session_hours, 5.0)
		self.assertTrue(args.no_data)
		self.assertFalse(args.rebuild_tokenizer)
		self.assertEqual(args.stop_margin_minutes, 20.0)
		self.assertEqual(args.data_tokens, 1e10)

	def test_write_train_config_overrides_and_preserves(self):
		with tempfile.TemporaryDirectory() as tmp:
			core = kl.kontur_core_dir()
			work = Path(tmp)
			args = kl.parse_args(["--session-hours", "3", "--stop-margin-minutes", "15", "--tokens-total", "2000000000", "--ckpt-every-minutes", "10", "--keep", "3"])
			path = kl.write_train_config(core, work, args)
			with open(path, encoding="utf-8") as f:
				cfg = __import__("yaml").safe_load(f.read())
			self.assertEqual(cfg["tokens_total"], 2_000_000_000)
			self.assertEqual(cfg["max_hours"], 3.0)
			self.assertEqual(cfg["stop_margin_minutes"], 15.0)
			self.assertEqual(cfg["ckpt_every_minutes"], 10.0)
			self.assertEqual(cfg["keep"], 3)
			self.assertTrue(cfg["allow_neg_eigval"])
			self.assertEqual(cfg["d_model"], 768)
			self.assertEqual(cfg["n_layers"], 32)
			self.assertTrue(cfg["shards"].endswith("shards"))
			self.assertTrue(cfg["kontur_tok"].endswith("kontur-tok.json"))
			self.assertTrue(cfg["out"].endswith("ckpt"))

if __name__ == "__main__":
	unittest.main()
