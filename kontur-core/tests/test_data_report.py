import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, "kontur-core/src")

from kontur_tok import ShardWriter, tok_version, train_tokenizer_from_texts
from data_report import report

class TestDataReport(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()
		self.root = self.tmp.name
		samples = ["int f%d(void) { return %d; }\n" % (i, i) for i in range(200)]
		self.tok_path = os.path.join(self.root, "tok.json")
		tok = train_tokenizer_from_texts(iter(samples), self.tok_path, vocab_size=512)
		self.eos = tok.token_to_id("<|eos|>")
		self.bos = tok.token_to_id("<|bos|>")
		self.n_vocab = tok.get_vocab_size()
		self.version = tok_version(tok)
		rng = np.random.default_rng(0)
		self.ids = rng.integers(1, self.n_vocab, 4000, dtype=np.int64).astype(np.uint16)

	def tearDown(self):
		self.tmp.cleanup()

	def _writer(self, name):
		path = os.path.join(self.root, name)
		return path, ShardWriter(path, 300, self.n_vocab, self.version, 64, eos_id=self.eos, bos_id=self.bos, resume=False, save_every_docs=1000)

	def _build(self, train_ids=None, hold_ids=None, category="code"):
		train, tw = self._writer("shards")
		hold, hw = self._writer("holdout")
		for chunk in train_ids if train_ids is not None else [self.ids[i:i + 100] for i in range(0, 1000, 100)]:
			tw.add_doc(chunk, category=category)
		for chunk in hold_ids if hold_ids is not None else [self.ids[1000:1100]]:
			hw.add_doc(chunk, category=category)
		tw.flush()
		hw.flush()
		return train, hold

	def test_report_ok(self):
		train, hold = self._build()
		res = report(train, hold, self.tok_path, min_tokens=100, contam_windows=64)
		self.assertTrue(res["ok"], res["errors"])
		self.assertAlmostEqual(res["shares"]["code"], 1.0, places=6)
		self.assertEqual(res["train"]["complete"], True)
		self.assertEqual(res["holdout"]["complete"], True)
		self.assertEqual(res["errors"], [])
		self.assertTrue(len(res["train_head"]) > 0)
		self.assertEqual(res["contamination"]["holdout_windows_matched"], 0)
		self.assertEqual(res["contamination"]["verdict"], "ok")
		self.assertTrue(res["contamination_ok"])

	def test_report_flags_short_budget(self):
		train, hold = self._build()
		res = report(train, hold, self.tok_path, min_tokens=10 ** 9)
		self.assertFalse(res["ok"])
		self.assertTrue(any("tokens" in e for e in res["errors"]))

	def test_report_flags_missing_shard(self):
		train, hold = self._build()
		with open(os.path.join(train, "manifest.json"), "r", encoding="utf-8") as f:
			m = json.load(f)
		os.remove(os.path.join(train, m["shards"][0]))
		res = report(train, hold, self.tok_path, contam_windows=0)
		self.assertFalse(res["ok"])
		self.assertTrue(any("missing shards" in e for e in res["errors"]))

	def test_report_detects_holdout_leak(self):
		leak = self.ids[1000:1128].copy()
		train_ids = [self.ids[0:100], leak, self.ids[200:300]]
		train, hold = self._build(train_ids=train_ids, hold_ids=[leak])
		res = report(train, hold, self.tok_path, contam_windows=4096, max_train_tokens=10 ** 6)
		self.assertGreaterEqual(res["contamination"]["holdout_windows_matched"], 1)
		self.assertEqual(res["contamination"]["verdict"], "leak")
		self.assertFalse(res["contamination_ok"])

	def test_report_flags_version_mismatch(self):
		train, hold = self._build()
		with open(os.path.join(train, "manifest.json"), "r", encoding="utf-8") as f:
			m = json.load(f)
		m["tok_version"] = "deadbeef"
		with open(os.path.join(train, "manifest.json"), "w", encoding="utf-8") as f:
			json.dump(m, f)
		res = report(train, hold, self.tok_path, contam_windows=0)
		self.assertFalse(res["ok"])
		self.assertTrue(any("tok_version" in e for e in res["errors"]))

if __name__ == "__main__":
	unittest.main()
