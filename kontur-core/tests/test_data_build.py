import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, "kontur-core/src")

from kontur_tok import ShardWriter, train_tokenizer_from_texts
import corpus_streaming as cs

class FakeIterable:
	def __init__(self, rows):
		self.rows = rows

	def skip(self, n):
		return FakeIterable(self.rows[int(n):])

	def __iter__(self):
		return iter(self.rows)

def _rows(dataset):
	out = []
	for i in range(4000):
		if dataset == "fake/code":
			out.append({"code": "int f%d(void) { return %d; }\n" % (i, i), "language": "C", "license": "mit"})
		elif dataset == "fake/docs":
			out.append({"text": "Technical documentation paragraph %d. RFC 2119 keywords and man page style notes.\n" % i})
		else:
			out.append({"text": "Технический русский текст номер %d. Разговорный пример и документация.\n" % i})
	return out

def _fake_load(src, token):
	return FakeIterable(_rows(src["dataset"]))

class TestDataBuild(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()
		self.root = self.tmp.name
		samples = []
		for i in range(400):
			samples.append("int f%d(void) { return %d; }\n" % (i, i))
			samples.append("Technical documentation paragraph %d. RFC 2119 man page notes.\n" % i)
			samples.append("Технический русский текст номер %d. Разговорная речь.\n" % i)
		self.tok_path = os.path.join(self.root, "tok.json")
		tok = train_tokenizer_from_texts(iter(samples), self.tok_path, vocab_size=512)
		self.eos = tok.token_to_id("<|eos|>")
		self.bos = tok.token_to_id("<|bos|>")
		self.n_vocab = tok.get_vocab_size()

	def tearDown(self):
		self.tmp.cleanup()

	def test_shard_writer_resume(self):
		out = os.path.join(self.root, "w")
		ids = (np.arange(1000, 4500) % 500 + 1).astype(np.uint16)
		w = ShardWriter(out, 1000, self.n_vocab, "v1", 64, eos_id=self.eos, bos_id=self.bos, resume=True, save_every_docs=1)
		half = 1700
		w.add_doc(ids[:half])
		w.save()
		self.assertGreater(w.total, 0)
		w2 = ShardWriter(out, 1000, self.n_vocab, "v1", 64, eos_id=self.eos, bos_id=self.bos, resume=True, save_every_docs=1)
		self.assertEqual(w2.total, w.total)
		self.assertEqual(w2.pending, w.pending)
		w2.add_doc(ids[half:])
		w2.flush()
		joined = []
		for name in w2.shards:
			joined.append(np.fromfile(os.path.join(out, name), dtype=np.uint16))
		allids = np.concatenate(joined)
		expected = np.concatenate([
			np.array([self.bos], dtype=np.uint16), ids[:half], np.array([self.eos], dtype=np.uint16),
			np.array([self.bos], dtype=np.uint16), ids[half:], np.array([self.eos], dtype=np.uint16),
		])
		self.assertTrue(np.array_equal(allids, expected))

	def _cfg(self, total_tokens=3000):
		return {
			"seed": 0,
			"total_tokens": total_tokens,
			"shard_tokens": 700,
			"save_every_docs": 3,
			"n_vocab": self.n_vocab,
			"holdout_frac": 0.10,
			"min_bytes": 16,
			"max_bytes": 100000,
			"dedup": True,
			"license_filter": True,
			"exclude_minified_generated": False,
			"kontur_tok": self.tok_path,
			"mix": {"code": 0.70, "tech_docs_reasoning": 0.20, "russian": 0.10},
			"code_languages": ["C"],
			"sources": {
				"code": [{"dataset": "fake/code", "text_field": "code", "lang_field": "language", "license_field": "license", "weight": 1.0}],
				"tech_docs_reasoning": [{"dataset": "fake/docs", "text_field": "text", "weight": 1.0}],
				"russian": [{"dataset": "fake/ru", "text_field": "text", "weight": 1.0}],
			},
		}

	def _build(self, total_tokens, out=None):
		import yaml
		cfg = self._cfg(total_tokens)
		cfg_path = os.path.join(self.root, "cfg_%d.yaml" % total_tokens)
		with open(cfg_path, "w", encoding="utf-8") as f:
			yaml.safe_dump(cfg, f, allow_unicode=True)
		out = out or os.path.join(self.root, "shards")
		old = cs._load_source
		cs._load_source = _fake_load
		try:
			return out, cs.build_streaming(cfg_path, out_dir=out, total_tokens=total_tokens, resume=True)
		finally:
			cs._load_source = old

	def test_build_streaming_mix_and_holdout(self):
		out, info = self._build(3000)
		train = info["train"]
		hold = info["holdout"]
		self.assertGreaterEqual(train["total_tokens"], 3000)
		self.assertGreaterEqual(train["per_category"]["code"], 2000)
		self.assertTrue(0.6 < train["per_category"]["code"] / train["total_tokens"] < 0.8)
		self.assertTrue(0.12 < train["per_category"]["tech_docs_reasoning"] / train["total_tokens"] < 0.28)
		self.assertTrue(0.05 < train["per_category"]["russian"] / train["total_tokens"] < 0.16)
		self.assertGreater(hold["total_tokens"], 0)
		self.assertEqual(train["n_shards"], len(train["shards"]))
		for name in train["shards"]:
			arr = np.fromfile(os.path.join(out, name), dtype=np.uint16)
			self.assertEqual(int(arr[0]), self.bos)
			self.assertIn(int(self.eos), arr.tolist())
			self.assertLess(int(arr.max()), self.n_vocab)
		self.assertTrue(os.path.exists(os.path.join(out, "manifest.json")))
		self.assertTrue(os.path.exists(os.path.join(out, "state.json")))
		with open(os.path.join(out, "manifest.json"), "r", encoding="utf-8") as f:
			m = json.load(f)
		self.assertTrue(m["complete"])
		self.assertEqual(m["partial_gen"], -1)

	def test_grow_targets_resumes_without_rewriting_shards(self):
		out, first = self._build(1500)
		first_tokens = first["train"]["total_tokens"]
		first_shards = list(first["train"]["shards"])
		self.assertTrue(first["train"]["complete"])
		out2, second = self._build(3000, out=out)
		self.assertEqual(out2, out)
		self.assertGreater(second["train"]["total_tokens"], first_tokens)
		self.assertGreaterEqual(second["train"]["total_tokens"], 3000)
		self.assertTrue(second["train"]["complete"])
		self.assertEqual(second["train"]["shards"][:len(first_shards)], first_shards)
		self.assertGreaterEqual(second["train"]["per_category"]["code"], 2000)
		total = second["train"]["total_tokens"]
		cat = second["train"]["per_category"]
		self.assertTrue(0.6 < cat["code"] / total < 0.8)
		self.assertTrue(0.12 < cat["tech_docs_reasoning"] / total < 0.28)
		self.assertTrue(0.05 < cat["russian"] / total < 0.16)
		out3, third = self._build(3000, out=out)
		self.assertEqual(third["train"]["total_tokens"], total)
		self.assertEqual(third["train"]["n_shards"], second["train"]["n_shards"])

if __name__ == "__main__":
	unittest.main()
