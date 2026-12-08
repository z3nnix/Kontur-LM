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

	def test_diff_format_renders_unified_diff(self):
		ex = {
			"old_file": "src/x.c",
			"new_file": "src/x.c",
			"old_contents": "int f(void) {\n\treturn 1;\n}\n",
			"new_contents": "int f(void) {\n\treturn 2;\n}\n",
			"subject": "fix: return 2",
			"message": "fix: return 2\n\nBody text.",
			"license": "mit",
		}
		cfg = {"min_bytes": 16, "max_bytes": 100000, "license_filter": True}
		src = {"format": "diff", "license_field": "license"}
		text = cs.doc_text(ex, src, cfg)
		self.assertIn("fix: return 2", text)
		self.assertIn("--- a/src/x.c", text)
		self.assertIn("+++ b/src/x.c", text)
		self.assertIn("-\treturn 1;", text)
		self.assertIn("+\treturn 2;", text)
		self.assertNotIn("Body text.", text.split("--- a/")[1])

	def test_diff_format_skips_empty(self):
		text = cs.doc_text({"old_contents": "", "new_contents": ""}, {"format": "diff"}, {"min_bytes": 1, "max_bytes": 1000})
		self.assertEqual(text, "")

	def test_load_source_with_data_files_uses_loader(self):
		import datasets
		calls = []
		orig = datasets.load_dataset

		def fake_load(name, **kw):
			calls.append((name, kw))
			return FakeIterable([{"text": "x"}])

		datasets.load_dataset = fake_load
		try:
			cs._load_source({"dataset": "fake/json", "loader": "json", "data_files": "https://example/x.jsonl", "split": "train"}, None)
		finally:
			datasets.load_dataset = orig
		self.assertEqual(len(calls), 1)
		self.assertEqual(calls[0][0], "json")
		self.assertEqual(calls[0][1]["data_files"], "https://example/x.jsonl")
		self.assertTrue(calls[0][1]["streaming"])

	def test_required_source_failure_raises(self):
		def fail(src, token):
			raise OSError("gated")

		old = cs._load_source
		cs._load_source = fail
		try:
			with self.assertRaises(RuntimeError):
				cs._make_streams({"sources": {"code": [{"dataset": "x/y", "required": True}]}}, "code", None, {})
		finally:
			cs._load_source = old

	def test_optional_source_failure_is_skipped(self):
		def fail(src, token):
			raise OSError("gated")

		old = cs._load_source
		cs._load_source = fail
		try:
			streams = cs._make_streams({"sources": {"code": [{"dataset": "x/y"}]}}, "code", None, {})
		finally:
			cs._load_source = old
		self.assertEqual(streams, [])

	def test_unreachable_target_terminates_with_shortfall(self):
		import yaml
		rows = {k: _rows(k)[:200] for k in ("fake/code", "fake/docs", "fake/ru")}

		def fake_load(src, token):
			return FakeIterable(rows[src["dataset"]])

		cfg = self._cfg(400000)
		cfg_path = os.path.join(self.root, "cfg_short.yaml")
		with open(cfg_path, "w", encoding="utf-8") as f:
			yaml.safe_dump(cfg, f, allow_unicode=True)
		out = os.path.join(self.root, "short")
		old = cs._load_source
		cs._load_source = fake_load
		try:
			info = cs.build_streaming(cfg_path, out_dir=out, total_tokens=400000, resume=True)
		finally:
			cs._load_source = old
		self.assertTrue(info["train"]["complete"])
		for c in ("code", "tech_docs_reasoning", "russian"):
			self.assertGreater(info["shortfall"][c], 0)

	def test_exclude_lockfiles(self):
		cfg = {"min_bytes": 1, "max_bytes": 100000, "exclude_lockfiles": True}
		body = "\t\"lodash\": \"^4.0.0\"\n" * 30
		ex = {"content": body, "path": "repo/package-lock.json"}
		self.assertEqual(cs.doc_text(ex, {"text_field": "content"}, cfg), "")
		ex2 = {"content": body, "path": "repo/Cargo.lock"}
		self.assertEqual(cs.doc_text(ex2, {"text_field": "content"}, cfg), "")
		ex3 = {"content": body, "path": "repo/Cargo.toml"}
		self.assertNotEqual(cs.doc_text(ex3, {"text_field": "content"}, cfg), "")
		# commitpackft-style fields
		diff = {"old_file": "Cargo.lock", "new_file": "Cargo.lock", "old_contents": "a", "new_contents": "b"}
		self.assertEqual(cs.doc_text(diff, {"format": "diff"}, cfg), "")

	def test_strip_starcoder_tags(self):
		ex = {"content": "<reponame>org/repo<filename>src/x.c\nint main(void) { return 0; }\n"}
		cfg = {"min_bytes": 1, "max_bytes": 10000}
		out = cs.doc_text(ex, {"text_field": "content", "strip_starcoder_tags": True}, cfg)
		self.assertTrue(out.startswith("int main(void)"), out)
		self.assertNotIn("<reponame>", out)
		self.assertNotIn("<filename>", out)

if __name__ == "__main__":
	unittest.main()
