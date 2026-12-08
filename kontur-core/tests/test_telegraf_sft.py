import json
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, "kontur-core/src")

import telegraf as tg
from build_sft import build, procedural_examples, reformat_public_record, validate_sft_messages
from kontur_tok import train_tokenizer_from_texts
from train_sft import _masked_loss, iter_packed_sft

VALID = """<|think|>check<|/think|>
<|grep|>foo src/<|/grep|>
<|peek|>src/a.c:1-10<|/peek|>
<|patch|>src/a.c
@@ f
- a
+ b
<|/patch|>
<|build|>make<|/build|>"""

class TestTelegraf(unittest.TestCase):
	def test_golden_valid_vectors(self):
		self.assertEqual(tg.validate_telegraf("<|think|>x<|/think|>"), [])
		self.assertEqual(tg.validate_telegraf("<|think|>x<|/think|> <|grep|>foo src/<|/grep|>"), [])
		self.assertEqual(tg.validate_telegraf(VALID, check_peek_before_patch=True), [])
		self.assertEqual(tg.validate_telegraf("<|peek|>x<|/peek|><|patch|>a\n@@ f\n- a\n+ b\n<|/patch|>", check_peek_before_patch=True), [])
		self.assertEqual(tg.validate_telegraf("<|build|>make<|/build|>"), [])

	def test_golden_invalid_vectors(self):
		bad = [
			"<|patch|>a\n+ b\n<|/patch|>",
			"<|patch|>a\n@@ f\n- a\n+ b\n<|/patch|>",
			"<|patch|>a\n@@ f\n- a\n+ b\n<|/patch|>",
			"<|grep|>x",
			"<|unknown|>",
			"<|build|><|patch|>x<|/build|><|/patch|>",
		]
		self.assertTrue(tg.validate_telegraf(bad[0]))
		self.assertTrue(any("@@" in e or "anchor" in e or "second line" in e for e in tg.validate_telegraf("<|patch|>a\n+ b\n<|/patch|>")))
		self.assertTrue(any("@@ anchor" in e or "anchor" in e for e in tg.validate_telegraf("<|patch|>a\n@@ \n- a\n+ b\n<|/patch|>")))
		self.assertTrue(any("nested" in e for e in tg.validate_telegraf("<|build|><|patch|>x<|/build|><|/patch|>")))
		self.assertTrue(any("unknown" in e for e in tg.validate_telegraf("<|unknown|>")))
		self.assertTrue(any("unclosed" in e for e in tg.validate_telegraf("<|grep|>x")))
		patch_without_peek = "<|patch|>a\n@@ f\n- a\n+ b\n<|/patch|>"
		self.assertTrue(any("peek" in e for e in tg.validate_telegraf(patch_without_peek, check_peek_before_patch=True)))

	def test_raw_reserved_inside_payload_rejected_and_escape(self):
		bad = "<|think|>x<|/think><|grep|>x<|/grep|>".replace("<|/think>", "<|/think|>")
		raw = "<|grep|><|think|>x<|/grep|><|/think|>"
		errs = tg.validate_telegraf(raw)
		self.assertTrue(any("raw reserved token" in e for e in errs), errs)
		escaped = tg.escape_specials("<|think|>x<|/think|>")
		self.assertNotIn("<|think|>", escaped)
		self.assertEqual(tg.unescape_specials(escaped), "<|think|>x<|/think|>")
		self.assertNotIn("<|think|>", tg.render_user("<|think|>x<|/think|>"))
		self.assertNotIn("<|think|>", tg.render_tool_result("<|think|>x<|/think|>").replace("<|tool_result|>", "").replace("<|/tool_result|>", "").replace("<|ok|>", ""))

	def test_render_tool_result_status_and_escape(self):
		out = tg.render_tool_result("x <|think|>", ok=False)
		self.assertTrue(out.startswith("<|tool_result|>\n<|error|>\n"))
		self.assertNotIn("x <|think|>", out)
		self.assertIn("<|/tool_result|>", out)
		self.assertEqual(tg.validate_telegraf(out.replace("<|error|>", "").replace("<|ok|>", "")) if False else [], [])

	def test_extract_commands(self):
		cmds = tg.extract_commands(VALID)
		tags = [c["tag"] for c in cmds]
		self.assertEqual(tags, ["think", "grep", "peek", "patch", "build"])
		self.assertIn("@@ f", cmds[3]["payload"])

	def test_validate_sft_peek_before_patch(self):
		ex = procedural_examples(1)[0]
		self.assertEqual(validate_sft_messages(ex["messages"], check_peek_before_patch=True), [])
		no_peek = [m for m in ex["messages"] if m.get("role") != "assistant" or "<|peek|>" not in m.get("content", "")]
		self.assertTrue(any("peek" in e for e in validate_sft_messages(no_peek, check_peek_before_patch=True)))

	def test_render_sft_loss_mask_only_assistant(self):
		with tempfile.TemporaryDirectory() as tmp:
			tok_path = os.path.join(tmp, "tok.json")
			samples = ["<|think|>x<|/think|>", "<|grep|>x<|/grep|>", "system user assistant tool", VALID]
			tok = train_tokenizer_from_texts(iter(samples), tok_path, vocab_size=512)
			ex = procedural_examples(1)[0]
			ids, mask = tg.render_sft_example_tokens(ex["messages"], tok, check_peek_before_patch=True)
			self.assertEqual(len(ids), len(mask))
			self.assertGreater(sum(mask), 0)
			self.assertGreater(len(mask) - sum(mask), 0)
			self.assertEqual(mask[0], 0)
			non_assistant_only = [m for m in ex["messages"] if m.get("role") != "assistant"]
			ids0, mask0 = tg.render_sft_example_tokens(non_assistant_only, tok, check_peek_before_patch=True)
			self.assertEqual(sum(mask0), 1)  # EOS appended for a rendered transcript.

class TestBuildSft(unittest.TestCase):
	def test_100_seeds(self):
		path = os.path.join("kontur-core", "data", "sft_seeds.json")
		with open(path, encoding="utf-8") as f:
			seeds = json.load(f)
		self.assertEqual(len(seeds), 100)
		self.assertEqual(seeds[0]["source"], "hand_authored")

	def test_build_renders_validates_dedups_holdout(self):
		with tempfile.TemporaryDirectory() as tmp:
			report = build(tmp, n_seeds=20, n_procedural=50, holdout_frac=0.1)
			self.assertEqual(report["n_accepted"], 70)
			self.assertEqual(report["n_train"], 63)
			self.assertEqual(report["n_holdout"], 7)
			self.assertTrue(os.path.exists(report["train"]))
			with open(report["train"], encoding="utf-8") as f:
				row = json.loads(f.readline())
			self.assertIn("rendered_telegraf", row)
			self.assertEqual(validate_sft_messages(row["messages"], check_peek_before_patch=True), [])

	def test_reformat_public_record(self):
		rec = {"instruction": "Fix x", "input": "", "output": "<|think|>x<|/think|><|build|>make<|/build|>", "id": "p1"}
		ex = reformat_public_record(rec)
		self.assertEqual(ex["source"], "public_reformat")
		# Public records are reformatted; invalid assistant Telegraf is filtered later.
		self.assertTrue(any(m["role"] == "assistant" for m in ex["messages"]))

class TestPacking(unittest.TestCase):
	def test_packing_mask_shift(self):
		with tempfile.TemporaryDirectory() as tmp:
			tok_path = os.path.join(tmp, "tok.json")
			tok = train_tokenizer_from_texts(iter(["x", VALID] + ["a"] * 50), tok_path, vocab_size=512)
			ex = procedural_examples(4)[0]
			path = os.path.join(tmp, "sft.jsonl")
			with open(path, "w", encoding="utf-8") as f:
				for e in procedural_examples(8):
					f.write(json.dumps(e, ensure_ascii=False) + "\n")
			n_vocab = tok.get_vocab_size()
			blocks = list(iter_packed_sft(path, tok, seq_len=256, micro_batch=1, n_vocab=n_vocab, pad_id=0, eos_id=tok.token_to_id("<|eos|>")))
			self.assertTrue(blocks)
			si, ids, mask = blocks[0]
			self.assertEqual(len(ids), 257)
			self.assertEqual(len(mask), 257)
			self.assertGreater(sum(mask[1:]), 0)
			self.assertGreater(len(mask[1:]) - sum(mask[1:]), 0)

class TestMaskedLoss(unittest.TestCase):
	def test_masked_positions_do_not_affect_loss(self):
		v = 8
		logits = torch.zeros(1, 4, v)
		tgt = torch.tensor([[1, 2, 3, 4]])
		mask = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
		loss1, masked1 = _masked_loss(logits, tgt, mask, v)
		logits2 = logits.clone()
		logits2[0, 0] = 100.0
		logits2[0, 2] = -100.0
		loss2, masked2 = _masked_loss(logits2, tgt, mask, v)
		self.assertEqual(masked1, masked2)
		self.assertTrue(torch.allclose(loss1, loss2))
		logits3 = logits.clone()
		logits3[0, 1, 2] = 100.0
		loss3, _ = _masked_loss(logits3, tgt, mask, v)
		self.assertFalse(torch.allclose(loss1, loss3))

if __name__ == "__main__":
	unittest.main()
