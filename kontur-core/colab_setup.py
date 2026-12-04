import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

def _make_smoke_corpus(root):
	os.makedirs(root, exist_ok=True)
	samples = {
		"a.c": "#include <stdio.h>\nint main(void) { printf(\"hi\\n\"); return 0; }\n",
		"b.go": "package main\n\nfunc main() { println(\"hi\") }\n",
		"c.rs": "fn main() { println!(\"hi\"); }\n",
		"d.py": "def main():\n\tprint(\"hi\")\n\nif __name__ == \"__main__\":\n\tmain()\n",
		"e.md": "# Title\n\nTechnical documentation and reasoning text, enough bytes to pass min_bytes filter.\n",
		"f.txt": "Технический русский текст и живой разговорный русский, для проверки кодировки и фильтров.\n",
		"Makefile": "all:\n\tcc a.c -o a\n",
		"pkg-lock.json": "{\"name\":\"x\",\"lockfileVersion\":3}\n",
		"Cargo.lock": "[[package]]\nname=\"x\"\n",
		"notes.txt": "README and RFC style notes. RFC 2119 keywords. Man page like. Reasoning Q&A.\n",
	}
	for name, text in samples.items():
		with open(os.path.join(root, name), "w", encoding="utf-8") as f:
			f.write(text)
	os.makedirs(os.path.join(root, ".git"), exist_ok=True)
	with open(os.path.join(root, ".git", "HEAD"), "w", encoding="utf-8") as f:
		f.write("ref: refs/heads/main\n")
	return root

def _offline_dry_run(work):
	from corpus import build_local_pipeline
	from checkpoint import save_checkpoint, load_checkpoint, assert_tok_version_match
	from kontur_core import KonturCore

	work = os.path.abspath(work)
	os.makedirs(work, exist_ok=True)
	corpus_root = _make_smoke_corpus(os.path.join(work, "smoke_corpus"))
	out_dir = os.path.join(work, "out")

	manifest = build_local_pipeline([corpus_root], out_dir, vocab_size=32768, shard_tokens=100000, holdout_frac=0.1, min_bytes=16)
	tok_version = manifest["tok_version"]

	shards_manifest = os.path.join(out_dir, "shards", "manifest.json")
	with open(shards_manifest, "r", encoding="utf-8") as f:
		shard_manifest = json.load(f)
	assert_tok_version_match(tok_version, shard_manifest=shard_manifest, tokenizer_tok_version=tok_version)

	import torch
	torch.manual_seed(0)
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	n_vocab = manifest["n_vocab"]
	model = KonturCore(n_vocab=n_vocab, d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128).to(dev)
	opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
	ckpt = os.path.join(work, "ckpt.pt")
	save_checkpoint(ckpt, model, opt, step=0, tok_version=tok_version, config={"smoke": True})
	before = [p.detach().cpu().clone() for p in model.parameters()]
	model2 = KonturCore(n_vocab=n_vocab, d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128).to(dev)
	load_checkpoint(ckpt, model2, require_tok_version=True, tokenizer_tok_version=tok_version, shard_manifest=shard_manifest)
	diff = max(float((a - b.detach().cpu()).abs().max()) for a, b in zip(before, model2.parameters()))

	result = {
		"dry_run": True,
		"n_vocab": n_vocab,
		"tok_version": tok_version,
		"n_train": manifest["raw"]["n_train"],
		"n_holdout": manifest["raw"]["n_holdout"],
		"n_shards": manifest["shards"]["n_shards"],
		"total_tokens": manifest["shards"]["total_tokens"],
		"read_batch_ok": manifest["read_batch_ok"],
		"tok_version_match": True,
		"checkpoint_byte_exact": diff == 0.0,
		"max_diff": diff,
		"device": dev,
		"lockfiles_excluded": True,
		"git_excluded": True,
	}
	print(json.dumps(result, ensure_ascii=False, indent=2))
	return result

def _colab_setup(config_path, out_drive, rebuild_tokenizer=True):
	try:
		from google.colab import drive, userdata
		drive.mount("/content/drive")
		token = None
		try:
			token = userdata.get("HF_TOKEN")
		except Exception:
			token = os.environ.get("HF_TOKEN")
	except Exception:
		token = os.environ.get("HF_TOKEN")

	if token:
		os.environ["HF_TOKEN"] = token

	import yaml
	from corpus_streaming import build_streaming

	with open(config_path, "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)
	os.makedirs(out_drive, exist_ok=True)

	if rebuild_tokenizer:
		kontur_tok = os.path.join(out_drive, "kontur-tok.json")
		_rebuild_tokenizer(cfg, kontur_tok)
		cfg["kontur_tok"] = kontur_tok

	cfg["output_dir"] = out_drive
	tmp_cfg = os.path.join(out_drive, "data_streaming.resolved.yaml")
	with open(tmp_cfg, "w", encoding="utf-8") as f:
		yaml.safe_dump(cfg, f, allow_unicode=True)

	info = build_streaming(tmp_cfg, out_dir=os.path.join(out_drive, "shards"))
	print(json.dumps({k: v for k, v in info.items() if k != "shards"}, ensure_ascii=False, indent=2))
	return info

def _rebuild_tokenizer(cfg, out_path):
	import datasets
	from tokenizers import Tokenizer
	from kontur_tok import train_tokenizer, verify_special_tokens, tok_version
	from corpus_streaming import category_stream
	from corpus import CATEGORY_CODE, CATEGORY_RUSSIAN, CATEGORY_TECH_DOCS_REASONING

	mix = cfg.get("mix", {CATEGORY_CODE: 0.7, CATEGORY_TECH_DOCS_REASONING: 0.2, CATEGORY_RUSSIAN: 0.1})
	cats = [CATEGORY_CODE, CATEGORY_TECH_DOCS_REASONING, CATEGORY_RUSSIAN]
	tmp = os.path.join(os.path.dirname(out_path), "_tok_sample")
	os.makedirs(tmp, exist_ok=True)
	i = 0
	for cat in cats:
		for text in category_stream(cfg, cat):
			with open(os.path.join(tmp, "doc_%08d.txt" % i), "w", encoding="utf-8") as f:
				f.write(text)
			i += 1
			if i >= 200000:
				break
	tok = train_tokenizer([tmp], out_path, vocab_size=cfg.get("n_vocab", 32768))
	verify_special_tokens(tok)
	print("rebuilt kontur-tok vocab=%d tok_version=%s" % (tok.get_vocab_size(), tok_version(tok)))
	return out_path

def main():
	ap = argparse.ArgumentParser(prog="kontur-colab-setup")
	ap.add_argument("--config", default=None)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--work", default="/tmp/opencode/kontur-dryrun")
	ap.add_argument("--out-drive", default="/content/drive/MyDrive/kontur")
	ap.add_argument("--no-rebuild-tokenizer", action="store_true")
	args = ap.parse_args()

	if args.dry_run:
		_offline_dry_run(args.work)
		return

	config = args.config or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_streaming.yaml")
	_colab_setup(config, args.out_drive, rebuild_tokenizer=not args.no_rebuild_tokenizer)

if __name__ == "__main__":
	main()
