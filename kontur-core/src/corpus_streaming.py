import argparse
import json
import os

import yaml

from corpus import CATEGORY_CODE, CATEGORY_RUSSIAN, CATEGORY_TECH_DOCS_REASONING, MIX_RATIOS, normalize
from kontur_tok import SPECIAL_TOTAL, VOCAB_SIZE, pack_shards_from_iterator

def _text_of(example, field):
	v = example.get(field)
	if v is None:
		return ""
	return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

def _langs_of(example, field):
	if not field:
		return []
	v = example.get(field)
	if isinstance(v, list):
		return [str(x).lower() for x in v]
	return [str(v).lower()] if v is not None else []

def _is_minified_generated(text):
	if len(text) > 5000 and text.count("\n") == 0:
		return True
	if "Code generated" in text[:200] or "DO NOT EDIT" in text[:200]:
		return True
	return False

def _license_ok(example, license_field):
	if not license_field:
		return True
	lic = example.get(license_field)
	if lic is None:
		return True
	return True

def category_stream(cfg, category):
	import datasets
	token = os.environ.get(cfg.get("hf_token_env", "HF_TOKEN"))
	langs = set(cfg.get("code_languages", [])) if category == CATEGORY_CODE else None

	def gen():
		for src in cfg["sources"].get(category, []):
			name = src["dataset"]
			split = src.get("split", "train")
			kwargs = {"streaming": True}
			if src.get("name"):
				kwargs["name"] = src["name"]
			if token:
				kwargs["token"] = token
			ds = datasets.load_dataset(name, split=split, **kwargs)
			text_field = src.get("text_field", "text")
			lang_field = src.get("lang_field")
			for ex in ds:
				text = _text_of(ex, text_field)
				if not text:
					continue
				if category == CATEGORY_CODE and langs is not None and lang_field:
					if not any(x in langs for x in _langs_of(ex, lang_field)):
						continue
				if cfg.get("exclude_minified_generated") and _is_minified_generated(text):
					continue
				if cfg.get("license_filter") and not _license_ok(ex, src.get("license_field")):
					continue
				n = len(text.encode("utf-8", "ignore"))
				if n < cfg.get("min_bytes", 64) or n > cfg.get("max_bytes", 1_000_000):
					continue
				yield normalize(text)

	return gen()

def build_streaming(config_path, out_dir=None):
	import datasets

	with open(config_path, "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)
	out_dir = out_dir or cfg.get("output_dir", "/content/drive/MyDrive/kontur/shards")
	os.makedirs(out_dir, exist_ok=True)

	from tokenizers import Tokenizer
	tok = Tokenizer.from_file(cfg["kontur_tok"])

	mix = cfg.get("mix", MIX_RATIOS)
	cats = [CATEGORY_CODE, CATEGORY_TECH_DOCS_REASONING, CATEGORY_RUSSIAN]
	probs = [mix.get(c, 0.0) for c in cats]
	s = sum(probs) or 1.0
	probs = [p / s for p in probs]

	streams = [datasets.IterableDataset.from_generator(lambda c=c: category_stream(cfg, c)) for c in cats]
	interleaved = datasets.interleave_datasets(streams, probabilities=probs, seed=cfg.get("seed", 0))

	def texts():
		for rec in interleaved:
			yield rec if isinstance(rec, str) else json.dumps(rec, ensure_ascii=False)

	info = pack_shards_from_iterator(tok, texts(), os.path.join(out_dir, "shards"), shard_tokens=cfg.get("shard_tokens", 1_000_000))
	info["mix"] = mix
	info["n_vocab"] = VOCAB_SIZE
	info["special_total"] = SPECIAL_TOTAL
	print(json.dumps({k: v for k, v in info.items() if k != "shards"}, ensure_ascii=False, indent=2))
	return info

def main():
	ap = argparse.ArgumentParser(prog="kontur-stream")
	ap.add_argument("--config", required=True)
	ap.add_argument("--out", default=None)
	args = ap.parse_args()
	build_streaming(args.config, args.out)

if __name__ == "__main__":
	main()
