import argparse
import json
import os

import numpy as np
from tokenizers import Tokenizer

from kontur_tok import tok_version


def _load_manifest(path):
	with open(os.path.join(path, "manifest.json"), "r", encoding="utf-8") as f:
		return json.load(f)


def _shard_files(path, manifest):
	return [os.path.join(path, name) for name in manifest.get("shards", [])]


def _sample_windows(files, window, count, seed):
	gen = np.random.default_rng(seed)
	hashes = set()
	if not files:
		return hashes
	per_file = max(1, count // len(files))
	for path in files:
		arr = np.memmap(path, dtype=np.uint16, mode="r")
		try:
			n = int(arr.size)
			if n <= window:
				windows = [np.asarray(arr, dtype=np.int64)]
			else:
				starts = gen.integers(0, n - window, size=per_file)
				windows = [np.asarray(arr[s:s + window], dtype=np.int64) for s in starts]
			for w in windows:
				hashes.add(hash(w.tobytes()))
		finally:
			arr._mmap.close()
	return hashes


def _scan_overlap(files, window, hold_hashes, max_tokens, chunk_tokens=4_000_000, per_chunk=4096):
	if not files or not hold_hashes or max_tokens <= 0:
		return None
	found = set()
	checked = 0
	seen = 0
	tail = np.empty(0, dtype=np.int64)
	for path in files:
		arr = np.memmap(path, dtype=np.uint16, mode="r")
		try:
			n = int(arr.size)
			pos = 0
			while pos < n and seen < max_tokens:
				take = min(chunk_tokens, n - pos)
				chunk = np.asarray(arr[pos:pos + take], dtype=np.int64)
				pos += take
				seen += take
				buf = np.concatenate([tail, chunk])
				if buf.size < window:
					tail = buf
					continue
				idx = np.lib.stride_tricks.sliding_window_view(buf, window)
				step = max(1, idx.shape[0] // per_chunk)
				for row in idx[::step]:
					checked += 1
					h = hash(row.tobytes())
					if h in hold_hashes and h not in found:
						found.add(h)
				tail = buf[-(window - 1):] if window > 1 else buf[-1:]
		finally:
			arr._mmap.close()
		if seen >= max_tokens:
			break
	possible = max(1, seen - max(1, window) + 1)
	return {
		"train_tokens_scanned": seen,
		"window": window,
		"holdout_windows": len(hold_hashes),
		"holdout_windows_matched": len(found),
		"holdout_window_ratio": len(found) / float(len(hold_hashes)),
		"train_windows_checked": checked,
		"train_window_coverage": checked / float(possible),
	}


def _decode_head(path, tok, n_tokens):
	arr = np.memmap(path, dtype=np.uint16, mode="r")
	try:
		n = min(n_tokens, int(arr.size))
		ids = [int(x) for x in np.asarray(arr[:n])]
	finally:
		arr._mmap.close()
	return tok.decode(ids)


def report(shards, holdout, tokenizer_path, min_tokens=0, contam_windows=2048, window=128, max_train_tokens=2_000_000_000, seed=0, mix=None, contam_max_ratio=0.01):
	out = {"shards": os.path.abspath(shards), "holdout": os.path.abspath(holdout), "ok": True, "errors": []}
	tok = Tokenizer.from_file(tokenizer_path)
	version = tok_version(tok)
	out["tokenizer"] = {"path": os.path.abspath(tokenizer_path), "n_vocab": tok.get_vocab_size(), "tok_version": version}

	train_m = _load_manifest(shards)
	hold_m = _load_manifest(holdout) if os.path.isdir(holdout) else None
	out["train"] = {k: train_m.get(k) for k in ("total_tokens", "total_docs", "n_shards", "shard_tokens", "complete", "per_category")}
	out["holdout"] = None if hold_m is None else {k: hold_m.get(k) for k in ("total_tokens", "total_docs", "n_shards", "complete", "per_category")}

	for name, m in (("train", train_m), ("holdout", hold_m)):
		if m is None:
			continue
		if m.get("tok_version") != version:
			out["ok"] = False
			out["errors"].append("%s tok_version %s != tokenizer %s" % (name, str(m.get("tok_version"))[:12], version[:12]))
		if m.get("n_vocab") != tok.get_vocab_size():
			out["ok"] = False
			out["errors"].append("%s n_vocab %s != tokenizer %s" % (name, m.get("n_vocab"), tok.get_vocab_size()))
	if hold_m is not None and hold_m.get("tok_version") != train_m.get("tok_version"):
		out["ok"] = False
		out["errors"].append("train/holdout tok_version mismatch")
	if not train_m.get("complete"):
		out["ok"] = False
		out["errors"].append("train shards not complete")
	if hold_m is not None and not hold_m.get("complete"):
		out["ok"] = False
		out["errors"].append("holdout shards not complete")
	if train_m.get("total_tokens", 0) < min_tokens:
		out["ok"] = False
		out["errors"].append("train tokens %d < required %d" % (train_m.get("total_tokens", 0), min_tokens))

	total = max(1, train_m.get("total_tokens", 0))
	cats = train_m.get("per_category", {})
	out["shares"] = {k: v / total for k, v in cats.items()}
	if mix:
		out["mix_target"] = mix
		out["mix_delta"] = {k: round(v / total - float(mix.get(k, 0.0)), 6) for k, v in cats.items()}

	files = _shard_files(shards, train_m)
	existing = [p for p in files if os.path.exists(p)]
	sizes = [os.path.getsize(p) for p in existing]
	out["shard_bytes"] = {"min": min(sizes) if sizes else 0, "max": max(sizes) if sizes else 0, "total": sum(sizes)}
	missing = [os.path.basename(p) for p in files if not os.path.exists(p)]
	if missing:
		out["ok"] = False
		out["errors"].append("missing shards: %s" % missing[:5])

	if existing:
		out["train_head"] = _decode_head(existing[0], tok, 200)
	hold_files = _shard_files(holdout, hold_m) if hold_m else []
	hold_existing = [p for p in hold_files if os.path.exists(p)]
	if hold_existing:
		out["holdout_head"] = _decode_head(hold_existing[0], tok, 200)

	if contam_windows > 0 and hold_existing:
		hold_hashes = _sample_windows(hold_existing, window, contam_windows, seed)
		out["contamination"] = _scan_overlap(existing, window, hold_hashes, max_train_tokens)
		if out["contamination"] is not None:
			ratio = out["contamination"]["holdout_window_ratio"]
			out["contamination"]["max_ratio"] = contam_max_ratio
			out["contamination"]["verdict"] = "ok" if ratio <= contam_max_ratio else "leak"
			out["contamination_ok"] = ratio <= contam_max_ratio
	return out


def main():
	ap = argparse.ArgumentParser(prog="kontur-data-report")
	ap.add_argument("--shards", default="/content/drive/MyDrive/kontur/shards")
	ap.add_argument("--holdout", default=None)
	ap.add_argument("--tokenizer", default="/content/drive/MyDrive/kontur/kontur-tok.json")
	ap.add_argument("--config", default=None)
	ap.add_argument("--min-tokens", type=int, default=0)
	ap.add_argument("--contam-windows", type=int, default=2048)
	ap.add_argument("--contam-window", type=int, default=128)
	ap.add_argument("--contam-max-ratio", type=float, default=0.01)
	ap.add_argument("--max-train-tokens", type=int, default=2_000_000_000)
	ap.add_argument("--out", default=None)
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	holdout = args.holdout
	if not holdout:
		base = os.path.basename(os.path.normpath(args.shards))
		holdout = os.path.join(os.path.dirname(os.path.normpath(args.shards)), "holdout")
	mix = None
	if args.config:
		import yaml
		with open(args.config, "r", encoding="utf-8") as f:
			cfg = yaml.safe_load(f) or {}
		mix = cfg.get("mix")
	res = report(args.shards, holdout, args.tokenizer, min_tokens=args.min_tokens, contam_windows=args.contam_windows, window=args.contam_window, max_train_tokens=args.max_train_tokens, seed=args.seed, mix=mix, contam_max_ratio=args.contam_max_ratio)
	out_path = args.out or os.path.join(os.path.dirname(os.path.normpath(args.shards)), "data_report.json")
	text = json.dumps(res, ensure_ascii=False, indent=2)
	print(text, flush=True)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	with open(out_path, "w", encoding="utf-8") as f:
		f.write(text)
	if not res["ok"]:
		raise SystemExit(1)


if __name__ == "__main__":
	main()
