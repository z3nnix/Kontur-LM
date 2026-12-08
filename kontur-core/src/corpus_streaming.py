import argparse
import difflib
import hashlib
import json
import os
import re
import time

import yaml

from corpus import CATEGORY_CODE, CATEGORY_RUSSIAN, CATEGORY_TECH_DOCS_REASONING, MIX_RATIOS, normalize
from kontur_tok import SPECIAL_TOTAL, VOCAB_SIZE, ShardWriter, tok_version

_STARCODER_TAGS_RE = re.compile(r"^<reponame>.*?<filename>.*?\n", re.DOTALL)

def _get(example, field):
	cur = example
	for part in str(field).split("."):
		if not isinstance(cur, dict):
			return None
		cur = cur.get(part)
	return cur

def _text_of(example, field):
	v = _get(example, field)
	if v is None:
		return ""
	if isinstance(v, str):
		return v
	return json.dumps(v, ensure_ascii=False)

def _chat_text(messages):
	parts = []
	for m in messages or []:
		if not isinstance(m, dict):
			continue
		role = str(m.get("role", "user"))
		content = str(m.get("content", ""))
		if content:
			parts.append("%s: %s" % (role, content))
	return "\n".join(parts)

def _langs_of(example, field):
	if not field:
		return []
	v = _get(example, field)
	if isinstance(v, list):
		return [str(x).lower() for x in v]
	return [str(v).lower()] if v is not None else []

_LOCKFILE_NAMES = {
	"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "pnpm-lock.yml",
	"cargo.lock", "poetry.lock", "uv.lock", "gemfile.lock", "composer.lock", "pipfile.lock",
	"go.sum", "packages.lock.json", "paket.lock", "mix.lock", "pubspec.lock", "flake.lock",
	"podfile.lock", "bun.lockb", "bun.lock", "shrinkwrap.yaml", "dependency-reduced-pom.xml",
}

def _is_lockfile_name(name):
	base = name.replace("\\", "/").split("/")[-1].lower()
	if base in _LOCKFILE_NAMES:
		return True
	return base.endswith(".lock")

def _is_lockfile(example, src):
	for field in ("path", "file", "filename", "new_file", "old_file", "new_filename", "old_filename"):
		v = _get(example, field)
		if isinstance(v, str) and v.strip() and _is_lockfile_name(v.strip()):
			return True
	return False

def _is_minified_generated(text):
	if len(text) > 5000 and text.count("\n") == 0:
		return True
	if "Code generated" in text[:200] or "DO NOT EDIT" in text[:200]:
		return True
	return False

def _license_ok(example, src):
	field = src.get("license_field")
	if not field:
		return True
	allowed = [str(x).lower() for x in src.get("allowed_licenses", [])]
	lic = _get(example, field)
	if lic is None:
		return bool(src.get("allow_missing_license", True))
	vals = lic if isinstance(lic, list) else [lic]
	vals = [str(x).lower() for x in vals]
	if not allowed:
		return True
	return any(v in allowed for v in vals)

def _load_source(src, token):
	import datasets
	kwargs = {"split": src.get("split", "train"), "streaming": True}
	if src.get("name"):
		kwargs["name"] = src["name"]
	if src.get("data_dir"):
		kwargs["data_dir"] = src["data_dir"]
	if src.get("revision"):
		kwargs["revision"] = src["revision"]
	for k, v in src.get("load_kwargs", {}).items():
		kwargs[k] = v
	if token:
		kwargs["token"] = token
	if src.get("data_files"):
		return datasets.load_dataset(src.get("loader", "parquet"), data_files=src["data_files"], **kwargs)
	return datasets.load_dataset(src["dataset"], **kwargs)

class SourceStream:
	def __init__(self, key, src, token=None, skip=0):
		self.key = key
		self.src = src
		self.token = token
		self.weight = float(src.get("weight", 1.0))
		self._cur = 0.0
		self.consumed = 0
		self.retries = 0
		self._it = self._open(int(skip))

	def _open(self, skip):
		last = None
		for attempt in range(3):
			try:
				ds = _load_source(self.src, self.token)
				last = None
				break
			except Exception as e:
				last = e
				self.retries += 1
				if attempt < 2:
					time.sleep(2 * (attempt + 1))
		if last is not None:
			raise last
		if skip > 0:
			if hasattr(ds, "skip"):
				ds = ds.skip(int(skip))
			else:
				import itertools
				ds = itertools.islice(ds, int(skip), None)
			self.consumed = int(skip)
		return iter(ds)

	def reopen(self):
		self._it = self._open(self.consumed)

	def __iter__(self):
		return self

	def __next__(self):
		ex = next(self._it)
		self.consumed += 1
		return ex

def _make_streams(cfg, category, token, skip):
	out = []
	for i, src in enumerate(cfg["sources"].get(category, [])):
		key = "%s:%d:%s:%s:%s" % (category, i, src.get("dataset"), src.get("name", ""), src.get("data_dir", ""))
		try:
			s = SourceStream(key, src, token=token, skip=skip.get(key, 0))
		except Exception as e:
			print(json.dumps({"event": "source_error", "category": category, "dataset": src.get("dataset"), "error": str(e)}, ensure_ascii=False), flush=True)
			if src.get("required"):
				raise RuntimeError("required source %s failed: %s" % (src.get("dataset"), e))
			continue
		out.append(s)
	return out

def weighted_round_robin(streams):
	active = list(streams)
	total = sum(max(0.0, s.weight) for s in active) or 1.0
	while active:
		for s in active:
			s._cur += s.weight
		idx = max(range(len(active)), key=lambda j: active[j]._cur)
		s = active[idx]
		s._cur -= total
		try:
			yield s, next(s)
		except StopIteration:
			active.pop(idx)
		except Exception as e:
			print(json.dumps({"event": "source_stop", "source": s.key, "error": str(e)}, ensure_ascii=False), flush=True)
			active.pop(idx)

def _diff_text(example, src):
	old = _text_of(example, src.get("old_field", "old_contents"))
	new = _text_of(example, src.get("new_field", "new_contents"))
	if not old and not new:
		return ""
	old_file = _text_of(example, src.get("old_file_field", "old_file")) or "a"
	new_file = _text_of(example, src.get("new_file_field", "new_file")) or "b"
	parts = []
	subject = _text_of(example, "subject").strip()
	message = _text_of(example, "message").strip()
	if subject:
		parts.append(subject)
	if message and message != subject:
		parts.append(message[:2000])
	diff = difflib.unified_diff(
		old.splitlines(keepends=True),
		new.splitlines(keepends=True),
		fromfile="a/" + old_file,
		tofile="b/" + new_file,
		n=3,
	)
	parts.append("".join(diff))
	return "\n".join(p for p in parts if p).strip()

def doc_text(example, src, cfg):
	if src.get("format") == "diff":
		text = _diff_text(example, src)
	elif src.get("format") == "chat" or src.get("text_field") == "messages":
		text = _chat_text(_get(example, "messages"))
	else:
		text = _text_of(example, src.get("text_field", "text"))
	if not text:
		return ""
	if src.get("strip_starcoder_tags"):
		stripped = _STARCODER_TAGS_RE.sub("", text, count=1)
		if stripped != text:
			text = stripped
		else:
			nl = text.find("\n")
			if nl != -1 and text.startswith("<reponame>"):
				text = text[nl + 1:]
	text = normalize(text)
	langs_cfg = src.get("code_languages") or cfg.get("code_languages")
	if src.get("lang_field") and langs_cfg:
		langs = set(x.lower() for x in langs_cfg)
		if not any(x in langs for x in _langs_of(example, src["lang_field"])):
			return ""
	n = len(text.encode("utf-8", "ignore"))
	if n < cfg.get("min_bytes", 64) or n > cfg.get("max_bytes", 1_000_000):
		return ""
	if cfg.get("exclude_minified_generated") and _is_minified_generated(text):
		return ""
	if cfg.get("exclude_lockfiles") and _is_lockfile(example, src):
		return ""
	if cfg.get("license_filter") and not _license_ok(example, src):
		return ""
	if src.get("score_field") and src.get("min_score") is not None:
		v = _get(example, src["score_field"])
		if v is None or float(v) < float(src["min_score"]):
			return ""
	for field, allowed in src.get("equals", {}).items():
		v = _get(example, field)
		if isinstance(allowed, list):
			if v not in allowed:
				return ""
		elif v != allowed:
			return ""
	for field, allowed in src.get("equals_ci", {}).items():
		v = _get(example, field)
		if v is None:
			return ""
		if str(v).lower() != str(allowed).lower():
			return ""
	for field, minimum in src.get("min_value", {}).items():
		v = _get(example, field)
		if v is None or float(v) < float(minimum):
			return ""
	for bad in src.get("drop_if_contains", []):
		if bad in text:
			return ""
	return text

def _bucket(digest, hf):
	return int.from_bytes(digest[:4], "big") / 4294967296.0 < hf

def _snapshot(streams):
	return {"sources": {s.key: s.consumed for cat in streams.values() for s in cat}}

def _mix_targets(cfg, total):
	mix = cfg.get("mix", MIX_RATIOS)
	cats = [CATEGORY_CODE, CATEGORY_TECH_DOCS_REASONING, CATEGORY_RUSSIAN]
	s = sum(float(mix.get(c, 0.0)) for c in cats) or 1.0
	return cats, {c: int(round(total * float(mix.get(c, 0.0)) / s)) for c in cats}

def _hold_dir(out_dir):
	if os.path.basename(out_dir) == "shards":
		return os.path.join(os.path.dirname(out_dir), "holdout")
	return out_dir + "-holdout"

def build_streaming(config_path, out_dir=None, total_tokens=None, resume=True, token=None, tokenizer_path=None):
	with open(config_path, "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)
	out_dir = os.path.abspath(out_dir or cfg.get("output_dir", "/content/drive/MyDrive/kontur/shards"))
	os.makedirs(out_dir, exist_ok=True)
	token = token or os.environ.get(cfg.get("hf_token_env", "HF_TOKEN"))

	from tokenizers import Tokenizer
	tok = Tokenizer.from_file(tokenizer_path or cfg["kontur_tok"])
	version = tok_version(tok)
	n_vocab = tok.get_vocab_size()
	eos = tok.token_to_id("<|eos|>")
	bos = tok.token_to_id("<|bos|>")
	if eos is None or bos is None:
		raise ValueError("tokenizer lacks <|eos|>/<|bos|>")

	total = int(total_tokens or cfg.get("total_tokens") or 500_000_000)
	hf = float(cfg.get("holdout_frac", 0.0))
	shard_tokens = int(cfg.get("shard_tokens", 100_000_000))
	save_every = int(cfg.get("save_every_docs", 1024))
	cats, targets = _mix_targets(cfg, total)
	hold_targets = {c: int(round(targets[c] * hf / (1.0 - hf))) for c in cats} if hf > 0 else {c: 0 for c in cats}

	train_writer = ShardWriter(out_dir, shard_tokens, n_vocab, version, SPECIAL_TOTAL, eos_id=eos, bos_id=bos, resume=resume, save_every_docs=save_every)
	hold_writer = ShardWriter(_hold_dir(out_dir), shard_tokens, n_vocab, version, SPECIAL_TOTAL, eos_id=eos, bos_id=bos, resume=resume, save_every_docs=save_every) if hf > 0 else None

	done = {c: int(train_writer.per_category.get(c, 0)) for c in cats}
	if train_writer.complete and all(done[c] >= targets[c] for c in cats):
		info = {"out": out_dir, "total_tokens": total, "targets": targets, "done": done, "shortfall": {c: 0 for c in cats}, "train": train_writer._manifest(), "holdout": hold_writer._manifest() if hold_writer else None}
		print(json.dumps({"event": "already_complete", "out": out_dir, "total_tokens": train_writer.total}, ensure_ascii=False), flush=True)
		return info

	skip = train_writer.state.get("sources", {})
	streams = {c: _make_streams(cfg, c, token, skip) for c in cats}
	rr = {c: weighted_round_robin(streams[c]) for c in cats}
	hold_done = {c: int(hold_writer.per_category.get(c, 0)) for c in cats} if hold_writer else {c: 0 for c in cats}
	exhausted = set()
	seen = set()
	dedup = bool(cfg.get("dedup", True))
	print(json.dumps({"event": "build_start", "out": out_dir, "total_tokens": total, "targets": targets, "holdout_targets": hold_targets, "resume": resume, "done": done, "tok_version": version[:12]}, ensure_ascii=False), flush=True)

	while True:
		if all(done[c] >= targets[c] for c in cats):
			break
		if all(c in exhausted for c in cats):
			break
		progressed = False
		for c in cats:
			if done[c] >= targets[c] or c in exhausted:
				continue
			try:
				src, ex = next(rr[c])
			except StopIteration:
				exhausted.add(c)
				print(json.dumps({"event": "category_exhausted", "category": c, "tokens": done[c], "target": targets[c]}, ensure_ascii=False), flush=True)
				continue
			text = doc_text(ex, src.src, cfg)
			if not text:
				continue
			digest = hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest()
			if dedup and digest in seen:
				continue
			seen.add(digest)
			ids = tok.encode(text, add_special_tokens=False).ids
			if not ids:
				continue
			progressed = True
			snap = _snapshot(streams)
			if hold_writer is not None and hold_done[c] < hold_targets[c] and _bucket(digest, hf):
				hold_writer.add_doc(ids, category=c, state=snap)
				train_writer.state = snap
				hold_done[c] = int(hold_writer.per_category.get(c, 0))
			else:
				train_writer.add_doc(ids, category=c, state=snap)
				done[c] = int(train_writer.per_category.get(c, 0))
		if not progressed and all(done[c] >= targets[c] or c in exhausted for c in cats):
			break

	train_writer.flush()
	if hold_writer is not None:
		hold_writer.flush()
	info = {
		"out": out_dir,
		"total_tokens": total,
		"targets": targets,
		"done": done,
		"shortfall": {c: max(0, targets[c] - done[c]) for c in cats},
		"train": train_writer._manifest(),
		"holdout": hold_writer._manifest() if hold_writer else None,
	}
	print(json.dumps({"event": "build_done", "out": out_dir, "total_tokens": train_writer.total, "holdout_tokens": hold_writer.total if hold_writer else 0, "shortfall": info["shortfall"], "tok_version": version[:12]}, ensure_ascii=False), flush=True)
	return info

def sample_texts(cfg, n_docs=200000, token=None, dedup=True):
	cats, quotas = _mix_targets(cfg, n_docs)
	streams = {c: _make_streams(cfg, c, token, {}) for c in cats}
	rr = {c: weighted_round_robin(streams[c]) for c in cats}
	got = {c: 0 for c in cats}
	seen = set()
	while any(got[c] < quotas[c] for c in cats):
		progressed = False
		for c in cats:
			if got[c] >= quotas[c]:
				continue
			try:
				src, ex = next(rr[c])
			except StopIteration:
				got[c] = quotas[c]
				continue
			text = doc_text(ex, src.src, cfg)
			if not text:
				continue
			if dedup:
				h = hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest()
				if h in seen:
					continue
				seen.add(h)
			progressed = True
			got[c] += 1
			yield text
		if not progressed and all(got[c] >= quotas[c] for c in cats):
			break

def main():
	ap = argparse.ArgumentParser(prog="kontur-stream")
	ap.add_argument("--config", required=True)
	ap.add_argument("--out", default=None)
	ap.add_argument("--tokens", type=float, default=None)
	ap.add_argument("--no-resume", action="store_true")
	args = ap.parse_args()
	build_streaming(args.config, args.out, total_tokens=args.tokens, resume=not args.no_resume)

if __name__ == "__main__":
	main()
