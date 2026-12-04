import argparse
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import unicodedata

CODE_EXTS = {
	".c", ".h", ".cc", ".cpp", ".hpp", ".cxx", ".hxx", ".cu", ".cuh",
	".go", ".rs", ".py", ".lua", ".wren", ".s", ".asm",
	".md", ".txt", ".rst", ".json", ".toml", ".yaml", ".yml",
	".mk", ".cmake", ".sh", ".ld", ".lds", ".make",
	"Makefile", "CMakeLists.txt",
}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "target", "dist", "build", ".cache", ".idea", ".vscode"}
BINARY_EXTS = {".o", ".so", ".a", ".dylib", ".dll", ".exe", ".bin", ".kstate", ".pyc", ".class", ".jar", ".wasm", ".img", ".iso", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".xz", ".7z", ".bz2", ".tar"}
LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "npm-shrinkwrap.json", "Cargo.lock", "poetry.lock", "Pipfile.lock", "go.sum", "go.mod.sum", "composer.lock", "Gemfile.lock", "flake.lock", "pubspec.lock", "packages.lock.json"}
LOCK_EXTS = {".lock", ".lockb"}
MAN_EXTS = re.compile(r"\.[0-9]([a-z]+)?(\.gz)?$")

CATEGORY_CODE = "code"
CATEGORY_TECH_DOCS_REASONING = "tech_docs_reasoning"
CATEGORY_RUSSIAN = "russian"
MIX_RATIOS = {CATEGORY_CODE: 0.70, CATEGORY_TECH_DOCS_REASONING: 0.20, CATEGORY_RUSSIAN: 0.10}

def _is_text_file(name):
	base = os.path.basename(name)
	if base in LOCKFILES or base.lower() in {x.lower() for x in LOCKFILES}:
		return False
	_, ext = os.path.splitext(name)
	ext = ext.lower()
	if base.endswith(".lock") or ext in LOCK_EXTS:
		return False
	if ext in BINARY_EXTS:
		return False
	if base in CODE_EXTS:
		return True
	if ext in CODE_EXTS:
		return True
	if base.endswith(".gz"):
		inner = base[:-3]
		_, iext = os.path.splitext(inner)
		return iext.lower() in CODE_EXTS or _is_man_file(base)
	if _is_man_file(name):
		return True
	return False

def _is_man_file(name):
	base = os.path.basename(name)
	return bool(MAN_EXTS.search(base))

def _looks_binary(text):
	if "\x00" in text:
		return True
	return False

def read_text(path):
	try:
		if path.endswith(".gz"):
			with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
				data = f.read()
		else:
			with open(path, "r", encoding="utf-8", errors="ignore") as f:
				data = f.read()
	except (OSError, EOFError, gzip.BadGzipFile):
		return ""
	if _looks_binary(data):
		return ""
	if _is_man_file(path) or _is_man_file(path[:-3] if path.endswith(".gz") else path):
		return _man_to_text(path, data)
	return data

def _man_to_text(path, raw):
	if shutil.which("mandoc"):
		try:
			out = subprocess.run(["mandoc", "-Tutf8", path], capture_output=True, timeout=20)
			if out.returncode == 0 and out.stdout:
				return out.stdout.decode("utf-8", "ignore")
		except (OSError, subprocess.SubprocessError):
			pass
	return raw

def iter_source_files(roots):
	for root in roots:
		if os.path.isfile(root):
			if _is_text_file(root):
				yield root
			continue
		for dirpath, dirnames, filenames in os.walk(root):
			dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
			for name in sorted(filenames):
				if _is_text_file(name):
					yield os.path.join(dirpath, name)

def normalize(text):
	text = unicodedata.normalize("NFC", text)
	text = text.replace("\r\n", "\n").replace("\r", "\n")
	text = "\n".join(line.rstrip() for line in text.split("\n"))
	return text.strip("\n")

def _hash(s):
	return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()

def _norm_key(s):
	return re.sub(r"\s+", " ", s).strip().lower()

def collect(roots, min_bytes=64, max_bytes=1_000_000, dedup=True, holdout_frac=0.0, seed=0, source_name=""):
	docs = []
	seen_exact = set()
	seen_norm = set()
	for path in iter_source_files(roots):
		raw = read_text(path)
		if not raw:
			continue
		text = normalize(raw)
		n = len(text.encode("utf-8", "ignore"))
		if n < min_bytes or n > max_bytes:
			continue
		if dedup:
			h = _hash(text)
			if h in seen_exact:
				continue
			seen_exact.add(h)
			nk = _norm_key(text)
			if nk in seen_norm:
				continue
			seen_norm.add(nk)
		docs.append({"text": text, "path": path, "bytes": n, "source": source_name or _common(roots)})

	rng = random.Random(seed)
	rng.shuffle(docs)
	n_hold = int(len(docs) * holdout_frac)
	holdout = docs[:n_hold]
	train = docs[n_hold:]
	return train, holdout

def _common(roots):
	try:
		return os.path.commonpath([os.path.abspath(r) for r in roots] or ["."])
	except ValueError:
		return ""

def write_jsonl(docs, path):
	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	with open(path, "w", encoding="utf-8") as f:
		for d in docs:
			f.write(json.dumps(d, ensure_ascii=False) + "\n")
	return path

def texts_of(jsonl_path):
	out = []
	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if line:
				out.append(json.loads(line)["text"])
	return out

def assemble_mix(sources, ratios, out_path, seed=0, total=None):
	names = list(sources.keys())
	if len(ratios) != len(names):
		raise ValueError("ratios length must match sources")
	rsum = sum(ratios)
	norm = [r / rsum for r in ratios]
	rng = random.Random(seed)
	pools = {k: list(v) for k, v in sources.items()}
	for k in pools:
		rng.shuffle(pools[k])
	target_total = total if total is not None else sum(len(v) for v in pools.values())
	out = []
	for name, frac in zip(names, norm):
		want = int(round(target_total * frac))
		pool = pools[name]
		take = min(want, len(pool))
		out.extend(pool[:take])
	rng.shuffle(out)
	return write_jsonl(out, out_path)

def jsonl_texts_to_corpus_dir(jsonl_paths, out_dir):
	os.makedirs(out_dir, exist_ok=True)
	i = 0
	for p in jsonl_paths:
		for t in texts_of(p):
			with open(os.path.join(out_dir, "doc_%08d.txt" % i), "w", encoding="utf-8") as f:
				f.write(t)
			i += 1
	return out_dir

def build(roots, out_dir, min_bytes=64, max_bytes=1_000_000, dedup=True, holdout_frac=0.02, seed=0, source_name=""):
	os.makedirs(out_dir, exist_ok=True)
	train, holdout = collect(roots, min_bytes=min_bytes, max_bytes=max_bytes, dedup=dedup, holdout_frac=holdout_frac, seed=seed, source_name=source_name)
	train_path = write_jsonl(train, os.path.join(out_dir, "train.jsonl"))
	hold_path = write_jsonl(holdout, os.path.join(out_dir, "holdout.jsonl"))
	manifest = {
		"n_train": len(train),
		"n_holdout": len(holdout),
		"train_bytes": sum(d["bytes"] for d in train),
		"holdout_bytes": sum(d["bytes"] for d in holdout),
		"min_bytes": min_bytes,
		"max_bytes": max_bytes,
		"dedup": dedup,
		"holdout_frac": holdout_frac,
		"seed": seed,
		"source_name": source_name,
		"train_path": train_path,
		"holdout_path": hold_path,
	}
	with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
		json.dump(manifest, f, ensure_ascii=False, indent=2)
	return manifest

def build_local_pipeline(roots, out_dir, vocab_size=32768, shard_tokens=1_000_000, holdout_frac=0.02, seed=0, min_bytes=64, max_bytes=1_000_000):
	os.makedirs(out_dir, exist_ok=True)
	raw = build(roots, os.path.join(out_dir, "corpus"), min_bytes=min_bytes, max_bytes=max_bytes, dedup=True, holdout_frac=holdout_frac, seed=seed)
	train_txt = jsonl_texts_to_corpus_dir([raw["train_path"]], os.path.join(out_dir, "train_txt"))

	from kontur_tok import train_tokenizer, verify_special_tokens, tok_version, pack_shards, read_batch

	tok_path = os.path.join(out_dir, "kontur-tok.json")
	tok = train_tokenizer([train_txt], tok_path, vocab_size=vocab_size)
	verify_special_tokens(tok)
	version = tok_version(tok)

	shards_dir = os.path.join(out_dir, "shards")
	info = pack_shards(tok, [train_txt], shards_dir, shard_tokens=shard_tokens)
	inp, tgt = read_batch(info["shards"][0], 0, min(128, max(1, info["total_tokens"] - 1)), n_vocab=tok.get_vocab_size())

	manifest = {
		"raw": raw,
		"tok_version": version,
		"kontur_tok": tok_path,
		"n_vocab": tok.get_vocab_size(),
		"shards": info,
		"holdout_path": raw["holdout_path"],
		"read_batch_ok": bool((inp[1:] == tgt[:-1]).all()),
	}
	with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
		json.dump(manifest, f, ensure_ascii=False, indent=2)
	return manifest

def main():
	ap = argparse.ArgumentParser(prog="kontur-corpus")
	ap.add_argument("--corpus", nargs="+", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--min-bytes", type=int, default=64)
	ap.add_argument("--max-bytes", type=int, default=1_000_000)
	ap.add_argument("--no-dedup", action="store_true")
	ap.add_argument("--holdout-frac", type=float, default=0.02)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--source-name", default="")
	args = ap.parse_args()
	m = build(args.corpus, args.out, min_bytes=args.min_bytes, max_bytes=args.max_bytes, dedup=not args.no_dedup, holdout_frac=args.holdout_frac, seed=args.seed, source_name=args.source_name)
	print(json.dumps(m, ensure_ascii=False, indent=2))

if __name__ == "__main__":
	main()
