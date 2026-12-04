import argparse
import os

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

VOCAB_SIZE = 32768
N_SPECIAL = 64
SHARD_TOKENS = 1_000_000

_CONTROL = [
	"<|pad|>",
	"<|unk|>",
	"<|bos|>",
	"<|eos|>",
	"<|endoftext|>",
]
_FIM = [
	"<|fim_prefix|>",
	"<|fim_middle|>",
	"<|fim_suffix|>",
]
_TELEGRAPH = [
	"<|think|>",
	"<|/think|>",
	"<|grep|>",
	"<|/grep|>",
	"<|peek|>",
	"<|/peek|>",
	"<|patch|>",
	"<|/patch|>",
	"<|build|>",
	"<|/build|>",
	"<|tool_result|>",
	"<|/tool_result|>",
]

def _special_tokens():
	named = _CONTROL + _FIM + _TELEGRAPH
	reserved = ["<|reserved_%02d|>" % i for i in range(N_SPECIAL - len(named))]
	return named + reserved

SPECIAL_TOKENS = _special_tokens()

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "target", "dist", "build"}
CODE_EXTS = {
	".c", ".h", ".cc", ".cpp", ".hpp", ".cxx", ".hxx", ".cu", ".cuh",
	".go", ".rs", ".py", ".lua", ".wren", ".s", ".asm",
	".md", ".txt", ".rst", ".json", ".toml", ".yaml", ".yml",
	".mk", ".cmake", ".sh", ".ld", ".lds", ".mk", ".make",
	"Makefile", "CMakeLists.txt",
}

def _is_text_file(name):
	base = os.path.basename(name)
	if base in CODE_EXTS:
		return True
	_, ext = os.path.splitext(name)
	return ext.lower() in CODE_EXTS

def _iter_corpus_files(roots):
	for root in roots:
		if os.path.isfile(root):
			yield root
			continue
		for dirpath, dirnames, filenames in os.walk(root):
			dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
			for name in sorted(filenames):
				path = os.path.join(dirpath, name)
				if _is_text_file(name):
					yield path

def _read_text(path):
	try:
		with open(path, "r", encoding="utf-8", errors="ignore") as f:
			return f.read()
	except OSError:
		return ""

def train_tokenizer(corpus_roots, out_path, vocab_size=VOCAB_SIZE):
	tok = Tokenizer(BPE(unk_token=None))
	tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
	tok.decoder = ByteLevelDecoder()
	trainer = BpeTrainer(
		vocab_size=vocab_size,
		special_tokens=SPECIAL_TOKENS,
		initial_alphabet=ByteLevel.alphabet(),
		show_progress=False,
	)

	def gen():
		for path in _iter_corpus_files(corpus_roots):
			text = _read_text(path)
			if text:
				yield text

	tok.train_from_iterator(gen(), trainer)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	tok.save(out_path)
	return tok

def encode(tok, text):
	return tok.encode(text, add_special_tokens=False).ids

def pack_shards(tok, corpus_roots, out_dir, shard_tokens=SHARD_TOKENS):
	os.makedirs(out_dir, exist_ok=True)
	buf = np.empty(0, dtype=np.uint16)
	shard_idx = 0
	total = 0
	paths = []

	def flush(arr, idx):
		path = os.path.join(out_dir, "shard_%05d.bin" % idx)
		arr.tofile(path)
		return path

	for path in _iter_corpus_files(corpus_roots):
		text = _read_text(path)
		if not text:
			continue
		ids = np.array(encode(tok, text), dtype=np.uint16)
		buf = np.concatenate([buf, ids])
		total += len(ids)
		while len(buf) >= shard_tokens:
			paths.append(flush(buf[:shard_tokens], shard_idx))
			buf = buf[shard_tokens:]
			shard_idx += 1

	if len(buf) > 0:
		paths.append(flush(buf, shard_idx))

	return {"shards": paths, "total_tokens": total, "n_shards": len(paths)}

def verify_roundtrip(tok, samples):
	for s in samples:
		ids = encode(tok, s)
		back = tok.decode(ids, skip_special_tokens=False)
		assert back == s, "roundtrip mismatch: %r -> %r" % (s, back)

def verify_special_tokens(tok):
	for sp in SPECIAL_TOKENS:
		assert tok.token_to_id(sp) is not None, "missing special token %s" % sp
	assert len(SPECIAL_TOKENS) == N_SPECIAL, len(SPECIAL_TOKENS)

def main():
	ap = argparse.ArgumentParser(prog="kontur-tok")
	sub = ap.add_subparsers(dest="cmd", required=True)

	tr = sub.add_parser("train")
	tr.add_argument("--corpus", nargs="+", required=True)
	tr.add_argument("--out", required=True)
	tr.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)

	pk = sub.add_parser("pack")
	pk.add_argument("--corpus", nargs="+", required=True)
	pk.add_argument("--tokenizer", required=True)
	pk.add_argument("--out", required=True)
	pk.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)

	args = ap.parse_args()

	if args.cmd == "train":
		tok = train_tokenizer(args.corpus, args.out, args.vocab_size)
		verify_special_tokens(tok)
		print("vocab_size=%d special=%d -> %s" % (tok.get_vocab_size(), len(SPECIAL_TOKENS), args.out))
	elif args.cmd == "pack":
		tok = Tokenizer.from_file(args.tokenizer)
		info = pack_shards(tok, args.corpus, args.out, args.shard_tokens)
		print("total_tokens=%d n_shards=%d -> %s" % (info["total_tokens"], info["n_shards"], args.out))

if __name__ == "__main__":
	main()
