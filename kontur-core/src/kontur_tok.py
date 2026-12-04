import argparse
import hashlib
import json
import os

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from corpus import iter_source_files, read_text

VOCAB_SIZE = 32768
PIN_MAX = 32
SPECIAL_TOTAL = 64
SHARD_TOKENS = 1_000_000

CONTROL = [
	"<|pad|>",
	"<|unk|>",
	"<|bos|>",
	"<|eos|>",
	"<|endoftext|>",
]
FIM = [
	"<|fim_prefix|>",
	"<|fim_middle|>",
	"<|fim_suffix|>",
]
TELEGRAPH = [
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
	"<|error|>",
	"<|ok|>",
]
NAMED = CONTROL + FIM + TELEGRAPH

def _special_tokens():
	assert len(NAMED) <= PIN_MAX, len(NAMED)
	reserved = ["<|reserved_%02d|>" % (len(NAMED) + i) for i in range(SPECIAL_TOTAL - len(NAMED))]
	return NAMED + reserved

SPECIAL_TOKENS = _special_tokens()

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
		for path in iter_source_files(corpus_roots):
			text = read_text(path)
			if text:
				yield text

	tok.train_from_iterator(gen(), trainer)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	tok.save(out_path)
	return tok

def encode(tok, text):
	return tok.encode(text, add_special_tokens=False).ids

def pack_shards(tok, corpus_roots, out_dir, shard_tokens=SHARD_TOKENS, manifest_path=None):
	def gen():
		for path in iter_source_files(corpus_roots):
			text = read_text(path)
			if text:
				yield text

	return pack_shards_from_iterator(tok, gen(), out_dir, shard_tokens=shard_tokens, manifest_path=manifest_path)

def pack_shards_from_iterator(tok, texts, out_dir, shard_tokens=SHARD_TOKENS, manifest_path=None):
	os.makedirs(out_dir, exist_ok=True)
	version = tok_version(tok)
	n_vocab = tok.get_vocab_size()
	buf = np.empty(0, dtype=np.uint16)
	shard_idx = 0
	total = 0
	paths = []

	def flush(arr, idx):
		path = os.path.join(out_dir, "shard_%05d.bin" % idx)
		arr.tofile(path)
		return path

	for text in texts:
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

	manifest = {
		"n_vocab": n_vocab,
		"tok_version": version,
		"special_total": SPECIAL_TOTAL,
		"dtype": "uint16",
		"shard_tokens": shard_tokens,
		"n_shards": len(paths),
		"total_tokens": total,
		"shards": [os.path.basename(p) for p in paths],
	}
	mpath = manifest_path or os.path.join(out_dir, "manifest.json")
	with open(mpath, "w", encoding="utf-8") as f:
		json.dump(manifest, f, ensure_ascii=False, indent=2)
	return {"shards": paths, "total_tokens": total, "n_shards": len(paths), "tok_version": version, "manifest": mpath}

def verify_roundtrip(tok, samples):
	for s in samples:
		ids = encode(tok, s)
		back = tok.decode(ids, skip_special_tokens=False)
		assert back == s, "roundtrip mismatch: %r -> %r" % (s, back)

def verify_special_tokens(tok):
	for i, sp in enumerate(SPECIAL_TOKENS):
		tid = tok.token_to_id(sp)
		assert tid is not None, "missing special token %s" % sp
		assert tid == i, "special token %s has id %s, expected %d" % (sp, tid, i)
	assert len(SPECIAL_TOKENS) == SPECIAL_TOTAL, len(SPECIAL_TOKENS)
	assert len(NAMED) <= PIN_MAX
	for sp in NAMED:
		assert tok.token_to_id(sp) < PIN_MAX, "named special %s not pinned < %d" % (sp, PIN_MAX)

def tok_version(tok):
	vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
	canonical = "\n".join("%d\t%s" % (i, tok_str) for tok_str, i in vocab)
	payload = str(tok.get_vocab_size()) + "\n" + canonical + "\n" + "\n".join(SPECIAL_TOKENS)
	return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def read_batch(shard_path, offset, seq_len, n_vocab=VOCAB_SIZE):
	arr = np.fromfile(shard_path, dtype=np.uint16)
	assert offset + seq_len + 1 <= arr.size, "offset+seq_len+1 exceeds shard"
	window = arr[offset:offset + seq_len + 1].astype(np.int64)
	assert int(window.max()) < n_vocab, "token id >= n_vocab"
	inp = window[:-1]
	tgt = window[1:]
	return inp, tgt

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
		print("vocab_size=%d named=%d special_total=%d tok_version=%s -> %s" % (tok.get_vocab_size(), len(NAMED), len(SPECIAL_TOKENS), tok_version(tok), args.out))
	elif args.cmd == "pack":
		tok = Tokenizer.from_file(args.tokenizer)
		info = pack_shards(tok, args.corpus, args.out, args.shard_tokens)
		print("total_tokens=%d n_shards=%d -> %s" % (info["total_tokens"], info["n_shards"], args.out))

if __name__ == "__main__":
	main()
