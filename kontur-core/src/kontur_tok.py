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

def train_tokenizer_from_texts(texts, out_path, vocab_size=VOCAB_SIZE):
	tok = Tokenizer(BPE(unk_token=None))
	tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
	tok.decoder = ByteLevelDecoder()
	trainer = BpeTrainer(
		vocab_size=vocab_size,
		special_tokens=SPECIAL_TOKENS,
		initial_alphabet=ByteLevel.alphabet(),
		show_progress=False,
	)
	tok.train_from_iterator(texts, trainer)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	tok.save(out_path)
	return tok

def train_tokenizer(corpus_roots, out_path, vocab_size=VOCAB_SIZE):
	def gen():
		for path in iter_source_files(corpus_roots):
			text = read_text(path)
			if text:
				yield text

	return train_tokenizer_from_texts(gen(), out_path, vocab_size)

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

def _atomic_json(path, obj):
	tmp = path + ".tmp"
	with open(tmp, "w", encoding="utf-8") as f:
		json.dump(obj, f, ensure_ascii=False, indent=2)
	os.replace(tmp, path)

class ShardWriter:
	def __init__(self, out_dir, shard_tokens, n_vocab, tok_version, special_total, eos_id=None, bos_id=None, resume=True, save_every_docs=1024):
		self.out_dir = os.path.abspath(out_dir)
		self.shard_tokens = int(shard_tokens)
		self.n_vocab = int(n_vocab)
		self.tok_version = tok_version
		self.special_total = int(special_total)
		self.eos_id = eos_id
		self.bos_id = bos_id
		self.save_every_docs = int(save_every_docs)
		self.manifest_path = os.path.join(self.out_dir, "manifest.json")
		self.state_path = os.path.join(self.out_dir, "state.json")
		self.partial_gen = -1
		self.parts = []
		self.pending = 0
		self.total = 0
		self.n_docs = 0
		self.n_shards = 0
		self.shards = []
		self.per_category = {}
		self.state = {}
		self.complete = False
		self._last_save = 0
		os.makedirs(self.out_dir, exist_ok=True)
		if resume:
			self._load()
		if self.n_shards == 0 and self.total == 0:
			self.save()

	def _load(self):
		if not os.path.exists(self.state_path):
			return
		with open(self.state_path, "r", encoding="utf-8") as f:
			st = json.load(f)
		if st.get("tok_version") != self.tok_version:
			raise ValueError("shard tok_version mismatch in %s" % self.state_path)
		self.total = int(st.get("total_tokens", 0))
		self.n_docs = int(st.get("total_docs", 0))
		self.n_shards = int(st.get("n_shards", 0))
		self.shards = list(st.get("shards", []))
		self.per_category = dict(st.get("per_category", {}))
		self.state = dict(st.get("state", {}))
		self.complete = bool(st.get("complete", False))
		self.partial_gen = int(st.get("partial_gen", -1))
		self._last_save = self.n_docs
		for name in self.shards:
			if not os.path.exists(os.path.join(self.out_dir, name)):
				raise FileNotFoundError("missing shard %s" % os.path.join(self.out_dir, name))
		if self.partial_gen >= 0:
			path = self._partial_name(self.partial_gen)
			if not os.path.exists(path):
				raise FileNotFoundError("missing partial %s" % path)
			arr = np.load(path)
			self.parts = [arr] if arr.size else []
			self.pending = int(arr.size)

	def _partial_name(self, gen):
		return os.path.join(self.out_dir, "partial_%06d.npy" % gen)

	def _manifest(self):
		return {
			"n_vocab": self.n_vocab,
			"tok_version": self.tok_version,
			"special_total": self.special_total,
			"dtype": "uint16",
			"shard_tokens": self.shard_tokens,
			"n_shards": self.n_shards,
			"total_tokens": self.total,
			"total_docs": self.n_docs,
			"per_category": self.per_category,
			"shards": list(self.shards),
			"partial_tokens": self.pending,
			"partial_gen": self.partial_gen,
			"complete": self.complete,
		}

	def save(self):
		old_gen = self.partial_gen
		new_gen = -1
		if self.pending > 0:
			new_gen = old_gen + 1
			path = self._partial_name(new_gen)
			tmp = path + ".tmp"
			with open(tmp, "wb") as f:
				np.save(f, np.concatenate(self.parts) if len(self.parts) > 1 else self.parts[0])
			os.replace(tmp, path)
		st = self._manifest()
		st["partial_gen"] = new_gen
		st["state"] = self.state
		_atomic_json(self.state_path, st)
		self.partial_gen = new_gen
		if old_gen >= 0 and old_gen != new_gen:
			old = self._partial_name(old_gen)
			if os.path.exists(old):
				os.remove(old)
		_atomic_json(self.manifest_path, self._manifest())
		self._last_save = self.n_docs

	def _write_shard(self, chunk):
		name = "shard_%05d.bin" % self.n_shards
		path = os.path.join(self.out_dir, name)
		tmp = path + ".tmp"
		chunk.tofile(tmp)
		os.replace(tmp, path)
		self.shards.append(name)
		self.n_shards += 1

	def _flush_all_pending(self):
		if self.pending == 0:
			return
		cat = np.concatenate(self.parts) if len(self.parts) > 1 else self.parts[0]
		self._write_shard(cat)
		self.parts = []
		self.pending = 0
		self.save()

	def _flush_full(self):
		while self.pending >= self.shard_tokens:
			n = 0
			acc = 0
			while n < len(self.parts) and acc < self.shard_tokens:
				acc += int(self.parts[n].size)
				n += 1
			chunk = np.concatenate(self.parts[:n]) if n > 1 else self.parts[0]
			rest = self.parts[n:]
			self._write_shard(chunk)
			self.parts = rest
			self.pending = int(sum(int(p.size) for p in rest))
			self.save()

	def add_doc(self, ids, category=None, state=None):
		if ids is None or len(ids) == 0:
			return 0
		lead = 1 if self.bos_id is not None else 0
		tail = 1 if self.eos_id is not None else 0
		arr = np.empty(len(ids) + lead + tail, dtype=np.uint16)
		i = 0
		if lead:
			arr[i] = self.bos_id
			i += 1
		arr[i:i + len(ids)] = ids
		i += len(ids)
		if tail:
			arr[i] = self.eos_id
		if int(arr.max(initial=0)) >= self.n_vocab:
			raise ValueError("token id >= n_vocab")
		self.parts.append(arr)
		self.pending += arr.size
		self.total += arr.size
		self.n_docs += 1
		if category is not None:
			self.per_category[category] = self.per_category.get(category, 0) + int(arr.size)
		if state is not None:
			self.state = state
		self._flush_full()
		if self.n_docs - self._last_save >= self.save_every_docs:
			self.save()
		return int(arr.size)

	def flush(self):
		self._flush_all_pending()
		self.complete = True
		self.save()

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
