import argparse
import json
import os

from corpus import build_local_pipeline


def main():
	ap = argparse.ArgumentParser(prog="kontur-proxy-data")
	ap.add_argument("--roots", nargs="+", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--vocab", type=int, default=32768)
	ap.add_argument("--shard-tokens", type=int, default=2000000)
	ap.add_argument("--holdout-frac", type=float, default=0.02)
	ap.add_argument("--min-bytes", type=int, default=64)
	ap.add_argument("--max-bytes", type=int, default=1000000)
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	manifest = build_local_pipeline(
		args.roots,
		args.out,
		vocab_size=args.vocab,
		shard_tokens=args.shard_tokens,
		holdout_frac=args.holdout_frac,
		seed=args.seed,
		min_bytes=args.min_bytes,
		max_bytes=args.max_bytes,
	)
	report = {
		"out": os.path.abspath(args.out),
		"roots": [os.path.abspath(r) for r in args.roots],
		"n_vocab": manifest["n_vocab"],
		"tok_version": manifest["tok_version"],
		"total_tokens": manifest["shards"]["total_tokens"],
		"n_shards": manifest["shards"]["n_shards"],
		"shards_manifest": manifest["shards"]["manifest"],
		"n_train": manifest["raw"]["n_train"],
		"n_holdout": manifest["raw"]["n_holdout"],
		"train_bytes": manifest["raw"]["train_bytes"],
		"holdout_bytes": manifest["raw"]["holdout_bytes"],
	}
	print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
	main()
