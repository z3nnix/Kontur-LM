import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from telegraf import extract_commands, render_assistant, render_system, render_tool_result, render_user, validate_telegraf

SYSTEM_PROMPT = "You are Kontur. Emit only valid Kontur Telegraf. Before <|patch|> first run <|peek|>. Keep patches short, patch by anchors, then <|build|>. Escape raw reserved tokens inside payloads."

def _tag(payload_tag, payload):
	return "<|%s|>%s<|/%s|>" % (payload_tag, payload, payload_tag)

def _think(text):
	return _tag("think", text)

def _grep(pattern, path="."):
	return _tag("grep", "%s %s" % (pattern, path)).replace("\n", " ")

def _peek(ref):
	return _tag("peek", ref)

def _patch(path, anchor, removed, added):
	body = []
	if removed:
		body.extend("- " + line for line in removed)
	if added:
		body.extend("+ " + line for line in added)
	return _tag("patch", "\n".join([path, "@@ " + anchor, *body, ""]))

def _build(cmd):
	return _tag("build", cmd)

def _ok(content="ok"):
	return content

def _asst(content):
	errors = validate_telegraf(content)
	if errors:
		raise ValueError("bad assistant %s: %s" % (content[:100], errors[:4]))
	return {"role": "assistant", "content": content}

def _user(content):
	return {"role": "user", "content": content}

def _tool(content, ok=True):
	return {"role": "tool_result", "content": content, "ok": ok}

def procedural_examples(n=100, verified=False, disjoint_prefix="sft"):
	examples = []
	langs = [
		("C", "int %s(void) { return %d; }\n", "int %s(void) { return %d; }", "cc -fsyntax-only"),
		("C", "int %s(void) {\n\treturn %d;\n}\n", "int %s(void) {\n\treturn %d;\n}", "cc -fsyntax-only"),
		("Python", "def %s():\n\treturn %d\n", "def %s():\n\treturn %d", "python -m unittest"),
		("Go", "package main\n\nfunc %s() int { return %d }\n", "func %s() int { return %d }", "go test ./..."),
		("Rust", "fn %s() -> i32 { %d }\n", "fn %s() -> i32 { %d }", "cargo check"),
	]
	for i in range(n):
		lang, _, _, build_cmd = langs[i % len(langs)]
		name = "%s_fn_%03d" % (disjoint_prefix, i)
		path = {"C": "src/%s.c" % name, "Python": "%s.py" % name, "Go": "%s.go" % name, "Rust": "src/%s.rs" % name}[lang]
		old_value = i % 97
		new_value = old_value + 1
		snippet = ""
		if lang == "C":
			snippet = "int %s(void) {\n\treturn %d;\n}\n" % (name, old_value)
			old_lines = ["\treturn %d;" % old_value]
			new_lines = ["\treturn %d;" % new_value]
		elif lang == "Python":
			snippet = "def %s():\n\treturn %d\n" % (name, old_value)
			old_lines = ["\treturn %d" % old_value]
			new_lines = ["\treturn %d" % new_value]
		elif lang == "Go":
			snippet = "package main\n\nfunc %s() int { return %d }\n" % (name, old_value)
			old_lines = ["func %s() int { return %d }" % (name, old_value)]
			new_lines = ["func %s() int { return %d }" % (name, new_value)]
		else:
			snippet = "fn %s() -> i32 { %d }\n" % (name, old_value)
			old_lines = ["fn %s() -> i32 { %d }" % (name, old_value)]
			new_lines = ["fn %s() -> i32 { %d }" % (name, new_value)]
		assistant1 = _think("Locate %s, read it, change return value by one, run tests." % name) + "\n" + _grep(name, ".")
		assistant2 = _peek("%s" % path)
		assistant3 = _patch(path, name, old_lines, new_lines) + "\n" + _build(build_cmd)
		messages = [
			{"role": "system", "content": SYSTEM_PROMPT},
			_user("In %s, change %s to return %d instead of %d. Keep everything else unchanged." % (path, name, new_value, old_value)),
			_asst(assistant1),
			_tool("%s\n%d:%s" % (path, 1, name), ok=True),
			_asst(assistant2),
			_tool("%s\n%s" % (path, snippet), ok=True),
			_asst(assistant3),
			_tool("patch applied\nbuild ok", ok=True),
			_asst(_think("The minimal patch was applied and build/test command ran.") + "\n" + _build(build_cmd)),
			_tool("ok", ok=True),
		]
		examples.append({
			"id": "procedural_%04d" % i,
			"language": lang,
			"source": "procedural_synthetic",
			"verified_build": verified,
			"verified_tests": verified,
			"messages": messages,
		})
	return examples

def _message_from_record(m):
	if not isinstance(m, dict):
		return None
	role = m.get("role") or m.get("from") or m.get("speaker")
	if role in ("system", "prompt"):
		role = "system"
	elif role in ("human", "user", "instruction"):
		role = "user"
	elif role in ("gpt", "assistant", "model", "completion"):
		role = "assistant"
	elif role in ("tool", "function", "observation", "tool_result"):
		role = "tool_result"
	else:
		role = role or "user"
	content = m.get("content", m.get("value", m.get("text", "")))
	if not isinstance(content, str):
		content = json.dumps(content, ensure_ascii=False)
	out = {"role": role, "content": content}
	if role == "tool_result":
		out["ok"] = bool(m.get("ok", not m.get("error", False)))
	return out

def reformat_public_record(rec):
	if isinstance(rec, dict) and rec.get("messages"):
		messages = [_message_from_record(m) for m in rec["messages"]]
		messages = [m for m in messages if m]
	elif isinstance(rec, dict) and rec.get("instruction"):
		messages = [_user(rec.get("instruction", "") + ("\n" + rec.get("input", "") if rec.get("input") else ""))]
		out = rec.get("output", rec.get("response", rec.get("completion", "")))
		messages.append(_asst(out))
	else:
		messages = [_user(str(rec))]
	if not any(m.get("role") == "system" for m in messages):
		messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
	return {"id": str(rec.get("id", rec.get("commit", ""))) if isinstance(rec, dict) else "", "source": "public_reformat", "messages": messages}

def _rendered(messages):
	parts = []
	for m in messages:
		role = m.get("role")
		if role == "system":
			parts.append(render_system(m.get("content", "")))
		elif role == "user":
			parts.append(render_user(m.get("content", "")))
		elif role == "assistant":
			parts.append(render_assistant(m.get("content", "")))
		elif role == "tool_result":
			parts.append(render_tool_result(m.get("content", ""), ok=m.get("ok", True)))
		parts.append("\n")
	return "".join(parts)

def validate_sft_messages(messages, check_peek_before_patch=True, check_build_after_patch=False):
	errors = []
	seen_peek = False
	seen_patch = False
	for m in messages:
		if m.get("role") != "assistant":
			continue
		content = m.get("content", "")
		errors.extend(validate_telegraf(content))
		cmds = extract_commands(content)
		tags = [c["tag"] for c in cmds]
		if check_peek_before_patch:
			i = 0
			while i < len(tags):
				if tags[i] == "peek":
					seen_peek = True
				if tags[i] == "patch":
					if not seen_peek and not any(t == "peek" for t in tags[:i]):
						errors.append("<|peek|> before <|patch|> is required")
					seen_patch = True
				i += 1
		if check_build_after_patch and seen_patch and "build" not in tags:
			errors.append("<|build|> after <|patch|> is recommended")
	return sorted(set(errors))

def build(out_dir, n_seeds=100, n_procedural=1000, holdout_frac=0.02, seed=0, require_verified=False, input_jsonl=None, include_unverified=False, max_bytes=1_000_000):
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	seeds_path = Path(__file__).resolve().parent.parent / "data" / "sft_seeds.json"
	seeds = []
	if seeds_path.exists():
		with open(seeds_path, encoding="utf-8") as f:
			seeds = json.load(f)
	if len(seeds) < n_seeds:
		seeds = seeds + procedural_examples(n_seeds - len(seeds), verified=not require_verified, disjoint_prefix="seedgen")
	seeds = seeds[:n_seeds]
	for ex in seeds:
		ex.setdefault("source", "hand_authored")
		ex.setdefault("verified_build", False)
		ex.setdefault("verified_tests", False)
	examples = list(seeds) + procedural_examples(n_procedural, verified=False, disjoint_prefix="synthetic")
	if input_jsonl:
		with open(input_jsonl, encoding="utf-8") as f:
			for line in f:
				if line.strip():
					examples.append(reformat_public_record(json.loads(line)))
	accepted = []
	rejected = []
	for ex in examples:
		messages = ex.get("messages", [])
		errs = validate_sft_messages(messages, check_peek_before_patch=True)
		if errs:
			rejected.append({"id": ex.get("id"), "errors": errs[:8]})
			continue
		if require_verified and not (ex.get("verified_build") or include_unverified):
			rejected.append({"id": ex.get("id"), "errors": ["not verified by successful build/tests"]})
			continue
		rendered = _rendered(messages)
		if len(rendered.encode("utf-8")) > max_bytes:
			rejected.append({"id": ex.get("id"), "errors": ["too large"]})
			continue
		digest = hashlib.blake2b(rendered.encode("utf-8", "ignore"), digest_size=8).hexdigest()
		ex2 = dict(ex)
		ex2["rendered_telegraf"] = rendered
		ex2["digest"] = digest
		accepted.append(ex2)
	# dedup
	seen = set()
	deduped = []
	for ex in accepted:
		if ex["digest"] in seen:
			continue
		seen.add(ex["digest"])
		deduped.append(ex)
	accepted = deduped
	rng = random.Random(seed)
	rng.shuffle(accepted)
	n_holdout = max(1, int(round(len(accepted) * holdout_frac))) if accepted and holdout_frac > 0 else 0
	holdout = accepted[:n_holdout]
	train = accepted[n_holdout:]
	def write_jsonl(name, rows):
		path = out_dir / name
		with open(path, "w", encoding="utf-8") as f:
			for row in rows:
				f.write(json.dumps(row, ensure_ascii=False) + "\n")
		return str(path)
	train_path = write_jsonl("sft_train.jsonl", train)
	holdout_path = write_jsonl("sft_holdout.jsonl", holdout)
	all_path = write_jsonl("sft.jsonl", accepted)
	report = {
		"n_seeds": len(seeds),
		"n_procedural": n_procedural,
		"n_accepted": len(accepted),
		"n_train": len(train),
		"n_holdout": len(holdout),
		"n_rejected": len(rejected),
		"rejected_sample": rejected[:50],
		"require_verified": require_verified,
		"sources": sorted(set(ex.get("source", "unknown") for ex in accepted)),
		"train": train_path,
		"holdout": holdout_path,
		"all": all_path,
		"gate_dry_run_1m": False,
		"filter": "format + validate_telegraf + peek-before-patch + optional verified_build/test + dedup",
	}
	with open(out_dir / "build_sft_report.json", "w", encoding="utf-8") as f:
		json.dump(report, f, ensure_ascii=False, indent=2)
	print(json.dumps(report, ensure_ascii=False, indent=2))
	return report

def main():
	ap = argparse.ArgumentParser(prog="kontur-build-sft")
	ap.add_argument("--out", default="/content/drive/MyDrive/kontur/sft")
	ap.add_argument("--n-seeds", type=int, default=100)
	ap.add_argument("--n-procedural", type=int, default=1000)
	ap.add_argument("--holdout-frac", type=float, default=0.02)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--require-verified", action="store_true")
	ap.add_argument("--include-unverified", action="store_true")
	ap.add_argument("--input-jsonl", default=None)
	ap.add_argument("--max-bytes", type=int, default=1_000_000)
	args = ap.parse_args()
	build(args.out, n_seeds=args.n_seeds, n_procedural=args.n_procedural, holdout_frac=args.holdout_frac, seed=args.seed, require_verified=args.require_verified, input_jsonl=args.input_jsonl, include_unverified=args.include_unverified, max_bytes=args.max_bytes)

if __name__ == "__main__":
	main()
