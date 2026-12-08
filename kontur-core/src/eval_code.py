import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from kontur_tok import FIM

FIM_PREFIX = "<|fim_prefix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_SUFFIX = "<|fim_suffix|>"

def fim_prompt(prefix, suffix):
	return FIM_PREFIX + prefix + FIM_MIDDLE + FIM_SUFFIX + suffix + FIM_MIDDLE

def fim_exact_match(predictions, expected):
	n = max(1, len(expected))
	correct = sum(1 for p, e in zip(predictions, expected) if str(p).strip() == str(e).strip())
	return correct / n

def compile_python(source):
	try:
		compile(source, "<fim>", "exec")
		return True
	except SyntaxError:
		return False

def compile_c(source, exe="cc"):
	if not shutil.which(exe):
		return None
	with tempfile.TemporaryDirectory() as tmp:
		p = Path(tmp) / "x.c"
		p.write_text(source, encoding="utf-8")
		cp = subprocess.run([exe, "-fsyntax-only", str(p)], capture_output=True, timeout=30)
		return cp.returncode == 0

def evaluate_fim_cases(cases, generate_fn, max_tasks=30, compile_check=True):
	cases = list(cases)[:max_tasks]
	predictions = []
	expected = []
	compile_results = []
	for case in cases:
		prefix = case.get("prefix", "")
		suffix = case.get("suffix", "")
		middle = case.get("middle", case.get("expected", ""))
		language = case.get("language", "python").lower()
		pred = generate_fn(fim_prompt(prefix, suffix), max_new_tokens=128, turn=0)
		pred = _trim_fim_prediction(pred)
		predictions.append(pred)
		expected.append(middle)
		if compile_check:
			full_source = prefix + pred + suffix
			if language in ("python", "py"):
				compile_results.append(compile_python(full_source))
			elif language in ("c", "cpp", "c++"):
				ok = compile_c(full_source, "cc" if language == "c" else "c++")
				if ok is not None:
					compile_results.append(ok)
			else:
				compile_results.append(compile_python(full_source))
	exact = fim_exact_match(predictions, expected)
	compile_rate = (sum(1 for x in compile_results if x) / len(compile_results)) if compile_results else None
	report = {
		"n_tasks": len(cases),
		"fim_exact_match": exact,
		"compile_rate": compile_rate,
		"pass@1": exact,
		"compile_checked": len(compile_results),
		"examples": [
			{"id": c.get("id"), "predicted": p, "expected": e, "exact": str(p).strip() == str(e).strip()}
			for c, p, e in zip(cases, predictions, expected)
		],
	}
	return report

def _trim_fim_prediction(text):
	text = "" if text is None else str(text)
	if FIM_MIDDLE in text:
		text = text.split(FIM_MIDDLE, 1)[1]
	for stop in (FIM_MIDDLE, FIM_SUFFIX, FIM_PREFIX, "<|eos|>", "<|endoftext|>"):
		if stop in text:
			text = text.split(stop, 1)[0]
	return text

def default_fim_cases(max_tasks=30):
	cases = []
	for i in range(max_tasks):
		cases.append({
			"id": "fim_%02d" % (i + 1),
			"language": "python",
			"prefix": "def f%d():\n\treturn " % i,
			"suffix": "\n",
			"middle": str(i + 1),
		})
	return cases

def main():
	ap = argparse.ArgumentParser(prog="kontur-eval-code")
	ap.add_argument("--kontur-tok", default=None)
	ap.add_argument("--ckpt", default=None)
	ap.add_argument("--cases", default=None)
	ap.add_argument("--max-tasks", type=int, default=30)
	ap.add_argument("--out-json", default="/content/drive/MyDrive/kontur/code_eval.json")
	ap.add_argument("--no-compile", action="store_true")
	ap.add_argument("--scripted", action="store_true")
	args = ap.parse_args()
	if args.cases:
		with open(args.cases, encoding="utf-8") as f:
			cases = json.load(f)
	else:
		cases = default_fim_cases(args.max_tasks)
	if args.scripted:
		def generate_fn(prompt, max_new_tokens=128, turn=0):
			if FIM_MIDDLE in prompt:
				prefix = prompt.split(FIM_MIDDLE, 1)[0][len(FIM_PREFIX):]
				m = re.search(r"return $", prefix)
				n = re.search(r"f(\d+)\(", prefix)
				num = int(n.group(1)) + 1 if n else 1
				return str(num)
			return ""
	else:
		if not args.kontur_tok or not args.ckpt:
			raise SystemExit("--kontur-tok and --ckpt are required (or use --scripted)")
		from agent import make_kontur_generator
		gen = make_kontur_generator(args.ckpt, args.kontur_tok)
		def generate_fn(prompt, max_new_tokens=128, turn=0):
			return gen(prompt, max_new_tokens=max_new_tokens, turn=turn)
	report = evaluate_fim_cases(cases, generate_fn, max_tasks=args.max_tasks, compile_check=not args.no_compile)
	Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
	with open(args.out_json, "w", encoding="utf-8") as f:
		json.dump(report, f, ensure_ascii=False, indent=2)
	print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
	main()
