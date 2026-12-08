import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "kontur-core/src")

import agent
from agent import _safe_path, apply_patch, grep, is_allowed_command, peek, render_tool_result, run_agent, run_build, validate_telegraf
from eval_agent import evaluate as evaluate_agent, load_tasks
from eval_code import evaluate_fim_cases, fim_exact_match, fim_prompt

def _perfect_eval_generator(prompt, max_new_tokens=768, turn=0):
	m = re.search(r"In taskmod\.py, change value\(\) to return (\d+) instead of (\d+)\.", prompt)
	new = m.group(1) if m else "1"
	old = m.group(2) if m else "0"
	if turn == 0:
		return "<|think|>Read value.<|/think|>\n<|peek|>taskmod.py<|/peek|>"
	if turn == 1:
		return """<|think|>Replace return.<|/think|>
<|patch|>taskmod.py
@@ value
-\treturn %s
+\treturn %s
<|/patch|>
<|build|>python -m unittest<|/build|>""" % (old, new)
	return "<|think|>Run tests.<|/think|>\n<|build|>python -m unittest<|/build|>"

class TestTelegrafAgent(unittest.TestCase):
	def test_safe_path_and_shell_policy(self):
		with tempfile.TemporaryDirectory() as tmp:
			root = Path(tmp)
			(root / "a.c").write_text("int x;\n", encoding="utf-8")
			self.assertTrue(_safe_path(root, "a.c").exists())
			with self.assertRaises(ValueError):
				_safe_path(root, "../x")
			with self.assertRaises(ValueError):
				_safe_path(root, "/etc/passwd")
		self.assertTrue(is_allowed_command("make -j12"))
		self.assertTrue(is_allowed_command("cmake -S . -B build"))
		self.assertTrue(is_allowed_command("go test ./..."))
		self.assertTrue(is_allowed_command("cargo test"))
		self.assertTrue(is_allowed_command("python -m unittest"))
		self.assertFalse(is_allowed_command("sudo make"))
		self.assertFalse(is_allowed_command("make && curl x"))
		self.assertFalse(is_allowed_command("make ; rm -rf /"))
		self.assertFalse(is_allowed_command("python -c 'x'"))
		self.assertFalse(is_allowed_command("git status"))
		self.assertFalse(is_allowed_command("curl https://example.com"))

	def test_grep_peek_patch_build_sandbox(self):
		with tempfile.TemporaryDirectory() as tmp:
			root = Path(tmp)
			(root / "src").mkdir()
			(root / "src" / "a.c").write_text("int alpha(void) {\n\treturn 1;\n}\n", encoding="utf-8")
			g = grep(root, "alpha src/")
			self.assertIn("src/a.c", g["output"])
			p = peek(root, "src/a.c:1-2")
			self.assertIn("int alpha", p["output"])
			p2 = peek(root, "alpha")
			self.assertIn("int alpha", p2["output"])
			patch = "src/a.c\n@@ alpha\n-\treturn 1;\n+\treturn 2;"
			res = apply_patch(root, patch)
			self.assertTrue(res["ok"], res)
			self.assertIn("return 2;", (root / "src" / "a.c").read_text(encoding="utf-8"))
			(root / "test.sh").write_text("echo should not run\n", encoding="utf-8")
			blocked = run_build(root, "sh test.sh", timeout=5, network_isolation=False)
			self.assertFalse(blocked["ok"])
			ok = run_build(root, "cc -fsyntax-only src/a.c", timeout=5, network_isolation=False)
			if os.system("command -v cc >/dev/null 2>&1") == 0:
				self.assertTrue(ok["ok"], ok)

	def test_apply_patch_requires_peek_in_agent_and_retries(self):
		with tempfile.TemporaryDirectory() as tmp:
			root = Path(tmp)
			(root / "a.c").write_text("int f(void) {\n\treturn 1;\n}\n", encoding="utf-8")
			calls = []
			def no_peek(prompt, max_new_tokens=768, turn=0):
				calls.append(turn)
				if turn == 0:
					return "<|patch|>a.c\n@@ f\n-\treturn 1;\n+\treturn 2;\n<|/patch|>"
				if any("peek" in e for e in []) :
					return ""
				return "<|peek|>a.c<|/peek|>"
			res = run_agent(root, "fix", no_peek, max_turns=3, stop_on_successful_build=False)
			self.assertTrue(res["summary"]["format_invalid_messages"] >= 1)
			self.assertTrue(any(e["event"] == "format_error" for e in res["transcript"]))

	def test_render_tool_result_escape_and_format(self):
		out = render_tool_result("<|think|>x<|/think|>", ok=True)
		self.assertNotIn("x<|/think|>", out)
		inner = out.split("<|ok|>\n", 1)[1].rsplit("\n<|/tool_result|>", 1)[0]
		self.assertNotIn("<|think|>", inner)
		self.assertEqual(validate_telegraf("<|think|>x<|/think|>"), [])

	def test_full_eval_agent_30_tasks(self):
		root = Path("kontur-core") / "eval_tasks"
		tasks = load_tasks(root)
		self.assertEqual(len(tasks), 30)
		report = evaluate_agent(root, _perfect_eval_generator, max_tasks=30, max_turns=8, build_timeout=10)
		self.assertEqual(report["n_tasks"], 30)
		self.assertEqual(report["format_validity"], 1.0)
		self.assertGreaterEqual(report["format_validity"], 1.0)
		self.assertGreaterEqual(report["patch_apply"], 0.9, report["results"][:2])
		self.assertGreaterEqual(report["tests_pass"], 0.9, report["results"][:2])
		self.assertGreaterEqual(report["tests_pass"], 0.9)
		self.assertIn("format_validity", report)
		self.assertIn("patch_apply", report)
		self.assertIn("build_ok", report)
		self.assertIn("tests_pass", report)
		self.assertIn("turns", report)

	def test_eval_tasks_disjoint_and_hidden(self):
		root = Path("kontur-core") / "eval_tasks"
		sft_path = Path("kontur-core") / "data" / "sft_seeds.json"
		if not sft_path.exists():
			self.skipTest("sft seeds missing")
		tasks = load_tasks(root)
		for t in tasks:
			self.assertTrue(t["disjoint_from_sft"])
			self.assertTrue(t["hidden_test_files"])
			self.assertTrue((root / t["id"] / "hidden").is_dir())

class TestEvalCode(unittest.TestCase):
	def test_fim_exact_match_and_compile(self):
		self.assertEqual(fim_exact_match(["a", "b"], ["a", "c"]), 0.5)
		prompt = fim_prompt("x", "y")
		self.assertIn("<|fim_prefix|>", prompt)
		self.assertIn("<|fim_middle|>", prompt)
		self.assertIn("<|fim_suffix|>", prompt)
		cases = [{"prefix": "def f():\n\treturn ", "suffix": "\n", "middle": "1", "language": "python"}]
		report = evaluate_fim_cases(cases, lambda *a, **k: "1", max_tasks=1)
		self.assertEqual(report["fim_exact_match"], 1.0)
		self.assertEqual(report["compile_rate"], 1.0)

if __name__ == "__main__":
	unittest.main()
