import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from telegraf import (
	ERROR_TOKEN,
	OK_TOKEN,
	extract_commands,
	render_system,
	render_tool_result,
	render_user,
	validate_telegraf,
)

SYSTEM_PROMPT = """You are Kontur. Emit Kontur Telegraf only.
Commands: <|think|>...<|/think|>, <|grep|>pattern path?<|/grep|>, <|peek|>file:start-end<|/peek|>, <|patch|>file
@@ anchor
- old
+ new
<|/patch|>, <|build|>command<|/build|>.
Always emit <|peek|> before <|patch|>. Keep patches short. Do not nest commands. Do not emit raw reserved tokens inside payloads. Escape them."""

ALLOWED_EXECUTABLES = {
	"make", "cmake", "ctest", "ninja", "meson",
	"gcc", "cc", "g++", "c++", "clang", "clang++",
	"go", "cargo", "rustc",
	"pytest", "python", "python3",
	"mypy", "ruff",
}
SHELL_META_RE = re.compile(r"[;&|><`\n\r$]")

def _safe_path(root, rel):
	root = Path(root).resolve()
	rel = str(rel).strip()
	if not rel:
		raise ValueError("empty path")
	p = (root / rel).resolve()
	p.relative_to(root)
	if rel.startswith("/") or rel.startswith("~"):
		raise ValueError("absolute paths are not allowed")
	return p

def _rel(root, p):
	return str(Path(p).resolve().relative_to(Path(root).resolve()))

def is_allowed_command(command):
	command = (command or "").strip()
	if not command or SHELL_META_RE.search(command):
		return False
	try:
		argv = shlex.split(command)
	except ValueError:
		return False
	if not argv:
		return False
	exe = Path(argv[0]).name
	if exe not in ALLOWED_EXECUTABLES:
		return False
	if exe in ("python", "python3"):
		if len(argv) >= 3 and argv[1] == "-m" and argv[2] in ("unittest", "pytest", "mypy"):
			return len(argv) == 3 or all(not a.startswith("-c") for a in argv[3:])
		if len(argv) >= 2 and argv[1] in ("test.py", "tests.py", "unittest"):
			return False
		return len(argv) >= 2 and argv[1].startswith("test") and argv[1].endswith(".py")
	if exe == "pytest":
		return True
	if exe == "make":
		return True
	if exe == "go":
		return len(argv) >= 2 and argv[1] in ("test", "build", "vet")
	if exe == "cargo":
		return len(argv) >= 2 and argv[1] in ("test", "check", "build", "clippy")
	if exe == "cmake":
		return True
	if exe == "mypy":
		return True
	if exe == "ruff":
		return len(argv) >= 2 and argv[1] in ("check", "format", "lint")
	if exe in ("gcc", "cc", "g++", "c++", "clang", "clang++"):
		return True
	if exe == "rustc":
		return True
	return False

def _scrubbed_env(root):
	return {
		"PATH": os.environ.get("PATH", ""),
		"HOME": str(root),
		"TMPDIR": str(root),
		"LANG": "C.UTF-8",
		"LC_ALL": "C.UTF-8",
		"NO_NETWORK": "1",
		"CARGO_NET_OFFLINE": "true",
		"GOPROXY": "off",
		"PIP_NO_INDEX": "1",
		"PYTHONDONTWRITEBYTECODE": "1",
	}

def _rlimits(timeout):
	try:
		import resource
		resource.setrlimit(resource.RLIMIT_CPU, (int(timeout), int(timeout) + 1))
		resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
		resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
	except Exception:
		pass

def _sandbox_wrap(argv, root):
	if shutil.which("bwrap"):
		wrapped = [
			"bwrap", "--unshare-net", "--die-with-parent", "--new-session",
			"--bind", str(root), str(root),
			"--ro-bind", "/usr", "/usr",
			"--ro-bind", "/bin", "/bin",
			"--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
			"--chdir", str(root),
		]
		if os.path.isdir("/lib"):
			wrapped += ["--ro-bind", "/lib", "/lib"]
		if os.path.isdir("/lib64"):
			wrapped += ["--ro-bind", "/lib64", "/lib64"]
		return wrapped + argv, True
	if shutil.which("unshare"):
		return ["unshare", "-n", *argv], "attempted"
	return argv, False

def run_build(root, command, timeout=60, cwd=None, network_isolation=True):
	root = Path(root).resolve()
	if cwd is None:
		cwd = root
	elif isinstance(cwd, Path) or os.path.isabs(str(cwd)):
		cwd = Path(cwd).resolve()
		cwd.relative_to(root)
	else:
		cwd = _safe_path(root, str(cwd))
	if not is_allowed_command(command):
		return {"ok": False, "error": "command not allowed", "command": command, "output": ""}
	try:
		argv = shlex.split(command)
	except ValueError as e:
		return {"ok": False, "error": str(e), "command": command, "output": ""}
	run_argv = argv
	network_isolated = False
	if network_isolation:
		run_argv, network_isolated = _sandbox_wrap(argv, root)
	proc = None
	try:
		proc = subprocess.Popen(
			run_argv,
			cwd=str(cwd),
			env=_scrubbed_env(root),
			stdin=subprocess.DEVNULL,
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE,
			text=True,
			start_new_session=True,
			preexec_fn=lambda: _rlimits(timeout),
		)
		out, err = proc.communicate(timeout=timeout)
		output = (out or "") + (err or "")
		ok = proc.returncode == 0
		if network_isolated and proc.returncode != 0:
			low = output.lower()
			if any(marker in low for marker in ("operation not permitted", "unshare", "bwrap", "execvp", "no such file or directory", "failed to execute")):
				retry = run_build(root, command, timeout=timeout, cwd=cwd, network_isolation=False)
				retry["network_isolated"] = False
				retry["sandbox_warning"] = output[:500]
				return retry
		return {"ok": ok, "returncode": proc.returncode, "command": command, "output": output[-12000:], "network_isolated": bool(network_isolated), "network_isolation_mode": network_isolated or "scrubbed-env+allowlist-only"}
	except subprocess.TimeoutExpired:
		if proc is not None:
			try:
				os.killpg(proc.pid, signal.SIGKILL)
			except Exception:
				proc.kill()
			out, err = proc.communicate()
			output = (out or "") + (err or "")
		else:
			output = ""
		return {"ok": False, "error": "timeout", "command": command, "output": output[-12000:], "network_isolated": bool(network_isolated)}
	except Exception as e:
		return {"ok": False, "error": str(e), "command": command, "output": ""}

def grep(root, payload):
	parts = payload.strip().split(maxsplit=1)
	if not parts or not parts[0]:
		return {"ok": False, "output": "grep requires pattern, path?"}
	pattern = parts[0]
	rel_path = parts[1].strip() if len(parts) > 1 else "."
	try:
		base = _safe_path(root, rel_path)
	except Exception as e:
		return {"ok": False, "output": str(e)}
	if shutil.which("rg"):
		cmd = ["rg", "-n", "-S", "--no-heading", pattern, str(base)]
		try:
			cp = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=10, env=_scrubbed_env(root))
			return {"ok": cp.returncode in (0, 1), "output": (cp.stdout + cp.stderr)[:12000]}
		except Exception as e:
			return {"ok": False, "output": str(e)}
	try:
		regex = re.compile(pattern, re.IGNORECASE)
	except re.error as e:
		return {"ok": False, "output": "bad regex: %s" % e}
	root_path = Path(root).resolve()
	matches = []
	if base.is_file():
		files = [base]
	else:
		files = [p for p in base.rglob("*") if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts]
	for p in files[:5000]:
		try:
			text = p.read_text(encoding="utf-8", errors="replace")
		except Exception:
			continue
		for i, line in enumerate(text.splitlines(), 1):
			if regex.search(line):
				matches.append("%s:%d:%s" % (_rel(root_path, p), i, line))
			if len(matches) >= 200:
				break
		if len(matches) >= 200:
			break
	return {"ok": True, "output": "\n".join(matches)[:12000]}

def peek(root, payload):
	value = payload.strip()
	if not value:
		return {"ok": False, "output": "peek requires file:start-end or symbol"}
	root_path = Path(root).resolve()
	m = re.match(r"^(.*?):(\d+)-(\d+)$", value)
	if m:
		try:
			p = _safe_path(root_path, m.group(1))
			start = max(1, int(m.group(2)))
			end = max(start, int(m.group(3)))
			lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
			chunk = lines[start - 1:end]
			out = "\n".join(chunk)
			return {"ok": p.exists(), "output": ("%s:%d-%d\n%s" % (m.group(1), start, min(end, len(lines)), out))[:12000]}
		except Exception as e:
			return {"ok": False, "output": str(e)}
	needle = value
	for p in root_path.rglob("*"):
		if not p.is_file() or ".git" in p.parts or ".venv" in p.parts:
			continue
		try:
			lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
		except Exception:
			continue
		for i, line in enumerate(lines):
			if needle in line or re.search(r"\b%s\b" % re.escape(needle), line):
				a = max(1, i + 1 - 5)
				b = min(len(lines), i + 1 + 10)
				rel = _rel(root_path, p)
				return {"ok": True, "output": "%s:%d-%d\n%s" % (rel, a, b, "\n".join(lines[a - 1:b]))[:12000]}
	try:
		p = _safe_path(root_path, value)
		if p.is_file():
			return {"ok": True, "output": p.read_text(encoding="utf-8", errors="replace")[:12000]}
	except Exception:
		pass
	return {"ok": False, "output": "symbol/file not found: %s" % value}

def _parse_anchor_patch(payload):
	lines = payload.strip("\n").splitlines()
	if len(lines) < 3:
		raise ValueError("patch requires file, @@ anchor, -/+ lines")
	path = lines[0].strip()
	anchor_line = lines[1].strip()
	if not anchor_line.startswith("@@"):
		raise ValueError("patch second line must start @@")
	anchor = anchor_line[2:].strip()
	body = lines[2:]
	removed = [l[1:] for l in body if l.startswith("-")]
	added = [l[1:] for l in body if l.startswith("+")]
	return path, anchor, removed, added, body

def _apply_anchor_patch(root, payload):
	path, anchor, removed, added, body = _parse_anchor_patch(payload)
	p = _safe_path(root, path)
	if not p.exists():
		return {"ok": False, "output": "file not found: %s" % path}
	content = p.read_text(encoding="utf-8", errors="replace")
	newline = "\r\n" if "\r\n" in content else "\n"
	file_lines = content.replace("\r\n", "\n").split("\n")
	if removed:
		for i in range(0, len(file_lines) - len(removed) + 1):
			if file_lines[i:i + len(removed)] == removed:
				file_lines[i:i + len(removed)] = added
				p.write_text(newline.join(file_lines), encoding="utf-8")
				return {"ok": True, "output": "patched %s by removed-block match" % path}
		for i, line in enumerate(file_lines):
			if anchor and anchor in line:
				for j in range(i + 1, min(len(file_lines), i + 40)):
					if file_lines[j:j + len(removed)] == removed:
						file_lines[j:j + len(removed)] = added
						p.write_text(newline.join(file_lines), encoding="utf-8")
						return {"ok": True, "output": "patched %s by anchor + removed match" % path}
				break
		return {"ok": False, "output": "removed lines not found for anchor %r in %s; removed=%r added=%r" % (anchor, path, removed[:5], added[:5])}
	if added:
		for i, line in enumerate(file_lines):
			if anchor and anchor in line:
				file_lines[i + 1:i + 1] = added
				p.write_text(newline.join(file_lines), encoding="utf-8")
				return {"ok": True, "output": "inserted after anchor in %s" % path}
		return {"ok": False, "output": "anchor not found: %s" % anchor}
	return {"ok": False, "output": "patch has no -/+ lines"}

def _apply_unified_diff(root, payload):
	with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as f:
		f.write(payload)
		patch_file = f.name
	try:
		if shutil.which("git"):
			cp = subprocess.run(["git", "apply", "--whitespace=nowarn", patch_file], cwd=str(root), capture_output=True, text=True, timeout=30, env=_scrubbed_env(root))
			return {"ok": cp.returncode == 0, "output": (cp.stdout + cp.stderr)[:12000]}
		if shutil.which("patch"):
			cp = subprocess.run(["patch", "-p1", "-i", patch_file], cwd=str(root), capture_output=True, text=True, timeout=30, env=_scrubbed_env(root))
			return {"ok": cp.returncode == 0, "output": (cp.stdout + cp.stderr)[:12000]}
		return {"ok": False, "output": "neither git nor patch available"}
	finally:
		os.remove(patch_file)

def apply_patch(root, payload):
	root = Path(root).resolve()
	payload = payload.strip("\n")
	try:
		if payload.lstrip().startswith("--- a/") or payload.lstrip().startswith("--- /") or payload.lstrip().startswith("--- "):
			return _apply_unified_diff(root, payload.lstrip())
		return _apply_anchor_patch(root, payload)
	except Exception as e:
		return {"ok": False, "output": str(e)}

def _format_tool_result(name, result, ok=None):
	if ok is None:
		ok = bool(result.get("ok"))
	body = result.get("output", result.get("error", "")) or result.get("error", "")
	if isinstance(body, dict):
		body = json.dumps(body, ensure_ascii=False)
	prefix = "%s %s\n" % (name, "ok" if ok else "error")
	return render_tool_result(prefix + str(body), ok=ok, error=not ok)

def run_agent(repo, task, generate_fn, max_turns=12, kontur_tok=None, transcript_path=None, stop_on_successful_build=True, build_timeout=60):
	repo = Path(repo).resolve()
	repo.mkdir(parents=True, exist_ok=True)
	history_parts = [SYSTEM_PROMPT, "\n", render_user(task), "\n"]
	history = "".join(history_parts)
	transcript = [{"event": "user", "task": task}, {"event": "system", "content": SYSTEM_PROMPT}]
	n_format_valid = 0
	n_format_invalid = 0
	n_patch_attempt = 0
	n_patch_ok = 0
	n_build_attempt = 0
	n_build_ok = 0
	n_peek = 0
	n_grep = 0
	n_retry = 0
	peeked = False
	saw_patch = False
	saw_build_ok_after_patch = False

	for turn in range(max_turns):
		output = generate_fn(history, max_new_tokens=768, turn=turn)
		transcript.append({"event": "assistant", "turn": turn, "content": output})
		history += output + "\n"
		errors = validate_telegraf(output)
		cmds = extract_commands(output)
		tags = [c["tag"] for c in cmds]
		if any(c["tag"] == "patch" for c in cmds) and not (peeked or "peek" in tags):
			errors.append("<|peek|> before <|patch|> is required")
		if errors:
			n_format_invalid += 1
			n_retry += 1
			msg = "\n".join(sorted(set(errors))[:12])
			tool = render_tool_result("Telegraf format error; retry with valid commands.\n" + msg, ok=False, error=True)
			history += tool + "\n"
			transcript.append({"event": "format_error", "turn": turn, "errors": errors, "tool_result": tool})
			continue
		n_format_valid += 1
		if not cmds:
			n_retry += 1
			tool = render_tool_result("No Telegraf command. Emit <|grep|>, <|peek|>, <|patch|>, <|build|> or stop only when done.", ok=False, error=True)
			history += tool + "\n"
			transcript.append({"event": "empty_retry", "turn": turn, "tool_result": tool})
			continue

		for cmd in cmds:
			tag = cmd["tag"]
			payload = cmd["payload"].strip()
			if tag == "think":
				transcript.append({"event": "think", "turn": turn})
				continue
			if tag == "grep":
				n_grep += 1
				result = grep(repo, payload)
				tool = _format_tool_result("grep", result)
				history += tool + "\n"
				transcript.append({"event": "grep", "turn": turn, "query": payload, "result": result, "tool_result": tool})
			elif tag == "peek":
				n_peek += 1
				result = peek(repo, payload)
				tool = _format_tool_result("peek", result)
				history += tool + "\n"
				transcript.append({"event": "peek", "turn": turn, "ref": payload, "result": result, "tool_result": tool})
				if result.get("ok"):
					peeked = True
			elif tag == "patch":
				n_patch_attempt += 1
				saw_patch = True
				result = apply_patch(repo, payload)
				if result.get("ok"):
					n_patch_ok += 1
				else:
					n_retry += 1
				tool = _format_tool_result("patch", result)
				history += tool + "\n"
				transcript.append({"event": "patch", "turn": turn, "ok": result.get("ok"), "result": result, "tool_result": tool})
			elif tag == "build":
				n_build_attempt += 1
				result = run_build(repo, payload, timeout=build_timeout)
				if result.get("ok"):
					n_build_ok += 1
					if saw_patch:
						saw_build_ok_after_patch = True
				else:
					n_retry += 1
				tool = _format_tool_result("build", result, ok=result.get("ok"))
				history += tool + "\n"
				transcript.append({"event": "build", "turn": turn, "command": payload, "ok": result.get("ok"), "result": result, "tool_result": tool})
				if result.get("ok") and stop_on_successful_build and (not saw_patch or saw_build_ok_after_patch):
					break
		if saw_build_ok_after_patch and stop_on_successful_build:
			break
		if n_build_ok and not saw_patch and stop_on_successful_build:
			break
	summary = {
		"ok": bool(n_format_valid or n_format_invalid),
		"format_validity": n_format_valid / max(1, n_format_valid + n_format_invalid),
		"format_valid_messages": n_format_valid,
		"format_invalid_messages": n_format_invalid,
		"patch_attempts": n_patch_attempt,
		"patch_applied": n_patch_ok,
		"patch_apply": bool(n_patch_ok) if n_patch_attempt else None,
		"build_attempts": n_build_attempt,
		"build_ok": n_build_ok,
		"build": bool(n_build_ok) if n_build_attempt else None,
		"tests_pass": bool(saw_build_ok_after_patch or n_build_ok),
		"turns": turn + 1 if max_turns else 0,
		"retries": n_retry,
		"grep": n_grep,
		"peek": n_peek,
		"stop_reason": "successful_build" if (saw_build_ok_after_patch or n_build_ok) else "max_turns",
	}
	transcript.append({"event": "summary", **summary})
	if transcript_path:
		Path(transcript_path).parent.mkdir(parents=True, exist_ok=True)
		with open(transcript_path, "w", encoding="utf-8") as f:
			json.dump(transcript, f, ensure_ascii=False, indent=2)
	return {"transcript": transcript, "summary": summary, "history": history}

def make_kontur_generator(ckpt, kontur_tok, max_seq_len=4096, d_model=768, n_layers=32, n_heads=6, d_head=128, d_ff=1664, mup_base_width=768, mup_base_d_ff=1664, bitlinear=True, allow_neg_eigval=True):
	import torch
	from checkpoint import load_checkpoint
	from kontur_core import KonturCore
	from kontur_tok import tok_version
	from tokenizers import Tokenizer
	if not torch.cuda.is_available():
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA; no CPU fallback")
	dev = "cuda"
	tok = Tokenizer.from_file(kontur_tok)
	n_vocab = tok.get_vocab_size()
	version = tok_version(tok)
	model = KonturCore(n_vocab=n_vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_head=d_head, d_ff=d_ff, allow_neg_eigval=allow_neg_eigval)
	if bitlinear:
		from bitlinear import apply_bitlinear
		apply_bitlinear(model)
	from mup import apply_muP_init
	apply_muP_init(model, base_width=mup_base_width, base_d_ff=mup_base_d_ff)
	model = model.to(dev)
	model.eval()
	load_checkpoint(ckpt, model, None, map_location=dev, restore_rng=False, require_tok_version=True, tokenizer_tok_version=version)
	def gen(prompt, max_new_tokens=768, turn=0):
		prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
		keep = max(1, max_seq_len - max_new_tokens - 16)
		ids = list(prompt_ids[-keep:])
		original_len = len(ids)
		generated = []
		closers = ("<|/grep|>", "<|/peek|>", "<|/patch|>", "<|/build|>", "<|/think|>")
		for _ in range(max_new_tokens):
			window = ids[-max_seq_len:]
			inp = torch.tensor([window], dtype=torch.long, device=dev)
			with torch.no_grad():
				logits = model(inp, use_checkpoint=False)[0, -1]
			nxt = int(logits.argmax().item())
			ids.append(nxt)
			generated.append(nxt)
			piece = tok.decode(generated[-256:])
			if any(c in piece for c in closers):
				if "<|patch|>" in piece:
					if "<|/patch|>" in piece:
						break
				else:
					break
		return tok.decode(generated)
	return gen

def main():
	ap = argparse.ArgumentParser(prog="kontur-agent")
	ap.add_argument("--kontur-tok", required=True)
	ap.add_argument("--ckpt", required=True)
	ap.add_argument("--repo", required=True)
	ap.add_argument("--task", required=True)
	ap.add_argument("--max-turns", type=int, default=12)
	ap.add_argument("--max-new-tokens", type=int, default=768)
	ap.add_argument("--build-timeout", type=int, default=60)
	ap.add_argument("--transcript", default=None)
	ap.add_argument("--d-model", type=int, default=768)
	ap.add_argument("--n-layers", type=int, default=32)
	ap.add_argument("--n-heads", type=int, default=6)
	ap.add_argument("--d-head", type=int, default=128)
	ap.add_argument("--d-ff", type=int, default=1664)
	args = ap.parse_args()
	gen = make_kontur_generator(args.ckpt, args.kontur_tok, d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_head=args.d_head, d_ff=args.d_ff)
	def generate(prompt, max_new_tokens=args.max_new_tokens, turn=0):
		return gen(prompt, max_new_tokens=max_new_tokens, turn=turn)
	res = run_agent(args.repo, args.task, generate, max_turns=args.max_turns, kontur_tok=args.kontur_tok, transcript_path=args.transcript, build_timeout=args.build_timeout)
	print(json.dumps(res["summary"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
	main()
