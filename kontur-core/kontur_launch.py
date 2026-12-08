import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/z3nnix/Kontur-LM.git"
PIP_PACKAGES = [
	"tokenizers==0.23.3",
	"datasets==5.2.0",
	"einops",
	"pyyaml",
	"flash-linear-attention==0.6.1",
]

def _truthy(value):
	return str(value).strip().lower() in ("1", "true", "yes", "on")

def is_colab():
	try:
		import google.colab  # noqa: F401
		return True
	except Exception:
		return os.path.isdir("/content/drive")

def repo_root(value=None):
	if value:
		return Path(value).expanduser().resolve()
	p = Path(__file__).resolve()
	if p.parent.name == "kontur-core":
		return p.parent.parent
	cwd = Path.cwd().resolve()
	if (cwd / "kontur-core").is_dir():
		return cwd
	if cwd.name == "kontur-core" and (cwd / "src").is_dir():
		return cwd.parent
	return p.parent.parent

def kontur_core_dir(value=None):
	root = repo_root(value)
	if (root / "kontur-core").is_dir():
		return root / "kontur-core"
	return root

def load_dotenv(path):
	if not path or not os.path.isfile(path):
		return
	for raw in Path(path).read_text(encoding="utf-8").splitlines():
		line = raw.strip()
		if not line or line.startswith("#") or "=" not in line:
			continue
		key, val = line.split("=", 1)
		key = key.strip()
		val = val.strip().strip('"').strip("'")
		if key and key not in os.environ:
			os.environ[key] = val

def load_colab_secrets():
	try:
		from google.colab import userdata
	except Exception:
		return
	for key in ("HF_TOKEN", "GITHUB_TOKEN", "OUT_DRIVE", "KONTUR_HOME"):
		try:
			val = userdata.get(key)
		except Exception:
			val = None
		if val and key not in os.environ:
			os.environ[key] = val

def choose_work_dir(explicit=None, repo_dir=None, service="auto"):
	if explicit:
		return Path(explicit).expanduser().resolve()
	for key in ("KONTUR_HOME", "OUT_DRIVE"):
		if os.environ.get(key):
			return Path(os.environ[key]).expanduser().resolve()
	colab = is_colab() if service == "auto" else service == "colab"
	if colab:
		base = Path("/content/drive/MyDrive")
		if base.is_dir() or service == "colab":
			return (base / "kontur").resolve()
	root = repo_root(repo_dir)
	return (root / ".kontur-run").resolve()

def mount_drive(service="auto"):
	colab = is_colab() if service == "auto" else service == "colab"
	if not colab:
		return False
	mountpoint = Path("/content/drive")
	if (mountpoint / "MyDrive").is_dir():
		return True
	try:
		from google.colab import drive
		drive.mount(str(mountpoint))
		return True
	except Exception as e:
		print(json.dumps({"event": "drive_mount_skipped", "error": str(e)[:300]}, ensure_ascii=False), flush=True)
		return False

def pip_install(skip=False, install_torch=False):
	if skip or _truthy(os.environ.get("KONTUR_SKIP_PIP")):
		return
	pkgs = list(PIP_PACKAGES)
	if install_torch:
		pkgs = ["torch", "triton"] + pkgs
	subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

def clone_or_update(repo_url, dest, skip=False):
	if skip:
		return repo_root(dest)
	dest = Path(dest).expanduser().resolve()
	if (dest / "kontur-core").is_dir():
		subprocess.call(["git", "-C", str(dest), "pull", "--ff-only"])
		return dest
	if dest.exists():
		raise RuntimeError("repo dest exists but kontur-core not found: %s" % dest)
	subprocess.check_call(["git", "clone", repo_url, str(dest)])
	return dest

def run(cmd, cwd=None):
	print(json.dumps({"event": "run", "cmd": [str(c) for c in cmd][:8], "cwd": str(cwd or os.getcwd())}, ensure_ascii=False), flush=True)
	subprocess.check_call([str(c) for c in cmd], cwd=str(cwd) if cwd else None)

def build_data(core, work_dir, args):
	from colab_setup import _colab_setup
	out_drive = str(work_dir)
	total_tokens = args.data_tokens
	_colab_setup(
		str(core / "data_streaming.yaml"),
		out_drive,
		rebuild_tokenizer=args.rebuild_tokenizer,
		total_tokens=total_tokens,
		sample_docs=args.sample_docs,
		resume=not args.no_resume,
		force_tokenizer=args.force_tokenizer,
	)

def write_train_config(core, work_dir, args):
	import yaml
	with open(core / "configs" / "kontur-0.3b.yaml", "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f) or {}
	cfg["shards"] = str(work_dir / "shards")
	cfg["kontur_tok"] = str(work_dir / "kontur-tok.json")
	cfg["out"] = str(work_dir / "ckpt")
	cfg["allow_neg_eigval"] = True
	cfg["auto_resume"] = True
	cfg["max_hours"] = args.session_hours
	cfg["stop_margin_minutes"] = args.stop_margin_minutes
	if args.tokens_total is not None:
		cfg["tokens_total"] = float(args.tokens_total)
	if args.ckpt_every_minutes is not None:
		cfg["ckpt_every_minutes"] = float(args.ckpt_every_minutes)
	if args.keep is not None:
		cfg["keep"] = int(args.keep)
	resolved = work_dir / "kontur-0.3b.resolved.yaml"
	with open(resolved, "w", encoding="utf-8") as f:
		yaml.safe_dump(cfg, f, allow_unicode=True)
	return resolved

def train(core, work_dir, args):
	resolved = write_train_config(core, work_dir, args)
	cmd = [
		sys.executable,
		str(core / "src" / "train_phase2.py"),
		"--config", str(resolved),
		"--max-hours", str(args.session_hours),
		"--stop-margin-minutes", str(args.stop_margin_minutes),
	]
	if args.stop_at:
		cmd += ["--stop-at", args.stop_at]
	if args.resume_from:
		cmd += ["--resume-from", args.resume_from]
	if args.no_auto_resume:
		cmd += ["--no-auto-resume"]
	run(cmd, cwd=core)

def parse_args(argv=None):
	ap = argparse.ArgumentParser(prog="kontur-launch")
	ap.add_argument("--repo-dir", default=None)
	ap.add_argument("--repo-url", default=REPO_URL)
	ap.add_argument("--clone", action="store_true")
	ap.add_argument("--clone-dir", default="/content/kontur")
	ap.add_argument("--work-dir", default=None)
	ap.add_argument("--service", choices=("auto", "colab", "local"), default="auto")
	ap.add_argument("--skip-pip", action="store_true")
	ap.add_argument("--install-torch", action="store_true")
	ap.add_argument("--no-data", action="store_true")
	ap.add_argument("--no-train", action="store_true")
	ap.add_argument("--no-resume", action="store_true")
	ap.add_argument("--no-auto-resume", action="store_true")
	ap.add_argument("--rebuild-tokenizer", action="store_true", default=True)
	ap.add_argument("--no-rebuild-tokenizer", dest="rebuild_tokenizer", action="store_false")
	ap.add_argument("--force-tokenizer", action="store_true")
	ap.add_argument("--data-tokens", type=float, default=1e10)
	ap.add_argument("--sample-docs", type=int, default=200000)
	ap.add_argument("--tokens-total", type=float, default=None)
	ap.add_argument("--session-hours", type=float, default=11.0)
	ap.add_argument("--stop-margin-minutes", type=float, default=20.0)
	ap.add_argument("--stop-at", default=None)
	ap.add_argument("--resume-from", default=None)
	ap.add_argument("--ckpt-every-minutes", type=float, default=None)
	ap.add_argument("--keep", type=int, default=None)
	args = ap.parse_args(argv)
	if args.rebuild_tokenizer and os.environ.get("KONTUR_REBUILD_TOKENIZER") == "0":
		args.rebuild_tokenizer = False
	return args

def main(argv=None):
	args = parse_args(argv)
	repo_dir = args.repo_dir
	if args.clone:
		repo_dir = clone_or_update(args.repo_url, args.clone_dir, skip=args.skip_pip)
	root = repo_root(repo_dir)
	core = kontur_core_dir(repo_dir)
	load_dotenv(core / ".env")
	load_colab_secrets()
	os.environ.setdefault("HF_HOME", str(Path(os.environ.get("KONTUR_HOME", str(root / ".kontur-run"))) / "hf_cache"))
	os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
	os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
	os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
	if os.environ.get("HF_TOKEN"):
		os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])

	mount_drive(args.service)
	work_dir = choose_work_dir(args.work_dir, repo_dir, args.service)
	work_dir.mkdir(parents=True, exist_ok=True)

	print(json.dumps({"event": "kontur_launch", "repo": str(root), "core": str(core), "work_dir": str(work_dir), "service": args.service, "colab": is_colab(), "hf_token_set": bool(os.environ.get("HF_TOKEN")), "session_hours": args.session_hours, "stop_margin_minutes": args.stop_margin_minutes}, ensure_ascii=False), flush=True)

	pip_install(skip=args.skip_pip, install_torch=args.install_torch)

	sys.path.insert(0, str(core / "src"))
	os.chdir(core)

	if not args.no_data:
		build_data(core, work_dir, args)
	if not args.no_train:
		train(core, work_dir, args)
	return 0

if __name__ == "__main__":
	raise SystemExit(main())
