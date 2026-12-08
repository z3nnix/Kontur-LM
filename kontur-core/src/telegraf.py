import re

from kontur_tok import CONTROL, FIM, SPECIAL_TOKENS, TELEGRAPH

TELEGRAPH_TAGS = ("think", "grep", "peek", "patch", "build")
OPEN_TO_CLOSE = {tag: "<|/%s|>" % tag for tag in TELEGRAPH_TAGS}
CLOSE_TO_OPEN = {v: k for k, v in OPEN_TO_CLOSE.items()}
OPEN_TAGS = {tag: "<|%s|>" % tag for tag in TELEGRAPH_TAGS}
OPEN_TAGS_REV = {v: k for k, v in OPEN_TAGS.items()}
TOOL_RESULT_OPEN = "<|tool_result|>"
TOOL_RESULT_CLOSE = "<|/tool_result|>"
OK_TOKEN = "<|ok|>"
ERROR_TOKEN = "<|error|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
RESERVED_TOKENS = set(SPECIAL_TOKENS + CONTROL + FIM + TELEGRAPH)
ALLOWED_CONTROL_IN_MESSAGE = {OK_TOKEN, ERROR_TOKEN}
ROLES = ("system", "user", "tool_result", "assistant")

def escape_specials(text):
	text = "" if text is None else str(text)
	return text.replace("<|", "<\u200b|")

def unescape_specials(text):
	return str(text).replace("<\u200b|", "<|")

def render_system(content):
	return escape_specials(content)

def render_user(content):
	return escape_specials(content)

def render_assistant(content, validate=True):
	content = "" if content is None else str(content)
	if validate:
		errors = validate_telegraf(content)
		if errors:
			raise ValueError("invalid assistant Telegraf: %s" % errors[:5])
	return content

def render_tool_result(content, ok=True, error=False, status=None):
	if status is None:
		status = OK_TOKEN if ok and not error else ERROR_TOKEN
	elif status not in (OK_TOKEN, ERROR_TOKEN):
		raise ValueError("tool_result status must be <|ok|> or <|error|>")
	body = escape_specials(content)
	return TOOL_RESULT_OPEN + "\n" + status + "\n" + body + "\n" + TOOL_RESULT_CLOSE

def render_message(role, content, **kw):
	if role == "system":
		return render_system(content)
	if role == "user":
		return render_user(content)
	if role == "assistant":
		return render_assistant(content, validate=kw.get("validate", True))
	if role == "tool_result":
		return render_tool_result(content, ok=kw.get("ok", True), error=kw.get("error", False), status=kw.get("status"))
	raise ValueError("unknown role %r" % role)

def _token_name(tok):
	return tok[2:-2]

def _is_close(tok):
	name = _token_name(tok)
	return name.startswith("/")

def _open_name_for_close(tok):
	name = _token_name(tok)
	return name[1:] if name.startswith("/") else name

def _payload_errors(tag, payload):
	errors = []
	for reserved in sorted(RESERVED_TOKENS, key=len, reverse=True):
		if reserved in payload:
			errors.append("raw reserved token %s in %s payload; escape it" % (reserved, tag))
	if payload.count("\u200b") == 0 and "<|\u200b" in payload:
		errors.append("malformed escaped token in %s payload" % tag)
	if tag == "grep":
		if not payload.strip():
			errors.append("grep requires pattern, path?")
		elif len(payload.strip().splitlines()) > 1:
			errors.append("grep payload must be one line: pattern SP path?")
	elif tag == "peek":
		value = payload.strip()
		if not value:
			errors.append("peek requires file:start-end or symbol")
		elif "\n" in value or " " in value:
			errors.append("peek payload must be file:start-end or one symbol")
	elif tag == "patch":
		if payload.lstrip().startswith("--- a/") or payload.lstrip().startswith("--- /"):
			if "+++" not in payload:
				errors.append("patch unified diff missing +++")
			if "@@" not in payload:
				errors.append("patch unified diff missing @@ hunk")
		else:
			lines = payload.strip().splitlines()
			if len(lines) < 3:
				errors.append("patch requires file, @@ anchor, -/+ lines")
			else:
				if not lines[0].strip():
					errors.append("patch requires file path")
				if not lines[1].strip().startswith("@@"):
					errors.append("patch second line must start @@")
				body = lines[2:]
				if not any(l.startswith("+") or l.startswith("-") for l in body):
					errors.append("patch hunk requires - or + lines")
				if not body:
					errors.append("patch hunk is empty")
				anchor = lines[1].strip()[2:].strip() if len(lines[1].strip()) >= 2 else ""
				if not anchor:
					errors.append("patch @@ anchor is empty")
	elif tag == "build":
		if not payload.strip():
			errors.append("build requires shell command")
	elif tag == "think":
		pass
	return errors

def scan_message(text, check_peek_before_patch=False, check_trajectory=False):
	text = "" if text is None else str(text)
	errors = []
	pos = 0
	open_tag = None
	open_start = None
	open_payload_start = None
	commands_seen = []
	while pos < len(text):
		m = TOKEN_RE.search(text, pos)
		if not m:
			break
		tok = m.group(0)
		name = _token_name(tok)
		if name.startswith("<|"):
			errors.append("malformed token %s" % tok)
		if open_tag:
			close = OPEN_TO_CLOSE.get(open_tag, "<|/%s|>" % open_tag)
			if tok == close:
				payload = text[open_payload_start:m.start()]
				for e in _payload_errors(open_tag, payload):
					errors.append(e)
				commands_seen.append(open_tag)
				if check_peek_before_patch and open_tag == "patch":
					recent = commands_seen[-8:]
					if "peek" not in recent:
						errors.append("<|peek|> before <|patch|> is required")
				open_tag = None
				open_start = None
				open_payload_start = None
			elif name.startswith("/") or name in OPEN_TAGS.values() or name in OPEN_TAGS or tok in OPEN_TAGS.values():
				errors.append("nested or mismatched token %s inside <|%s|>" % (tok, open_tag))
			pos = m.end()
			continue
		if tok in OPEN_TAGS.values():
			open_tag = OPEN_TAGS_REV[tok]
			open_start = m.start()
			open_payload_start = m.end()
			if check_peek_before_patch and open_tag == "patch":
				if "peek" not in commands_seen[-8:]:
					errors.append("<|peek|> before <|patch|> is required")
		elif tok == TOOL_RESULT_OPEN:
			close_m = text.find(TOOL_RESULT_CLOSE, m.end())
			if close_m == -1:
				errors.append("unclosed <|tool_result|>")
				pos = m.end()
				continue
			inner = text[m.end():close_m]
			for reserved in sorted(RESERVED_TOKENS - {OK_TOKEN, ERROR_TOKEN}, key=len, reverse=True):
				if reserved in inner:
					errors.append("raw reserved token %s inside tool_result" % reserved)
			pos = close_m + len(TOOL_RESULT_CLOSE)
			continue
		elif tok in (OK_TOKEN, ERROR_TOKEN):
			if not commands_seen and not open_tag:
				pass
		elif name.startswith("/"):
			errors.append("unexpected closing token %s" % tok)
		elif name in CLOSE_TO_OPEN:
			errors.append("unexpected closing token %s" % tok)
		elif name in OPEN_TO_CLOSE:
			errors.append("unexpected opening token %s" % tok)
		elif tok in CONTROL or tok in FIM or tok in SPECIAL_TOKENS:
			errors.append("reserved token outside payload %s" % tok)
		else:
			errors.append("unknown token %s" % tok)
		pos = m.end()
	if open_tag:
		errors.append("unclosed <|%s|>" % open_tag)
	if check_trajectory and check_peek_before_patch:
		pass
	return errors

def validate_telegraf(text, check_peek_before_patch=False):
	text = "" if text is None else str(text)
	errors = scan_message(text, check_peek_before_patch=check_peek_before_patch)
	if check_peek_before_patch:
		pos = 0
		seen = []
		for m in TOKEN_RE.finditer(text):
			tok = m.group(0)
			if tok == OPEN_TAGS["peek"]:
				seen.append("peek")
			elif tok == OPEN_TAGS["patch"]:
				if "peek" not in seen[-8:]:
					msg = "<|peek|> before <|patch|> is required"
					if msg not in errors:
						errors.append(msg)
		return sorted(set(errors))
	return errors

def extract_commands(text, include_think=True):
	commands = []
	text = "" if text is None else str(text)
	pos = 0
	while pos < len(text):
		m = TOKEN_RE.search(text, pos)
		if not m:
			break
		tok = m.group(0)
		if tok not in OPEN_TAGS.values():
			pos = m.end()
			continue
		tag = OPEN_TAGS_REV[tok]
		close = OPEN_TO_CLOSE[tag]
		close_pos = text.find(close, m.end())
		if close_pos == -1:
			break
		payload = text[m.end():close_pos]
		if include_think or tag != "think":
			commands.append({"tag": tag, "payload": payload})
		pos = close_pos + len(close)
	return commands

def commands_of(text, tag=None):
	cmds = extract_commands(text)
	if tag is not None:
		return [c for c in cmds if c["tag"] == tag]
	return cmds

def render_sft_example_tokens(messages, tok, include_system=True, check_peek_before_patch=True):
	ids = []
	mask = []
	if include_system:
		system = [m for m in messages if m.get("role") == "system"]
		system_text = render_system(system[0].get("content", "")) if system else render_system("You emit Kontur Telegraf. Use <|think|>, <|grep|>, <|peek|>, <|patch|>, <|build|>.")
		part = system_text + "\n"
		part_ids = tok.encode(part, add_special_tokens=False).ids
		ids.extend(part_ids)
		mask.extend([0] * len(part_ids))
	for m in messages:
		role = m.get("role", "user")
		if role == "system" and include_system:
			continue
		if role == "assistant":
			rendered = render_assistant(m.get("content", ""), validate=check_peek_before_patch)
		elif role == "tool_result":
			rendered = render_tool_result(m.get("content", ""), ok=m.get("ok", True), error=m.get("error", False), status=m.get("status"))
		elif role == "user":
			rendered = render_user(m.get("content", ""))
		elif role == "system":
			rendered = render_system(m.get("content", ""))
		else:
			raise ValueError("unknown role %r" % role)
		rendered = rendered + "\n"
		part_ids = tok.encode(rendered, add_special_tokens=False).ids
		ids.extend(part_ids)
		mask.extend([1 if role == "assistant" else 0] * len(part_ids))
	eos_id = tok.token_to_id(EOS_TOKEN)
	if eos_id is not None:
		ids.append(eos_id)
		mask.append(1)
	return ids, mask

def shift_mask(ids, mask):
	if len(ids) < 2:
		return [], [], []
	return ids[:-1], ids[1:], mask[1:]
