"""Action DSL definitions, formatters, and strict parser."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .config import APP_NAMES, VALID_ACTION_KINDS, VALID_SCROLL_DIRECTIONS

_KNOWN_APP_SET = set(APP_NAMES)
_STOP_TOKENS = ("<EOS>", "<PAD>", "<BOS>", "<ACT>")
_LEADING_TAG_RE = re.compile(r"^<([A-Z]+)>\s*(.*)$", re.DOTALL)
_LEADING_WORD_RE = re.compile(r"^([A-Z]+)(?:\s+(.*))?$", re.DOTALL)


@dataclass(frozen=True)
class Action:
    """Structured phone-control action."""

    kind: str
    target: int | str | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        kind = self.kind.upper()
        if kind not in VALID_ACTION_KINDS:
            raise ValueError(f"Unsupported action kind: {self.kind!r}")
        object.__setattr__(self, "kind", kind)


def format_action_tokens(action: Action) -> str:
    """Format an action using special verb tokens for model supervision."""
    k = action.kind
    tag = f"<{k}>"
    if k == "OPEN":
        if not isinstance(action.target, str) or not action.target.strip():
            raise ValueError("OPEN requires non-empty app name target")
        return f"{tag} {action.target.strip().lower()}"
    if k == "TAP":
        if not isinstance(action.target, int) or isinstance(action.target, bool) or action.target < 0:
            raise ValueError("TAP requires non-negative integer target index")
        return f"{tag} {action.target}"
    if k == "TYPE":
        if not isinstance(action.target, int) or isinstance(action.target, bool) or action.target < 0:
            raise ValueError("TYPE requires non-negative integer target index")
        if action.text is None or not str(action.text).strip():
            raise ValueError("TYPE requires non-empty text")
        clean_text = " ".join(str(action.text).strip().split())
        return f"{tag} {action.target} {clean_text}"
    if k == "SCROLL":
        direction = str(action.target or "").strip().lower()
        if direction not in VALID_SCROLL_DIRECTIONS:
            raise ValueError(f"SCROLL direction must be one of {VALID_SCROLL_DIRECTIONS}, got {action.target!r}")
        return f"{tag} {direction}"
    return tag


def format_action_human(action: Action) -> str:
    """Format an action cleanly for logs and CLI output."""
    k = action.kind
    if k == "OPEN":
        return f"OPEN {action.target}"
    if k == "TAP":
        return f"TAP {action.target}"
    if k == "TYPE":
        return f"TYPE {action.target} {action.text}"
    if k == "SCROLL":
        return f"SCROLL {action.target}"
    return k


def parse_action(raw: str, *, allow_unknown_app: bool = True) -> Action | None:
    """Parse either `<TAP> 2` or `TAP 2` into a validated Action, or None if invalid."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    for stop in _STOP_TOKENS:
        if stop in s:
            s = s.split(stop, 1)[0].strip()
    if not s:
        return None

    m = _LEADING_TAG_RE.match(s)
    if m:
        verb, rest = m.group(1).upper(), (m.group(2) or "").strip()
    else:
        m2 = _LEADING_WORD_RE.match(s)
        if not m2:
            return None
        verb, rest = m2.group(1).upper(), (m2.group(2) or "").strip()

    if verb not in VALID_ACTION_KINDS:
        return None

    if verb in ("BACK", "HOME", "ENTER", "WAIT", "DONE"):
        if rest:
            return None
        return Action(kind=verb)

    if verb == "OPEN":
        if not rest:
            return None
        parts = rest.split()
        if len(parts) != 1:
            return None
        app = parts[0].strip().lower()
        if not app or (not allow_unknown_app and app not in _KNOWN_APP_SET):
            return None
        return Action(kind="OPEN", target=app)

    if verb == "SCROLL":
        parts = rest.split()
        if len(parts) != 1:
            return None
        direction = parts[0].strip().lower()
        if direction not in VALID_SCROLL_DIRECTIONS:
            return None
        return Action(kind="SCROLL", target=direction)

    if verb == "TAP":
        parts = rest.split()
        if len(parts) != 1 or not parts[0].isdigit():
            return None
        return Action(kind="TAP", target=int(parts[0]))

    if verb == "TYPE":
        parts = rest.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            return None
        text = " ".join(parts[1].strip().split())
        if not text:
            return None
        return Action(kind="TYPE", target=int(parts[0]), text=text)

    return None


def action_equal(a: Action | None, b: Action | None) -> bool:
    """Compare two actions with normalized text whitespace."""
    if a is None or b is None:
        return False
    if a.kind != b.kind or a.target != b.target:
        return False
    if a.kind == "TYPE":
        ta = " ".join((a.text or "").strip().split())
        tb = " ".join((b.text or "").strip().split())
        return ta == tb
    return True
