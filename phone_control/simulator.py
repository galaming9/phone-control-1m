"""Stateful 10-app virtual Android phone simulator with compact UI observations and oracle policy."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from .actions import Action, format_action_tokens
from .config import APP_NAMES


@dataclass
class UIElement:
    """Single interactive or informational element on screen."""

    index: int
    role: str  # "btn" | "toggle" | "input" | "info" | "text"
    label: str
    value: str = ""
    bounds: tuple[int, int, int, int] | None = None
    element_id: str = ""

    @property
    def center(self) -> tuple[int, int] | None:
        if self.bounds is None:
            return None
        x1, y1, x2, y2 = self.bounds
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def format_line(self) -> str:
        val_part = f" {self.value}" if self.value else ""
        return f'[{self.index}] {self.role} "{self.label}"{val_part}'


@dataclass
class TaskSpec:
    """Structured task specification used by the oracle and evaluator."""

    app: str
    kind: str
    goal: str
    params: dict[str, Any] = field(default_factory=dict)
    initial_app: str = "home"
    initial_scroll: int = 0
    already_satisfied: bool = False


CONTACTS_PAGE_0: list[str] = ["Budi", "Siti", "Andi", "Rina", "Dewi"]
CONTACTS_PAGE_1: list[str] = ["Eko", "Fajar", "Gita", "Hadi", "Maya"]
ALL_CONTACTS: list[str] = CONTACTS_PAGE_0 + CONTACTS_PAGE_1

SETTINGS_PAGE_0: list[tuple[str, str]] = [
    ("wifi", "Wi-Fi"),
    ("bluetooth", "Bluetooth"),
    ("airplane", "Mode Pesawat"),
]
SETTINGS_PAGE_1: list[tuple[str, str]] = [
    ("location", "Lokasi"),
    ("hotspot", "Hotspot"),
    ("dark_mode", "Tema Gelap"),
]
ALL_SETTINGS: list[tuple[str, str]] = SETTINGS_PAGE_0 + SETTINGS_PAGE_1

PLAYLISTS: list[str] = ["Lofi Santai", "Pop Indo", "Fokus Kerja", "Akustik"]
BOOKMARKS: list[str] = ["google.com", "wikipedia.org", "github.com", "detik.com"]


def _safe_calc(expr: str) -> str:
    """Evaluate simple integer arithmetic (+, -, *, /) safely."""
    import ast
    import operator

    ops: dict[type[ast.AST], Any] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                return float("nan")
            return float(ops[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.operand)))
        raise ValueError("Unsupported expression")

    cleaned = expr.strip().replace("x", "*").replace("X", "*").replace(":", "/")
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval(tree)
        if val != val:
            return "error"
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.2f}".rstrip("0").rstrip(".")
    except Exception:
        return "error"


class PhoneSimulator:
    """Compact stateful simulator covering 10 Android-like apps."""

    def __init__(self, seed: int = 42, shuffle_ui: bool = True) -> None:
        self.rng = random.Random(seed)
        self.shuffle_ui = shuffle_ui
        self._last_elements: list[UIElement] = []
        self._last_screen_key: str = ""
        self.reset()

    def reset(self, *, initial_app: str = "home", initial_scroll: int = 0) -> None:
        self.current_app: str = initial_app if initial_app in APP_NAMES else "home"
        self.screen: str = "main"
        self.scroll_page: int = max(0, min(1, initial_scroll))
        self.back_stack: list[tuple[str, str, int]] = []
        self.history: list[Action] = []
        self.steps_taken: int = 0
        self.done: bool = False

        # Settings state
        self.toggles: dict[str, bool] = {
            "wifi": False,
            "bluetooth": False,
            "airplane": False,
            "location": False,
            "hotspot": False,
            "dark_mode": False,
            "silent": False,
        }
        self.volume: int = 50
        self.brightness: int = 50
        self.volume_delta: int = 0
        self.brightness_delta: int = 0

        # WhatsApp state
        self.wa_contact: str | None = None
        self.wa_draft: str = ""
        self.wa_sent: list[tuple[str, str]] = []

        # Clock state
        self.alarm_time_draft: str = ""
        self.alarm_label_draft: str = ""
        self.alarms: list[tuple[str, str]] = [("05:00", "Subuh")]
        self.timer_draft: str = ""
        self.active_timer: str | None = None

        # Calculator state
        self.calc_draft: str = ""
        self.calc_result: str = ""
        self.calc_last_expr: str = ""

        # Notes state
        self.note_title_draft: str = ""
        self.note_body_draft: str = ""
        self.notes: list[tuple[str, str]] = [("Jadwal", "Rapat pagi")]

        # YouTube state
        self.yt_draft: str = ""
        self.yt_query: str = ""
        self.yt_playing: str = ""
        self.yt_paused: bool = False
        self.yt_liked: bool = False
        self.yt_fullscreen: bool = False

        # Browser state
        self.browser_draft: str = ""
        self.browser_url: str = ""
        self.browser_history: list[str] = []

        # Music state
        self.music_playing: bool = False
        self.music_shuffle: bool = False
        self.music_repeat: bool = False
        self.music_track: int = 1
        self.music_playlist: str = "Lofi Santai"
        self.music_actions: list[str] = []

        # Contacts state
        self.contacts: list[str] = list(ALL_CONTACTS)
        self.contact_detail: str | None = None
        self.contact_calling: str | None = None
        self.contact_name_draft: str = ""
        self.contact_phone_draft: str = ""
        self.added_contacts: list[tuple[str, str]] = []

        self._last_screen_key = ""
        self._last_elements = self._build_elements()

    def _screen_key(self) -> str:
        return (
            f"{self.current_app}|{self.screen}|{self.scroll_page}|"
            f"{self.wa_contact}|{self.contact_detail}|{self.yt_query}|{self.yt_playing}"
        )

    def _build_elements(self) -> list[UIElement]:
        items: list[tuple[str, str, str, str]] = []  # (element_id, role, label, value)
        app = self.current_app
        scr = self.screen

        if app == "home":
            items = [
                ("open:settings", "btn", "Settings", ""),
                ("open:whatsapp", "btn", "WhatsApp", ""),
                ("open:clock", "btn", "Clock", ""),
                ("open:calculator", "btn", "Calculator", ""),
                ("open:notes", "btn", "Notes", ""),
                ("open:youtube", "btn", "YouTube", ""),
                ("open:browser", "btn", "Browser", ""),
                ("open:music", "btn", "Music", ""),
                ("open:contacts", "btn", "Contacts", ""),
            ]
        elif app == "settings":
            if scr == "main":
                if self.scroll_page == 0:
                    for key, label in SETTINGS_PAGE_0:
                        items.append((f"toggle:{key}", "toggle", label, "on" if self.toggles[key] else "off"))
                    items.append(("nav:sound", "btn", "Suara", ""))
                    items.append(("nav:display", "btn", "Tampilan", ""))
                else:
                    for key, label in SETTINGS_PAGE_1:
                        items.append((f"toggle:{key}", "toggle", label, "on" if self.toggles[key] else "off"))
                    items.append(("info:battery", "info", "Baterai", "82%"))
                    items.append(("info:about", "info", "Tentang HP", "Android 15"))
            elif scr == "sound":
                items = [
                    ("info:volume", "info", "Volume", f"{self.volume}%"),
                    ("act:vol_up", "btn", "Volume Naik", ""),
                    ("act:vol_down", "btn", "Volume Turun", ""),
                    ("toggle:silent", "toggle", "Mode Senyap", "on" if self.toggles["silent"] else "off"),
                    ("nav:back", "btn", "Kembali", ""),
                ]
            elif scr == "display":
                items = [
                    ("info:brightness", "info", "Kecerahan", f"{self.brightness}%"),
                    ("act:bright_up", "btn", "Kecerahan Naik", ""),
                    ("act:bright_down", "btn", "Kecerahan Turun", ""),
                    ("toggle:dark_mode", "toggle", "Tema Gelap", "on" if self.toggles["dark_mode"] else "off"),
                    ("nav:back", "btn", "Kembali", ""),
                ]
        elif app == "whatsapp":
            if scr == "main":
                if self.scroll_page == 0:
                    page_contacts = CONTACTS_PAGE_0
                else:
                    page_contacts = CONTACTS_PAGE_1
                for name in page_contacts:
                    items.append((f"chat:{name}", "btn", name, ""))
            elif scr == "chat":
                items.append(("info:chat", "info", "Chat", self.wa_contact or ""))
                last_msg = ""
                for c, m in reversed(self.wa_sent):
                    if c == self.wa_contact:
                        last_msg = m
                        break
                if last_msg:
                    items.append(("info:sent", "info", "Terkirim", last_msg))
                items.append(("input:wa_msg", "input", "Ketik pesan", self.wa_draft))
                items.append(("act:wa_send", "btn", "Kirim", ""))
                items.append(("nav:back", "btn", "Kembali", ""))
        elif app == "clock":
            if scr == "main":
                for tm, lb in self.alarms[-2:]:
                    items.append((f"info:alarm:{tm}", "info", f"Alarm {tm}", lb))
                if self.active_timer:
                    items.append(("info:timer", "info", "Timer aktif", f"{self.active_timer}m"))
                items.append(("nav:add_alarm", "btn", "Tambah Alarm", ""))
                items.append(("nav:timer", "btn", "Timer", ""))
            elif scr == "add_alarm":
                items = [
                    ("input:alarm_time", "input", "Jam", self.alarm_time_draft),
                    ("input:alarm_label", "input", "Label", self.alarm_label_draft),
                    ("act:alarm_save", "btn", "Simpan", ""),
                    ("nav:back", "btn", "Kembali", ""),
                ]
            elif scr == "timer":
                if self.active_timer:
                    items.append(("info:timer", "info", "Timer aktif", f"{self.active_timer}m"))
                items.append(("input:timer_min", "input", "Menit", self.timer_draft))
                items.append(("act:timer_start", "btn", "Mulai", ""))
                items.append(("nav:back", "btn", "Kembali", ""))
        elif app == "calculator":
            items = [
                ("input:calc_expr", "input", "Ekspresi", self.calc_draft),
                ("act:calc_eq", "btn", "Hitung", ""),
                ("act:calc_clear", "btn", "Bersihkan", ""),
            ]
            if self.calc_result:
                items.append(("info:calc_res", "info", "Hasil", f"{self.calc_last_expr}={self.calc_result}"))
        elif app == "notes":
            if scr == "main":
                items.append(("nav:new_note", "btn", "Catatan Baru", ""))
                for title, _ in self.notes[-4:]:
                    items.append((f"info:note:{title}", "text", title, ""))
            elif scr == "editor":
                items = [
                    ("input:note_title", "input", "Judul", self.note_title_draft),
                    ("input:note_body", "input", "Isi", self.note_body_draft),
                    ("act:note_save", "btn", "Simpan", ""),
                    ("nav:back", "btn", "Kembali", ""),
                ]
        elif app == "youtube":
            if scr == "main":
                items = [
                    ("input:yt_search", "input", "Cari di YouTube", self.yt_draft),
                    ("act:yt_go", "btn", "Cari", ""),
                    ("yt:feed:Musik Santai", "btn", "Musik Santai", ""),
                    ("yt:feed:Berita Pagi", "btn", "Berita Pagi", ""),
                ]
            elif scr == "results":
                q = self.yt_query or "video"
                items = [
                    ("input:yt_search", "input", "Cari di YouTube", self.yt_draft),
                    ("act:yt_go", "btn", "Cari", ""),
                    (f"yt:play:{q}", "btn", f"{q} HD", ""),
                    (f"yt:other:{q}", "btn", f"Review {q}", ""),
                    ("nav:back", "btn", "Kembali", ""),
                ]
            elif scr == "player":
                items = [
                    ("info:yt_now", "info", "Memutar", self.yt_playing),
                    ("toggle:yt_play", "toggle", "Putar", "off" if self.yt_paused else "on"),
                    ("toggle:yt_like", "toggle", "Suka", "on" if self.yt_liked else "off"),
                    ("toggle:yt_full", "toggle", "Layar Penuh", "on" if self.yt_fullscreen else "off"),
                    ("nav:back", "btn", "Kembali", ""),
                ]
        elif app == "browser":
            if self.browser_url:
                items.append(("info:url", "info", "Halaman", self.browser_url))
            items.append(("input:url", "input", "Ketik URL atau cari", self.browser_draft))
            items.append(("act:url_go", "btn", "Buka", ""))
            items.append(("act:refresh", "btn", "Segarkan", ""))
            items.append(("nav:back", "btn", "Kembali", ""))
            for bm in BOOKMARKS[:2]:
                items.append((f"bm:{bm}", "btn", bm, ""))
        elif app == "music":
            items = [
                ("info:track", "info", "Track", f"#{self.music_track} {self.music_playlist}"),
                ("toggle:music_play", "toggle", "Putar", "on" if self.music_playing else "off"),
                ("act:music_next", "btn", "Berikutnya", ""),
                ("act:music_prev", "btn", "Sebelumnya", ""),
                ("toggle:music_shuffle", "toggle", "Acak", "on" if self.music_shuffle else "off"),
                ("toggle:music_repeat", "toggle", "Ulangi", "on" if self.music_repeat else "off"),
            ]
            for pl in PLAYLISTS:
                items.append((f"pl:{pl}", "btn", pl, ""))
        elif app == "contacts":
            if scr == "main":
                items.append(("nav:add_contact", "btn", "Tambah Kontak", ""))
                if self.scroll_page == 0:
                    subset = self.contacts[:5]
                else:
                    subset = self.contacts[5:12]
                for name in subset:
                    items.append((f"contact:{name}", "btn", name, ""))
            elif scr == "add":
                items = [
                    ("input:contact_name", "input", "Nama", self.contact_name_draft),
                    ("input:contact_phone", "input", "Nomor", self.contact_phone_draft),
                    ("act:contact_save", "btn", "Simpan", ""),
                    ("nav:back", "btn", "Kembali", ""),
                ]
            elif scr == "detail":
                items.append(("info:contact", "info", "Kontak", self.contact_detail or ""))
                if self.contact_calling:
                    items.append(("info:calling", "info", "Memanggil", self.contact_calling))
                items.append(("act:contact_call", "btn", "Telepon", ""))
                items.append(("act:contact_msg", "btn", "Pesan", ""))
                items.append(("nav:back", "btn", "Kembali", ""))

        # Preserve element order within a screen while shuffling once on screen entry.
        key = self._screen_key()
        if self.shuffle_ui and key == self._last_screen_key and len(self._last_elements) == len(items):
            id_to_data = {eid: (role, label, val) for eid, role, label, val in items}
            rebuilt: list[UIElement] = []
            for idx, prev in enumerate(self._last_elements):
                if prev.element_id in id_to_data:
                    role, label, val = id_to_data[prev.element_id]
                    rebuilt.append(UIElement(idx, role, label, val, element_id=prev.element_id))
            if len(rebuilt) == len(items):
                self._last_elements = rebuilt
                return rebuilt

        if self.shuffle_ui and len(items) > 1:
            # Keep info elements lightly shuffled with controls so index grounding is truly learned.
            self.rng.shuffle(items)

        elements = [
            UIElement(index=idx, role=role, label=label, value=val, element_id=eid)
            for idx, (eid, role, label, val) in enumerate(items)
        ]
        self._last_screen_key = key
        self._last_elements = elements
        return elements

    def get_elements(self) -> list[UIElement]:
        return self._build_elements()

    def _push_nav(self) -> None:
        self.back_stack.append((self.current_app, self.screen, self.scroll_page))

    def _find_idx(self, element_id: str) -> int | None:
        for el in self._last_elements:
            if el.element_id == element_id:
                return el.index
        return None

    def format_observation(self, goal: str, history: list[Action] | None = None) -> str:
        elements = self.get_elements()
        hist = self.history if history is None else history
        hist_slice = hist[-4:]
        if hist_slice:
            hist_str = " <SEP> ".join(format_action_tokens(a) for a in hist_slice)
        else:
            hist_str = "none"

        ui_lines = "\n".join(el.format_line() for el in elements)
        return (
            f"<GOAL> {goal}\n"
            f"<APP> {self.current_app}\n"
            f"<HIST> {hist_str}\n"
            f"<UI>\n"
            f"{ui_lines}\n"
            f"<ACT>"
        )

    def _handle_tap(self, el: UIElement) -> tuple[bool, str]:
        eid = el.element_id

        if eid.startswith("open:"):
            target_app = eid.split(":", 1)[1]
            self._push_nav()
            self.current_app = target_app
            self.screen = "main"
            self.scroll_page = 0
            return True, f"opened {target_app}"

        if eid == "nav:back":
            if self.back_stack:
                self.current_app, self.screen, self.scroll_page = self.back_stack.pop()
            else:
                self.screen = "main"
                self.scroll_page = 0
            return True, "went back"

        if eid.startswith("toggle:"):
            key = eid.split(":", 1)[1]
            if key == "yt_play":
                self.yt_paused = not self.yt_paused
                return True, f"yt_paused={self.yt_paused}"
            if key == "yt_like":
                self.yt_liked = not self.yt_liked
                return True, f"yt_liked={self.yt_liked}"
            if key == "yt_full":
                self.yt_fullscreen = not self.yt_fullscreen
                return True, f"yt_full={self.yt_fullscreen}"
            if key == "music_play":
                self.music_playing = not self.music_playing
                self.music_actions.append("play" if self.music_playing else "pause")
                return True, f"music_playing={self.music_playing}"
            if key == "music_shuffle":
                self.music_shuffle = not self.music_shuffle
                self.music_actions.append("shuffle")
                return True, f"music_shuffle={self.music_shuffle}"
            if key == "music_repeat":
                self.music_repeat = not self.music_repeat
                self.music_actions.append("repeat")
                return True, f"music_repeat={self.music_repeat}"
            if key in self.toggles:
                self.toggles[key] = not self.toggles[key]
                return True, f"{key}={'on' if self.toggles[key] else 'off'}"

        if eid == "nav:sound":
            self._push_nav()
            self.screen = "sound"
            return True, "opened sound"
        if eid == "nav:display":
            self._push_nav()
            self.screen = "display"
            return True, "opened display"
        if eid == "act:vol_up":
            self.volume = min(100, self.volume + 10)
            self.volume_delta += 1
            return True, f"volume={self.volume}%"
        if eid == "act:vol_down":
            self.volume = max(0, self.volume - 10)
            self.volume_delta -= 1
            return True, f"volume={self.volume}%"
        if eid == "act:bright_up":
            self.brightness = min(100, self.brightness + 10)
            self.brightness_delta += 1
            return True, f"brightness={self.brightness}%"
        if eid == "act:bright_down":
            self.brightness = max(0, self.brightness - 10)
            self.brightness_delta -= 1
            return True, f"brightness={self.brightness}%"

        if eid.startswith("chat:"):
            name = eid.split(":", 1)[1]
            self._push_nav()
            self.wa_contact = name
            self.wa_draft = ""
            self.screen = "chat"
            return True, f"opened chat {name}"
        if eid == "act:wa_send":
            if self.wa_contact and self.wa_draft.strip():
                self.wa_sent.append((self.wa_contact, self.wa_draft.strip()))
                self.wa_draft = ""
                return True, "message sent"
            return False, "empty message"

        if eid == "nav:add_alarm":
            self._push_nav()
            self.screen = "add_alarm"
            self.alarm_time_draft = ""
            self.alarm_label_draft = ""
            return True, "opened add alarm"
        if eid == "nav:timer":
            self._push_nav()
            self.screen = "timer"
            self.timer_draft = ""
            return True, "opened timer"
        if eid == "act:alarm_save":
            if self.alarm_time_draft.strip():
                self.alarms.append((self.alarm_time_draft.strip(), self.alarm_label_draft.strip() or "Alarm"))
                self.alarm_time_draft = ""
                self.alarm_label_draft = ""
                self.screen = "main"
                return True, "alarm saved"
            return False, "empty alarm time"
        if eid == "act:timer_start":
            if self.timer_draft.strip():
                self.active_timer = self.timer_draft.strip()
                self.timer_draft = ""
                return True, f"timer started {self.active_timer}m"
            return False, "empty timer minutes"

        if eid == "act:calc_eq":
            if self.calc_draft.strip():
                self.calc_last_expr = self.calc_draft.strip()
                self.calc_result = _safe_calc(self.calc_last_expr)
                return True, f"calc={self.calc_result}"
            return False, "empty expression"
        if eid == "act:calc_clear":
            self.calc_draft = ""
            self.calc_result = ""
            self.calc_last_expr = ""
            return True, "calculator cleared"

        if eid == "nav:new_note":
            self._push_nav()
            self.screen = "editor"
            self.note_title_draft = ""
            self.note_body_draft = ""
            return True, "opened note editor"
        if eid == "act:note_save":
            if self.note_title_draft.strip() and self.note_body_draft.strip():
                self.notes.append((self.note_title_draft.strip(), self.note_body_draft.strip()))
                self.note_title_draft = ""
                self.note_body_draft = ""
                self.screen = "main"
                return True, "note saved"
            return False, "incomplete note"

        if eid == "act:yt_go":
            if self.yt_draft.strip():
                self.yt_query = self.yt_draft.strip()
                self.yt_draft = ""
                self._push_nav()
                self.screen = "results"
                return True, f"youtube search {self.yt_query}"
            return False, "empty yt query"
        if eid.startswith("yt:play:") or eid.startswith("yt:other:") or eid.startswith("yt:feed:"):
            title = eid.split(":", 2)[2]
            self._push_nav()
            self.yt_playing = title
            self.yt_paused = False
            self.yt_liked = False
            self.screen = "player"
            return True, f"playing {title}"

        if eid == "act:url_go":
            if self.browser_draft.strip():
                self.browser_url = self.browser_draft.strip()
                self.browser_history.append(self.browser_url)
                self.browser_draft = ""
                return True, f"opened {self.browser_url}"
            return False, "empty url"
        if eid.startswith("bm:"):
            url = eid.split(":", 1)[1]
            self.browser_url = url
            self.browser_history.append(url)
            return True, f"opened bookmark {url}"
        if eid == "act:refresh":
            return True, "refreshed"

        if eid == "act:music_next":
            self.music_track += 1
            self.music_actions.append("next")
            return True, f"track #{self.music_track}"
        if eid == "act:music_prev":
            self.music_track = max(1, self.music_track - 1)
            self.music_actions.append("prev")
            return True, f"track #{self.music_track}"
        if eid.startswith("pl:"):
            pl = eid.split(":", 1)[1]
            self.music_playlist = pl
            self.music_playing = True
            self.music_actions.append(f"playlist:{pl}")
            return True, f"playlist {pl}"

        if eid == "nav:add_contact":
            self._push_nav()
            self.screen = "add"
            self.contact_name_draft = ""
            self.contact_phone_draft = ""
            return True, "opened add contact"
        if eid == "act:contact_save":
            if self.contact_name_draft.strip() and self.contact_phone_draft.strip():
                name = self.contact_name_draft.strip()
                phone = self.contact_phone_draft.strip()
                self.contacts.append(name)
                self.added_contacts.append((name, phone))
                self.contact_name_draft = ""
                self.contact_phone_draft = ""
                self.screen = "main"
                return True, f"contact saved {name}"
            return False, "incomplete contact"
        if eid.startswith("contact:"):
            name = eid.split(":", 1)[1]
            self._push_nav()
            self.contact_detail = name
            self.contact_calling = None
            self.screen = "detail"
            return True, f"opened contact {name}"
        if eid == "act:contact_call":
            if self.contact_detail:
                self.contact_calling = self.contact_detail
                return True, f"calling {self.contact_calling}"
            return False, "no contact selected"
        if eid == "act:contact_msg":
            if self.contact_detail:
                self._push_nav()
                self.current_app = "whatsapp"
                self.screen = "chat"
                self.wa_contact = self.contact_detail
                return True, f"jump to whatsapp {self.wa_contact}"
            return False, "no contact selected"

        return False, f"no-op element {eid}"

    def _handle_type(self, el: UIElement, text: str) -> tuple[bool, str]:
        eid = el.element_id
        clean = " ".join(text.strip().split())
        if not clean:
            return False, "empty text"
        if eid == "input:wa_msg":
            self.wa_draft = clean
            return True, f"typed wa_msg={clean}"
        if eid == "input:alarm_time":
            self.alarm_time_draft = clean
            return True, f"typed alarm_time={clean}"
        if eid == "input:alarm_label":
            self.alarm_label_draft = clean
            return True, f"typed alarm_label={clean}"
        if eid == "input:timer_min":
            self.timer_draft = clean
            return True, f"typed timer_min={clean}"
        if eid == "input:calc_expr":
            self.calc_draft = clean
            return True, f"typed calc_expr={clean}"
        if eid == "input:note_title":
            self.note_title_draft = clean
            return True, f"typed note_title={clean}"
        if eid == "input:note_body":
            self.note_body_draft = clean
            return True, f"typed note_body={clean}"
        if eid == "input:yt_search":
            self.yt_draft = clean
            return True, f"typed yt_search={clean}"
        if eid == "input:url":
            self.browser_draft = clean
            return True, f"typed url={clean}"
        if eid == "input:contact_name":
            self.contact_name_draft = clean
            return True, f"typed contact_name={clean}"
        if eid == "input:contact_phone":
            self.contact_phone_draft = clean
            return True, f"typed contact_phone={clean}"
        return False, f"element {el.index} ({el.role}) is not editable"

    def step(self, action: Action) -> tuple[bool, str]:
        """Apply an action to the virtual phone and update screen state."""
        elements = self.get_elements()
        self.history.append(action)
        self.steps_taken += 1

        k = action.kind
        if k == "DONE":
            self.done = True
            return True, "done"
        if k == "WAIT":
            return True, "waited"
        if k == "HOME":
            self._push_nav()
            self.current_app = "home"
            self.screen = "main"
            self.scroll_page = 0
            return True, "went home"
        if k == "BACK":
            if self.back_stack:
                self.current_app, self.screen, self.scroll_page = self.back_stack.pop()
            else:
                self.current_app = "home"
                self.screen = "main"
                self.scroll_page = 0
            return True, "went back"
        if k == "OPEN":
            app = str(action.target or "").lower()
            if app not in APP_NAMES:
                return False, f"unknown app {app}"
            self._push_nav()
            self.current_app = app
            self.screen = "main"
            self.scroll_page = 0
            return True, f"opened {app}"
        if k == "SCROLL":
            direction = str(action.target or "").lower()
            if direction == "down":
                self.scroll_page = min(1, self.scroll_page + 1)
                return True, f"scrolled down to page {self.scroll_page}"
            if direction == "up":
                self.scroll_page = max(0, self.scroll_page - 1)
                return True, f"scrolled up to page {self.scroll_page}"
            return True, f"scrolled {direction}"
        if k == "ENTER":
            if self.current_app == "calculator":
                el = next((e for e in elements if e.element_id == "act:calc_eq"), None)
                return self._handle_tap(el) if el else (False, "no enter target")
            if self.current_app == "browser":
                el = next((e for e in elements if e.element_id == "act:url_go"), None)
                return self._handle_tap(el) if el else (False, "no enter target")
            if self.current_app == "youtube":
                el = next((e for e in elements if e.element_id == "act:yt_go"), None)
                return self._handle_tap(el) if el else (False, "no enter target")
            return False, "enter had no effect"
        if k == "TAP":
            idx = action.target
            if not isinstance(idx, int) or idx < 0 or idx >= len(elements):
                return False, f"invalid tap index {idx}"
            return self._handle_tap(elements[idx])
        if k == "TYPE":
            idx = action.target
            if not isinstance(idx, int) or idx < 0 or idx >= len(elements):
                return False, f"invalid type index {idx}"
            return self._handle_type(elements[idx], action.text or "")
        return False, f"unhandled action {k}"

    def is_goal_satisfied(self, task: TaskSpec) -> bool:
        """Check whether the virtual phone state satisfies `task`."""
        k = task.kind
        p = task.params
        if k == "open_app":
            return self.current_app == p["target_app"]
        if k == "toggle_setting":
            return self.toggles[p["setting"]] == bool(p["value"])
        if k == "adjust_sound":
            sub = p["sub"]
            if sub == "vol_up":
                return self.volume_delta > 0
            if sub == "vol_down":
                return self.volume_delta < 0
            if sub == "silent":
                return self.toggles["silent"] == bool(p.get("value", True))
        if k == "adjust_display":
            sub = p["sub"]
            if sub == "bright_up":
                return self.brightness_delta > 0
            if sub == "bright_down":
                return self.brightness_delta < 0
            if sub == "dark_mode":
                return self.toggles["dark_mode"] == bool(p.get("value", True))
        if k == "send_message":
            contact = p["contact"].lower()
            msg = " ".join(p["message"].lower().split())
            return any(c.lower() == contact and " ".join(m.lower().split()) == msg for c, m in self.wa_sent)
        if k == "set_alarm":
            tm = p["time"].strip()
            lb = p["label"].strip().lower()
            return any(t.strip() == tm and l.strip().lower() == lb for t, l in self.alarms)
        if k == "start_timer":
            return self.active_timer == str(p["minutes"]).strip()
        if k == "calculate":
            target_expr = "".join(p["expr"].split()).lower()
            cur_expr = "".join(self.calc_last_expr.split()).lower()
            return bool(self.calc_result) and cur_expr == target_expr
        if k == "create_note":
            title = " ".join(p["title"].lower().split())
            body = " ".join(p["body"].lower().split())
            return any(" ".join(t.lower().split()) == title and " ".join(b.lower().split()) == body for t, b in self.notes)
        if k == "search_play_youtube":
            q = " ".join(p["query"].lower().split())
            playing = self.yt_playing.lower()
            liked_ok = (not p.get("like", False)) or self.yt_liked
            return self.current_app == "youtube" and self.screen == "player" and q in playing and liked_ok
        if k == "open_url":
            target = p["target"].strip().lower()
            return any(u.strip().lower() == target for u in self.browser_history)
        if k == "music_control":
            act = p["control"]
            if act == "play":
                return self.music_playing is True
            if act == "pause":
                return self.music_playing is False and "pause" in self.music_actions
            if act == "next":
                return "next" in self.music_actions
            if act == "prev":
                return "prev" in self.music_actions
            if act == "shuffle":
                return self.music_shuffle is True
            if act == "repeat":
                return self.music_repeat is True
        if k == "play_playlist":
            return self.music_playing and self.music_playlist.lower() == p["playlist"].lower()
        if k == "add_contact":
            name = p["name"].strip().lower()
            phone = p["phone"].strip()
            return any(n.strip().lower() == name and ph.strip() == phone for n, ph in self.added_contacts)
        if k == "call_contact":
            return (self.contact_calling or "").lower() == p["contact"].lower()
        return False

    def prepare_task(self, task: TaskSpec) -> None:
        """Reset phone into a valid starting state matching `task`."""
        self.reset(initial_app=task.initial_app, initial_scroll=task.initial_scroll)
        k = task.kind
        p = task.params
        if k == "toggle_setting":
            setting = p["setting"]
            desired = bool(p["value"])
            self.toggles[setting] = desired if task.already_satisfied else (not desired)
        elif k == "adjust_sound" and p["sub"] == "silent":
            desired = bool(p.get("value", True))
            self.toggles["silent"] = desired if task.already_satisfied else (not desired)
        elif k == "adjust_display" and p["sub"] == "dark_mode":
            desired = bool(p.get("value", True))
            self.toggles["dark_mode"] = desired if task.already_satisfied else (not desired)
        elif k == "music_control":
            ctrl = p["control"]
            if ctrl == "play":
                self.music_playing = task.already_satisfied
            elif ctrl == "pause":
                self.music_playing = not task.already_satisfied
                if task.already_satisfied:
                    self.music_actions.append("pause")
            elif ctrl == "shuffle":
                self.music_shuffle = task.already_satisfied
            elif ctrl == "repeat":
                self.music_repeat = task.already_satisfied
            elif ctrl == "prev":
                self.music_track = 3
        elif k == "play_playlist":
            other = [pl for pl in PLAYLISTS if pl != p["playlist"]]
            self.music_playlist = p["playlist"] if task.already_satisfied else self.rng.choice(other)
            self.music_playing = task.already_satisfied
        elif k == "open_app" and task.already_satisfied:
            self.current_app = p["target_app"]
        self._last_screen_key = ""
        self._last_elements = self._build_elements()

    def oracle_action(self, task: TaskSpec) -> Action:
        """Deterministic expert policy solving any TaskSpec from any valid phone state."""
        elements = self.get_elements()
        if self.is_goal_satisfied(task):
            return Action("DONE")

        k = task.kind
        p = task.params

        def _idx(eid: str) -> int | None:
            for el in elements:
                if el.element_id == eid:
                    return el.index
            return None

        if k == "open_app":
            return Action("OPEN", target=p["target_app"])

        if k == "toggle_setting":
            if self.current_app != "settings":
                return Action("OPEN", target="settings")
            if self.screen != "main":
                i_back = _idx("nav:back")
                return Action("TAP", i_back) if i_back is not None else Action("BACK")
            setting = p["setting"]
            idx = _idx(f"toggle:{setting}")
            if idx is not None:
                return Action("TAP", idx)
            need_page = 0 if any(s == setting for s, _ in SETTINGS_PAGE_0) else 1
            return Action("SCROLL", "down" if self.scroll_page < need_page else "up")

        if k == "adjust_sound":
            if self.current_app != "settings":
                return Action("OPEN", target="settings")
            if self.screen == "main":
                idx = _idx("nav:sound")
                if idx is not None:
                    return Action("TAP", idx)
                return Action("SCROLL", "up")
            if self.screen != "sound":
                return Action("BACK")
            target_eid = {"vol_up": "act:vol_up", "vol_down": "act:vol_down", "silent": "toggle:silent"}[p["sub"]]
            idx = _idx(target_eid)
            return Action("TAP", idx) if idx is not None else Action("BACK")

        if k == "adjust_display":
            if self.current_app != "settings":
                return Action("OPEN", target="settings")
            if self.screen == "main":
                idx = _idx("nav:display")
                if idx is not None:
                    return Action("TAP", idx)
                return Action("SCROLL", "up")
            if self.screen != "display":
                return Action("BACK")
            target_eid = {"bright_up": "act:bright_up", "bright_down": "act:bright_down", "dark_mode": "toggle:dark_mode"}[p["sub"]]
            idx = _idx(target_eid)
            return Action("TAP", idx) if idx is not None else Action("BACK")

        if k == "send_message":
            contact = p["contact"]
            msg = " ".join(p["message"].strip().split())
            if self.current_app != "whatsapp":
                return Action("OPEN", target="whatsapp")
            if self.screen == "main":
                idx = _idx(f"chat:{contact}")
                if idx is not None:
                    return Action("TAP", idx)
                need_page = 0 if contact in CONTACTS_PAGE_0 else 1
                return Action("SCROLL", "down" if self.scroll_page < need_page else "up")
            if self.wa_contact != contact:
                i_back = _idx("nav:back")
                return Action("TAP", i_back) if i_back is not None else Action("BACK")
            if self.wa_draft.strip() != msg:
                idx = _idx("input:wa_msg")
                return Action("TYPE", idx, msg)
            return Action("TAP", _idx("act:wa_send"))

        if k == "set_alarm":
            tm = p["time"].strip()
            lb = p["label"].strip()
            if self.current_app != "clock":
                return Action("OPEN", target="clock")
            if self.screen == "main":
                return Action("TAP", _idx("nav:add_alarm"))
            if self.screen != "add_alarm":
                return Action("BACK")
            if self.alarm_time_draft.strip() != tm:
                return Action("TYPE", _idx("input:alarm_time"), tm)
            if self.alarm_label_draft.strip() != lb:
                return Action("TYPE", _idx("input:alarm_label"), lb)
            return Action("TAP", _idx("act:alarm_save"))

        if k == "start_timer":
            mins = str(p["minutes"]).strip()
            if self.current_app != "clock":
                return Action("OPEN", target="clock")
            if self.screen == "main":
                return Action("TAP", _idx("nav:timer"))
            if self.screen != "timer":
                return Action("BACK")
            if self.timer_draft.strip() != mins:
                return Action("TYPE", _idx("input:timer_min"), mins)
            return Action("TAP", _idx("act:timer_start"))

        if k == "calculate":
            expr = " ".join(p["expr"].strip().split())
            if self.current_app != "calculator":
                return Action("OPEN", target="calculator")
            if self.calc_draft.strip() != expr:
                return Action("TYPE", _idx("input:calc_expr"), expr)
            return Action("TAP", _idx("act:calc_eq"))

        if k == "create_note":
            title = " ".join(p["title"].strip().split())
            body = " ".join(p["body"].strip().split())
            if self.current_app != "notes":
                return Action("OPEN", target="notes")
            if self.screen == "main":
                return Action("TAP", _idx("nav:new_note"))
            if self.note_title_draft.strip() != title:
                return Action("TYPE", _idx("input:note_title"), title)
            if self.note_body_draft.strip() != body:
                return Action("TYPE", _idx("input:note_body"), body)
            return Action("TAP", _idx("act:note_save"))

        if k == "search_play_youtube":
            q = " ".join(p["query"].strip().split())
            if self.current_app != "youtube":
                return Action("OPEN", target="youtube")
            if self.screen == "main":
                if self.yt_draft.strip() != q:
                    return Action("TYPE", _idx("input:yt_search"), q)
                return Action("TAP", _idx("act:yt_go"))
            if self.screen == "results":
                idx = _idx(f"yt:play:{q}")
                if idx is not None:
                    return Action("TAP", idx)
                return Action("TAP", _idx("nav:back"))
            if self.screen == "player":
                if q.lower() not in self.yt_playing.lower():
                    return Action("TAP", _idx("nav:back"))
                if p.get("like", False) and not self.yt_liked:
                    return Action("TAP", _idx("toggle:yt_like"))
            return Action("DONE")

        if k == "open_url":
            target = " ".join(p["target"].strip().split())
            if self.current_app != "browser":
                return Action("OPEN", target="browser")
            if self.browser_draft.strip() != target:
                return Action("TYPE", _idx("input:url"), target)
            return Action("TAP", _idx("act:url_go"))

        if k == "music_control":
            if self.current_app != "music":
                return Action("OPEN", target="music")
            ctrl = p["control"]
            eid_map = {
                "play": "toggle:music_play",
                "pause": "toggle:music_play",
                "next": "act:music_next",
                "prev": "act:music_prev",
                "shuffle": "toggle:music_shuffle",
                "repeat": "toggle:music_repeat",
            }
            return Action("TAP", _idx(eid_map[ctrl]))

        if k == "play_playlist":
            if self.current_app != "music":
                return Action("OPEN", target="music")
            return Action("TAP", _idx(f"pl:{p['playlist']}"))

        if k == "add_contact":
            name = " ".join(p["name"].strip().split())
            phone = " ".join(p["phone"].strip().split())
            if self.current_app != "contacts":
                return Action("OPEN", target="contacts")
            if self.screen == "main":
                return Action("TAP", _idx("nav:add_contact"))
            if self.screen != "add":
                return Action("BACK")
            if self.contact_name_draft.strip() != name:
                return Action("TYPE", _idx("input:contact_name"), name)
            if self.contact_phone_draft.strip() != phone:
                return Action("TYPE", _idx("input:contact_phone"), phone)
            return Action("TAP", _idx("act:contact_save"))

        if k == "call_contact":
            contact = p["contact"]
            if self.current_app != "contacts":
                return Action("OPEN", target="contacts")
            if self.screen == "main":
                idx = _idx(f"contact:{contact}")
                if idx is not None:
                    return Action("TAP", idx)
                need_page = 0 if contact in self.contacts[:5] else 1
                return Action("SCROLL", "down" if self.scroll_page < need_page else "up")
            if self.contact_detail != contact:
                i_back = _idx("nav:back")
                return Action("TAP", i_back) if i_back is not None else Action("BACK")
            return Action("TAP", _idx("act:contact_call"))

        return Action("DONE")
