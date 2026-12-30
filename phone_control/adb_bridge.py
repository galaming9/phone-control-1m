"""Android ADB bridge: parses uiautomator XML into compact UIElements and builds adb shell commands."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

from .actions import Action
from .simulator import UIElement

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
_SHELL_SPECIAL_RE = re.compile(r"([\\'\"`$&;|<>()*?\[\]{}~!#])")

APP_TO_PACKAGE: dict[str, str] = {
    "settings": "com.android.settings",
    "whatsapp": "com.whatsapp",
    "clock": "com.google.android.deskclock",
    "calculator": "com.google.android.calculator",
    "notes": "com.google.android.keep",
    "youtube": "com.google.android.youtube",
    "browser": "com.android.chrome",
    "music": "com.google.android.apps.youtube.music",
    "contacts": "com.google.android.contacts",
}

PACKAGE_TO_APP: dict[str, str] = {pkg: app for app, pkg in APP_TO_PACKAGE.items()}
PACKAGE_TO_APP.update(
    {
        "com.android.deskclock": "clock",
        "com.android.calculator2": "calculator",
        "com.android.browser": "browser",
        "com.google.android.apps.nexuslauncher": "home",
        "com.android.launcher3": "home",
    }
)

SAMPLE_SETTINGS_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.android.settings" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" bounds="[0,0][1080,2400]">
    <node index="0" text="Setelan" resource-id="com.android.settings:id/title" class="android.widget.TextView" package="com.android.settings" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" bounds="[72,140][420,240]" />
    <node index="1" text="Wi-Fi" resource-id="com.android.settings:id/switch_wifi" class="android.widget.Switch" package="com.android.settings" content-desc="Wi-Fi" checkable="true" checked="false" clickable="true" enabled="true" focusable="true" bounds="[48,300][1032,460]" />
    <node index="2" text="Bluetooth" resource-id="com.android.settings:id/switch_bt" class="android.widget.Switch" package="com.android.settings" content-desc="Bluetooth" checkable="true" checked="true" clickable="true" enabled="true" focusable="true" bounds="[48,476][1032,636]" />
    <node index="3" text="Mode Pesawat" resource-id="com.android.settings:id/switch_airplane" class="android.widget.Switch" package="com.android.settings" content-desc="Mode Pesawat" checkable="true" checked="false" clickable="true" enabled="true" focusable="true" bounds="[48,652][1032,812]" />
    <node index="4" text="Suara" resource-id="com.android.settings:id/row_sound" class="android.widget.Button" package="com.android.settings" content-desc="Suara" checkable="false" checked="false" clickable="true" enabled="true" focusable="true" bounds="[48,828][1032,988]" />
    <node index="5" text="Tampilan" resource-id="com.android.settings:id/row_display" class="android.widget.Button" package="com.android.settings" content-desc="Tampilan" checkable="false" checked="false" clickable="true" enabled="true" focusable="true" bounds="[48,1004][1032,1164]" />
    <node index="6" text="" resource-id="com.android.settings:id/search_bar" class="android.widget.EditText" package="com.android.settings" content-desc="Cari setelan" checkable="false" checked="false" clickable="true" enabled="true" focusable="true" bounds="[48,180][1032,276]" />
  </node>
</hierarchy>
"""


def find_adb() -> str | None:
    """Locate `adb` executable via PATH, ANDROID_HOME/ANDROID_SDK_ROOT, or standard Windows SDK path."""
    found = shutil.which("adb")
    if found:
        return found
    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        root = os.environ.get(env_key)
        if root:
            candidate = Path(root) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
            if candidate.exists():
                return str(candidate)
    win_default = Path.home() / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    if win_default.exists():
        return str(win_default)
    return None


def parse_bounds(bounds_str: str) -> tuple[int, int, int, int] | None:
    m = _BOUNDS_RE.search(bounds_str or "")
    if not m:
        return None
    x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 5))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _node_label(node: ET.Element) -> str:
    for attr in ("text", "content-desc"):
        val = (node.attrib.get(attr) or "").strip()
        if val:
            return " ".join(val.split())
    # Grab first non-empty descendant label for clickable containers
    for child in node.iter():
        if child is node:
            continue
        for attr in ("text", "content-desc"):
            val = (child.attrib.get(attr) or "").strip()
            if val:
                return " ".join(val.split())
    rid = (node.attrib.get("resource-id") or "").strip()
    if "/" in rid:
        return rid.split("/", 1)[1].replace("_", " ").strip()
    return ""


def _map_role(node: ET.Element) -> tuple[str, str]:
    cls = (node.attrib.get("class") or "").lower()
    checkable = node.attrib.get("checkable") == "true"
    checked = node.attrib.get("checked") == "true"
    clickable = node.attrib.get("clickable") == "true"
    focusable = node.attrib.get("focusable") == "true"

    if "edittext" in cls:
        return "input", (node.attrib.get("text") or "").strip()
    if checkable or any(k in cls for k in ("switch", "checkbox", "togglebutton", "radiobutton")):
        return "toggle", "on" if checked else "off"
    if "button" in cls or clickable:
        return "btn", ""
    if focusable and not clickable:
        return "btn", ""
    return "info", ""


def parse_uiautomator_xml(xml_text: str, max_elements: int = 24) -> list[UIElement]:
    """Parse Android `uiautomator dump` XML into compact numbered `UIElement`s."""
    root = ET.fromstring(xml_text)
    elements: list[UIElement] = []
    seen: set[tuple[str, str, tuple[int, int, int, int]]] = set()

    for node in root.iter("node"):
        if node.attrib.get("enabled", "true") == "false":
            continue
        bounds = parse_bounds(node.attrib.get("bounds", ""))
        if bounds is None:
            continue

        clickable = node.attrib.get("clickable") == "true"
        checkable = node.attrib.get("checkable") == "true"
        cls = (node.attrib.get("class") or "").lower()
        is_input = "edittext" in cls
        is_text = "textview" in cls and bool((node.attrib.get("text") or "").strip())

        if not (clickable or checkable or is_input or is_text):
            continue

        label = _node_label(node)
        if not label:
            continue
        role, val = _map_role(node)
        if role == "input" and label == val:
            label = (node.attrib.get("content-desc") or "input").strip() or "input"
        key = (role, label.lower(), bounds)
        if key in seen:
            continue
        seen.add(key)

        elements.append(
            UIElement(
                index=len(elements),
                role=role,
                label=label[:40],
                value=val[:32],
                bounds=bounds,
                element_id=node.attrib.get("resource-id", ""),
            )
        )
        if len(elements) >= max_elements:
            break

    return elements


def escape_adb_text(text: str) -> str:
    """Escape text for `adb shell input text` (spaces become `%s`)."""
    cleaned = " ".join(text.strip().split())
    escaped = _SHELL_SPECIAL_RE.sub(r"\\\1", cleaned)
    return escaped.replace(" ", "%s")


def format_adb_observation(goal: str, app: str, elements: list[UIElement], history: list[Action]) -> str:
    from .actions import format_action_tokens

    hist_slice = history[-4:]
    hist_str = " <SEP> ".join(format_action_tokens(a, grounded=False) for a in hist_slice) if hist_slice else "none"
    ui_lines = "\n".join(el.format_line() for el in elements)
    return (
        f"<GOAL> {goal}\n"
        f"<APP> {app}\n"
        f"<HIST> {hist_str}\n"
        f"<UI>\n"
        f"{ui_lines}\n"
        f"<ACT>"
    )


class ADBPhoneController:
    """Safe ADB wrapper that defaults to `dry_run=True`."""

    def __init__(
        self,
        adb_path: str | None = None,
        serial: str | None = None,
        screen_size: tuple[int, int] = (1080, 2400),
    ) -> None:
        self.adb_path = adb_path or find_adb() or "adb"
        self.serial = serial
        self.screen_size = screen_size

    def _base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def list_devices(self) -> list[str]:
        res = subprocess.run([self.adb_path, "devices"], capture_output=True, text=True, check=False)
        devices: list[str] = []
        for line in res.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def get_foreground_app(self) -> str:
        cmd = self._base_cmd() + ["shell", "dumpsys", "activity", "activities"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if "topResumedActivity" in line or "mResumedActivity" in line:
                for pkg, app in PACKAGE_TO_APP.items():
                    if pkg in line:
                        return app
        return "home"

    def dump_ui(self, max_elements: int = 24) -> list[UIElement]:
        dump_cmd = self._base_cmd() + ["shell", "uiautomator", "dump", "/sdcard/window_dump.xml"]
        subprocess.run(dump_cmd, capture_output=True, text=True, check=True)
        cat_cmd = self._base_cmd() + ["shell", "cat", "/sdcard/window_dump.xml"]
        res = subprocess.run(cat_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
        return parse_uiautomator_xml(res.stdout, max_elements=max_elements)

    def build_adb_commands(self, action: Action, elements: list[UIElement]) -> list[list[str]]:
        base = self._base_cmd()
        w, h = self.screen_size
        k = action.kind

        if k == "OPEN":
            app = str(action.target or "").lower()
            pkg = APP_TO_PACKAGE.get(app)
            if not pkg:
                return []
            return [base + ["shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1"]]
        if k == "TAP":
            idx = action.target
            if isinstance(idx, int) and 0 <= idx < len(elements):
                center = elements[idx].center
                if center is not None:
                    return [base + ["shell", "input", "tap", str(center[0]), str(center[1])]]
            return []
        if k == "TYPE":
            idx = action.target
            if isinstance(idx, int) and 0 <= idx < len(elements) and action.text:
                center = elements[idx].center
                if center is not None:
                    return [
                        base + ["shell", "input", "tap", str(center[0]), str(center[1])],
                        base + ["shell", "input", "text", escape_adb_text(action.text)],
                    ]
            return []
        if k == "SCROLL":
            d = str(action.target or "down").lower()
            cx = w // 2
            cy = h // 2
            coords = {
                "down": (cx, int(h * 0.72), cx, int(h * 0.28)),
                "up": (cx, int(h * 0.28), cx, int(h * 0.72)),
                "left": (int(w * 0.20), cy, int(w * 0.80), cy),
                "right": (int(w * 0.80), cy, int(w * 0.20), cy),
            }[d]
            return [base + ["shell", "input", "swipe", *(str(c) for c in coords), "300"]]
        if k == "BACK":
            return [base + ["shell", "input", "keyevent", "4"]]
        if k == "HOME":
            return [base + ["shell", "input", "keyevent", "3"]]
        if k == "ENTER":
            return [base + ["shell", "input", "keyevent", "66"]]
        return []

    def execute_action(
        self,
        action: Action,
        elements: list[UIElement],
        *,
        dry_run: bool = True,
    ) -> list[str]:
        cmds = self.build_adb_commands(action, elements)
        rendered = [" ".join(c) for c in cmds]
        if dry_run:
            return rendered
        for cmd in cmds:
            subprocess.run(cmd, check=True)
        return rendered
