"""Tests for Android ADB XML parsing and shell command building."""

from phone_control.actions import Action
from phone_control.adb_bridge import (
    ADBPhoneController,
    SAMPLE_SETTINGS_XML,
    escape_adb_text,
    parse_uiautomator_xml,
)


def test_parse_sample_settings_xml() -> None:
    elements = parse_uiautomator_xml(SAMPLE_SETTINGS_XML)
    labels = {el.label: el for el in elements}
    assert "Wi-Fi" in labels
    assert labels["Wi-Fi"].role == "toggle"
    assert labels["Wi-Fi"].value == "off"
    assert labels["Wi-Fi"].center == (540, 380)

    assert "Bluetooth" in labels
    assert labels["Bluetooth"].value == "on"

    assert "Cari setelan" in labels
    assert labels["Cari setelan"].role == "input"


def test_escape_adb_text() -> None:
    assert escape_adb_text("halo apa kabar") == "halo%sapa%skabar"
    assert escape_adb_text("a&b $HOME") == r"a\&b%s\$HOME"


def test_build_adb_commands_dry_run() -> None:
    elements = parse_uiautomator_xml(SAMPLE_SETTINGS_XML)
    wifi = next(el for el in elements if el.label == "Wi-Fi")
    search = next(el for el in elements if el.role == "input")
    ctrl = ADBPhoneController(adb_path="adb", serial="emulator-5554")

    tap_cmds = ctrl.execute_action(Action("TAP", wifi.index), elements, dry_run=True)
    assert tap_cmds == ["adb -s emulator-5554 shell input tap 540 380"]

    type_cmds = ctrl.execute_action(Action("TYPE", search.index, "mode pesawat"), elements, dry_run=True)
    assert len(type_cmds) == 2
    assert "input tap" in type_cmds[0]
    assert "input text mode%spesawat" in type_cmds[1]

    open_cmds = ctrl.build_adb_commands(Action("OPEN", "settings"), elements)
    assert open_cmds[0][-3:] == ["-c", "android.intent.category.LAUNCHER", "1"]

    scroll_cmds = ctrl.execute_action(Action("SCROLL", "down"), elements, dry_run=True)
    assert "input swipe" in scroll_cmds[0]

    back_cmds = ctrl.execute_action(Action("BACK"), elements, dry_run=True)
    assert back_cmds == ["adb -s emulator-5554 shell input keyevent 4"]


def test_parse_grounded_and_compact_actions() -> None:
    from phone_control.actions import action_equal, format_action_tokens, parse_action

    a_tap_g = parse_action('<TAP> "Wi-Fi" => 4<EOS>')
    a_tap_c = parse_action("<TAP> 4")
    a_tap_h = parse_action('TAP "Wi-Fi" => 4')
    assert a_tap_g == Action("TAP", 4, label="Wi-Fi")
    assert a_tap_c == Action("TAP", 4)
    assert a_tap_h == Action("TAP", 4, label="Wi-Fi")
    assert action_equal(a_tap_g, a_tap_c)
    assert format_action_tokens(a_tap_g, grounded=True) == '<TAP> "Wi-Fi" => 4'
    assert format_action_tokens(a_tap_g, grounded=False) == "<TAP> 4"

    a_type_g = parse_action('<TYPE> "Ketik pesan" => 1 halo apa kabar<EOS>')
    a_type_c = parse_action("TYPE 1 halo apa kabar")
    assert a_type_g == Action("TYPE", 1, "halo apa kabar", label="Ketik pesan")
    assert action_equal(a_type_g, a_type_c)
    assert not action_equal(a_type_g, parse_action('<TYPE> "Ketik pesan" => 2 halo apa kabar'))
    assert format_action_tokens(a_type_g, grounded=True) == '<TYPE> "Ketik pesan" => 1 halo apa kabar'
    assert format_action_tokens(a_type_g, grounded=False) == "<TYPE> 1 halo apa kabar"


def test_resolve_action_index_unique_and_ambiguous() -> None:
    from phone_control.actions import resolve_action_index
    from phone_control.simulator import UIElement

    els = [
        UIElement(0, "toggle", "Bluetooth", "off"),
        UIElement(1, "toggle", "Wi-Fi", "off"),
        UIElement(2, "btn", "Simpan", ""),
        UIElement(3, "btn", "Simpan", ""),
    ]
    # Mismatched index snaps to unique matching label
    snapped = resolve_action_index(Action("TAP", 0, label="Wi-Fi"), els)
    assert snapped == Action("TAP", 1, label="Wi-Fi")

    # Already matching index stays unchanged
    ok = resolve_action_index(Action("TAP", 1, label="Wi-Fi"), els)
    assert ok == Action("TAP", 1, label="Wi-Fi")

    # Ambiguous duplicate label stays untouched (keeps model's chosen index)
    ambig = resolve_action_index(Action("TAP", 2, label="Simpan"), els)
    assert ambig == Action("TAP", 2, label="Simpan")
    ambig_oob = resolve_action_index(Action("TAP", 9, label="Simpan"), els)
    assert ambig_oob == Action("TAP", 9, label="Simpan")
