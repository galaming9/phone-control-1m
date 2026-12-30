"""Bilingual 1,000,000-token procedural phone-control corpus generator and PyTorch Dataset."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any
import zlib

import torch
from torch.utils.data import Dataset

from .actions import format_action_tokens
from .config import APP_NAMES, ModelConfig
from .simulator import ALL_CONTACTS, ALL_SETTINGS, PLAYLISTS, SETTINGS_PAGE_0, PhoneSimulator, TaskSpec
from .tokenizer import ByteBPETokenizer


def _is_eval_item(text: str) -> bool:
    """Deterministic cross-process hash split (~20% eval, ~80% train)."""
    return (zlib.crc32(text.encode("utf-8")) % 5) == 0


def _sample_split_value(rng: random.Random, builder, split_key: str, max_tries: int = 200) -> str:
    want_eval = split_key != "train"
    last = builder(rng)
    for _ in range(max_tries):
        val = builder(rng)
        last = val
        if _is_eval_item(val) == want_eval:
            return val
    return last


# --- Fair compositional phrasing templates (shared core intent vocabulary) ---

OPEN_APP_TEMPLATES = {
    "train": [
        "buka {app}",
        "buka aplikasi {app}",
        "tolong buka {app}",
        "silakan buka {app}",
        "jalankan {app}",
        "open {app}",
        "please open {app}",
        "launch {app}",
    ],
    "eval": [
        "silakan buka aplikasi {app}",
        "please open {app} app",
        "tolong jalankan {app}",
        "open {app} app",
    ],
}

TOGGLE_ON_TEMPLATES = {
    "train": [
        "nyalakan {label}",
        "aktifkan {label}",
        "hidupkan {label}",
        "tolong aktifkan {label}",
        "turn on {label}",
        "enable {label}",
        "please turn on {label}",
    ],
    "eval": [
        "tolong nyalakan {label}",
        "please enable {label}",
    ],
}

TOGGLE_OFF_TEMPLATES = {
    "train": [
        "matikan {label}",
        "nonaktifkan {label}",
        "tolong matikan {label}",
        "turn off {label}",
        "disable {label}",
        "please turn off {label}",
    ],
    "eval": [
        "tolong nonaktifkan {label}",
        "please disable {label}",
    ],
}

SOUND_TEMPLATES = {
    "vol_up": {
        "train": ["naikkan volume", "besarkan suara", "tolong naikkan volume", "increase volume", "turn volume up"],
        "eval": ["tolong besarkan volume", "please increase volume"],
    },
    "vol_down": {
        "train": ["turunkan volume", "kecilkan suara", "tolong turunkan volume", "decrease volume", "turn volume down"],
        "eval": ["tolong kecilkan suara", "please decrease volume"],
    },
    "silent": {
        "train": ["aktifkan mode senyap", "nyalakan mode senyap", "bisukan hp", "enable silent mode", "turn on silent mode"],
        "eval": ["tolong aktifkan mode senyap", "please enable silent mode"],
    },
}

DISPLAY_TEMPLATES = {
    "bright_up": {
        "train": ["naikkan kecerahan", "naikkan kecerahan layar", "terangkan layar", "increase brightness", "turn brightness up"],
        "eval": ["tolong naikkan kecerahan layar", "please increase brightness"],
    },
    "bright_down": {
        "train": ["turunkan kecerahan", "turunkan kecerahan layar", "redupkan layar", "decrease brightness", "turn brightness down"],
        "eval": ["tolong turunkan kecerahan layar", "please decrease brightness"],
    },
}

WA_TEMPLATES = {
    "train": [
        "kirim pesan ke {contact}: {msg}",
        "chat {contact} di whatsapp: {msg}",
        "kirim whatsapp ke {contact}: {msg}",
        "tolong kirim pesan ke {contact}: {msg}",
        "send message to {contact}: {msg}",
        "message {contact} on whatsapp: {msg}",
    ],
    "eval": [
        "tolong kirim whatsapp ke {contact}: {msg}",
        "please send message to {contact}: {msg}",
    ],
}

WA_ID_OPEN = ["halo", "hai", "oke", "siap", "maaf", "tolong", "nanti", "besok", "sudah", "jangan"]
WA_ID_MID = ["saya", "aku", "kita", "bisa", "cek", "kirim", "beli", "tunggu", "lupa", "mulai", "sampai"]
WA_ID_END = ["pagi", "sore", "malam", "sekarang", "sebentar", "ya", "rumah", "kantor", "kopi", "laporan", "tugas", "jalan", "makan", "telepon"]

WA_EN_OPEN = ["hey", "hi", "ok", "please", "sorry", "see you", "call me", "check", "on my", "good"]
WA_EN_END = ["morning", "tonight", "tomorrow", "later", "now", "way", "email", "report", "home", "soon", "thanks", "team", "meeting", "chat"]


def _build_wa_msg(rng: random.Random) -> str:
    if rng.random() < 0.65:
        n = rng.choice([2, 3])
        if n == 2:
            return f"{rng.choice(WA_ID_OPEN)} {rng.choice(WA_ID_END)}"
        return f"{rng.choice(WA_ID_OPEN)} {rng.choice(WA_ID_MID)} {rng.choice(WA_ID_END)}"
    return f"{rng.choice(WA_EN_OPEN)} {rng.choice(WA_EN_END)}"


ALARM_TEMPLATES = {
    "train": [
        "pasang alarm jam {time} label {label}",
        "buat alarm jam {time} label {label}",
        "tolong pasang alarm jam {time} label {label}",
        "set alarm {time} label {label}",
    ],
    "eval": [
        "tolong buat alarm jam {time} label {label}",
        "please set alarm {time} label {label}",
    ],
}

ALARM_LABELS_POOL = [
    "Bangun", "Olahraga", "Kuliah", "Rapat", "Obat", "Belajar", "Kerja", "Sahur",
    "Istirahat", "Jogging", "Meeting", "Sholat", "Kelas", "Masak", "Lari", "Minum",
    "Tidur", "Presentasi", "Ujian", "Pagi", "Siang", "Sore",
]


def _build_alarm_time(rng: random.Random) -> str:
    hour = rng.randint(5, 23)
    minute = rng.choice(list(range(0, 60, 5)))
    return f"{hour:02d}:{minute:02d}"


TIMER_TEMPLATES = {
    "train": [
        "pasang timer {minutes} menit",
        "mulai timer {minutes} menit",
        "tolong pasang timer {minutes} menit",
        "set timer {minutes} minutes",
        "start {minutes} minute timer",
    ],
    "eval": [
        "tolong mulai timer {minutes} menit",
        "please set timer {minutes} minutes",
    ],
}

CALC_TEMPLATES = {
    "train": [
        "hitung {expr}",
        "kalkulator {expr}",
        "tolong hitung {expr}",
        "calculate {expr}",
    ],
    "eval": [
        "tolong kalkulator {expr}",
        "please calculate {expr}",
    ],
}

NOTE_TEMPLATES = {
    "train": [
        "buat catatan {title}: {body}",
        "simpan catatan {title}: {body}",
        "tulis catatan {title}: {body}",
        "create note {title}: {body}",
        "add note {title}: {body}",
    ],
    "eval": [
        "tolong buat catatan {title}: {body}",
        "please add note {title}: {body}",
    ],
}

NOTE_TITLES_POOL = [
    "Belanja", "Tugas", "Ide", "Resep", "Jadwal", "Catatan", "List", "Rencana",
    "Buku", "Belajar", "Agenda", "Target", "Draft", "Proyek", "Kuliah", "Kerja",
    "Prioritas", "Mingguan", "Keuangan", "CatatanKu",
]

NOTE_ID_VERBS = ["beli", "kumpul", "baca", "minum", "bayar", "cuci", "siapkan", "cek", "tulis", "rapikan", "kirim"]
NOTE_ID_OBJS = ["susu", "roti", "telur", "air", "listrik", "motor", "slide", "laporan", "bab", "kopi", "beras", "buku", "tugas", "meja"]
NOTE_ID_TIME = ["pagi", "siang", "sore", "malam", "besok", "nanti", "minggu ini", "bulan ini", "hari ini"]

NOTE_EN_VERBS = ["buy", "review", "call", "finish", "send", "read", "check", "update"]
NOTE_EN_OBJS = ["milk", "eggs", "notes", "report", "code", "slides", "math", "docs", "mom", "team"]


def _build_note_body(rng: random.Random) -> str:
    if rng.random() < 0.7:
        return f"{rng.choice(NOTE_ID_VERBS)} {rng.choice(NOTE_ID_OBJS)} {rng.choice(NOTE_ID_TIME)}"
    return f"{rng.choice(NOTE_EN_VERBS)} {rng.choice(NOTE_EN_OBJS)} {rng.choice(['today', 'tonight', 'now'])}"


YT_TEMPLATES = {
    "train": [
        "cari video {query} di youtube",
        "putar {query} di youtube",
        "search youtube {query}",
        "play {query} on youtube",
    ],
    "eval": [
        "tolong putar {query} di youtube",
        "please play {query} on youtube",
    ],
}

YT_LIKE_TEMPLATES = {
    "train": [
        "putar {query} di youtube dan sukai",
        "play {query} on youtube and like",
        "search {query} on youtube and like",
    ],
    "eval": [
        "tolong putar {query} di youtube dan sukai",
        "please search {query} on youtube and like",
    ],
}

YT_PREFIX = ["tutorial", "resep", "musik", "review", "tips", "belajar", "lagu", "video", "cara", "cover", "live", "podcast"]
YT_TOPIC = ["python", "rust", "lofi", "akustik", "santai", "kopi", "nasi goreng", "mie goreng", "hp", "gitar", "piano", "coding", "linux", "masak", "workout", "berita", "jazz", "soto"]


def _build_yt_query(rng: random.Random) -> str:
    return f"{rng.choice(YT_PREFIX)} {rng.choice(YT_TOPIC)}"


BROWSER_TEMPLATES = {
    "train": [
        "buka situs {target} di browser",
        "cari {target} di browser",
        "buka {target} di browser",
        "open {target} in browser",
    ],
    "eval": [
        "tolong buka {target} di browser",
        "please open {target} in browser",
    ],
}

BROWSER_DOMAINS = [
    "google", "github", "wikipedia", "youtube", "detik", "kompas", "openai",
    "mozilla", "bbc", "reddit", "pytorch", "python", "rustlang", "tempo",
    "cnn", "medium", "stackoverflow", "arxiv", "kaggle", "huggingface",
]
BROWSER_TLDS = [".com", ".org", ".id", ".net", ".io"]
BROWSER_SEARCH_A = ["cuaca", "berita", "kurs", "resep", "jadwal", "harga", "tips", "docs"]
BROWSER_SEARCH_B = ["jakarta", "bandung", "surabaya", "teknologi", "olahraga", "dolar", "soto", "pytorch", "python", "kopi", "linux", "laptop"]


def _build_browser_target(rng: random.Random) -> str:
    if rng.random() < 0.55:
        return f"{rng.choice(BROWSER_DOMAINS)}{rng.choice(BROWSER_TLDS)}"
    return f"{rng.choice(BROWSER_SEARCH_A)} {rng.choice(BROWSER_SEARCH_B)}"


MUSIC_CTRL_TEMPLATES = {
    "play": {"train": ["putar musik", "lanjutkan lagu", "play music", "resume music"], "eval": ["tolong putar musik", "please play music"]},
    "pause": {"train": ["jeda musik", "pause lagu", "hentikan musik", "pause music"], "eval": ["tolong jeda musik", "please pause music"]},
    "next": {"train": ["lagu berikutnya", "ganti lagu", "next song", "skip song"], "eval": ["tolong lagu berikutnya", "please next song"]},
    "prev": {"train": ["lagu sebelumnya", "track sebelumnya", "previous song"], "eval": ["tolong lagu sebelumnya", "please previous song"]},
    "shuffle": {"train": ["aktifkan acak musik", "nyalakan mode acak", "shuffle playlist"], "eval": ["tolong aktifkan acak musik", "please shuffle playlist"]},
    "repeat": {"train": ["ulangi lagu", "aktifkan repeat musik", "mode ulangi lagu"], "eval": ["tolong ulangi lagu", "please repeat song"]},
}

PLAYLIST_TEMPLATES = {
    "train": ["putar playlist {pl}", "mainkan playlist {pl}", "play playlist {pl}", "buka musik dan putar {pl}"],
    "eval": ["tolong putar playlist {pl}", "please play playlist {pl}"],
}

CONTACT_NAMES_POOL = [
    "Rama", "Nadia", "Tono", "Wulan", "Dina", "Yoga", "Sari", "Bagas", "Lia", "Reza",
    "Arif", "Citra", "Vina", "Dimas", "Agus", "Bayu", "Rizky", "Putri", "Indra", "Tia",
    "Ilham", "Nisa", "Raka", "Sinta", "Fikri", "Lestari", "Gilang", "Tari", "Danu", "Mila",
    "Ayu", "Bima", "Cahya", "Dwi", "Farhan", "Galih", "Hana", "Intan", "Joko", "Kartika",
]

ADD_CONTACT_TEMPLATES = {
    "train": [
        "tambah kontak {name} nomor {phone}",
        "simpan kontak {name} nomor {phone}",
        "tolong tambah kontak {name} nomor {phone}",
        "add contact {name} number {phone}",
    ],
    "eval": [
        "tolong simpan kontak {name} nomor {phone}",
        "please add contact {name} number {phone}",
    ],
}

CALL_TEMPLATES = {
    "train": ["telepon {contact}", "hubungi {contact}", "panggil {contact}", "call {contact}"],
    "eval": ["tolong telepon {contact}", "please call {contact}"],
}


def _build_phone(rng: random.Random, split_key: str) -> str:
    prefix = rng.choice(["0812", "0813", "0821", "0856", "0857", "0896", "0822"])
    length = rng.choice([10, 11, 12])
    body_len = length - len(prefix) - 1
    body = "".join(str(rng.randint(0, 9)) for _ in range(body_len))
    last = rng.choice(["8", "9"]) if split_key != "train" else rng.choice(["0", "1", "2", "3", "4", "5", "6", "7"])
    return prefix + body + last


def sample_task(rng: random.Random, split: str = "train", *, forced_app: str | None = None) -> TaskSpec:
    """Sample a diverse compositional TaskSpec for 'train' or held-out 'eval'."""
    split_key = "train" if split == "train" else "eval"
    app = forced_app if forced_app is not None else rng.choice(APP_NAMES)
    other_apps = [a for a in APP_NAMES if a != app]

    r_init = rng.random()
    if r_init < 0.55:
        initial_app = "home"
    elif r_init < 0.80:
        initial_app = rng.choice(other_apps)
    else:
        initial_app = app
    initial_scroll = rng.choice([0, 1]) if initial_app in ("settings", "whatsapp", "contacts") else 0
    already = rng.random() < 0.08

    if app == "home":
        target_app = rng.choice([a for a in APP_NAMES if a != "home"])
        start = rng.choice([a for a in APP_NAMES if a != target_app]) if not already else target_app
        goal = rng.choice(OPEN_APP_TEMPLATES[split_key]).format(app=target_app)
        return TaskSpec(
            app="home",
            kind="open_app",
            goal=goal,
            params={"target_app": target_app},
            initial_app=start,
            initial_scroll=0,
            already_satisfied=already,
        )

    if app == "settings":
        choice = rng.random()
        if choice < 0.68:
            setting, label = rng.choice(ALL_SETTINGS)
            desired = rng.choice([True, False])
            tmpls = TOGGLE_ON_TEMPLATES[split_key] if desired else TOGGLE_OFF_TEMPLATES[split_key]
            goal = rng.choice(tmpls).format(label=label.lower())
            req_page = 0 if any(s == setting for s, _ in SETTINGS_PAGE_0) else 1
            # Markov fix: only mark already_satisfied when the toggle is actually visible on screen.
            already_visible = already and initial_app == "settings" and initial_scroll == req_page
            return TaskSpec(
                app="settings",
                kind="toggle_setting",
                goal=goal,
                params={"setting": setting, "value": desired},
                initial_app=initial_app,
                initial_scroll=initial_scroll,
                already_satisfied=already_visible,
            )
        if choice < 0.86:
            sub = rng.choice(["vol_up", "vol_down", "silent"])
            goal = rng.choice(SOUND_TEMPLATES[sub][split_key])
            return TaskSpec(
                app="settings",
                kind="adjust_sound",
                goal=goal,
                params={"sub": sub, "value": True},
                initial_app=initial_app,
                initial_scroll=initial_scroll,
                already_satisfied=False,
            )
        sub = rng.choice(["bright_up", "bright_down"])
        goal = rng.choice(DISPLAY_TEMPLATES[sub][split_key])
        return TaskSpec(
            app="settings",
            kind="adjust_display",
            goal=goal,
            params={"sub": sub, "value": True},
            initial_app=initial_app,
            initial_scroll=initial_scroll,
            already_satisfied=False,
        )

    if app == "whatsapp":
        contact = rng.choice(ALL_CONTACTS)
        msg = _sample_split_value(rng, _build_wa_msg, split_key)
        goal = rng.choice(WA_TEMPLATES[split_key]).format(contact=contact, msg=msg)
        return TaskSpec(
            app="whatsapp",
            kind="send_message",
            goal=goal,
            params={"contact": contact, "message": msg},
            initial_app=initial_app,
            initial_scroll=initial_scroll,
            already_satisfied=False,
        )

    if app == "clock":
        if rng.random() < 0.6:
            tm = _sample_split_value(rng, _build_alarm_time, split_key)
            lb = rng.choice(ALARM_LABELS_POOL)
            goal = rng.choice(ALARM_TEMPLATES[split_key]).format(time=tm, label=lb)
            return TaskSpec(
                app="clock",
                kind="set_alarm",
                goal=goal,
                params={"time": tm, "label": lb},
                initial_app=initial_app,
                initial_scroll=0,
                already_satisfied=False,
            )
        want_eval = split_key != "train"
        for _ in range(50):
            m_int = rng.randint(1, 90)
            if ((m_int % 5) == 0) == want_eval:
                mins = str(m_int)
                break
        else:
            mins = "15" if want_eval else "12"
        goal = rng.choice(TIMER_TEMPLATES[split_key]).format(minutes=mins)
        return TaskSpec(
            app="clock",
            kind="start_timer",
            goal=goal,
            params={"minutes": mins},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=False,
        )

    if app == "calculator":
        want_eval = split_key != "train"
        op = rng.choice(["+", "-", "*"])
        for _ in range(100):
            if op == "*":
                a = rng.randint(2, 99)
                b = rng.randint(2, 29)
            else:
                a = rng.randint(2, 999)
                b = rng.randint(2, 99)
            if (((a + b) % 5) == 0) == want_eval:
                break
        expr = f"{a}{op}{b}"
        goal = rng.choice(CALC_TEMPLATES[split_key]).format(expr=expr)
        return TaskSpec(
            app="calculator",
            kind="calculate",
            goal=goal,
            params={"expr": expr},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=False,
        )

    if app == "notes":
        title = rng.choice(NOTE_TITLES_POOL)
        body = _sample_split_value(rng, _build_note_body, split_key)
        goal = rng.choice(NOTE_TEMPLATES[split_key]).format(title=title, body=body)
        return TaskSpec(
            app="notes",
            kind="create_note",
            goal=goal,
            params={"title": title, "body": body},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=False,
        )

    if app == "youtube":
        q = _sample_split_value(rng, _build_yt_query, split_key)
        like = rng.random() < 0.3
        tmpls = YT_LIKE_TEMPLATES[split_key] if like else YT_TEMPLATES[split_key]
        goal = rng.choice(tmpls).format(query=q)
        return TaskSpec(
            app="youtube",
            kind="search_play_youtube",
            goal=goal,
            params={"query": q, "like": like},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=False,
        )

    if app == "browser":
        target = _sample_split_value(rng, _build_browser_target, split_key)
        goal = rng.choice(BROWSER_TEMPLATES[split_key]).format(target=target)
        return TaskSpec(
            app="browser",
            kind="open_url",
            goal=goal,
            params={"target": target},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=False,
        )

    if app == "music":
        already_visible = already and initial_app == "music"
        if rng.random() < 0.65:
            ctrl = rng.choice(list(MUSIC_CTRL_TEMPLATES.keys()))
            goal = rng.choice(MUSIC_CTRL_TEMPLATES[ctrl][split_key])
            return TaskSpec(
                app="music",
                kind="music_control",
                goal=goal,
                params={"control": ctrl},
                initial_app=initial_app,
                initial_scroll=0,
                already_satisfied=(already_visible and ctrl in ("play", "pause", "shuffle", "repeat")),
            )
        pl = rng.choice(PLAYLISTS)
        goal = rng.choice(PLAYLIST_TEMPLATES[split_key]).format(pl=pl)
        return TaskSpec(
            app="music",
            kind="play_playlist",
            goal=goal,
            params={"playlist": pl},
            initial_app=initial_app,
            initial_scroll=0,
            already_satisfied=already_visible,
        )

    # contacts
    if rng.random() < 0.55:
        name = rng.choice(CONTACT_NAMES_POOL)
        phone = _build_phone(rng, split_key)
        goal = rng.choice(ADD_CONTACT_TEMPLATES[split_key]).format(name=name, phone=phone)
        return TaskSpec(
            app="contacts",
            kind="add_contact",
            goal=goal,
            params={"name": name, "phone": phone},
            initial_app=initial_app,
            initial_scroll=initial_scroll,
            already_satisfied=False,
        )
    contact = rng.choice(ALL_CONTACTS)
    goal = rng.choice(CALL_TEMPLATES[split_key]).format(contact=contact)
    return TaskSpec(
        app="contacts",
        kind="call_contact",
        goal=goal,
        params={"contact": contact},
        initial_app=initial_app,
        initial_scroll=initial_scroll,
        already_satisfied=False,
    )


def _rollout_episode(
    sim: PhoneSimulator,
    task: TaskSpec,
    max_steps: int = 8,
) -> list[dict[str, Any]]:
    sim.prepare_task(task)
    records: list[dict[str, Any]] = []
    for _ in range(max_steps):
        obs = sim.format_observation(task.goal)
        act = sim.oracle_action(task)
        act_text = format_action_tokens(act)
        records.append(
            {
                "app": task.app,
                "task_kind": task.kind,
                "action_kind": act.kind,
                "goal": task.goal,
                "obs": obs,
                "action": act_text,
            }
        )
        sim.step(act)
        if act.kind == "DONE":
            break
    return records


def _tokenize_record(tok: ByteBPETokenizer, rec: dict[str, Any], max_seq_len: int) -> tuple[list[int], int] | None:
    obs_ids = tok.encode(rec["obs"], add_bos=True, add_eos=False)
    act_ids = tok.encode(rec["action"], add_bos=False, add_eos=True)
    if not obs_ids or obs_ids[-1] != tok.act_id:
        return None
    full_ids = obs_ids + act_ids
    if len(full_ids) > max_seq_len:
        return None
    act_pos = len(obs_ids) - 1
    return full_ids, act_pos


def _write_split(
    path: Path,
    sim: PhoneSimulator,
    tok: ByteBPETokenizer,
    rng: random.Random,
    *,
    split: str,
    target_tokens: int,
    max_seq_len: int,
) -> dict[str, Any]:
    total_tokens = 0
    action_tokens = 0
    episodes = 0
    steps = 0
    dropped_overlong = 0
    app_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        while total_tokens < target_tokens:
            task = sample_task(rng, split=split)
            ep_records = _rollout_episode(sim, task)
            episodes += 1
            for rec in ep_records:
                tokenized = _tokenize_record(tok, rec, max_seq_len=max_seq_len)
                if tokenized is None:
                    dropped_overlong += 1
                    continue
                ids, act_pos = tokenized
                rec_out = {
                    "app": rec["app"],
                    "task_kind": rec["task_kind"],
                    "action_kind": rec["action_kind"],
                    "goal": rec["goal"],
                    "obs": rec["obs"],
                    "action": rec["action"],
                    "ids": ids,
                    "act_pos": act_pos,
                }
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                total_tokens += len(ids)
                action_tokens += len(ids) - (act_pos + 1)
                steps += 1
                app_counts[rec["app"]] += 1
                kind_counts[rec["action_kind"]] += 1

    return {
        "split": split,
        "total_tokens": total_tokens,
        "action_tokens": action_tokens,
        "episodes": episodes,
        "steps": steps,
        "dropped_overlong": dropped_overlong,
        "avg_tokens_per_step": round(total_tokens / max(1, steps), 2),
        "app_steps": dict(sorted(app_counts.items())),
        "action_kind_steps": dict(sorted(kind_counts.items())),
    }


def build_corpus(
    out_dir: str | Path,
    *,
    target_tokens: int = 1_000_000,
    val_tokens: int = 80_000,
    test_tokens: int = 80_000,
    vocab_size: int = 1152,
    max_seq_len: int = 256,
    seed: int = 42,
    warmup_episodes: int = 2500,
    n_test_tasks: int = 100,
) -> dict[str, Any]:
    """Generate digit-safe tokenizer + train/val/test JSONL splits + closed-loop test tasks."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sim = PhoneSimulator(seed=seed + 101, shuffle_ui=True)

    warmup_texts: list[str] = []
    for _ in range(warmup_episodes):
        task = sample_task(rng, split="train")
        for rec in _rollout_episode(sim, task):
            warmup_texts.append(rec["obs"] + " " + rec["action"])

    tok = ByteBPETokenizer()
    tok.train(warmup_texts, vocab_size=vocab_size, min_freq=2)
    tok.save(out / "tokenizer.json")

    train_stats = _write_split(
        out / "train.jsonl",
        PhoneSimulator(seed=seed + 202, shuffle_ui=True),
        tok,
        random.Random(seed + 1),
        split="train",
        target_tokens=target_tokens,
        max_seq_len=max_seq_len,
    )
    val_stats = _write_split(
        out / "val.jsonl",
        PhoneSimulator(seed=seed + 303, shuffle_ui=True),
        tok,
        random.Random(seed + 2),
        split="eval",
        target_tokens=val_tokens,
        max_seq_len=max_seq_len,
    )
    test_stats = _write_split(
        out / "test.jsonl",
        PhoneSimulator(seed=seed + 404, shuffle_ui=True),
        tok,
        random.Random(seed + 3),
        split="eval",
        target_tokens=test_tokens,
        max_seq_len=max_seq_len,
    )

    task_rng = random.Random(seed + 999)
    test_tasks: list[dict[str, Any]] = []
    per_app = max(1, n_test_tasks // len(APP_NAMES))
    for app in APP_NAMES:
        for _ in range(per_app):
            task = sample_task(task_rng, split="eval", forced_app=app)
            test_tasks.append(asdict(task))
    while len(test_tasks) < n_test_tasks:
        test_tasks.append(asdict(sample_task(task_rng, split="eval")))

    (out / "test_tasks.json").write_text(
        json.dumps(test_tasks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "vocab_size": tok.vocab_size,
        "target_tokens": target_tokens,
        "max_seq_len": max_seq_len,
        "seed": seed,
        "train": train_stats,
        "val": val_stats,
        "test": test_stats,
        "n_test_tasks": len(test_tasks),
    }
    (out / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stats


class ActionSFTDataset(Dataset):
    """In-memory tokenized dataset loaded from JSONL split."""

    def __init__(self, jsonl_path: str | Path, max_seq_len: int = 256) -> None:
        self.samples: list[tuple[list[int], int]] = []
        self.meta: list[dict[str, Any]] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ids = rec["ids"]
                act_pos = int(rec["act_pos"])
                if len(ids) > max_seq_len or act_pos >= len(ids) - 1:
                    continue
                self.samples.append((ids, act_pos))
                self.meta.append(
                    {
                        "app": rec["app"],
                        "task_kind": rec["task_kind"],
                        "action_kind": rec["action_kind"],
                        "obs": rec["obs"],
                        "action": rec["action"],
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


def collate_action_batch(
    batch: list[tuple[list[int], int]],
    *,
    pad_id: int = 0,
    loss_mode: str = "action_only",
    max_seq_len: int = 256,
    return_obs_targets: bool = False,
):
    """Collate variable-length (ids, act_pos) items into shifted (x, y) tensors.

    With x = padded[:, :-1] and y = padded[:, 1:]:
    - y[i, act_pos[i]] corresponds to x[i, act_pos[i]] == <ACT>, so it predicts
      the FIRST action token!
    - Setting y[i, :act_pos[i]] = -100 masks out observation tokens while keeping
      supervision on every action token through <EOS>.
    - When return_obs_targets=True (used for 'weighted' loss), returns (x, y_act, y_obs)
      where y_obs supervises only the observation prefix (:act_pos).
    """
    max_len = min(max_seq_len, max(len(ids) for ids, _ in batch))
    if max_len < 2:
        raise ValueError("Batch sequences must have length >= 2")

    bsz = len(batch)
    padded = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    act_positions: list[int] = []
    for i, (ids, act_pos) in enumerate(batch):
        trimmed = ids[:max_len]
        padded[i, : len(trimmed)] = torch.tensor(trimmed, dtype=torch.long)
        act_positions.append(act_pos)

    x = padded[:, :-1]
    y_full = padded[:, 1:].clone()
    y_full[y_full == pad_id] = -100

    if return_obs_targets:
        y_act = y_full.clone()
        y_obs = y_full.clone()
        for i, act_pos in enumerate(act_positions):
            cutoff = min(act_pos, y_full.shape[1])
            y_act[i, :cutoff] = -100
            y_obs[i, cutoff:] = -100
        return x, y_act, y_obs

    y = y_full
    if loss_mode == "action_only":
        for i, act_pos in enumerate(act_positions):
            cutoff = min(act_pos, y.shape[1])
            y[i, :cutoff] = -100
    elif loss_mode not in ("full", "weighted"):
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}")

    return x, y


def load_test_tasks(path: str | Path) -> list[TaskSpec]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TaskSpec(**item) for item in raw]


def default_model_config_for_tokenizer(tok: ByteBPETokenizer, *, dropout: float | None = None) -> ModelConfig:
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        act_id=tok.act_id,
    )
    if dropout is not None:
        cfg.dropout = dropout
    return cfg
