"""Bilingual 1,000,000-token phone-control corpus generator and PyTorch Dataset."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any

import torch
from torch.utils.data import Dataset

from .actions import format_action_tokens
from .config import APP_NAMES, ModelConfig
from .simulator import ALL_CONTACTS, ALL_SETTINGS, PLAYLISTS, PhoneSimulator, TaskSpec
from .tokenizer import ByteBPETokenizer

# --- Disjoint phrasing templates (train vs eval) ---

OPEN_APP_TEMPLATES = {
    "train": [
        "buka aplikasi {app}",
        "buka {app}",
        "jalankan {app}",
        "tolong buka {app}",
        "open {app}",
        "launch {app} app",
    ],
    "eval": [
        "silakan buka aplikasi {app}",
        "please open {app}",
        "masuk ke {app}",
    ],
}

TOGGLE_ON_TEMPLATES = {
    "train": [
        "nyalakan {label}",
        "aktifkan {label}",
        "hidupkan {label}",
        "turn on {label}",
        "enable {label}",
    ],
    "eval": [
        "tolong aktifkan {label}",
        "switch on {label}",
    ],
}

TOGGLE_OFF_TEMPLATES = {
    "train": [
        "matikan {label}",
        "nonaktifkan {label}",
        "turn off {label}",
        "disable {label}",
    ],
    "eval": [
        "tolong matikan {label}",
        "switch off {label}",
    ],
}

SOUND_TEMPLATES = {
    "vol_up": {
        "train": ["naikkan volume", "besarkan suara", "increase volume"],
        "eval": ["tolong naikkan volume suara", "turn volume up"],
    },
    "vol_down": {
        "train": ["turunkan volume", "kecilkan suara", "decrease volume"],
        "eval": ["tolong kecilkan volume suara", "turn volume down"],
    },
    "silent": {
        "train": ["aktifkan mode senyap", "bisukan hp", "enable silent mode"],
        "eval": ["nyalakan mode senyap sekarang", "turn on silent mode"],
    },
}

DISPLAY_TEMPLATES = {
    "bright_up": {
        "train": ["naikkan kecerahan layar", "terangkan layar", "increase brightness"],
        "eval": ["buat layar lebih terang", "turn brightness up"],
    },
    "bright_down": {
        "train": ["turunkan kecerahan layar", "redupkan layar", "decrease brightness"],
        "eval": ["buat layar lebih redup", "turn brightness down"],
    },
    "dark_mode": {
        "train": ["aktifkan tema gelap", "pakai dark mode", "enable dark mode"],
        "eval": ["nyalakan tampilan tema gelap", "switch to dark mode"],
    },
}

WA_TEMPLATES = {
    "train": [
        "kirim pesan ke {contact}: {msg}",
        "chat {contact} di whatsapp: {msg}",
        "kirim whatsapp ke {contact}: {msg}",
        "send message to {contact}: {msg}",
    ],
    "eval": [
        "tolong kirim pesan whatsapp ke {contact}: {msg}",
        "message {contact} on whatsapp: {msg}",
    ],
}

WA_MESSAGES = {
    "train": [
        "halo apa kabar",
        "oke siap",
        "sudah di jalan",
        "nanti malam telepon ya",
        "terima kasih banyak",
        "tunggu sebentar",
        "besok ketemu jam 8",
        "tolong cek email",
        "saya sudah sampai",
        "selamat pagi",
        "jangan lupa makan",
        "bisa bantu sebentar",
        "meeting mulai jam 10",
        "kirimi file laporan",
        "good morning",
        "on my way",
        "see you tomorrow",
        "call me later",
        "ok thanks",
        "please check chat",
        "sudah makan belum",
        "kita jadi jalan",
        "nanti aku kabari",
        "siap berangkat sekarang",
        "maaf agak telat",
        "tolong belikan kopi",
        "tugas sudah selesai",
        "cek grup kelas",
        "sampai jumpa besok",
        "selamat malam",
    ],
    "eval": [
        "halo selamat pagi",
        "nanti aku telepon",
        "sudah sampai rumah",
        "terima kasih ya",
        "besok mulai jam 10",
        "see you later",
        "please call me",
        "oke terima kasih",
    ],
}

ALARM_TEMPLATES = {
    "train": [
        "pasang alarm jam {time} {label}",
        "buat alarm {time} label {label}",
        "set alarm {time} {label}",
    ],
    "eval": [
        "atur alarm pukul {time} label {label}",
        "create alarm at {time} {label}",
    ],
}

ALARM_TIMES = {
    "train": ["04:30", "05:00", "05:30", "06:00", "06:15", "06:30", "07:00", "07:30", "08:00", "09:00", "13:00", "20:00", "21:30"],
    "eval": ["04:45", "05:15", "06:45", "07:15", "08:30", "22:00"],
}

ALARM_LABELS = {
    "train": ["Bangun", "Olahraga", "Kuliah", "Rapat", "Obat", "Belajar", "Kerja", "Sahur", "Istirahat"],
    "eval": ["Jogging", "Meeting", "Sholat", "Kelas"],
}

TIMER_TEMPLATES = {
    "train": [
        "pasang timer {minutes} menit",
        "mulai timer {minutes} menit",
        "set timer {minutes} minutes",
    ],
    "eval": [
        "atur timer selama {minutes} menit",
        "start {minutes} minute timer",
    ],
}

TIMER_MINUTES = {
    "train": ["3", "5", "10", "12", "15", "20", "25", "30", "45"],
    "eval": ["7", "18", "35", "60"],
}

CALC_TEMPLATES = {
    "train": [
        "hitung {expr}",
        "kalkulator {expr}",
        "calculate {expr}",
    ],
    "eval": [
        "tolong hitung {expr}",
        "compute {expr}",
    ],
}

NOTE_TEMPLATES = {
    "train": [
        "buat catatan {title}: {body}",
        "tulis catatan judul {title} isi {body}",
        "create note {title}: {body}",
    ],
    "eval": [
        "simpan catatan {title}: {body}",
        "add note {title}: {body}",
    ],
}

NOTE_TITLES = {
    "train": ["Belanja", "Tugas", "Ide", "Resep", "Jadwal", "Catatan", "List", "Rencana", "Buku"],
    "eval": ["Belajar", "Agenda", "Target", "Draft"],
}

NOTE_BODIES = {
    "train": [
        "beli susu roti",
        "kumpul besok pagi",
        "baca bab tiga",
        "minum air putih",
        "rapat jam 9",
        "bayar listrik bulan ini",
        "cuci motor sore",
        "siapkan slide presentasi",
        "buy milk eggs",
        "review pull request",
        "call mom tonight",
        "finish math homework",
    ],
    "eval": [
        "beli roti telur",
        "siapkan laporan pagi",
        "review math notes",
        "bayar air bulan ini",
    ],
}

YT_TEMPLATES = {
    "train": [
        "cari video {query} di youtube",
        "putar {query} di youtube",
        "search youtube {query}",
    ],
    "eval": [
        "buka youtube lalu putar {query}",
        "play {query} on youtube",
    ],
}

YT_LIKE_TEMPLATES = {
    "train": [
        "putar {query} di youtube dan sukai",
        "search {query} on youtube and like",
    ],
    "eval": [
        "tonton {query} di youtube lalu like",
    ],
}

YT_QUERIES = {
    "train": [
        "lofi study",
        "resep nasi goreng",
        "tutorial python",
        "musik akustik",
        "berita hari ini",
        "lagu santai",
        "coding rust",
        "review hp baru",
        "tips belajar",
        "workout rumah",
        "piano cover",
        "cerita malam",
    ],
    "eval": [
        "tutorial rust",
        "musik lofi",
        "resep mie goreng",
        "tips coding",
    ],
}

BROWSER_TEMPLATES = {
    "train": [
        "buka situs {target} di browser",
        "cari {target} di browser",
        "open {target} in browser",
    ],
    "eval": [
        "kunjungi {target} lewat browser",
        "browse {target}",
    ],
}

BROWSER_TARGETS = {
    "train": [
        "google.com",
        "github.com",
        "wikipedia.org",
        "youtube.com",
        "detik.com",
        "kompas.com",
        "openai.com",
        "cuaca jakarta",
        "berita teknologi",
        "kurs dolar",
        "pytorch docs",
        "resep soto",
    ],
    "eval": [
        "mozilla.org",
        "bbc.com",
        "cuaca bandung",
        "berita olahraga",
    ],
}

MUSIC_CTRL_TEMPLATES = {
    "play": {"train": ["putar musik", "lanjutkan lagu", "play music"], "eval": ["nyalakan musik sekarang", "resume music"]},
    "pause": {"train": ["jeda musik", "pause lagu", "pause music"], "eval": ["hentikan sementara musik", "stop music"]},
    "next": {"train": ["lagu berikutnya", "ganti lagu", "next song"], "eval": ["lompat ke track selanjutnya", "skip song"]},
    "prev": {"train": ["lagu sebelumnya", "previous song"], "eval": ["putar lagu sebelumnya", "go previous track"]},
    "shuffle": {"train": ["aktifkan acak musik", "shuffle playlist"], "eval": ["nyalakan mode acak lagu", "turn on shuffle"]},
    "repeat": {"train": ["ulangi lagu", "aktifkan repeat musik"], "eval": ["nyalakan mode ulangi lagu", "turn on repeat"]},
}

PLAYLIST_TEMPLATES = {
    "train": ["putar playlist {pl}", "mainkan playlist {pl}", "play playlist {pl}"],
    "eval": ["buka musik dan putar {pl}", "listen to {pl}"],
}

NEW_CONTACT_NAMES = {
    "train": ["Rama", "Nadia", "Tono", "Wulan", "Dina", "Yoga", "Sari", "Bagas", "Lia", "Reza"],
    "eval": ["Arif", "Citra", "Vina", "Dimas"],
}

NEW_CONTACT_PHONES = {
    "train": [
        "081234567890",
        "085712345678",
        "082198765432",
        "081345678901",
        "089611223344",
        "081987654321",
        "085644556677",
        "082233445566",
    ],
    "eval": ["081299887766", "085700112233", "081377665544"],
}

CALL_TEMPLATES = {
    "train": ["telepon {contact}", "hubungi {contact}", "call {contact}"],
    "eval": ["panggil {contact} di kontak", "dial {contact}"],
}


def sample_task(rng: random.Random, split: str = "train", *, forced_app: str | None = None) -> TaskSpec:
    """Sample a diverse TaskSpec for the requested split ('train' or 'eval')."""
    split_key = "train" if split == "train" else "eval"
    app = forced_app if forced_app is not None else rng.choice(APP_NAMES)
    other_apps = [a for a in APP_NAMES if a != app]

    # Randomize starting app to teach OPEN navigation from anywhere.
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
        if choice < 0.65:
            setting, label = rng.choice(ALL_SETTINGS)
            desired = rng.choice([True, False])
            tmpls = TOGGLE_ON_TEMPLATES[split_key] if desired else TOGGLE_OFF_TEMPLATES[split_key]
            goal = rng.choice(tmpls).format(label=label.lower())
            return TaskSpec(
                app="settings",
                kind="toggle_setting",
                goal=goal,
                params={"setting": setting, "value": desired},
                initial_app=initial_app,
                initial_scroll=initial_scroll,
                already_satisfied=already,
            )
        if choice < 0.82:
            sub = rng.choice(["vol_up", "vol_down", "silent"])
            goal = rng.choice(SOUND_TEMPLATES[sub][split_key])
            return TaskSpec(
                app="settings",
                kind="adjust_sound",
                goal=goal,
                params={"sub": sub, "value": True},
                initial_app=initial_app,
                initial_scroll=initial_scroll,
                already_satisfied=(already and sub == "silent"),
            )
        sub = rng.choice(["bright_up", "bright_down", "dark_mode"])
        goal = rng.choice(DISPLAY_TEMPLATES[sub][split_key])
        return TaskSpec(
            app="settings",
            kind="adjust_display",
            goal=goal,
            params={"sub": sub, "value": True},
            initial_app=initial_app,
            initial_scroll=initial_scroll,
            already_satisfied=(already and sub == "dark_mode"),
        )

    if app == "whatsapp":
        contact = rng.choice(ALL_CONTACTS)
        msg = rng.choice(WA_MESSAGES[split_key])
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
            tm = rng.choice(ALARM_TIMES[split_key])
            lb = rng.choice(ALARM_LABELS[split_key])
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
        mins = rng.choice(TIMER_MINUTES[split_key])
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
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a = rng.randint(2, 35)
            b = rng.randint(2, 19)
        else:
            a = rng.randint(10, 250)
            b = rng.randint(2, 99)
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
        title = rng.choice(NOTE_TITLES[split_key])
        body = rng.choice(NOTE_BODIES[split_key])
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
        q = rng.choice(YT_QUERIES[split_key])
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
        target = rng.choice(BROWSER_TARGETS[split_key])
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
                already_satisfied=(already and ctrl in ("play", "pause", "shuffle", "repeat")),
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
            already_satisfied=already,
        )

    # contacts
    if rng.random() < 0.55:
        name = rng.choice(NEW_CONTACT_NAMES[split_key])
        phone = rng.choice(NEW_CONTACT_PHONES[split_key])
        goal = rng.choice(
            [
                f"tambah kontak {name} {phone}",
                f"simpan kontak {name} nomor {phone}",
                f"add contact {name} {phone}",
            ]
            if split_key == "train"
            else [
                f"buat kontak baru {name} {phone}",
                f"save contact {name} {phone}",
            ]
        )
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
    # Ensure <ACT> sits at obs_ids[-1]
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
    """Generate tokenizer + train/val/test JSONL splits + closed-loop test tasks."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sim = PhoneSimulator(seed=seed + 101, shuffle_ui=True)

    # 1. Warm-up episodes to train ByteBPETokenizer
    warmup_texts: list[str] = []
    for _ in range(warmup_episodes):
        task = sample_task(rng, split="train")
        for rec in _rollout_episode(sim, task):
            warmup_texts.append(rec["obs"] + " " + rec["action"])

    tok = ByteBPETokenizer()
    tok.train(warmup_texts, vocab_size=vocab_size, min_freq=2)
    tok.save(out / "tokenizer.json")

    # 2. Stream exact splits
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

    # 3. Balanced held-out closed-loop tasks (10 per app for n_test_tasks=100)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate variable-length (ids, act_pos) items into shifted (x, y) tensors.

    With x = padded[:, :-1] and y = padded[:, 1:]:
    - y[i, act_pos[i]] corresponds to x[i, act_pos[i]] == <ACT>, so it predicts
      the FIRST action token!
    - Setting y[i, :act_pos[i]] = -100 masks out observation tokens while keeping
      supervision on every action token through <EOS>.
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
    y = padded[:, 1:].clone()
    y[y == pad_id] = -100

    if loss_mode == "action_only":
        for i, act_pos in enumerate(act_positions):
            cutoff = min(act_pos, y.shape[1])
            y[i, :cutoff] = -100
    elif loss_mode != "full":
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}")

    return x, y


def load_test_tasks(path: str | Path) -> list[TaskSpec]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TaskSpec(**item) for item in raw]


def default_model_config_for_tokenizer(tok: ByteBPETokenizer) -> ModelConfig:
    return ModelConfig(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        act_id=tok.act_id,
    )
