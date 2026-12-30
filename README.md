# phone-control-1m

[![CI](https://github.com/galaming9/phone-control-1m/actions/workflows/ci.yml/badge.svg)](https://github.com/galaming9/phone-control-1m/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galaming9/phone-control-1m/blob/main/notebooks/experiment_colab.ipynb)

Model Transformer decoder-only ringan (**1.003.136 parameter**, `4.42 MB` FP32 / `1.59 MB` INT8) yang dilatih pada corpus **1.000.116 token** untuk mengontrol 10 aplikasi HP menggunakan representasi **UI Tree ringkas** berbasis indeks + **micro-CoT label grounding** (`"label" => idx`) dan bridge **Android ADB** (`uiautomator dump`).

## Kenapa Desain Ini Ringan untuk Eksperimen?

- **Model ~1.00M parameter**: `d_model=128`, `n_layers=6`, `n_heads=4`, `d_ff=200`, `vocab_size=1152`, `tie_embeddings=True` → tepat **1.003.136 parameter unik**.
- **Corpus 1.00M token**: `1.000.116` token training (`11.755` langkah, rata-rata `85.08` token/langkah) bilingual (Bahasa Indonesia & Inggris) pada 10 aplikasi virtual stateful (`home`, `settings`, `whatsapp`, `clock`, `calculator`, `notes`, `youtube`, `browser`, `music`, `contacts`) dengan generator prosedural & split train/eval disjoint berbasis CRC32 hash.
- **UI Tree ringkas + Micro-CoT Label Grounding**: Elemen layar ditulis dengan indeks di kanan langsung bersebelahan dengan label (`toggle "Wi-Fi" => 1 (off)`), lalu model mengeluarkan `<TAP> "Wi-Fi" => 1` / `<TYPE> "Ketik pesan" => 1 halo`. Desain ini mengubah pencarian indeks teracak dari *2-hop latent pointer* menjadi *1-hop induction copy*.
- **Cepat di CPU maupun GPU**: Training 16+8 epoch selesai dalam ~5.5 menit di NVIDIA A100-40GB (`60k–72k tok/s`). Inferensi FP32 lokal di **Intel N100 CPU** hanya **44.90 ms/langkah** (`min 28.74 ms`).

## Arsitektur & Pipeline

| Komponen | Spesifikasi |
| --- | --- |
| Model | `PhoneControlGPT` — 6-layer Decoder-Only Transformer (RoPE, RMSNorm, SwiGLU, PyTorch SDPA, KV-cache) |
| Parameter Unik | `1,003,136` (weight-tied embedding & `lm_head`: `147,456` emb + `855,680` non-emb) |
| Tokenizer | `ByteBPETokenizer` murni Python: 18 special token + 256 raw byte (zero `<UNK>`) + digit `0..9` anti-merge + BPE merges (`vocab=1152`) |
| Context Length | `max_seq_len = 256` |
| Training 2-Stage | Stage 1: weighted SFT (`act_loss + 0.10 * obs_loss`, 16 ep, `lr=3e-3`) → Stage 2: `action_only` polish (8 ep, `lr=6e-4`) |
| Format Aksi | `<OPEN> app`, `<TAP> "label" => idx`, `<TYPE> "label" => idx text`, `<SCROLL> dir`, `<BACK>`, `<HOME>`, `<ENTER>`, `<WAIT>`, `<DONE>` |
| ADB Bridge | Parser `uiautomator` XML ke `UIElement`, default `--dry-run` aman, opsi `--execute` untuk HP Android asli |

Contoh observasi layar & output model:

```text
<GOAL> nyalakan wifi
<APP> settings
<HIST> <OPEN> settings
<UI>
toggle "Bluetooth" => 0 (off)
toggle "Wi-Fi" => 1 (off)
btn "Suara" => 2
btn "Tampilan" => 3
toggle "Mode Pesawat" => 4 (off)
<ACT>
```

Output model:

```text
<TAP> "Wi-Fi" => 1
```

## Hasil Eksperimen (Google Colab NVIDIA A100-SXM4-40GB)

Semua eksperimen diukur pada split evaluasi held-out (`test.jsonl`: ~950–997 langkah, `test_tasks.json`: 100 task multi-langkah acak, 10 task/aplikasi, UI di-shuffle).

### Progresi Iterasi Desain (Ablasi)

| Versi | Perubahan Utama | Params | Offline Exact | Verb | Type Text | Closed-Loop Strict (raw idx) | Closed-Loop Grounded (label-resolved) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1 (1 ep)** | 4L, `[idx]` kiri, `action_only`, BPE biasa | 1,000,576 | 39.14% | 86.34% | 0.00% | 4.0% | — |
| **v1 (3 ep)** | Sama seperti v1, 3 epoch (overfit: `val_loss=2.11`) | 1,000,576 | 51.99% | 87.46% | 0.53% | 8.0% | — |
| **v2 (8 ep)** | 6L, `=> idx` kanan, digit-safe BPE, `obs_w=0.15`, data prosedural | 1,003,136 | 84.85% | 99.40% | 63.59% | 47.0% | — |
| **v2 (12 ep)** | Sama seperti v2, 12 epoch (`val_loss=0.140`) | 1,003,136 | 89.47% | 99.40% | 87.38% | 58.0% | — |
| **v3 Stage 1 (16 ep)** | Micro-CoT `"label" => idx`, Markov fix, `dropout=0.0`, `obs_w=0.10` | 1,003,136 | **93.36%** | **99.68%** | 83.59% | 68.0% | 81.0% |
| **v3 Stage 2 (selected)** | + Polish `action_only` (`lr=6e-4`, 8 ep, best ep 6) | 1,003,136 | 93.05% | 99.26% | 82.56% | **71.0%** | **82.0%** |

> Catatan: `Closed-Loop Grounded` menggunakan `resolve_action_index` yang hanya mencocokkan indeks bila nama label yang diprediksi model cocok **unik** pada daftar `UIElement` layar saat ini (label duplikat/ambigu tidak disentuh). Pada diagnostik Stage 1, dari ~430 langkah evaluasi, model hanya **1 kali** salah memilih label UI (`99.7%` semantic grounding).

### Performa per Aplikasi (v3 Stage 2, 100 Held-Out Tasks)

| Aplikasi | Offline Exact (%) | Closed-Loop Strict (%) | Closed-Loop Grounded (%) |
| --- | ---: | ---: | ---: |
| `home` | 89.47% | 100.0% | **100.0%** |
| `youtube` | 100.00% | 100.0% | **100.0%** |
| `settings` | 91.40% | 50.0% | **90.0%** |
| `music` | 69.49% | 20.0% | **90.0%** |
| `browser` | 98.70% | 90.0% | **90.0%** |
| `notes` | 99.37% | 90.0% | **90.0%** |
| `calculator` | 87.06% | 80.0% | **80.0%** |
| `whatsapp` | 93.43% | 80.0% | **80.0%** |
| `clock` | 96.23% | 70.0% | **70.0%** |
| `contacts` | 84.62% | 30.0% | **30.0%** |
| **Total / Rata-rata** | **93.05%** (`invalid=0`) | **71.0%** (`71/100`) | **82.0%** (`82/100`) |

### Kuantisasi Dinamis INT8 & Latensi

| Format | Ukuran File | Pengurangan | Agreement vs FP32 (80 sampel) | Exact Match (80 sampel) | Latensi CPU (Colab Xeon) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP32** | `4.419 MB` | — | 100.0% | 95.0% | `21.37 ms/step` |
| **Dynamic INT8** (`torch.ao`) | `1.588 MB` | **-64.07%** | **100.0%** | **95.0%** | `32.85 ms/step` |

- **Latensi FP32 lokal (Windows, Intel N100 4-core CPU)**: rata-rata **`44.90 ms/step`** (`min 28.74 ms`, `max 94.27 ms`).
- Pada matriks kecil `d_model=128`, Dynamic INT8 memangkas ukuran **64%** tanpa penurunan akurasi, namun overhead kuantisasi runtime membuatnya sedikit lebih lambat dari FP32 pada CPU x86.

## Keterbatasan Jujur

1. **Penyalinan angka acak panjang (`contacts`, `calculator`, `clock`)**: Pada model 1.00M parameter (`head_dim=32`), menyalin 10–12 digit nomor HP acak tanpa kesalahan terkadang meleset 1 digit (mis. `45+27` → `4+27`, `22:50` → `22:20`).
2. **Domain shift `uiautomator` XML nyata**: Uji `--mock-xml` (`SAMPLE_SETTINGS_XML` memiliki node ekstra `info "Setelan"` & `input "Cari setelan"`) menunjukkan model perlu fine-tuning singkat (`--init-from`) pada dump XML perangkat asli agar stabil di layar Android sesungguhnya.

## Struktur Repository

```text
phone-control-1m/
├── phone_control/
│   ├── config.py        # Hyperparameter (1,003,136 params) & special tokens
│   ├── actions.py       # Action DSL, parser grounded/compact, & label resolver
│   ├── tokenizer.py     # Pure-Python digit-safe ByteBPE (vocab 1152)
│   ├── model.py         # PhoneControlGPT (6L RoPE+RMSNorm+SwiGLU+SDPA+KV-cache)
│   ├── simulator.py     # Simulator stateful 10 aplikasi Android + oracle
│   ├── dataset.py       # Generator corpus 1M token prosedural (CRC32 split)
│   ├── train.py         # Training 2-stage (weighted -> action_only) + --init-from
│   ├── evaluate.py      # Evaluasi offline + closed-loop strict & grounded
│   ├── adb_bridge.py    # Parser uiautomator XML -> adb shell input
│   └── agent.py         # CLI agent (sim, interactive REPL, adb)
├── scripts/
│   ├── run_experiment.py   # End-to-end: data -> stage1 -> stage2 polish -> eval
│   └── export_quantized.py # Export & benchmark INT8 vs FP32
├── tests/                  # 13 unit & end-to-end pytest tests
├── notebooks/
│   └── experiment_colab.ipynb
├── pyproject.toml
├── .devcontainer/devcontainer.json
└── .github/workflows/
    ├── ci.yml
    └── train.yml
```

## Cara Menjalankan

### 1. Lokal (Windows / Linux)

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install pytest
pytest -v
python scripts/run_experiment.py --target-tokens 1000000 --epochs 16 --polish-epochs 8 --batch-size 32 --lr 0.003
python scripts/export_quantized.py --checkpoint checkpoints/phone_control_1m.pt
```

Di Windows PowerShell, jalankan `.\setup_venv.ps1` untuk membuat `.venv`, lalu `run_demo.bat` untuk REPL interaktif.

### 2. Google Colab / GitHub Codespaces / GitHub Actions

- **Google Colab**: Klik badge **Open in Colab** di atas untuk menjalankan pipeline penuh di GPU gratis.
- **GitHub Codespaces**: Buka repo di Codespaces (`.devcontainer/devcontainer.json` sudah menyiapkan Python 3.11 + PyTorch CPU + pytest).
- **GitHub Actions**: Buka tab **Actions → Train 1M-Token Model → Run workflow** untuk training cloud dan mengunduh checkpoint + report di **Artifacts**.

### 3. Uji Simulator & HP Android Asli (ADB)

```bash
# Simulator virtual
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode sim --goal "nyalakan wifi"
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode sim --goal "kirim pesan ke Budi: halo pagi"

# Interactive REPL
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode interactive

# Dry-run ADB tanpa HP tercolok (memakai SAMPLE_SETTINGS_XML)
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode adb --mock-xml --dry-run --goal "nyalakan wifi"

# Kontrol HP Android asli (USB/Wi-Fi debugging aktif)
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode adb --goal "nyalakan wifi" --execute
```

> Mode `--mode adb` default berjalan dalam **dry-run** (hanya mencetak perintah `adb shell ...`). Tambahkan `--execute` hanya saat ingin mengirim aksi nyata ke perangkat.

## Lisensi

[MIT](LICENSE)
