# phone-control-1m

[![CI](https://github.com/galaming9/phone-control-1m/actions/workflows/ci.yml/badge.svg)](https://github.com/galaming9/phone-control-1m/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galaming9/phone-control-1m/blob/main/notebooks/experiment_colab.ipynb)

Model Transformer decoder-only ringan (**1.000.576 parameter**, ~3.8 MB FP32) yang dilatih pada corpus **1.000.000 token** untuk mengontrol aplikasi HP menggunakan representasi **UI Tree ringkas** (berbasis indeks elemen) dan integrasi **Android ADB** (`uiautomator dump`).

## Kenapa Desain Ini Ringan untuk Eksperimen?

- **Model ~1.00M parameter**: `d_model=128`, `n_layers=4`, `n_heads=4`, `d_ff=384`, `vocab_size=1152`, `tie_embeddings=True` -> tepat **1.000.576 parameter unik**.
- **Corpus 1.00M token**: Episode multi-langkah bilingual (Bahasa Indonesia & Inggris) pada 10 aplikasi virtual stateful (`home`, `settings`, `whatsapp`, `clock`, `calculator`, `notes`, `youtube`, `browser`, `music`, `contacts`).
- **UI Tree ringkas (~60–140 token/langkah)**: Jauh lebih hemat dibanding memproses piksel gambar/screenshot, sehingga latensi CPU hanya hitungan milidetik per langkah.

## Arsitektur & Pipeline

| Komponen | Spesifikasi |
| --- | --- |
| Model | `PhoneControlGPT` — Decoder-Only Transformer (RoPE, RMSNorm, SwiGLU, PyTorch SDPA, KV-cache) |
| Parameter Unik | `1,000,576` (weight-tied embedding & `lm_head`) |
| Tokenizer | `ByteBPETokenizer` murni Python: 18 special token + 256 raw byte (zero `<UNK>`) + 878 BPE merges (`vocab=1152`) |
| Context Length | `max_seq_len = 256` |
| Objective | Action-only masked cross-entropy (loss dihitung dari token aksi pertama tepat setelah `<ACT>` hingga `<EOS>`) |
| Format Aksi | `<OPEN> app`, `<TAP> idx`, `<TYPE> idx text`, `<SCROLL> dir`, `<BACK>`, `<HOME>`, `<ENTER>`, `<WAIT>`, `<DONE>` |
| ADB Bridge | Parser `uiautomator` XML ke `UIElement`, default `--dry-run` aman, opsi `--execute` untuk HP Android asli |

Contoh observasi layar:

```text
<GOAL> nyalakan wifi
<APP> settings
<HIST> <OPEN> settings
<UI>
[0] toggle "Bluetooth" off
[1] toggle "Wi-Fi" off
[2] btn "Suara"
[3] btn "Tampilan"
[4] toggle "Mode Pesawat" off
<ACT>
```

Output model:

```text
<TAP> 1
```

## Struktur Repository

```text
phone-control-1m/
├── phone_control/
│   ├── config.py        # Hyperparameter & special tokens
│   ├── actions.py       # Action DSL & parser ketat
│   ├── tokenizer.py     # Pure-Python Byte-Level BPE (vocab 1152)
│   ├── model.py         # PhoneControlGPT (1,000,576 params) + KV-cache
│   ├── simulator.py     # Simulator stateful 10 aplikasi Android + oracle
│   ├── dataset.py       # Generator corpus 1M token (split train/eval disjoint)
│   ├── train.py         # Pipeline training CUDA (bf16) / CPU + checkpoint aman
│   ├── evaluate.py      # Evaluasi offline test + closed-loop 100 task
│   ├── adb_bridge.py    # Parser uiautomator XML -> adb shell input
│   └── agent.py         # CLI agent (sim, interactive REPL, adb)
├── scripts/
│   ├── run_experiment.py   # End-to-end: data -> train -> eval
│   └── export_quantized.py # Export & benchmark INT8 vs FP32
├── tests/                  # Unit & end-to-end pytest suite
├── notebooks/
│   └── experiment_colab.ipynb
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
python scripts/run_experiment.py --target-tokens 1000000 --epochs 3 --batch-size 16 --lr 0.003
python scripts/export_quantized.py --checkpoint checkpoints/phone_control_1m.pt
```

Di Windows PowerShell, jalankan `.\setup_venv.ps1` untuk membuat `.venv` otomatis, lalu `run_demo.bat` untuk REPL interaktif.

### 2. Google Colab / GitHub Codespaces / GitHub Actions

- **Google Colab**: Klik tombol **Open in Colab** di atas untuk menjalankan training di GPU gratis.
- **GitHub Codespaces**: Buka repo di Codespaces (`.devcontainer/devcontainer.json` sudah menyiapkan Python 3.11 + PyTorch CPU + pytest).
- **GitHub Actions**: Buka tab **Actions -> Train 1M-Token Model -> Run workflow** untuk training cloud dan mengunduh checkpoint + laporan hasil di **Artifacts**.

### 3. Uji Simulator & HP Android Asli (ADB)

```bash
# Simulator virtual
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode sim --goal "nyalakan wifi"
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode sim --goal "kirim pesan ke Budi: halo apa kabar"

# Interactive REPL
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode interactive

# Dry-run ADB tanpa HP tercolok (memakai SAMPLE_SETTINGS_XML)
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode adb --mock-xml --dry-run --goal "nyalakan wifi"

# Kontrol HP Android asli (USB/Wi-Fi debugging aktif)
python -m phone_control.agent --checkpoint checkpoints/phone_control_1m.pt --mode adb --goal "nyalakan wifi" --execute
```

> Catatan keamanan: mode `--mode adb` secara default berjalan dalam **dry-run** (hanya mencetak perintah `adb shell ...`). Tambahkan `--execute` hanya saat ingin benar-benar mengirim ketukan ke perangkat.

## Hasil Eksperimen

_Akan diperbarui setelah training 1M token selesai pada Google Colab NVIDIA A100-SXM4-40GB._

## Lisensi

[MIT](LICENSE)
