"""Unit tests for ByteBPETokenizer."""

from phone_control.config import SPECIAL_TOKENS
from phone_control.tokenizer import ByteBPETokenizer


def test_vocab_size_and_special_tokens_preserved(tmp_path) -> None:
    texts = [
        '<GOAL> nyalakan wifi <APP> settings <UI> [0] toggle "Wi-Fi" off <ACT> <TAP> 0 <EOS>',
        '<GOAL> kirim pesan ke Budi: halo apa kabar <APP> whatsapp <ACT> <TYPE> 1 halo apa kabar <EOS>',
        '<GOAL> turn on bluetooth <APP> settings <UI> [1] toggle "Bluetooth" off <ACT> <TAP> 1 <EOS>',
    ] * 80
    tok = ByteBPETokenizer().train(texts, vocab_size=1152, min_freq=1)
    assert tok.vocab_size <= 1152
    assert tok.vocab_size > tok.base_vocab_size

    # Verify every special token encodes to its exact single ID
    for expected_id, sp in enumerate(SPECIAL_TOKENS):
        ids = tok.encode(sp)
        assert ids == [expected_id], f"{sp} encoded to {ids}, expected {[expected_id]}"

    # Round-trip UTF-8 Indonesian, English, numbers, symbols, and emoji with zero UNK
    samples = [
        '<BOS><GOAL> nyalakan wifi 🚀\n<APP> settings\n<UI>\n[0] toggle "Wi-Fi" off\n<ACT><TAP> 0<EOS>',
        "Halo dunia! 123+456=579 — café naïve 日本語 📱",
    ]
    for s in samples:
        ids = tok.encode(s)
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == s

    # Save/load parity
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    for s in samples:
        assert loaded.encode(s) == tok.encode(s)
        assert loaded.decode(loaded.encode(s)) == s

    # Digit-safe check: every digit 0..9 encodes to its single raw-byte token and never merges
    for d in "0123456789":
        assert loaded.encode(d) == [loaded.byte_offset + ord(d)]
    expr_ids = loaded.encode("96-4")
    assert expr_ids == [
        loaded.byte_offset + ord("9"),
        loaded.byte_offset + ord("6"),
        loaded.encode("-")[0],
        loaded.byte_offset + ord("4"),
    ]
