"""Unit tests for the token_siap Python package (self-contained, no external model needed)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from token_siap import Tokenizer, __version__


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@pytest.fixture()
def mini_model(tmp_path: Path) -> tuple[Path, Path]:
    b2u = _gpt2_bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    # Add a few multi-byte merges for "Hello" and " world"
    next_id = 256
    merges = [
        ("H", "e"),
        ("l", "l"),
        ("ll", "o"),
        ("He", "llo"),
        (b2u[ord(" ")], "w"),
    ]
    for a, b in merges:
        vocab[a + b] = next_id
        next_id += 1

    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    merges_lines = ["#version: 0.2"] + [f"{a} {b}" for a, b in merges]
    merges_path.write_text("\n".join(merges_lines) + "\n", encoding="utf-8")
    return vocab_path, merges_path


def test_version_and_backend() -> None:
    assert __version__ == "0.1.1"
    with Tokenizer() as tok:
        assert isinstance(tok.simd_backend, str)
        assert tok.simd_backend != ""
        assert tok.vocab_size == 0


def test_missing_files_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Tokenizer(tmp_path / "missing_vocab.json", tmp_path / "missing_merges.txt")


def test_partial_paths_raise(mini_model: tuple[Path, Path]) -> None:
    vocab_path, _ = mini_model
    with pytest.raises(ValueError):
        Tokenizer(vocab_path, None)


def test_roundtrip_multilingual(mini_model: tuple[Path, Path]) -> None:
    vocab_path, merges_path = mini_model
    samples = [
        "",
        "Hello, world! This is a test.",
        "I don't like it. She's happy. We'll see.",
        "42 + 100 = 142. Price: $9.99 (15% off)",
        "line1\n\nline2\n  indented\n\t tabbed",
        "你好，世界！这是一个测试。",
        "हिन्दी पिए ₹ 1,234.50",
        "Hello 你好 Bonjour こんにちは 안녕하세요",
    ]
    with Tokenizer(vocab_path, merges_path) as tok:
        assert tok.vocab_size == 261
        for text in samples:
            ids = tok.encode(text)
            assert isinstance(ids, list)
            if text == "":
                assert ids == []
            else:
                assert len(ids) > 0
                assert all(isinstance(i, int) for i in ids)
            assert tok.decode(ids) == text
            assert tok.decode_bytes(ids) == text.encode("utf-8")


def test_merges_reduce_length(mini_model: tuple[Path, Path]) -> None:
    vocab_path, merges_path = mini_model
    with Tokenizer(vocab_path, merges_path) as tok:
        ids = tok.encode("Hello")
        # "Hello" merges completely into a single token (id 259).
        assert ids == [259]
        assert tok.decode(ids) == "Hello"


def test_special_tokens(mini_model: tuple[Path, Path]) -> None:
    vocab_path, merges_path = mini_model
    with Tokenizer(vocab_path, merges_path) as tok:
        assert tok.special_token_id("<|im_start|>") == 151644
        assert tok.special_token_id("<|endoftext|>") == 151643
        assert tok.special_token_id("<|nonexistent|>") == -1

        tok.add_special_token("<|custom|>", 151700)
        assert tok.special_token_id("<|custom|>") == 151700

        text = "<|im_start|>Hello<|custom|><|im_end|>"
        ids = tok.encode(text)
        assert ids == [151644, 259, 151700, 151645]
        assert tok.decode(ids) == text


def test_closed_tokenizer_errors(mini_model: tuple[Path, Path]) -> None:
    vocab_path, merges_path = mini_model
    tok = Tokenizer(vocab_path, merges_path)
    tok.close()
    with pytest.raises(RuntimeError):
        tok.encode("Hello")


def test_concurrent_encode_decode(mini_model: tuple[Path, Path]) -> None:
    vocab_path, merges_path = mini_model
    sample = "Hello, world! 你好 हिन्दी 12345 " * 200
    errors: list[BaseException] = []

    with Tokenizer(vocab_path, merges_path) as tok:
        ref_ids = tok.encode(sample)

        def worker() -> None:
            try:
                for _ in range(10):
                    ids = tok.encode(sample)
                    assert ids == ref_ids
                    assert tok.decode(ids) == sample
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert errors == []
