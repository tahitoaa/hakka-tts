import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from convert_audio import TARGET_SR, convert, read_wav, trim_silence, write_wav  # noqa: E402

SR = 48000


def _signal() -> np.ndarray:
    """0,5 s de silence, 1 s de sinus à 220 Hz, 0,5 s de silence."""
    t = np.arange(SR) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    silence = np.zeros(SR // 2, dtype=np.float32)
    return np.concatenate([silence, tone, silence])


def test_trim_garde_la_parole_et_la_marge():
    y = trim_silence(_signal(), SR)
    assert abs(len(y) / SR - 1.2) < 0.02  # 1 s de son + 2 x 0,1 s de marge


def test_convert(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst.wav"  # source sans extension
    write_wav(src, _signal(), SR)
    before, after, warns = convert(src, dst)
    x, sr = read_wav(dst)
    assert sr == TARGET_SR
    assert abs(before - 2.0) < 1e-3 and abs(after - 1.2) < 0.02
    assert abs(np.max(np.abs(x)) - 10 ** (-1 / 20)) < 0.01
    assert warns == []
