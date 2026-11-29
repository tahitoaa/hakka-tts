"""Conversion des audios pour l'entraînement : wav mono 16 bits 44,1 kHz,
silences de début et de fin coupés, volume normalisé.

À lancer après prepare_dataset.py, dont il lit data/metadata.csv :
    python scripts/convert_audio.py

Sorties (dans --out, défaut : data/) :
    wavs/<nom>.wav : audios convertis
    train.csv      : wavs/<nom>.wav|pinyin|phonemes|tons|durée
    audio_report.txt : avertissements (audio saturé, trop court, trop faible...)
"""
from __future__ import annotations

import argparse
import csv
import wave
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 44100
FRAME_S = 0.010      # fenêtre d'analyse du silence : 10 ms
SILENCE_DB = -40.0   # seuil de silence, relatif à la trame la plus forte
MARGIN_S = 0.10      # marge gardée avant et après la parole
PEAK = 10 ** (-1 / 20)  # normalisation de crête à -1 dBFS
MIN_DUR_S = 0.3


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Lit un wav PCM 16 bits, renvoie un signal mono en flottants [-1, 1]."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{w.getsampwidth() * 8} bits non géré (16 bits attendus)")
        sr, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    x = data.astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    data = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def trim_silence(x: np.ndarray, sr: int) -> np.ndarray:
    """Coupe le silence de début et de fin (énergie par trames de 10 ms)."""
    n = max(1, int(sr * FRAME_S))
    frames = len(x) // n
    if frames == 0:
        return x
    rms = np.sqrt(np.mean(x[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    voiced = np.flatnonzero(db > db.max() + SILENCE_DB)
    margin = int(sr * MARGIN_S)
    start = max(0, voiced[0] * n - margin)
    end = min(len(x), (voiced[-1] + 1) * n + margin)
    return x[start:end]


def resample(x: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return x
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def convert(src: Path, dst: Path) -> tuple[float, float, list[str]]:
    """Convertit un fichier ; renvoie (durée avant, durée après, avertissements)."""
    x, sr = read_wav(src)
    warnings = []
    if np.mean(np.abs(x) >= 0.999) > 1e-4:
        warnings.append("saturé")
    before = len(x) / sr
    x = resample(trim_silence(x, sr), sr)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak < 0.05:
        warnings.append(f"très faible (crête {20 * np.log10(peak + 1e-12):.0f} dBFS)")
    if peak > 0:
        x = x * (PEAK / peak)
    after = len(x) / TARGET_SR
    if after < MIN_DUR_S:
        warnings.append(f"trop court ({after:.2f} s)")
    write_wav(dst, x, TARGET_SR)
    return before, after, warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    wav_dir = args.out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with args.metadata.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="|"))

    out_rows, report, tot_before, tot_after = [], [], 0.0, 0.0
    for src, text, phones, tones, _ in rows:
        src_p = Path(src)
        rel = Path("wavs") / (src_p.stem + ".wav")
        try:
            before, after, warns = convert(src_p, args.out / rel)
        except (ValueError, wave.Error, EOFError, OSError) as e:
            report.append(f"ERREUR {src_p.name} ({text}) : {e}")
            continue
        tot_before += before
        tot_after += after
        if warns:
            report.append(f"{src_p.name} ({text}) : {', '.join(warns)}")
        out_rows.append([rel.as_posix(), text, phones, tones, f"{after:.2f}"])

    with (args.out / "train.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter="|").writerows(out_rows)
    summary = [
        f"Convertis : {len(out_rows)} / {len(rows)}",
        f"Durée : {tot_before / 60:.1f} min avant découpe, {tot_after / 60:.1f} min après",
        f"Avertissements : {len(report)}",
    ]
    (args.out / "audio_report.txt").write_text(
        "\n".join(summary + [""] + report) + "\n", encoding="utf-8"
    )
    print("\n".join(summary))


if __name__ == "__main__":
    main()
