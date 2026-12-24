"""Synthèse : pinyin hakka -> wav, avec un modèle affiné.

Usage (MeloTTS modifié par patch_melo.py) :
    python infer.py --config logs/hakka/config.json --ckpt logs/hakka/G_5000.pth \\
        --melo-dir /content/MeloTTS/melo --text "ngai² hok⁶" --out essai.wav
Sans --ckpt, prend le G_<étape>.pth le plus avancé du dossier de la config,
ou G_hakka.pth (modèle téléchargé à l'étape 7 du notebook).

En bibliothèque (démo web, space/app.py) :
    tts = HakkaTTS(config, ckpt, melo_dir)
    rate, audio = tts("ngai² hok⁶")   # audio : np.float32 dans [-1, 1]
"""
from __future__ import annotations

import argparse
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch


def find_checkpoint(folder: Path) -> Path:
    """G_<étape>.pth le plus avancé, sinon G_hakka.pth (modèle téléchargé, étape 7)."""
    steps = {int(m.group(1)): p for p in folder.glob("G_*.pth")
             if (m := re.fullmatch(r"G_(\d+)\.pth", p.name))}
    if steps:
        return steps[max(steps)]
    if (folder / "G_hakka.pth").exists():
        return folder / "G_hakka.pth"
    sys.exit(f"Aucun G_*.pth dans {folder} : préciser --ckpt")


class HakkaTTS:
    """Modèle chargé une fois, appelé pour chaque phrase."""

    def __init__(self, config: Path, ckpt: Path | None = None, melo_dir: Path | None = None,
                 device: str | None = None):
        melo_dir = Path(melo_dir or Path.cwd()).resolve()
        for p in (str(melo_dir.parent), str(melo_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import utils  # noqa: E402  (modules de MeloTTS)
        from models import SynthesizerTrn  # noqa: E402

        self._utils = utils
        self.hps = utils.get_hparams_from_file(str(config))
        self.ckpt = Path(ckpt) if ckpt else find_checkpoint(Path(config).parent)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        hps = self.hps
        self.model = SynthesizerTrn(
            len(hps.symbols),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            num_tones=hps.num_tones,
            num_languages=hps.num_languages,
            **hps.model,
        ).to(self.device).eval()
        state = torch.load(self.ckpt, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"], strict=True)
        self.symbol_to_id = {s: i for i, s in enumerate(hps.symbols)}
        self.sampling_rate = hps.data.sampling_rate

    @torch.no_grad()
    def __call__(self, text: str, speed: float = 1.0, noise_scale: float = 0.6,
                 noise_scale_w: float = 0.8, sdp_ratio: float = 0.2) -> tuple[int, np.ndarray]:
        bert, ja_bert, phones, tones, lang_ids = self._utils.get_text_for_tts_infer(
            text, "HAK", self.hps, self.device, self.symbol_to_id
        )
        d = self.device
        audio = self.model.infer(
            phones.to(d).unsqueeze(0),
            torch.LongTensor([phones.size(0)]).to(d),
            torch.LongTensor([0]).to(d),
            tones.to(d).unsqueeze(0),
            lang_ids.to(d).unsqueeze(0),
            bert.to(d).unsqueeze(0),
            ja_bert.to(d).unsqueeze(0),
            sdp_ratio=sdp_ratio, noise_scale=noise_scale, noise_scale_w=noise_scale_w,
            length_scale=1.0 / speed,
        )[0][0, 0].cpu().float().numpy()
        return self.sampling_rate, np.clip(audio, -1, 1)


def write_wav(path: Path, rate: int, audio: np.ndarray) -> None:
    data = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", type=Path, default=Path("hakka.wav"))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--melo-dir", type=Path, default=Path.cwd())
    args = ap.parse_args()

    tts = HakkaTTS(args.config, args.ckpt, args.melo_dir)
    rate, audio = tts(args.text, speed=args.speed)
    write_wav(args.out, rate, audio)
    print(f"{args.out} ({len(audio) / rate:.2f} s, modèle {tts.ckpt.name})")


if __name__ == "__main__":
    main()
