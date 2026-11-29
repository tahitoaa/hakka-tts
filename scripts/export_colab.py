"""Archive à déposer sur Google Drive pour le notebook Colab.

À lancer après convert_audio.py :
    python scripts/export_colab.py      # -> data/hakka_colab.zip

Contenu : wavs/*.wav et train.csv (chemins relatifs à l'archive).
"""
from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/hakka_colab.zip"))
    args = ap.parse_args()

    train = args.data / "train.csv"
    with train.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="|"))
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        z.write(train, "train.csv")
        for row in rows:
            z.write(args.data / row[0], row[0])
    size = args.out.stat().st_size / 1e6
    print(f"{args.out} : {len(rows)} audios, {size:.0f} Mo")


if __name__ == "__main__":
    main()
