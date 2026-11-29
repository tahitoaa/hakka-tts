"""Inventaire du corpus, contrôle des étiquettes et rapport de couverture.

Usage :
    # Étiquettes dans un CSV (colonnes : fichier, pinyin)
    python scripts/prepare_dataset.py --audio-dir /chemin/corpus --labels labels.csv

    # Étiquette = nom du fichier (ex. "ngai2_hok6.wav")
    python scripts/prepare_dataset.py --audio-dir /chemin/corpus

    # Export de l'application e_reo (wordCorpus.json, expressionCorpus.json et
    # audios nommés par leur UUID, sans extension)
    python scripts/prepare_dataset.py --ereo-dir ~/ws/hakka/e_reo_json/01_11_2026

Sorties dans --out (défaut : data/) :
    metadata.csv : fichier|pinyin|phonemes|tons|durée
    errors.csv   : fichiers dont l'étiquette n'a pas pu être analysée
    excluded.csv : entrées écartées par config/corpus_overrides.yaml
    coverage.txt : syllabes, initiales, finales et tons couverts ou absents
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import wave
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml  # noqa: E402
from hakka_g2p import G2PError, HakkaG2P  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}


EREO_CORPORA = ("wordCorpus.json", "expressionCorpus.json")
DEFAULT_OVERRIDES = Path(__file__).resolve().parent.parent / "config" / "corpus_overrides.yaml"


def duration(path: Path) -> float | None:
    """Durée d'un wav (les audios e_reo sont des wav sans extension)."""
    if path.suffix.lower() not in ("", ".wav"):
        return None  # autres formats : durée calculée après conversion en wav
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError, OSError):
        return None


def load_ereo(
    export_dir: Path, overrides: Path | None = DEFAULT_OVERRIDES
) -> tuple[list[Path], dict[str, str], list[tuple[Path, str, str]]]:
    """Fichiers et étiquettes d'un export e_reo.

    Chaque entrée de wordCorpus.json / expressionCorpus.json a un champ
    `audio` (UUID = nom du fichier) et `translations.target` (ex.
    "a¹kiu¹ 阿舅"), que HakkaG2P sait lire directement.

    `overrides` (config/corpus_overrides.yaml) corrige des étiquettes et
    écarte des entrées ; les entrées écartées sont renvoyées à part.
    """
    ov = yaml.safe_load(overrides.read_text(encoding="utf-8")) if overrides else {}
    corrections = (ov or {}).get("corrections") or {}
    exclude = (ov or {}).get("exclude") or {}
    files, labels, excluded = [], {}, []
    for name in EREO_CORPORA:
        corpus = json.loads((export_dir / name).read_text(encoding="utf-8"))
        for entry in corpus.values():
            audio = entry.get("audio")
            target = (entry.get("translations") or {}).get("target", "")
            if not audio:
                continue
            f = export_dir / audio
            if audio in exclude:
                excluded.append((f, target, exclude[audio]))
                continue
            files.append(f)
            labels[f.name] = corrections.get(audio, target)
    return files, labels, excluded


def load_labels(labels: Path | None, audio_files: list[Path]) -> dict[str, str]:
    if labels is None:
        return {f.name: f.stem.replace("_", " ") for f in audio_files}
    with labels.open(encoding="utf-8-sig", newline="") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        rows = list(csv.reader(fh, dialect))
    if rows and not any(r[0].lower().endswith(tuple(AUDIO_EXT)) for r in rows[:1]):
        rows = rows[1:]  # en-tête
    return {Path(r[0]).name: r[1] for r in rows if len(r) >= 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio-dir", type=Path)
    src.add_argument("--ereo-dir", type=Path, help="dossier d'un export e_reo")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    g2p = HakkaG2P()
    excluded = []
    if args.ereo_dir:
        files, labels, excluded = load_ereo(args.ereo_dir)
    else:
        files = sorted(p for p in args.audio_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT)
        labels = load_labels(args.labels, files)
    args.out.mkdir(parents=True, exist_ok=True)

    syl_c, ini_c, fin_c, tone_c = Counter(), Counter(), Counter(), Counter()
    ok, errors, total_dur = [], [], 0.0
    for f in files:
        text = labels.get(f.name)
        if text is None:
            errors.append((f, "", "pas d'étiquette"))
            continue
        if not f.is_file():
            errors.append((f, text, "fichier audio absent"))
            continue
        try:
            sylls = g2p.syllables(text)
            phones, tones = g2p.tokens(text)
        except G2PError as e:
            errors.append((f, text, str(e)))
            continue
        d = duration(f)
        total_dur += d or 0
        for s in sylls:
            syl_c[f"{s.initial}{s.final}{s.tone}"] += 1
            ini_c[s.initial or "∅"] += 1
            fin_c[s.final] += 1
            tone_c[s.tone] += 1
        ok.append((f, text, " ".join(phones), " ".join(map(str, tones)), d))

    with (args.out / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="|")
        for f, text, ph, tn, d in ok:
            w.writerow([f, text, ph, tn, f"{d:.2f}" if d else ""])
    with (args.out / "errors.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter="|").writerows(errors)
    with (args.out / "excluded.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter="|").writerows(excluded)

    missing_ini = sorted(set(g2p.initials) - set(ini_c))
    missing_fin = sorted(set(g2p.finals) - set(fin_c))
    report = [
        f"Fichiers audio : {len(files)}  |  analysés : {len(ok)}  |  erreurs : {len(errors)}"
        f"  |  écartés : {len(excluded)}",
        f"Durée totale (wav) : {total_dur / 60:.1f} min",
        f"Syllabes distinctes (avec ton) : {len(syl_c)}",
        "",
        "Tons : " + ", ".join(f"{t}={n}" for t, n in sorted(tone_c.items())),
        "Initiales absentes : " + (", ".join(missing_ini) or "aucune"),
        "Finales absentes : " + (", ".join(missing_fin) or "aucune"),
        "",
        "Syllabes les plus fréquentes :",
        *(f"  {s}: {n}" for s, n in syl_c.most_common(30)),
    ]
    (args.out / "coverage.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:7]))
    if errors:
        print(f"\nVoir {args.out / 'errors.csv'} pour les {len(errors)} étiquettes à corriger.")


if __name__ == "__main__":
    main()
