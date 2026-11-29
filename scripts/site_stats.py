"""Statistiques du dictionnaire des caractères du site, comparées au corpus audio.

Source : https://hakka-tahiti.vercel.app/api/sources-table (données de la page
/dictionnaire-caracteres) : pour chaque caractère, la lecture du lexique
(Wenfa) ou, hors lexique, la lecture déduite des correspondances avec sa
confiance.

Usage (après convert_audio.py, qui écrit data/train.csv) :
    python scripts/site_stats.py
    python scripts/site_stats.py --json chemin/sources.json   # fichier déjà téléchargé

Sorties (dans --out, défaut : data/) :
    site_stats.txt            : contrôle de l'inventaire, couverture du corpus
    recording_priorities.csv  : syllabes sans audio, par nombre de caractères
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hakka_g2p import G2PError, HakkaG2P  # noqa: E402

URL = "https://hakka-tahiti.vercel.app/api/sources-table"
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def load_rows(path: Path | None) -> list:
    if path:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    req = urllib.request.Request(URL, headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))["rows"]


def site_readings(rows: list, min_conf: int) -> tuple[dict, dict, list]:
    """{(ini, fin, ton): [caractères]} pour le lexique et pour les lectures
    déduites (confiance >= min_conf), et les lectures non reconnues.

    Les caractères sont rangés du plus courant au plus rare, d'après le nombre
    de dictionnaires hakka qui les citent (le site ne donne pas de fréquence)."""
    g2p = HakkaG2P()
    lexicon, guessed, bad = defaultdict(list), defaultdict(list), []
    for row in sorted(rows, key=lambda r: -len(r[7])):
        char, wenfa, guess = row[0], row[2], row[3]
        if wenfa:
            target, readings = lexicon, wenfa.split()
        elif guess:
            reading, _source, conf = guess.split("|")
            if int(conf) < min_conf:
                continue
            target, readings = guessed, [reading]
        else:
            continue
        for r in readings:
            try:
                s = g2p.syllable(r)
            except G2PError as e:
                bad.append((char, r, str(e)))
                continue
            target[(s.initial, s.final, s.tone)].append(char)
    return lexicon, guessed, bad


def corpus_syllables(train_csv: Path) -> Counter:
    g2p = HakkaG2P()
    counts = Counter()
    with train_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="|"):
            for s in g2p.syllables(row[1]):
                counts[(s.initial, s.final, s.tone)] += 1
    return counts


def name(key: tuple) -> str:
    ini, fin, tone = key
    return f"{ini}{fin}{str(tone).translate(SUP)}"


def coverage_line(label: str, table: dict, recorded: set, recorded_bases: set) -> str:
    n_chars = sum(len(v) for v in table.values())
    covered = sum(len(v) for k, v in table.items() if k in recorded)
    bases = {(i, f) for i, f, _ in table}
    return (f"{label} : {n_chars} car., {len(table)} syllabes avec ton dont "
            f"{len(set(table) & recorded)} enregistrées ; {len(bases)} sans ton dont "
            f"{len(bases & recorded_bases)} enregistrées ; caractères couverts : "
            f"{covered / (n_chars or 1):.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, help="sources-table déjà téléchargé")
    ap.add_argument("--train", type=Path, default=Path("data/train.csv"))
    ap.add_argument("--min-conf", type=int, default=50,
                    help="confiance minimale des lectures déduites (%%)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    rows = load_rows(args.json)
    lexicon, guessed, bad = site_readings(rows, args.min_conf)
    corpus = corpus_syllables(args.train)
    recorded = set(corpus)
    recorded_bases = {(i, f) for i, f, _ in recorded}
    g2p = HakkaG2P()

    both = defaultdict(list)
    for table in (lexicon, guessed):
        for k, v in table.items():
            both[k] += v
    used_ini = {i for i, _, _ in both} - {""}
    used_fin = {f for _, f, _ in both}
    tones = Counter()
    for (_, _, t), v in lexicon.items():
        tones[t] += len(v)

    report = [
        f"Dictionnaire : {len(rows)} caractères ; lectures déduites gardées si confiance >= {args.min_conf} %",
        f"Lectures non reconnues par phonemes.yaml : {len(bad)}",
        *(f"  {c} {r} : {e}" for c, r, e in bad[:20]),
        "Initiales du yaml absentes du dictionnaire : " + (", ".join(sorted(set(g2p.initials) - used_ini)) or "aucune"),
        "Finales du yaml absentes du dictionnaire : " + (", ".join(sorted(set(g2p.finals) - used_fin)) or "aucune"),
        "Tons du lexique (caractères) : " + ", ".join(f"{t}={n}" for t, n in sorted(tones.items())),
        "",
        coverage_line("Lexique", lexicon, recorded, recorded_bases),
        coverage_line("Hors lexique (déduites)", guessed, recorded, recorded_bases),
    ]

    missing = sorted(((k, v) for k, v in both.items() if k not in recorded),
                     key=lambda kv: (-len(kv[1]), name(kv[0])))
    with (args.out / "recording_priorities.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["syllabe", "caracteres", "exemples", "sans_ton_deja_enregistree"])
        for k, chars in missing:
            w.writerow([name(k), len(chars), "".join(chars[:8]),
                        "oui" if k[:2] in recorded_bases else "non"])
    new_bases = Counter()
    for k, chars in missing:
        if k[:2] not in recorded_bases:
            new_bases[k[0] + k[1]] += len(chars)
    report += [
        "",
        f"Syllabes sans audio : {len(missing)} (liste : recording_priorities.csv)",
        "Les plus fréquentes : " + " ".join(f"{name(k)}:{len(v)}" for k, v in missing[:30]),
        f"Syllabes sans ton jamais enregistrées : {len(new_bases)}",
        "Les plus fréquentes : " + " ".join(f"{b}:{n}" for b, n in new_bases.most_common(30)),
    ]
    (args.out / "site_stats.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
