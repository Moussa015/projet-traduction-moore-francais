# -*- coding: utf-8 -*-
"""Repère 30 sorties à classer et compte des erreurs observables.

La classe finale (nom propre, nombre, omission, ajout, copie, sens, orthographe)
est relue dans evaluation/erreurs_30.tsv. Ce script prépare le dossier de relecture
et des comptes automatiques qui ne dépendent pas d'un locuteur.

Usage :
    python src/analyze_errors.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import sacrebleu

from common import ROOT, read_tsv, words, write_tsv

DIGITS = re.compile(r"\d+(?:[.,]\d+)?")
OUT = ROOT / "evaluation"


def sentence_chrf(hyp: str, ref: str) -> float:
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def digit_set(text: str) -> set[str]:
    return set(DIGITS.findall(text))


def content_words(text: str) -> list[str]:
    return [token for token in words(text) if len(token) > 3]


def copy_rate(source: str, hyp: str) -> float:
    src = [token.casefold() for token in content_words(source)]
    if not src:
        return 0.0
    hay = hyp.casefold()
    return sum(1 for token in src if token in hay) / len(src)


def load_pair(table: list[dict], hyp_path: Path, src_field: str, ref_field: str, direction: str) -> list[dict]:
    hyps = hyp_path.read_text(encoding="utf-8").splitlines()
    if len(hyps) != len(table):
        raise SystemExit(f"{hyp_path} : {len(hyps)} lignes, table {len(table)}")
    rows = []
    for row, hyp in zip(table, hyps):
        ref = row[ref_field]
        src = row[src_field]
        ref_digits = digit_set(ref)
        hyp_digits = digit_set(hyp)
        rows.append(
            {
                "direction": direction,
                "id": row["id"],
                "source": src,
                "hyp": hyp,
                "ref": ref,
                "chrf": round(sentence_chrf(hyp, ref), 2),
                "ratio_mots": round(len(words(hyp)) / max(len(words(ref)), 1), 2),
                "chiffres_manquants": " ".join(sorted(ref_digits - hyp_digits)),
                "copie_source": round(copy_rate(src, hyp), 2),
            }
        )
    return rows


def pick(rows: list[dict], k_low: int, k_digit: int, k_random: int, seed: int) -> list[dict]:
    chosen = []
    seen = set()

    def take(candidates: list[dict], k: int, motif: str) -> None:
        for row in candidates:
            if len([item for item in chosen if item["motif"] == motif]) >= k:
                return
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            chosen.append({**row, "motif": motif})

    take(sorted(rows, key=lambda row: row["chrf"]), k_low, "chrf_bas")
    take([row for row in rows if row["chiffres_manquants"]], k_digit, "chiffre")
    rest = [row for row in rows if row["id"] not in seen]
    rng = random.Random(seed)
    rng.shuffle(rest)
    take(rest, k_random, "aleatoire")
    return chosen


def tallies(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "chrf_moyen_phrase": round(sum(row["chrf"] for row in rows) / n, 2),
        "hyp_vide": sum(1 for row in rows if not row["hyp"].strip()),
        "ratio_sous_0_5": sum(1 for row in rows if row["ratio_mots"] < 0.5),
        "ratio_au_dessus_1_5": sum(1 for row in rows if row["ratio_mots"] > 1.5),
        "chiffre_manquant": sum(1 for row in rows if row["chiffres_manquants"]),
        "copie_source_au_dessus_0_4": sum(1 for row in rows if row["copie_source"] >= 0.4),
    }


def main() -> None:
    if not (ROOT / "resultats" / "nllb" / "mafand_test_fr-mos.txt").exists():
        raise SystemExit("Traductions NLLB absentes. Lancez d'abord src/translate_nllb.py.")
    test = read_tsv(ROOT / "data" / "processed" / "test.tsv")
    fr_mos = load_pair(
        test,
        ROOT / "resultats" / "nllb" / "mafand_test_fr-mos.txt",
        "fr",
        "mos",
        "fr-mos",
    )
    mos_fr = load_pair(
        test,
        ROOT / "resultats" / "nllb" / "mafand_test_mos-fr.txt",
        "mos",
        "fr",
        "mos-fr",
    )
    selected = pick(fr_mos, 8, 4, 3, 7) + pick(mos_fr, 8, 4, 3, 8)
    for index, row in enumerate(selected, start=1):
        row["n"] = index
        row["categorie"] = ""
        row["commentaire"] = ""
    OUT.mkdir(parents=True, exist_ok=True)
    fields = [
        "n",
        "direction",
        "motif",
        "id",
        "chrf",
        "ratio_mots",
        "chiffres_manquants",
        "copie_source",
        "categorie",
        "commentaire",
        "source",
        "hyp",
        "ref",
    ]
    write_tsv(OUT / "candidats_30.tsv", selected, fields)
    summary = {"fr-mos": tallies(fr_mos), "mos-fr": tallies(mos_fr), "candidats": len(selected)}
    (OUT / "comptes_automatiques.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
