# -*- coding: utf-8 -*-
"""Calcule BLEU et chrF avec sacreBLEU et enregistre la signature.

Usage :
    python src/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import sacrebleu

from common import ROOT, read_tsv


def score(hyps: list[str], refs: list[str]) -> dict:
    if len(hyps) != len(refs):
        raise SystemExit(f"{len(hyps)} hypothèses pour {len(refs)} références")
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=0)
    chrf_pp = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    return {
        "n": len(refs),
        "bleu": round(float(bleu.score), 2),
        "bleu_signature": bleu.format(signature=True, width=0),
        "chrf": round(float(chrf.score), 2),
        "chrf_signature": chrf.format(signature=True, width=0),
        "chrfpp": round(float(chrf_pp.score), 2),
        "chrfpp_signature": chrf_pp.format(signature=True, width=0),
    }


def read_hyps(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def add_system(rows: list[dict], system: str, direction: str, split: str, hyps: list[str], refs: list[str]) -> None:
    if not hyps:
        print(f"absent : {system} {direction} {split}")
        return
    item = score(hyps, refs)
    item.update({"system": system, "direction": direction, "split": split})
    rows.append(item)
    print(f"{system:22} {direction:8} {split:16} BLEU {item['bleu']:6.2f}  chrF {item['chrf']:6.2f}  chrF++ {item['chrfpp']:6.2f}")


def main() -> None:
    test = read_tsv(ROOT / "data" / "processed" / "test.tsv")
    flores = read_tsv(ROOT / "data" / "processed" / "flores_devtest.tsv")
    rows: list[dict] = []

    add_system(rows, "copie", "fr-mos", "mafand-test", [row["fr"] for row in test], [row["mos"] for row in test])
    add_system(rows, "copie", "mos-fr", "mafand-test", [row["mos"] for row in test], [row["fr"] for row in test])

    tiny_specs = [
        ("tiny", "fr-mos", "resultats/tiny/fr-mos/test_hyp.txt", test, "mos", "mafand-test"),
        ("tiny", "mos-fr", "resultats/tiny/mos-fr/test_hyp.txt", test, "fr", "mafand-test"),
        ("tiny-avant-filtre", "fr-mos", "resultats/tiny/fr-mos-avant-filtre/test_hyp.txt", test, "mos", "mafand-test"),
    ]
    for system, direction, rel, table, ref_field, split in tiny_specs:
        add_system(rows, system, direction, split, read_hyps(ROOT / rel), [row[ref_field] for row in table])

    nllb_specs = [
        ("nllb-600M-int8", "fr-mos", "resultats/nllb/mafand_test_fr-mos.txt", test, "mos", "mafand-test"),
        ("nllb-600M-int8", "mos-fr", "resultats/nllb/mafand_test_mos-fr.txt", test, "fr", "mafand-test"),
        ("nllb-600M-int8", "fr-mos", "resultats/nllb/flores_devtest_fr-mos.txt", flores, "mos", "flores-devtest"),
        ("nllb-600M-int8", "mos-fr", "resultats/nllb/flores_devtest_mos-fr.txt", flores, "fr", "flores-devtest"),
    ]
    for system, direction, rel, table, ref_field, split in nllb_specs:
        add_system(rows, system, direction, split, read_hyps(ROOT / rel), [row[ref_field] for row in table])

    out = ROOT / "resultats" / "scores.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"écrit : {out}")


if __name__ == "__main__":
    main()
