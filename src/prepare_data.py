# -*- coding: utf-8 -*-
"""Audite les corpus et écrit le jeu mooré–français utilisé pour l'entraînement.

Le découpage officiel de MAFAND-MT est conservé. Le script ne mélange pas
les phrases de test dans le train : il retire du train les paires qui y
fuient, et il laisse dev et test intacts pour l'évaluation.

Usage, depuis la racine du projet :
    python src/prepare_data.py
"""

from __future__ import annotations

import json
import random
import re
import statistics
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, nfc, norm_key, read_lines, words, write_tsv

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
STATS = ROOT / "data" / "stats"

MAFAND_SRC = RAW / "mafand"
FLORES = RAW / "flores200_dataset"
NLLB_ZIP = RAW / "nllb" / "en-mos.txt.zip"
GLOSBE_JSON = RAW / "glosbe_sample30.json"

MULTI_SENT = re.compile(r"[.!?…][\"'»”]?\s+[A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]")
GLUED = re.compile(r"[.!?…][A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]")
GLOSBE_SLICES = (
    (10_000, 10),
    (250_000, 10),
    (1_500_000, 10),
)


def side_stats(lines: list[str]) -> dict:
    lengths = [len(words(line)) for line in lines]
    chars = [len(line) for line in lines]
    return {
        "phrases": len(lines),
        "mots_moyenne": round(statistics.mean(lengths), 2) if lengths else 0,
        "mots_mediane": round(statistics.median(lengths), 2) if lengths else 0,
        "chars_moyenne": round(statistics.mean(chars), 1) if chars else 0,
        "vides": sum(1 for line in lines if not line.strip()),
        "multi_phrases": sum(1 for line in lines if MULTI_SENT.search(line)),
        "point_colle": sum(1 for line in lines if GLUED.search(line)),
    }


def combining_count(lines: list[str]) -> int:
    total = 0
    for line in lines:
        total += sum(1 for ch in line if unicodedata.combining(ch))
    return total


def char_inventory(lines: list[str], limit: int = 40) -> list[dict]:
    counts: Counter[str] = Counter()
    for line in lines:
        for ch in line:
            if not ("A" <= ch <= "Z" or "a" <= ch <= "z" or ch.isdigit() or ch in " .,;:!?\"'«»’'-()[]/%+"):
                counts[ch] += 1
    rows = []
    for ch, n in counts.most_common(limit):
        rows.append(
            {
                "char": ch,
                "nom": unicodedata.name(ch, "?"),
                "occurrences": n,
                "combinant": bool(unicodedata.combining(ch)),
            }
        )
    return rows


def load_mafand(split: str) -> list[dict]:
    fr_lines = read_lines(MAFAND_SRC / f"{split}.fr")
    mos_lines = read_lines(MAFAND_SRC / f"{split}.mos")
    if len(fr_lines) != len(mos_lines):
        raise SystemExit(f"{split}: {len(fr_lines)} lignes fr contre {len(mos_lines)} lignes mos")
    rows = []
    for index, (fr, mos) in enumerate(zip(fr_lines, mos_lines)):
        rows.append(
            {
                "id": f"mafand-{split}-{index:04d}",
                "line": index,
                "fr_raw": fr,
                "mos_raw": mos,
                "fr": nfc(fr),
                "mos": nfc(mos),
            }
        )
    return rows


def ratio(fr: str, mos: str) -> float:
    wf, wm = len(words(fr)), len(words(mos))
    if wm == 0:
        return 99.0
    return wf / wm


def duplicate_report(rows: list[dict]) -> dict:
    seen_pair: dict[tuple[str, str], int] = {}
    seen_fr: dict[str, int] = {}
    seen_mos: dict[str, int] = {}
    extra_pairs = []
    same_fr = []
    same_mos = []
    for row in rows:
        pair = (norm_key(row["fr"]), norm_key(row["mos"]))
        fr_key, mos_key = pair
        if pair in seen_pair:
            extra_pairs.append({"ligne": row["line"], "premiere": seen_pair[pair], "fr": row["fr"][:180]})
        else:
            seen_pair[pair] = row["line"]
        if fr_key and fr_key in seen_fr and seen_fr[fr_key] != row["line"]:
            same_fr.append(row["line"])
        else:
            seen_fr[fr_key] = row["line"]
        if mos_key and mos_key in seen_mos and seen_mos[mos_key] != row["line"]:
            same_mos.append(row["line"])
        else:
            seen_mos[mos_key] = row["line"]
    return {
        "paires_en_double": len(extra_pairs),
        "exemples_paires": extra_pairs[:8],
        "francais_repete": len(same_fr),
        "moore_repete": len(same_mos),
    }


def leakage(train: list[dict], dev: list[dict], test: list[dict]) -> tuple[list[dict], dict]:
    dev_fr = {norm_key(r["fr"]) for r in dev if norm_key(r["fr"])}
    dev_mos = {norm_key(r["mos"]) for r in dev if norm_key(r["mos"])}
    test_fr = {norm_key(r["fr"]) for r in test if norm_key(r["fr"])}
    test_mos = {norm_key(r["mos"]) for r in test if norm_key(r["mos"])}
    kept = []
    removed = []
    loose = {"fr_dev": 0, "mos_dev": 0, "fr_test": 0, "mos_test": 0, "paire_dev": 0, "paire_test": 0}
    loose_unique = {key: set() for key in loose}
    for row in train:
        reasons = []
        fr_key, mos_key = norm_key(row["fr"]), norm_key(row["mos"])
        if fr_key in dev_fr:
            loose["fr_dev"] += 1
            loose_unique["fr_dev"].add(fr_key)
        if mos_key in dev_mos:
            loose["mos_dev"] += 1
            loose_unique["mos_dev"].add(mos_key)
        if fr_key in test_fr:
            loose["fr_test"] += 1
            loose_unique["fr_test"].add(fr_key)
        if mos_key in test_mos:
            loose["mos_test"] += 1
            loose_unique["mos_test"].add(mos_key)
        if fr_key in dev_fr and mos_key in dev_mos:
            loose["paire_dev"] += 1
            loose_unique["paire_dev"].add((fr_key, mos_key))
        if fr_key in test_fr and mos_key in test_mos:
            loose["paire_test"] += 1
            loose_unique["paire_test"].add((fr_key, mos_key))
        if not fr_key or not mos_key:
            reasons.append("cote_vide")
        if fr_key in dev_fr and mos_key in dev_mos:
            reasons.append("paire_dans_dev")
        elif fr_key in dev_fr:
            reasons.append("fr_dans_dev")
        elif mos_key in dev_mos:
            reasons.append("mos_dans_dev")
        if fr_key in test_fr and mos_key in test_mos:
            reasons.append("paire_dans_test")
        elif fr_key in test_fr:
            reasons.append("fr_dans_test")
        elif mos_key in test_mos:
            reasons.append("mos_dans_test")
        if reasons:
            removed.append({**row, "raison": "+".join(reasons)})
        else:
            kept.append(row)

    seen = set()
    deduped = []
    dup_removed = []
    for row in kept:
        key = (norm_key(row["fr"]), norm_key(row["mos"]))
        if key in seen:
            dup_removed.append({**row, "raison": "doublon_dans_train"})
        else:
            seen.add(key)
            deduped.append(row)

    def count_reason(rows: list[dict], needle: str) -> int:
        return sum(1 for row in rows if needle in row["raison"].split("+"))

    report = {
        "retirees_fuite_ou_vide": len(removed),
        "retirees_doublon": len(dup_removed),
        "paire_dans_dev": count_reason(removed, "paire_dans_dev"),
        "fr_dans_dev": count_reason(removed, "fr_dans_dev"),
        "mos_dans_dev": count_reason(removed, "mos_dans_dev"),
        "paire_dans_test": count_reason(removed, "paire_dans_test"),
        "fr_dans_test": count_reason(removed, "fr_dans_test"),
        "mos_dans_test": count_reason(removed, "mos_dans_test"),
        "cote_vide": count_reason(removed, "cote_vide"),
        "chevauchement_non_exclusif": loose,
        "chevauchement_phrases_uniques": {key: len(value) for key, value in loose_unique.items()},
        "exemples": [
            {
                "ligne": row["line"],
                "raison": row["raison"],
                "fr": row["fr"][:220],
                "mos": row["mos"][:220],
            }
            for row in (removed + dup_removed)[:12]
        ],
    }
    return deduped, report | {"retirees_detail": removed + dup_removed}


def length_flags(rows: list[dict]) -> dict:
    ratios = [ratio(row["fr"], row["mos"]) for row in rows]
    extreme = [row for row in rows if ratio(row["fr"], row["mos"]) > 2.5 or ratio(row["fr"], row["mos"]) < 0.4]
    return {
        "ratio_mots_fr_sur_mos_mediane": round(statistics.median(ratios), 3) if ratios else 0,
        "ratio_hors_0_4_2_5": len(extreme),
        "exemples_ratio": [
            {
                "ligne": row["line"],
                "ratio": round(ratio(row["fr"], row["mos"]), 2),
                "fr": row["fr"][:160],
                "mos": row["mos"][:160],
            }
            for row in extreme[:5]
        ],
    }


def sample_rows(rows: list[dict], k: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = rows if len(rows) <= k else rng.sample(rows, k)
    picked = sorted(picked, key=lambda row: row["line"])
    return [
        {"id": row["id"], "line": row["line"], "fr": row["fr"], "mos": row["mos"]}
        for row in picked
    ]


def load_flores(split_dir: str, suffix: str) -> list[dict]:
    folder = FLORES / split_dir
    fr_lines = read_lines(folder / f"fra_Latn.{suffix}")
    mos_lines = read_lines(folder / f"mos_Latn.{suffix}")
    if len(fr_lines) != len(mos_lines):
        raise SystemExit(f"FLORES {split_dir}: tailles différentes")
    rows = []
    for index, (fr, mos) in enumerate(zip(fr_lines, mos_lines)):
        rows.append(
            {
                "id": f"flores-{split_dir}-{index:04d}",
                "line": index,
                "fr": nfc(fr),
                "mos": nfc(mos),
            }
        )
    return rows


def overlap(left: list[dict], right: list[dict], left_name: str, right_name: str) -> dict:
    right_fr = {norm_key(row["fr"]) for row in right}
    right_mos = {norm_key(row["mos"]) for row in right}
    fr_hits = [row for row in left if norm_key(row["fr"]) in right_fr]
    mos_hits = [row for row in left if norm_key(row["mos"]) in right_mos]
    return {
        "comparaison": f"{left_name} contre {right_name}",
        "fr_exact_normalise": len(fr_hits),
        "mos_exact_normalise": len(mos_hits),
        "exemples_fr": [row["fr"][:180] for row in fr_hits[:3]],
        "exemples_mos": [row["mos"][:180] for row in mos_hits[:3]],
    }


def _zip_pair_names(names: list[str]) -> tuple[str, str] | None:
    en = [name for name in names if name.lower().endswith(".en") or ".en." in name.lower()]
    mos = [
        name
        for name in names
        if name.lower().endswith(".mos") or name.lower().endswith(".mos.txt") or ".mos." in name.lower()
    ]
    if en and mos:
        return en[0], mos[0]
    return None


def audit_nllb(test_rows: list[dict]) -> dict:
    if not NLLB_ZIP.exists():
        return {"present": False, "raison": "archive absente"}
    test_fr = {norm_key(row["fr"]) for row in test_rows}
    test_mos = {norm_key(row["mos"]) for row in test_rows}
    dev_note = {
        "present": True,
        "archive": str(NLLB_ZIP.relative_to(ROOT)).replace("\\", "/"),
        "octets": NLLB_ZIP.stat().st_size,
    }
    rng = random.Random(42)
    sample: list[tuple[str, str]] = []
    seen_pairs: set[int] = set()
    n = 0
    sum_en = 0
    sum_mos = 0
    empty = 0
    identical = 0
    dup_pairs = 0
    fr_hits = []
    mos_hits = []
    fr_hit_n = 0
    mos_hit_n = 0
    mos_hit_keys: set[str] = set()
    with zipfile.ZipFile(NLLB_ZIP) as archive:
        names = archive.namelist()
        dev_note["fichiers"] = names
        pair = _zip_pair_names(names)
        if pair is None:
            dev_note["erreur"] = "fichiers anglais/mooré introuvables dans l'archive"
            return dev_note
        en_name, mos_name = pair
        with archive.open(en_name) as en_handle, archive.open(mos_name) as mos_handle:
            for en_raw, mos_raw in zip(en_handle, mos_handle):
                en = nfc(en_raw.decode("utf-8", "replace"))
                mos = nfc(mos_raw.decode("utf-8", "replace"))
                n += 1
                sum_en += len(words(en))
                sum_mos += len(words(mos))
                if not en or not mos:
                    empty += 1
                if en and en.casefold() == mos.casefold():
                    identical += 1
                key = hash((norm_key(en), norm_key(mos)))
                if key in seen_pairs:
                    dup_pairs += 1
                else:
                    seen_pairs.add(key)
                if n <= 30:
                    sample.append((en, mos))
                else:
                    slot = rng.randint(0, n - 1)
                    if slot < 30:
                        sample[slot] = (en, mos)
                if norm_key(en) in test_fr:
                    fr_hit_n += 1
                    if len(fr_hits) < 8:
                        fr_hits.append({"en": en[:220], "mos": mos[:220]})
                mos_key = norm_key(mos)
                if mos_key in test_mos:
                    mos_hit_n += 1
                    mos_hit_keys.add(mos_key)
                    if len(mos_hits) < 8:
                        mos_hits.append({"en": en[:220], "mos": mos[:220]})
                if n % 400_000 == 0:
                    print(f"  NLLB : {n} paires lues", flush=True)
    dev_note.update(
        {
            "paires": n,
            "mots_en_moyenne": round(sum_en / n, 2) if n else 0,
            "mots_mos_moyenne": round(sum_mos / n, 2) if n else 0,
            "vides": empty,
            "cotes_identiques": identical,
            "doublons_exact": dup_pairs,
            "recouvrement_test_mafand_cote_en_egal_fr": fr_hit_n,
            "recouvrement_test_mafand_cote_mos": mos_hit_n,
            "recouvrement_test_mafand_mos_phrases_uniques": len(mos_hit_keys),
            "test_mos_phrases": len(test_mos),
            "exemples_recouvrement_mos": mos_hits,
            "exemples_recouvrement_fr": fr_hits,
            "echantillon_30": [
                {"en": en, "mos": mos} for en, mos in sample
            ],
            "echantillon": "reservoir aléatoire, graine 42, sur toute l'archive",
        }
    )
    return dev_note


def fetch_glosbe() -> dict:
    if GLOSBE_JSON.exists() and GLOSBE_JSON.stat().st_size > 1000:
        try:
            cached = json.loads(GLOSBE_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = None
        if isinstance(cached, dict) and cached.get("rows"):
            return cached
    rows = []
    total = None
    for offset, length in GLOSBE_SLICES:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=cidjeu/french-moore-parallel&config=default&split=train"
            f"&offset={offset}&length={length}"
        )
        print(f"  Glosbe : offset {offset}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        total = payload.get("num_rows_total")
        for item in payload.get("rows", []):
            row = item["row"]
            rows.append(
                {
                    "row_idx": item.get("row_idx"),
                    "french": row.get("french", ""),
                    "moore": row.get("moore", ""),
                    "source_domain": row.get("source_domain", ""),
                    "translator": row.get("translator", ""),
                    "translation_confidence": row.get("translation_confidence"),
                    "quality_score": row.get("quality_score"),
                }
            )
    result = {"num_rows_total": total, "rows": rows}
    GLOSBE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def glosbe_report(payload: dict) -> dict:
    rows = payload.get("rows", [])
    confs = [row["translation_confidence"] for row in rows if isinstance(row.get("translation_confidence"), (int, float))]
    repeated = 0
    for row in rows:
        tokens = words(row.get("moore", "").casefold())
        if len(tokens) != len(set(tokens)) and len(tokens) >= 3:
            # un même mot non trivial répété tout de suite
            for left, right in zip(tokens, tokens[1:]):
                if left == right and len(left) > 3:
                    repeated += 1
                    break
    return {
        "source": "https://huggingface.co/datasets/cidjeu/french-moore-parallel",
        "paires_annoncees": payload.get("num_rows_total"),
        "echantillon": len(rows),
        "methode_echantillon": "trois tranches du visualiseur (offsets 10000, 250000, 1500000), 10 lignes chacune",
        "confiance_moyenne_echantillon": round(sum(confs) / len(confs), 3) if confs else None,
        "lignes_avec_mot_immediatement_repere": repeated,
        "lignes": rows,
    }


def public_row(row: dict) -> dict:
    return {"id": row["id"], "fr": row["fr"], "mos": row["mos"]}


def main() -> None:
    STATS.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    print("MAFAND-MT fr-mos", flush=True)
    splits = {name: load_mafand(name) for name in ("train", "dev", "test")}
    raw_stats = {}
    for name, rows in splits.items():
        raw_stats[name] = {
            "fr": side_stats([row["fr_raw"] for row in rows]),
            "mos": side_stats([row["mos_raw"] for row in rows]),
            "nfc_fr_modifiees": sum(1 for row in rows if row["fr"] != row["fr_raw"].strip()),
            "nfc_mos_modifiees": sum(1 for row in rows if row["mos"] != row["mos_raw"].strip()),
            "combinants_mos": combining_count([row["mos_raw"] for row in rows]),
            "combinants_mos_apres_nfc": combining_count([row["mos"] for row in rows]),
        }
    inventory = char_inventory([row["mos"] for row in splits["train"]])
    dups = duplicate_report(splits["train"])
    cleaned, leak_report = leakage(splits["train"], splits["dev"], splits["test"])
    removed = leak_report.pop("retirees_detail")
    flags = {name: length_flags(rows) for name, rows in splits.items()}

    write_tsv(PROC / "train_before_filter.tsv", [public_row(row) for row in splits["train"]], ["id", "fr", "mos"])
    write_tsv(PROC / "train.tsv", [public_row(row) for row in cleaned], ["id", "fr", "mos"])
    write_tsv(PROC / "dev.tsv", [public_row(row) for row in splits["dev"]], ["id", "fr", "mos"])
    write_tsv(PROC / "test.tsv", [public_row(row) for row in splits["test"]], ["id", "fr", "mos"])
    write_tsv(
        PROC / "train_ecartes.tsv",
        [
            {
                "id": row["id"],
                "raison": row["raison"],
                "fr": row["fr"],
                "mos": row["mos"],
            }
            for row in removed
        ],
        ["id", "raison", "fr", "mos"],
    )

    print("FLORES-200", flush=True)
    flores = {
        "dev": load_flores("dev", "dev"),
        "devtest": load_flores("devtest", "devtest"),
    }
    write_tsv(PROC / "flores_dev.tsv", [public_row(row) for row in flores["dev"]], ["id", "fr", "mos"])
    write_tsv(PROC / "flores_devtest.tsv", [public_row(row) for row in flores["devtest"]], ["id", "fr", "mos"])

    print("Recouvrements et NLLB", flush=True)
    overlaps = [
        overlap(splits["test"], flores["devtest"], "MAFAND test", "FLORES devtest"),
        overlap(splits["test"], flores["dev"], "MAFAND test", "FLORES dev"),
        overlap(splits["train"], splits["dev"], "MAFAND train", "MAFAND dev"),
        overlap(splits["train"], splits["test"], "MAFAND train", "MAFAND test"),
    ]
    nllb = audit_nllb(splits["test"])
    if nllb.get("echantillon_30"):
        write_tsv(
            STATS / "echantillon_nllb_en_mos.tsv",
            [
                {"i": index, "en": row["en"], "mos": row["mos"]}
                for index, row in enumerate(nllb["echantillon_30"])
            ],
            ["i", "en", "mos"],
        )

    print("Glosbe", flush=True)
    try:
        glosbe = glosbe_report(fetch_glosbe())
    except Exception as exc:  # réseau facultatif : la fiche le dira
        glosbe = {"erreur": str(exc), "lignes": []}
    if glosbe.get("lignes"):
        write_tsv(
            STATS / "echantillon_glosbe.tsv",
            [
                {
                    "row_idx": row["row_idx"],
                    "source_domain": row["source_domain"],
                    "translation_confidence": row["translation_confidence"],
                    "french": row["french"],
                    "moore": row["moore"],
                }
                for row in glosbe["lignes"]
            ],
            ["row_idx", "source_domain", "translation_confidence", "french", "moore"],
        )

    samples = {
        "mafand_train": sample_rows(splits["train"], 30, 42),
        "mafand_dev": sample_rows(splits["dev"], 30, 42),
        "mafand_test": sample_rows(splits["test"], 30, 43),
        "flores_devtest": sample_rows(flores["devtest"], 30, 42),
    }
    for name, rows in samples.items():
        write_tsv(STATS / f"echantillon_{name}.tsv", rows, ["id", "line", "fr", "mos"])

    payload = {
        "mafand": {
            "depot": "https://github.com/masakhane-io/lafand-mt",
            "chemin": "data/text_files/fr-mos",
            "licence": "CC BY-NC 4.0 pour les traductions ; les textes français gardent la licence du site de presse",
            "citation": "Adelani et al., NAACL 2022",
            "stats_brutes": raw_stats,
            "doublons_train": dups,
            "fuites": {key: value for key, value in leak_report.items()},
            "ratios": flags,
            "inventaire_caracteres_mos_train": inventory,
            "train_conserve": len(cleaned),
            "train_initial": len(splits["train"]),
        },
        "flores": {
            "archive": "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
            "licence": "CC BY-SA 4.0",
            "usage": "évaluation seulement",
            "dev": len(flores["dev"]),
            "devtest": len(flores["devtest"]),
            "mots_fr_devtest": side_stats([row["fr"] for row in flores["devtest"]]),
            "mots_mos_devtest": side_stats([row["mos"] for row in flores["devtest"]]),
        },
        "recouvrements": overlaps,
        "nllb": {key: value for key, value in nllb.items() if key != "echantillon_30"},
        "glosbe": {key: value for key, value in glosbe.items() if key != "lignes"},
        "sujet_enseignant": {
            "train": 2493,
            "dev": 1492,
            "test": 1574,
            "mots_fr_train": 25.7,
            "mots_mos_train": 24.9,
            "doublons_train_annonces": 18,
            "dev_deja_dans_train": 15,
            "test_deja_dans_train": 5,
        },
    }
    (STATS / "audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "train_initial": len(splits["train"]),
            "train_conserve": len(cleaned),
            "dev": len(splits["dev"]),
            "test": len(splits["test"]),
            "fuites": leak_report,
            "doublons": dups,
            "flores_dev": len(flores["dev"]),
            "flores_devtest": len(flores["devtest"]),
            "nllb_paires": nllb.get("paires"),
            "nllb_recouvrement_mos": nllb.get("recouvrement_test_mafand_cote_mos"),
            "glosbe": glosbe.get("paires_annoncees"),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
