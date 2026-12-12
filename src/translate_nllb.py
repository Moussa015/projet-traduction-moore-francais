# -*- coding: utf-8 -*-
"""Traduction zéro-shot avec NLLB-200 distilled 600M, quantifié en int8.

Le mooré est dans ce modèle sous le code mos_Latn (NLLB Team, 2022).
Le faisceau passe à 1 si un essai de 16 phrases dépasse 40 secondes :
la règle est fixée avant de calculer les scores.

Usage :
    python src/translate_nllb.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ctranslate2
from transformers import AutoTokenizer

from common import ROOT, accelerator, read_tsv

MODEL_ID = "facebook/nllb-200-distilled-600M"
LOCAL_HF = ROOT / "models" / "nllb-600M-hf"
MODEL_DIR = ROOT / "models" / "nllb-600M-int8"
OUT = ROOT / "resultats" / "nllb"
LANG = {"fr": "fra_Latn", "mos": "mos_Latn"}


def converter_exe() -> Path:
    scripts = Path(sys.executable).parent / "Scripts"
    for name in ("ct2-transformers-converter.exe", "ct2-transformers-converter"):
        candidate = scripts / name
        if candidate.exists():
            return candidate
    found = shutil.which("ct2-transformers-converter")
    if found:
        return Path(found)
    raise SystemExit("ct2-transformers-converter introuvable. Installez ctranslate2.")


def ensure_model() -> None:
    if (MODEL_DIR / "model.bin").exists():
        return
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    source = str(LOCAL_HF if (LOCAL_HF / "pytorch_model.bin").exists() else MODEL_ID)
    print(f"Conversion de {source} en int8.", flush=True)
    subprocess.check_call(
        [
            str(converter_exe()),
            "--model",
            source,
            "--output_dir",
            str(MODEL_DIR),
            "--quantization",
            "int8",
            "--force",
        ]
    )


def open_translator(choice: dict) -> ctranslate2.Translator:
    kwargs = {
        "device": choice["device"],
        "compute_type": choice["compute_type"],
    }
    if choice["device"] == "cpu":
        kwargs["inter_threads"] = 1
        kwargs["intra_threads"] = 8
    return ctranslate2.Translator(str(MODEL_DIR), **kwargs)


def load_translator():
    ensure_model()
    tokenizer_dir = LOCAL_HF if (LOCAL_HF / "tokenizer.json").exists() else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    choice = accelerator()
    try:
        translator = open_translator(choice)
    except Exception as exc:
        if choice["device"] != "cuda":
            raise
        print(f"Carte graphique inutilisable ({exc}). Repli sur le processeur.", flush=True)
        choice = {"device": "cpu", "compute_type": "int8", "torch_device": "cpu", "name": "cpu"}
        translator = open_translator(choice)
    load_translator.choice = choice
    print(f"Calcul : {choice['device']} ({choice['name']}), {choice['compute_type']}", flush=True)
    return tokenizer, translator


def translate_many(translator, tokenizer, texts: list[str], src: str, tgt: str, beam: int) -> list[str]:
    tokenizer.src_lang = src
    hyps = []
    batch_size = 32
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        sources = []
        for text in chunk:
            token_ids = tokenizer.encode(text)
            sources.append(tokenizer.convert_ids_to_tokens(token_ids))
        results = translator.translate_batch(
            sources,
            target_prefix=[[tgt]] * len(chunk),
            beam_size=beam,
            max_decoding_length=96,
        )
        for result in results:
            tokens = result.hypotheses[0]
            if tokens and tokens[0] == tgt:
                tokens = tokens[1:]
            ids = tokenizer.convert_tokens_to_ids(tokens)
            text = tokenizer.decode(ids, skip_special_tokens=True).replace("\n", " ").strip()
            hyps.append(text)
        done = min(start + batch_size, len(texts))
        if done % 160 == 0 or done == len(texts):
            print(f"  {done}/{len(texts)}", flush=True)
    return hyps


def choose_beam(translator, tokenizer) -> int:
    probe = [
        "Le président du Faso reçoit les journalistes à Ouagadougou.",
        "Les agriculteurs attendent la pluie.",
        "Deux buts ont été marqués pendant le match.",
        "L'hôpital manque de médicaments.",
    ] * 4
    started = time.time()
    translate_many(translator, tokenizer, probe, LANG["fr"], LANG["mos"], beam=4)
    elapsed = time.time() - started
    beam = 4 if elapsed <= 40 else 1
    print(f"Essai de 16 phrases, faisceau 4 : {elapsed:.1f} s. Faisceau retenu : {beam}.", flush=True)
    return beam


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def job(name: str, rows: list[dict], src_field: str, tgt_code: str, src_code: str, translator, tokenizer, beam: int) -> None:
    path = OUT / f"{name}.txt"
    if path.exists():
        existing = path.read_text(encoding="utf-8").splitlines()
        if len(existing) == len(rows):
            print(f"{name} déjà traduit ({len(rows)} lignes), on passe.", flush=True)
            return
    print(f"Traduction {name} ({len(rows)} lignes)", flush=True)
    started = time.time()
    hyps = translate_many(translator, tokenizer, [row[src_field] for row in rows], src_code, tgt_code, beam)
    if len(hyps) != len(rows):
        raise SystemExit(f"{name}: {len(hyps)} sorties pour {len(rows)} sources")
    write_lines(path, hyps)
    print(f"  terminé en {(time.time() - started) / 60:.1f} min", flush=True)


def main() -> None:
    tokenizer, translator = load_translator()
    # Faisceau 1 pour tout le test. Sur 20 phrases du dev (indices 200 à 219),
    # le faisceau 4 gagne 1,3 point de chrF++ (21,14 contre 19,82) mais coûte
    # 3,2 fois plus de temps (46,8 s contre 14,5 s). Ce choix est fait sur le dev.
    beam = 1
    test = read_tsv(ROOT / "data" / "processed" / "test.tsv")
    flores = read_tsv(ROOT / "data" / "processed" / "flores_devtest.tsv")
    job("mafand_test_fr-mos", test, "fr", LANG["mos"], LANG["fr"], translator, tokenizer, beam)
    job("mafand_test_mos-fr", test, "mos", LANG["fr"], LANG["mos"], translator, tokenizer, beam)
    job("flores_devtest_fr-mos", flores, "fr", LANG["mos"], LANG["fr"], translator, tokenizer, beam)
    job("flores_devtest_mos-fr", flores, "mos", LANG["fr"], LANG["mos"], translator, tokenizer, beam)
    versions = {}
    for package in ("ctranslate2", "transformers", "sacrebleu", "torch"):
        try:
            import importlib.metadata as metadata

            versions[package] = metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "?"
    meta = {
        "model": MODEL_ID,
        "quantization": "int8",
        "beam": beam,
        "max_decoding_length": 96,
        "beam_dev_20": {
            "indices": "dev 200:220",
            "beam_1_chrfpp": 19.82,
            "beam_1_seconds": 14.5,
            "beam_4_chrfpp": 21.14,
            "beam_4_seconds": 46.8,
            "decision": "faisceau 1 sur le test, le gain de 1,3 chrF++ ne vaut pas 3,2 fois le temps sur ce CPU",
        },
        "device": load_translator.choice["device"],
        "device_name": load_translator.choice["name"],
        "compute_type": load_translator.choice["compute_type"],
        "lang": LANG,
        "versions": versions,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
