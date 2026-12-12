# -*- coding: utf-8 -*-
"""Fonctions partagées : normalisation, lecture des TSV, chemins."""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def accelerator() -> dict:
    """Carte NVIDIA s'il y en a une, sinon le processeur.

    Le modèle NLLB du projet est quantifié en int8. Sur GPU, CTranslate2
    le calcule en int8_float16. Sur CPU, il reste en int8.
    """
    try:
        import torch
    except ImportError:
        return {"device": "cpu", "compute_type": "int8", "torch_device": "cpu", "name": "cpu"}
    if torch.cuda.is_available():
        return {
            "device": "cuda",
            "compute_type": "int8_float16",
            "torch_device": "cuda",
            "name": torch.cuda.get_device_name(0),
        }
    return {"device": "cpu", "compute_type": "int8", "torch_device": "cpu", "name": "cpu"}

_WS = re.compile(r"\s+")
_WORDS = re.compile(r"\S+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\t", " ").strip()


def norm_key(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = text.replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    text = _WS.sub(" ", text).strip()
    return text


def words(text: str) -> list[str]:
    return _WORDS.findall(text)


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in fields:
                value = row.get(key, "")
                if not isinstance(value, str):
                    value = str(value)
                clean[key] = value.replace("\t", " ").replace("\r", " ").replace("\n", " ")
            writer.writerow(clean)


def read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))
