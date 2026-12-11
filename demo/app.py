# -*- coding: utf-8 -*-
"""Démonstration locale du traducteur NLLB mooré ↔ français.

L'avertissement demandé par le sujet est affiché en permanence.
Lancer depuis la racine du projet :

    python demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import read_tsv  # noqa: E402
from translate_nllb import LANG, MODEL_DIR, load_translator  # noqa: E402

WARNING = "Traduction automatique expérimentale, à vérifier par un locuteur."
LIMITS = (
    "Le système est prévu pour la presse. Il se trompe sur le dialogue, la santé "
    "et l'agriculture. Ne pas l'utiliser pour une décision importante."
)

_STATE = {"translator": None, "tokenizer": None}


def engine():
    if _STATE["translator"] is None:
        if not (MODEL_DIR / "model.bin").exists():
            raise gr.Error("Modèle absent. Exécutez d'abord : python src/translate_nllb.py")
        _STATE["tokenizer"], _STATE["translator"] = load_translator()
    return _STATE["tokenizer"], _STATE["translator"]


def translate(text: str, direction: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if direction.startswith("Français"):
        src, tgt = LANG["fr"], LANG["mos"]
    else:
        src, tgt = LANG["mos"], LANG["fr"]
    tokenizer, translator = engine()
    from translate_nllb import translate_many

    return translate_many(translator, tokenizer, [text], src, tgt, beam=4)[0]


def examples() -> list[list[str]]:
    path = ROOT / "data" / "processed" / "dev.tsv"
    if not path.exists():
        return []
    rows = []
    for row in read_tsv(path):
        if 40 <= len(row["fr"]) <= 120:
            rows.append([row["fr"], "Français → mooré"])
        if len(rows) >= 3:
            break
    return rows


def main() -> None:
    with gr.Blocks(title="Traducteur mooré ↔ français") as demo:
        gr.Markdown(f"# Traducteur mooré ↔ français\n\n**{WARNING}**\n\n{LIMITS}")
        direction = gr.Radio(
            ["Français → mooré", "Mooré → français"],
            value="Français → mooré",
            label="Sens",
        )
        source = gr.Textbox(lines=4, label="Texte source")
        button = gr.Button("Traduire")
        target = gr.Textbox(lines=4, label="Traduction")
        gr.Markdown(f"_{WARNING}_")
        button.click(translate, [source, direction], target)
        gr.Examples(examples=examples(), inputs=[source, direction])
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
