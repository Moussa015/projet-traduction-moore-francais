# -*- coding: utf-8 -*-
"""Petit Transformer entraîné de zéro sur MAFAND-MT.

Il sert de second système, à comparer au zéro-shot NLLB. Les hyperparamètres
sont fixés ici et le test n'entre pas dans le choix du modèle : l'arrêt
anticipé regarde un sous-ensemble du dev.

Usage :
    python src/train_tiny.py --direction fr-mos --out resultats/tiny/fr-mos
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import sacrebleu
import torch
import torch.nn as nn
from torch.nn.functional import cross_entropy

from common import ROOT, accelerator, read_tsv

PAD, UNK, BOS, EOS = 3, 0, 1, 2
VOCAB_SIZE = 1500
D_MODEL = 128
NHEAD = 4
LAYERS = 2
FF = 256
DROPOUT = 0.2
MAX_LEN = 80
WARMUP = 40
BASE_LR = 8e-4
BATCH = 64
EPOCHS = 24
PATIENCE = 5
DEV_SAMPLE = 120
DECODE_LEN = 40
SEED = 13


class TinyMT(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.d_model = D_MODEL
        self.emb = nn.Embedding(vocab, D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN + 8, D_MODEL)
        self.transformer = nn.Transformer(
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=LAYERS,
            num_decoder_layers=LAYERS,
            dim_feedforward=FF,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
        )
        self.out = nn.Linear(D_MODEL, vocab, bias=False)
        self.out.weight = self.emb.weight
        for parameter in self.transformer.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter, gain=0.5)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_h = self._embed(src)
        tgt_h = self._embed(tgt_in)
        length = tgt_in.size(1)
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tgt_in.device),
            diagonal=1,
        )
        hidden = self.transformer(
            src_h,
            tgt_h,
            tgt_mask=causal,
            src_key_padding_mask=src.eq(PAD),
            tgt_key_padding_mask=tgt_in.eq(PAD),
            memory_key_padding_mask=src.eq(PAD),
        )
        return self.out(hidden)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        return self.emb(tokens) + self.pos(positions)


def encode_text(sp, text: str) -> list[int]:
    ids = sp.encode(text, out_type=int)
    return ids[: MAX_LEN - 2]


def pad_batch(seqs: list[list[int]]) -> torch.Tensor:
    width = max(len(seq) for seq in seqs)
    out = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for i, seq in enumerate(seqs):
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


def make_example(sp, src_text: str, tgt_text: str) -> tuple[list[int], list[int], list[int]]:
    src = encode_text(sp, src_text) + [EOS]
    tgt = encode_text(sp, tgt_text)
    full = [BOS] + tgt + [EOS]
    return src, full[:-1], full[1:]


def batch_of(sp, pairs: list[tuple[str, str]]):
    srcs, ins, outs = [], [], []
    for src_text, tgt_text in pairs:
        src, tgt_in, tgt_out = make_example(sp, src_text, tgt_text)
        srcs.append(src)
        ins.append(tgt_in)
        outs.append(tgt_out)
    return pad_batch(srcs), pad_batch(ins), pad_batch(outs)


def set_lr(opt, step: int) -> float:
    step = max(step, 1)
    if step < WARMUP:
        lr = BASE_LR * step / WARMUP
    else:
        lr = BASE_LR * math.sqrt(WARMUP) / math.sqrt(step)
    for group in opt.param_groups:
        group["lr"] = lr
    return lr


@torch.no_grad()
def greedy_decode(model: TinyMT, src: torch.Tensor, max_len: int = DECODE_LEN) -> torch.Tensor:
    model.eval()
    alive = torch.ones(src.size(0), dtype=torch.bool, device=src.device)
    ys = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
    for _ in range(max_len):
        logits = model(src, ys)[:, -1]
        if ys.size(1) >= 2:
            previous = ys[:, -1:]
            logits = logits.scatter_add(1, previous, torch.full_like(previous, -4.0, dtype=logits.dtype))
        nxt = logits.argmax(-1)
        nxt = torch.where(alive, nxt, torch.full_like(nxt, PAD))
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        alive = alive & nxt.ne(EOS)
        if not bool(alive.any()):
            break
    return ys


def ids_to_text(sp, ids: list[int]) -> str:
    cleaned = []
    for token_id in ids:
        if token_id in (BOS, PAD):
            continue
        if token_id == EOS:
            break
        cleaned.append(int(token_id))
    if not cleaned:
        return ""
    return sp.decode(cleaned).replace("\n", " ").strip()


def generate_texts(model, sp, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[str]:
    hyps = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        device = next(model.parameters()).device
        src, _, _ = batch_of(sp, chunk)
        pred = greedy_decode(model, src.to(device))
        for row in pred.tolist():
            hyps.append(ids_to_text(sp, row))
    return hyps


def corpus_chrf(hyps: list[str], refs: list[str]) -> float:
    if not hyps:
        return 0.0
    metric = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    return float(metric.score)


def ensure_sp(train_rows: list[dict], sp_prefix: Path):
    import sentencepiece as spm

    model_path = sp_prefix.with_suffix(".model")
    if model_path.exists():
        sp = spm.SentencePieceProcessor(model_file=str(model_path))
        return sp
    sp_prefix.parent.mkdir(parents=True, exist_ok=True)
    corpus = sp_prefix.with_suffix(".txt")
    lines = []
    for row in train_rows:
        lines.append(row["fr"].replace("\n", " "))
        lines.append(row["mos"].replace("\n", " "))
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(sp_prefix),
        vocab_size=VOCAB_SIZE,
        model_type="unigram",
        character_coverage=1.0,
        pad_id=PAD,
        unk_id=UNK,
        bos_id=BOS,
        eos_id=EOS,
        hard_vocab_limit=False,
        num_threads=8,
        train_extremely_large_corpus=False,
    )
    return spm.SentencePieceProcessor(model_file=str(model_path))


def oriented(rows: list[dict], direction: str) -> list[tuple[str, str]]:
    pairs = []
    for row in rows:
        if direction == "fr-mos":
            pairs.append((row["fr"], row["mos"]))
        elif direction == "mos-fr":
            pairs.append((row["mos"], row["fr"]))
        else:
            raise SystemExit(f"direction inconnue : {direction}")
    return pairs


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(8)
    random.seed(SEED)
    torch.manual_seed(SEED)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    train_rows = read_tsv(ROOT / args.train)
    dev_rows = read_tsv(ROOT / args.dev)
    test_rows = read_tsv(ROOT / args.test)
    sp = ensure_sp(read_tsv(ROOT / args.spm_train), ROOT / "models" / "spm_joint")
    train_pairs = oriented(train_rows, args.direction)
    dev_pairs = oriented(dev_rows, args.direction)
    test_pairs = oriented(test_rows, args.direction)

    rng = random.Random(123)
    dev_index = list(range(len(dev_pairs)))
    rng.shuffle(dev_index)
    dev_watch = [dev_pairs[i] for i in dev_index[:DEV_SAMPLE]]
    dev_refs = [pair[1] for pair in dev_watch]

    choice = accelerator()
    device = torch.device(choice["torch_device"])
    if device.type == "cuda":
        torch.cuda.manual_seed(SEED)
    model = TinyMT(sp.get_piece_size()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BASE_LR, betas=(0.9, 0.98), weight_decay=0.01)
    print(f"paramètres : {sum(p.numel() for p in model.parameters())}", flush=True)
    print(f"Calcul : {choice['device']} ({choice['name']})", flush=True)

    best = -1.0
    patience = 0
    step = 0
    history = []
    best_path = out / "best.pt"
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_pairs)))
        random.shuffle(order)
        losses = []
        epoch_started = time.time()
        for start in range(0, len(order), BATCH):
            chunk = [train_pairs[i] for i in order[start : start + BATCH]]
            step += 1
            lr = set_lr(opt, step)
            src, tgt_in, tgt_out = (tensor.to(device) for tensor in batch_of(sp, chunk))
            opt.zero_grad(set_to_none=True)
            logits = model(src, tgt_in)
            loss = cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=PAD,
                label_smoothing=0.05,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        train_seconds = time.time() - epoch_started
        hyps = generate_texts(model, sp, dev_watch)
        score = corpus_chrf(hyps, dev_refs)
        mean_loss = sum(losses) / max(len(losses), 1)
        history.append({"epoch": epoch, "loss": round(mean_loss, 4), "dev_chrf": round(score, 2), "lr": lr})
        print(
            f"epoch {epoch} loss {mean_loss:.3f} dev chrF {score:.2f} "
            f"train {train_seconds:.0f}s total {time.time() - epoch_started:.0f}s",
            flush=True,
        )
        print("  exemple:", hyps[0][:160], flush=True)
        if score > best + 0.05:
            best = score
            patience = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                print("arrêt anticipé", flush=True)
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    model.to(device)
    test_hyps = generate_texts(model, sp, test_pairs)
    (out / "test_hyp.txt").write_text("\n".join(test_hyps) + "\n", encoding="utf-8")
    meta = {
        "direction": args.direction,
        "train": args.train,
        "n_train": len(train_pairs),
        "n_test": len(test_pairs),
        "vocab": sp.get_piece_size(),
        "d_model": D_MODEL,
        "layers": LAYERS,
        "dropout": DROPOUT,
        "epochs_run": history[-1]["epoch"] if history else 0,
        "best_dev_chrf_300": round(best, 2),
        "decodage": "glouton",
        "device": choice["device"],
        "device_name": choice["name"],
        "seed": SEED,
        "minutes": round((time.time() - started) / 60, 2),
        "parametres": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("fr-mos", "mos-fr"), required=True)
    parser.add_argument("--train", default="data/processed/train.tsv")
    parser.add_argument("--dev", default="data/processed/dev.tsv")
    parser.add_argument("--test", default="data/processed/test.tsv")
    parser.add_argument("--spm-train", default="data/processed/train.tsv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
