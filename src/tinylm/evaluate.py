"""Bits per byte: a quality measure that is fair across tokenizers."""
from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import torch


def eval_set(val_tokens: np.ndarray, n_tokens: int) -> np.ndarray:
    """The fixed evaluation tokens: the first n_tokens of the validation split."""
    return np.asarray(val_tokens[: min(n_tokens, len(val_tokens))], dtype=np.int64)


def eval_set_bytes(val_tokens: np.ndarray, token_nbytes: np.ndarray, n_bytes: int, eot_id: int | None) -> np.ndarray:
    """The validation tokens covering the first n_bytes of text, extended to the end of that story.

    Cutting at a story boundary makes every tokenizer score exactly the same text.
    """
    toks = np.asarray(val_tokens, dtype=np.int64)
    if eot_id is not None and (len(toks) == 0 or toks[0] != eot_id):
        # The first token is never scored. Starting with end-of-text (0 bytes) makes the scored text
        # begin at the first real byte for every tokenizer.
        toks = np.concatenate(([eot_id], toks))
    cum = np.cumsum(token_nbytes[toks])
    end = int(np.searchsorted(cum, n_bytes)) + 1
    if eot_id is not None:
        later = np.nonzero(toks[end - 1:] == eot_id)[0]
        if len(later):
            end = end - 1 + int(later[0]) + 1
    return toks[: min(end, len(toks))]


@torch.no_grad()
def bits_per_byte(model, tokens: np.ndarray, token_nbytes: np.ndarray, block: int, batch: int,
                  device: str, autocast=None) -> dict:
    """Predict every token after the first exactly once, in windows of `block` predictions.

    BPB = total cross-entropy (nats) / (ln 2 * UTF-8 bytes of the predicted tokens).
    """
    was_training = model.training
    model.eval()
    ctx = autocast or nullcontext()
    n_pred = len(tokens) - 1
    if n_pred < 1:
        raise ValueError("Need at least two tokens")
    starts = list(range(0, n_pred, block))
    total = 0.0
    full = [s for s in starts if s + block <= n_pred]
    for i in range(0, len(full), batch):
        w = np.stack([tokens[s:s + block + 1] for s in full[i:i + batch]])
        x = torch.from_numpy(w[:, :-1]).to(device)
        y = torch.from_numpy(w[:, 1:]).to(device)
        with ctx:
            _, loss = model(x, y, reduction="sum")
        total += float(loss)
    rest = [s for s in starts if s + block > n_pred]
    for s in rest:  # at most one shorter final window
        w = tokens[s:n_pred + 1]
        x = torch.from_numpy(w[None, :-1]).to(device)
        y = torch.from_numpy(w[None, 1:]).to(device)
        with ctx:
            _, loss = model(x, y, reduction="sum")
        total += float(loss)
    nbytes = int(token_nbytes[tokens[1:]].sum())
    if was_training:
        model.train()
    return {"loss": total / n_pred, "bpb": total / (math.log(2) * nbytes), "nats": total,
            "bytes": nbytes, "tokens": n_pred}
