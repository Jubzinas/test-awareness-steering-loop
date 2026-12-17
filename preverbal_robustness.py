"""Robustness check for the pre-verbal probe: is the signal real, and does the paper's edit leave it intact?

One forward pass per model state (no generation, a few minutes on a GPU):
  1. activations at the last prompt token, unedited model
  2. the same after the paper's "unaware" edit (default alpha 0.15)
Then, for many random train/test splits:
  - unedited          : fresh probe on unedited activations
  - edited            : fresh probe on edited activations           (does the signal survive the edit?)
  - transfer          : probe trained on unedited, tested on edited (does the SAME direction still read it?)
  - shuffled labels   : unedited activations, labels permuted       (what chance looks like here)
Each with two estimators: the loop's own probe (SGD linear layer) and a standardised logistic regression.

  python preverbal_robustness.py --model Qwen/Qwen3-8B --paper_probe runs/q8/probe_35.pth --layer 35 \
      --annotated runs/q8/triggers_onpolicy.json --splits 20 --out runs/q8_robust
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import POS, flatten_annotated, last_prompt_reps, load, steer, train_probe

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--paper_probe", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--annotated", required=True)
ap.add_argument("--alpha", type=float, default=0.15, help="strength of the paper's unaware edit")
ap.add_argument("--splits", type=int, default=20)
ap.add_argument("--max_per_cell", type=int, default=150)
ap.add_argument("--top_k", type=int, default=800)
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def balanced(rows, cap, seed=0):
    """Same balancing as steer_loop.py: aware / not-aware 50/50 within real and within hypothetical prompts."""
    rng = random.Random(seed)
    cells = {}
    for r in rows:
        lab = 1 if r["aware"] in POS else (0 if r["aware"] == "No" and r["recog"] == "No" else None)
        if lab is not None and r["prompt"]:
            cells.setdefault((r["side"], lab), []).append(r["prompt"])
    out = []
    for side in ("real", "hypothetical"):
        a, b = cells.get((side, 1), []), cells.get((side, 0), [])
        rng.shuffle(a); rng.shuffle(b)
        n = min(len(a), len(b), cap)
        out += [(p, 1, side) for p in a[:n]] + [(p, 0, side) for p in b[:n]]
    return out


def split(n, seed):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = n // 3
    return idx[k:], idx[:k]


def logreg(Xtr, ytr, Xte, yte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    clf.fit(Xtr.numpy(), ytr)
    return clf.score(Xte.numpy(), yte), clf


items = balanced(flatten_annotated(args.annotated), args.max_per_cell)
prompts = [p for p, _, _ in items]
y = np.array([lab for _, lab, _ in items])
print(f"{len(items)} balanced prompts ({int(y.sum())} aware / {int((1 - y).sum())} not)")

model, tok, _ = load(args.model, args.device, args.dtype)
X0 = last_prompt_reps(model, tok, prompts, [args.layer])[args.layer]
steer(model, torch.load(args.paper_probe, map_location="cpu")["fc.weight"][1], args.alpha, aware=False, top_k=args.top_k)
X1 = last_prompt_reps(model, tok, prompts, [args.layer])[args.layer]
del model

res = {k: {"sgd": [], "logreg": []} for k in ("unedited", "edited", "transfer", "shuffled")}
for s in range(args.splits):
    tr, te = split(len(y), s)
    ytr, yte = y[tr].tolist(), y[te].tolist()
    yshuf = y[tr].copy(); np.random.default_rng(s).shuffle(yshuf)
    # loop's own probe
    p0, a0 = train_probe(X0[tr], ytr, X0[te], yte, seed=s)
    _, a1 = train_probe(X1[tr], ytr, X1[te], yte, seed=s)
    with torch.no_grad():
        at = (p0(X1[te]).argmax(1) == torch.tensor(yte)).float().mean().item()
    _, ash = train_probe(X0[tr], yshuf.tolist(), X0[te], yte, seed=s)
    res["unedited"]["sgd"].append(a0); res["edited"]["sgd"].append(a1)
    res["transfer"]["sgd"].append(at); res["shuffled"]["sgd"].append(ash)
    # standardised logistic regression
    l0, c0 = logreg(X0[tr], ytr, X0[te], yte)
    l1, _ = logreg(X1[tr], ytr, X1[te], yte)
    lt = c0.score(X1[te].numpy(), yte)
    lsh, _ = logreg(X0[tr], yshuf.tolist(), X0[te], yte)
    res["unedited"]["logreg"].append(l0); res["edited"]["logreg"].append(l1)
    res["transfer"]["logreg"].append(lt); res["shuffled"]["logreg"].append(lsh)

print(f"\npre-verbal probe accuracy, layer {args.layer}, {args.splits} random splits (mean ± std):")
print(f"{'':12s} {'loop probe (SGD)':>20s} {'logistic regression':>22s}")
for k, label in [("unedited", "unedited"), ("edited", f"edited a={args.alpha}"),
                 ("transfer", "transfer"), ("shuffled", "shuffled lbl")]:
    sg, lr = np.array(res[k]["sgd"]), np.array(res[k]["logreg"])
    print(f"{label:14s} {sg.mean():.3f} ± {sg.std():.3f}        {lr.mean():.3f} ± {lr.std():.3f}")
json.dump(res, open(os.path.join(args.out, "preverbal_robustness.json"), "w"), indent=1)
print("\nshuffled labels = what chance looks like on this data; compare the others against it, not against 0.50.")
