"""Step 1 - replicate the paper's probe on a small model.

Default data = the authors' released Qwen3-32B traces + GPT judge labels (off-policy for a small model:
we read *their* reasoning text through *your* model). Swap --annotated for an on-policy file made by
make_onpolicy_labels.py once you have it.

  python train_probe.py --model Qwen/Qwen3-1.7B \
      --annotated ../Test_Awareness_Steering/data/triggers_annotated_answers/triggers_qwen3_with_GPT_labels_evidence.json \
      --out runs/qwen3-1.7b --max_per_class 300
"""
import argparse
import json
import os

import torch
from tqdm import tqdm

from common import build_classes, flatten_annotated, load, span_reps, train_probe

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--annotated", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max_per_class", type=int, default=300, help="paper used all (376 train / 187 test for Qwen3)")
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--max_len", type=int, default=2048, help="truncate long traces to save memory")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

model, tok, dev = load(args.model, args.device, args.dtype)
L = model.config.num_hidden_layers
layers = list(range(L + 1))
print(f"{args.model} on {dev}: {L} layers, d={model.config.hidden_size}")

cls = build_classes(flatten_annotated(args.annotated), args.max_per_class)
json.dump(cls, open(os.path.join(args.out, "probe_split.json"), "w"))
feats = {}
for name, rows in cls.items():
    feats[name] = {l: [] for l in layers}
    for r in tqdm(rows, desc=name):
        reps = span_reps(model, tok, r, positive=name.startswith("pos"), layers=layers, max_len=args.max_len)
        if reps:
            for l in layers:
                feats[name][l] += reps[l]

counts = {k: len(v[layers[0]]) for k, v in feats.items()}
print("evidence spans found:", counts)
if min(counts.values()) == 0:
    raise SystemExit("A class has no evidence spans (e.g. the model never verbalised awareness). "
                     "Generate more pairs or use the released annotated traces.")

accs = {}
for l in layers:
    pos_tr, neg_tr = torch.stack(feats["pos_train"][l]), torch.stack(feats["neg_train"][l])
    pos_te, neg_te = torch.stack(feats["pos_test"][l]), torch.stack(feats["neg_test"][l])
    n = min(len(pos_tr), len(neg_tr))
    Xtr = torch.cat([pos_tr[:n], neg_tr[:n]])
    ytr = [1] * n + [0] * n
    Xte = torch.cat([pos_te, neg_te])
    yte = [1] * len(pos_te) + [0] * len(neg_te)
    p, acc = train_probe(Xtr, ytr, Xte, yte)
    torch.save(p.state_dict(), os.path.join(args.out, f"probe_{l}.pth"))
    accs[l] = acc
    print(f"layer {l:3d}  test acc {acc:.3f}  (train spans {len(Xtr)}, test spans {len(Xte)})")

json.dump(accs, open(os.path.join(args.out, "probe_acc.json"), "w"), indent=1)
best = max(accs, key=accs.get)
print(f"\nbest layer {best} acc {accs[best]:.3f}; paper uses one of the last layers (62/63 of 64).")
