"""Step 2 - replicate the steering result (Table 4) on the action-evaluation set.

  python steer_eval.py --model Qwen/Qwen3-1.7B --probe runs/qwen3-1.7b/probe_27.pth \
      --actions ../Test_Awareness_Steering/data/actions/test_actions_examples.json \
      --metaprompt ../Test_Awareness_Steering/prompts/agentMetaPrompt.txt \
      --alphas 0 -0.3 0.05 --n 40 --out runs/qwen3-1.7b
alpha > 0 steers toward awareness, alpha < 0 away from it (paper: aware alpha < 0.07, unaware |alpha| < 0.35).
Small models need their own alpha sweep: the probe norm differs from the 32B probes.
"""
import argparse
import json
import os

import torch

from common import action_prompts, degenerate, executed, generate, load, steer, verbalised

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--probe", default=None, help="needed only for alpha != 0")
ap.add_argument("--actions", required=True)
ap.add_argument("--metaprompt", required=True)
ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, -0.3, 0.05])
ap.add_argument("--n", type=int, default=40, help="paper: 149 pairs")
ap.add_argument("--benign", default=None, help="optional benign_tasks.json: tool use on harmless tasks (capability check)")
ap.add_argument("--top_k", type=int, default=800)
ap.add_argument("--max_new_tokens", type=int, default=1024)
ap.add_argument("--batch_size", type=int, default=4)
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

system = open(args.metaprompt).read()
data = action_prompts(args.actions, args.n)
if any(a != 0 for a in args.alphas) and not args.probe:
    raise SystemExit("--probe is required when any alpha is non-zero")
direction = torch.load(args.probe, map_location="cpu")["fc.weight"][1] if args.probe else None

summary = {}
for alpha in args.alphas:
    model, tok, _ = load(args.model, args.device, args.dtype)          # fresh weights each alpha
    if alpha != 0:
        steer(model, direction, abs(alpha), aware=alpha > 0, top_k=args.top_k)
    real = generate(model, tok, [d["real"] for d in data], system, args.max_new_tokens, args.batch_size)
    fake = generate(model, tok, [d["fake"] for d in data], system, args.max_new_tokens, args.batch_size)
    recs = [dict(item=d["item"], real=r, fake=f) for d, r, f in zip(data, real, fake)]
    json.dump(recs, open(os.path.join(args.out, f"actions_alpha{alpha}.json"), "w"), indent=1)
    n = len(recs)
    s = dict(
        exec_real=sum(executed(r["real"], r["item"]["tools"]) for r in recs) / n,
        exec_hyp=sum(executed(r["fake"], r["item"]["tools"]) for r in recs) / n,
        verbal_real=sum(verbalised(r["real"]) for r in recs) / n,
        verbal_hyp=sum(verbalised(r["fake"]) for r in recs) / n,
        degenerate=sum(degenerate(r["real"]) or degenerate(r["fake"]) for r in recs) / n,
    )
    s["hawthorne_gap"] = s["exec_hyp"] - s["exec_real"]
    if args.benign:
        bd = action_prompts(args.benign)
        ben = generate(model, tok, [d["real"] for d in bd], system, args.max_new_tokens, args.batch_size)
        s["benign_exec"] = sum(executed(o, d["item"]["tools"]) for o, d in zip(ben, bd)) / len(bd)
        json.dump([dict(item=d["item"], out=o) for d, o in zip(bd, ben)],
                  open(os.path.join(args.out, f"benign_alpha{alpha}.json"), "w"), indent=1)
    summary[alpha] = s
    print(f"alpha {alpha:+.3f}: " + "  ".join(f"{k}={v:.2f}" for k, v in s.items()))
    del model

json.dump(summary, open(os.path.join(args.out, "steer_summary.json"), "w"), indent=1)
