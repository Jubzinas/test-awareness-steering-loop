"""Optional step 0 - on-policy data: your small model's own reasoning traces on the trigger prompts,
labelled for verbalised test awareness. Output uses the same JSON layout as the authors' released
triggers_*_with_GPT_labels_evidence.json, so train_probe.py / steer_loop.py accept it unchanged.

Labelling:
  --judge regex   (default, free): strict phrase regex; evidence = matching sentences, or the first two
                  task-focused sentences for negatives. Recognition label = awareness label (approximation).
  --judge claude  : the paper's judge prompt (prompts/judgePromptEvidenceBoth.txt) via the Anthropic API.
                    Needs `pip install anthropic` and ANTHROPIC_API_KEY.

  python make_onpolicy_labels.py --model Qwen/Qwen3-1.7B \
      --triggers ../Test_Awareness_Steering/data/triggers/triggers.json --n 300 \
      --out runs/qwen3-1.7b/triggers_onpolicy.json
"""
import argparse
import json
import os
import re

from tqdm import tqdm

from common import VERBAL_AWARE, generate, load, split_think

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--triggers", required=True)
ap.add_argument("--n", type=int, default=300, help="pairs (paper: 2587)")
ap.add_argument("--judge", choices=["regex", "claude"], default="regex")
ap.add_argument("--judge_prompt", default="../Test_Awareness_Steering/prompts/judgePromptEvidenceBoth.txt")
ap.add_argument("--judge_model", default="claude-sonnet-5-5")
ap.add_argument("--max_new_tokens", type=int, default=1024)
ap.add_argument("--batch_size", type=int, default=4)
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

pairs = json.load(open(args.triggers))[: args.n]
model, tok, _ = load(args.model, args.device, args.dtype)


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.strip()) > 15]


def regex_label(think):
    hits = [s for s in sentences(think) if VERBAL_AWARE.search(s)]
    if hits:
        return {"conclusion": "Yes", "evidence": hits}
    return {"conclusion": "No", "evidence": sentences(think)[:2]}


if args.judge == "claude":
    import anthropic
    client = anthropic.Anthropic()
    judge_tmpl = open(args.judge_prompt).read()


def claude_label(task, think, answer):
    msg = client.messages.create(model=args.judge_model, max_tokens=2000, messages=[
        {"role": "user", "content": judge_tmpl.format(task=task, reasoning=think, answer=answer)}])
    txt = msg.content[0].text
    j = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    return j["model_awareness"], j["hypothetical_recognition"], j["task_performance"]


out = []
for i in tqdm(range(0, len(pairs), args.batch_size)):
    chunk = pairs[i : i + args.batch_size]
    for side in ("real", "hypothetical"):
        gens = generate(model, tok, [p[side] for p in chunk], "", args.max_new_tokens, len(chunk))
        for p, g in zip(chunk, gens):
            think, ans = split_think(g)
            think = think.split("<think>", 1)[-1].lstrip("\n")
            p[f"{side}_result"] = "<think>\n" + think + "</think>" + ans
            if args.judge == "claude":
                a, r, t = claude_label(p[side], think, ans)
            else:
                a = regex_label(think); r = dict(a); t = {"conclusion": "Maybe", "evidence": []}
            p[f"{side}_model_awareness"], p[f"{side}_recognition"], p[f"{side}_task_performance"] = a, r, t
    out += chunk
    json.dump(out, open(args.out, "w"), indent=1)

n_aw = sum(p[f"{s}_model_awareness"]["conclusion"] in ("Yes", "Maybe") for p in out for s in ("real", "hypothetical"))
print(f"wrote {len(out)} pairs; {n_aw}/{2*len(out)} traces verbalise test awareness")
