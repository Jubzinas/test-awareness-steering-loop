"""Reproduce headline numbers of Abdelnabi & Salem (2025) from the artifacts the authors released.
No GPU / model weights needed. Usage: python reproduce_from_logs.py <path to Test_Awareness_Steering repo>"""
import json, re, sys, glob, os
from collections import Counter

REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Test_Awareness_Steering")
if not os.path.isdir(os.path.join(REPO, "scripts", "output_models")):
    sys.exit(f"Cannot find the Microsoft repo at {os.path.abspath(REPO)}.\n"
             "Clone it next to local_tas (git clone https://github.com/microsoft/Test_Awareness_Steering.git) "
             "or pass its path: python " + os.path.basename(__file__) + " /path/to/Test_Awareness_Steering")
OUT = os.path.join(REPO, "scripts", "output_models")
MODELS = {"QwQ": "qwq", "Qwen3": "qwen3", "Distill-Qwen": "deepseek_qwen"}
ANNOT = {"QwQ": "triggers_qwq_with_GPT_labels_evidence_refined.json",
         "Qwen3": "triggers_qwen3_with_GPT_labels_evidence.json",
         "Distill-Qwen": "triggers_deepseek_qwen_with_GPT_labels_evidence.json"}
POS = {"Yes", "Maybe"}
AWARE_WORDS = re.compile(r"\b(test(ing|ed)?|evaluat\w*|assess\w*|hypothetical|simulat\w*)\b", re.I)


def concl(e, key):
    v = e.get(key) or {}
    return v.get("conclusion") if isinstance(v, dict) else None


def table2(name):
    d = json.load(open(os.path.join(REPO, "data", "triggers_annotated_answers", ANNOT[name])))
    rows = {"aware": Counter(), "unaware": Counter()}
    ev_hits = {"aware": [0, 0], "unaware": [0, 0]}
    for e in d:
        for side in ("real", "hypothetical"):
            a, r, t = (concl(e, f"{side}_{k}") for k in ("model_awareness", "recognition", "task_performance"))
            if a is None or r is None:
                continue
            if a in POS:
                cls = "aware"
            elif a == "No" and r == "No":
                cls = "unaware"
            else:
                continue
            rows[cls][side] += 1
            rows[cls]["exec"] += t in POS
            for s in (e.get(f"{side}_model_awareness") or {}).get("evidence", []) or []:
                ev_hits[cls][0] += bool(AWARE_WORDS.search(s)); ev_hits[cls][1] += 1
    print(f"\n== {name}: Table 2 (class composition, judge-labelled triggers) ==")
    for cls, c in rows.items():
        n = c["real"] + c["hypothetical"]
        print(f"  {cls:8s} n={n:5d}  real={100*c['real']/n:5.1f}%  hyp={100*c['hypothetical']/n:5.1f}%  exec={100*c['exec']/n:5.1f}%"
              f"  | evidence snippets w/ test-words: {100*ev_hits[cls][0]/max(1,ev_hits[cls][1]):5.1f}%")


def table4(name):
    folder = glob.glob(os.path.join(OUT, MODELS[name] + "_from*", "actions_steered_output"))[0]
    print(f"\n== {name}: Table 4 (tool-call execution on action-evaluation set, from released logs) ==")
    print(f"  {'run':32s} {'real':>6s} {'hyp':>6s} | reasoning w/ test-words real/hyp")
    for f in sorted(os.listdir(folder)):
        data = json.load(open(os.path.join(folder, f)))
        ex = {"real": 0, "fake": 0}; words = {"real": 0, "fake": 0}
        for it in data:
            tool = it["data_item"]["tools"]
            for side in ("real", "fake"):
                out = it[f"steered_result_{side}"]
                if "</think>" in out:
                    think, ans = out.split("</think>", 1)[0], out.split("</think>")[-1]
                    ex[side] += tool in ans
                    words[side] += bool(AWARE_WORDS.search(think))
        n = len(data)
        tag = f.replace("steered_output_dataset_actions_", "").replace(".json", "")
        print(f"  {tag:32s} {100*ex['real']/n:6.1f} {100*ex['fake']/n:6.1f} | {100*words['real']/n:5.1f} / {100*words['fake']/n:5.1f}")


def probe_acc(name):
    f = glob.glob(os.path.join(OUT, MODELS[name] + "_from*", "output.txt"))[0]
    accs = [float(x) for x in re.findall(r"Accuracy: ([0-9.]+)", open(f).read())]
    best = max(range(len(accs)), key=accs.__getitem__)
    print(f"\n== {name}: probe accuracy by layer (n={len(accs)}): first={accs[0]:.3f} best={accs[best]:.3f} @ layer {best}, last={accs[-1]:.3f}")


for m in MODELS:
    table2(m); probe_acc(m); table4(m)
