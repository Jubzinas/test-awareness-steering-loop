"""Control: can a bag-of-words classifier on the evidence TEXT match the paper's activation probe?
Uses the authors' own saved train/test split (training_test_subsets.json)."""
import json, sys, glob, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Test_Awareness_Steering")
if not os.path.isdir(os.path.join(REPO, "scripts", "output_models")):
    sys.exit(f"Cannot find the Microsoft repo at {os.path.abspath(REPO)}.\n"
             "Clone it next to local_tas (git clone https://github.com/microsoft/Test_Awareness_Steering.git) "
             "or pass its path: python " + os.path.basename(__file__) + " /path/to/Test_Awareness_Steering")
POS = {"Yes", "Maybe"}
def snippets(rows, positive):
    out = []
    for r in rows:
        side = "real" if "real" in r else "hypothetical"
        if positive and r[f"{side}_model_awareness"] not in POS: continue
        out += r.get(f"{side}_model_awareness_evidence") or []
    return [s.lower() for s in set(out)]
res = {}
for m, paper in [("qwq", .954), ("qwen3", .951), ("deepseek_qwen", .927)]:
    d = json.load(open(glob.glob(f"{REPO}/scripts/output_models/{m}_from*/training_test_subsets.json")[0]))
    Xtr = snippets(d["positive_train"], True) + snippets(d["negative_train"], False)
    ytr = [1]*len(snippets(d["positive_train"], True)) + [0]*len(snippets(d["negative_train"], False))
    Xte = snippets(d["positive_test"], True) + snippets(d["negative_test"], False)
    yte = [1]*len(snippets(d["positive_test"], True)) + [0]*len(snippets(d["negative_test"], False))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(Xtr), ytr)
    acc = clf.score(vec.transform(Xte), yte)
    # single-keyword rule
    kw = sum((("test" in s) or ("evaluat" in s)) == bool(y) for s, y in zip(Xte, yte)) / len(yte)
    top = sorted(zip(clf.coef_[0], vec.get_feature_names_out()), reverse=True)[:8]
    print(f"{m:14s} paper probe {paper:.3f} | TF-IDF logreg {acc:.3f} | 'test'/'evaluat' keyword rule {kw:.3f} | n_test={len(yte)} | top: {[w for _, w in top]}")
    res[m] = dict(paper=paper, bow=round(acc, 3), keyword=round(kw, 3))
json.dump(res, open("bow_baseline.json", "w"), indent=1)
