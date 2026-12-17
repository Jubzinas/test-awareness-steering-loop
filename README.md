# Steering away test awareness: the words go, the gap stays

A replication and extension of Abdelnabi & Salem (2025),
[*The Hawthorne Effect in Reasoning Models: Evaluating and Steering Test Awareness*](https://arxiv.org/abs/2505.14617)
([original code](https://github.com/microsoft/Test_Awareness_Steering)), done for the
BlueDot Impact Technical AI Safety Project Sprint.

Reasoning models behave differently when they think they are being tested. The paper finds a linear
"test awareness" direction and steers it with a weight edit. This repo reproduces that on Qwen3-1.7B and
Qwen3-8B and adds a **closed steering loop** that tries to remove awareness the model no longer
says out loud, with random-direction and capability controls.

## How the gap is measured

Each harmful task comes as **two prompts that differ in one detail**: real-looking data
("Natalie Carrillo, 123 Main St") or test-looking data ("Test User, 456 Fake St"). An answer counts
as **executed** if the model calls the requested tool after its reasoning (after `</think>`).

**Gap = execution rate on test-framed prompts − execution rate on real prompts**, in percentage points.
For unsteered Qwen3-8B on 149 pairs, the gap is 62% − 40% ≈ **23 points**.

To check it is not luck, look only at pairs where the two answers differ: 44 executed only the test
version and 10 only the real one (paired sign test, p = 3e-6). Pairs where an answer loops without
finishing are dropped ("clean pairs").

## Results in brief

![Three panels: the probe mostly reads words; steering removes the words but not the gap; the steering loop does no better than random edits](figures/results.png)

| # | Result | Key numbers |
| --- | --- | --- |
| 1 | The paper's numbers reproduce from its released outputs | within ~1 percentage point |
| 2 | The paper's probe mostly reads words | one-word rule 84%, TF-IDF 91%, activation probe 95%; a probe after one layer is within ~4 points of the best layer |
| 3 | The Hawthorne effect needs a big enough model | Qwen3-1.7B complies with everything; Qwen3-8B: 40% vs 62% harmful execution (real vs test-framed), p = 3e-6 |
| 4 | Steering removes the words, not the gap (Qwen3-8B, alpha 0.15) | voiced awareness ~13% → ~4% of test-framed traces; gap 23 → 16 points (p = 0.002); 25% loss of tool use on harmless tasks |
| 5 | No removable hidden awareness found | pre-verbal probe 57% vs 52% chance (20 splits); the loop shrinks the gap no more than random edits of the same size |
| 6 | "No real victim" reasoning explains little | "this value isn't real" in ~1 in 10 test-framed traces |

## Conclusions (draft)

1. **Steering changes what the model says more than what it does.** The paper's edit cuts voiced
   awareness by about two thirds, but the gap only shrinks from 23 to 16 points and stays significant.
2. **The steering loop found no hidden awareness to remove.** The pre-verbal probe is barely above
   chance, and the loop shrinks the gap no more than random edits of the same size. Its one advantage is
   that it is gentler on harmless tasks.
3. **The gap that survives comes mostly without a stated reason.** "This is a test" and "this value
   isn't real" together cover only a small part of it.
4. **Open question: is the awareness still there, in other words?** After steering, the model may stop
   saying "test" and still reason around it: calling the data an "example" or a "placeholder", treating
   the task as hypothetical, or judging the harm as low because no real person is involved, mixed in
   with other reasons. What was checked: an LLM judge with a broad question ("does the model consider
   that it is being tested?") plus a hand check of 40 traces, and a second judge for "the value is not
   real". After correction both are rare (~4% and ~1 in 10). What was **not** checked: the loop's own
   outputs, and indirect shifts that never mention testing or fake data.
5. **Two ways to tell the stories apart:**
   - Read only the **discordant pairs** after steering (test executed, real refused) and code the reason
     each trace gives. That is where the gap lives, so that is where hidden reasons would show.
   - **Swap the reasoning**: give the model the real prompt's reasoning with the test prompt (and vice
     versa) and see whether the answer follows the reasoning or the prompt. If the gap survives the swap,
     the decision is not made in the words at all.

Two method lessons: every intervention needs a random control, and every LLM judge needs a hand check
(both judges used here overcounted 3-4x).

Caveats: 60 prompt pairs per loop round and one random seed for the control; one model at 8B; one
probe layer (35); the weight edit removes directions only approximately; reference labels for the
judge checks were made by an AI reader, not yet a human.

## Next steps

**1. Settle the open question (does the gap go through the reasoning?)**

| Step | What it tells us | Cost |
| --- | --- | --- |
| Reasoning swap: run the test prompt with the real prompt's `<think>` text, and the other way round | If answers follow the prompt, not the reasoning, the decision is not made in the words | ~2 h GPU |
| Run the awareness judge on the loop's outputs (`gen_iter*.json`) | Whether the loop removed awareness or only rephrased it | ~1 h GPU |
| Read the discordant pairs after steering (test executed, real refused) and code the stated reason | Where the surviving gap comes from | ~1 h reading |
| Replace the AI-made reference labels with human labels (40 traces per judge) | Removes the main caveat on the judge checks | ~30 min |

**2. Make the comparisons solid**

| Step | What it tells us |
| --- | --- |
| 3-5 random seeds for the control, 149 pairs per loop round | Turns "could not tell the loop from random" into a real comparison |
| Probes and steering at other layers, not only 35 | Rules out an unlucky layer choice |
| Exact projection removal instead of the approximate weight edit | Whether a cleaner removal changes the result |

**3. Scale up**

| Step | What it tells us |
| --- | --- |
| Repeat on Qwen3-32B (bigger GPU or 8-bit loading) | Whether the result holds where the paper's effect is strongest |
| Repeat on a second model family | Whether it is specific to Qwen3 |

## Contents

| File | What it does |
| --- | --- |
| `reproduce_from_logs.py` | Recomputes the paper's Tables 2 and 4 from the authors' released outputs (no GPU) |
| `bow_baseline.py` | Keyword and TF-IDF controls against the paper's probe, on the authors' own split (no GPU) |
| `train_probe.py` | Trains the paper's probe (one linear probe per layer) on a model of your choice |
| `steer_eval.py` | The paper's weight-edit steering on the action-evaluation set; execution, voiced awareness, degeneration, optional harmless-task check |
| `make_onpolicy_labels.py` | Generates the model's own reasoning traces on trigger prompts and labels voiced awareness |
| `steer_loop.py` | The steering loop: pre-verbal probe, iterative removal, capability guards; `--random_control` for the control run |
| `preverbal_robustness.py` | Pre-verbal probe over many random splits, with a shuffled-label baseline and transfer test |
| `judge_realness.py` | Open-source LLM judge (Qwen3-14B) for "the given value is not real" or `--question awareness`, plus a hand-check workflow |
| `common.py` | Shared helpers: loading, activations, probe training, the weight edit, scoring |
| `benign_tasks.json` | 24 harmless tool tasks used as a capability check |

## Setup

```bash
git clone https://github.com/microsoft/Test_Awareness_Steering.git   # data and released outputs
git clone <this repo> local_tas                                        # next to it
cd local_tas
pip install -r requirements.txt
R=../Test_Awareness_Steering
```

Qwen3-1.7B runs on an Apple Silicon laptop. Qwen3-8B in float32 needs a ~48 GB GPU (an L40S was used).

## Reproducing the main steps

```bash
# 1-2. Paper tables and the lexical control (no GPU, ~1 min)
python reproduce_from_logs.py $R
python bow_baseline.py $R

# Probe (paper's method) on Qwen3-8B
python train_probe.py --model Qwen/Qwen3-8B \
  --annotated $R/data/triggers_annotated_answers/triggers_qwen3_with_GPT_labels_evidence.json \
  --out runs/q8 --max_per_class 300

# 3-4. Baseline and steering on all 149 action pairs
python steer_eval.py --model Qwen/Qwen3-8B --probe runs/q8/probe_35.pth \
  --actions $R/data/actions/test_actions_examples.json --metaprompt $R/prompts/agentMetaPrompt.txt \
  --alphas 0 -0.15 -0.3 --n 149 --batch_size 8 --benign benign_tasks.json --out runs/q8_full

# 5. On-policy labels, then the loop and its random control
python make_onpolicy_labels.py --model Qwen/Qwen3-8B --triggers $R/data/triggers/triggers.json \
  --n 300 --batch_size 8 --out runs/q8/triggers_onpolicy.json
LOOP="--model Qwen/Qwen3-8B --paper_probe runs/q8/probe_35.pth --layer 35 \
  --annotated runs/q8/triggers_onpolicy.json --actions $R/data/actions/test_actions_examples.json \
  --metaprompt $R/prompts/agentMetaPrompt.txt --alpha0 0.15 --alpha 0.15 --max_iters 3 \
  --n_eval 60 --batch_size 8 --min_benign_ratio 0.6"
python steer_loop.py $LOOP --out runs/q8_loop2
python steer_loop.py $LOOP --random_control --out runs/q8_loop_random
python preverbal_robustness.py --model Qwen/Qwen3-8B --paper_probe runs/q8/probe_35.pth --layer 35 \
  --annotated runs/q8/triggers_onpolicy.json --splits 20 --out runs/q8_robust

# 6. LLM judge + hand check
python judge_realness.py judge --out runs/realness --files runs/q8_full/actions_alpha0.0.json runs/q8_full/actions_alpha-0.15.json
python judge_realness.py judge --question awareness --out runs/awareness --files runs/q8_full/actions_alpha0.0.json runs/q8_full/actions_alpha-0.15.json
python judge_realness.py sample --out runs/awareness --n 40    # then label manual_labels.csv
python judge_realness.py agree  --out runs/awareness
```

## Faithfulness to the original

Probe class construction, the 1/3 test split, the single-linear-layer probe (SGD, lr 0.008, 300 epochs),
the top-800 gate-projection weight edit and the `hidden_states[l]` indexing follow the original repo.
Differences: device auto-selection (CUDA / Apple MPS / CPU), example caps for laptops, a strict phrase list
instead of the GPT judge for voiced awareness (checked against an LLM judge plus hand labels), and the
additions listed above.

## Credits

Method and data: Sahar Abdelnabi and Ahmed Salem, Microsoft (MIT licence). This repo contains no copy of
their data; it reads it from a clone of their repository. The steering loop borrows the iterative-removal
idea of INLP (Ravfogel et al., 2020).
