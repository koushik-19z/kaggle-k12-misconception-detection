# Plan v3 (2026-10-26) — DGX route to the top 10

Deadline 2026-11-17 23:59 UTC. 5 submissions/day, 2 final picks. Public LB on 2026-10-24: #1 0.8330, #10 0.8125, #20 0.7980.
Our best public score: 0.62266 (sub03, CPU stack on the public baseline's zero-shot OCR). Gap to the top-10 bar: about +0.19.

## 1. What the public notebooks offer (all 7 read, 2026-10-24/26)
None reports a public score above 0.597 (honghanhhh baseline: zero-shot Qwen3.5-9B OCR + TF-IDF + prior + 9B rerank). The others are
priors, tabular/CNN/ResNet features (cannot read handwriting), a Qwen2.5-VL-3B reader + mDeBERTa diagnoser (zaouiyassine, no score
shown) and EDA. avikdas567's claimed CV 0.72 is in-sample leakage (priors fit on all train). **Public methods alone top out near 0.60;
the leaders' 0.81-0.83 comes from methods that are not public.** Ideas taken from them: diagnoser on gold + machine copies (already
ours), reader head on the last prompt token (ours), pairwise LR stacker (ours, `src/stack_pairwise.py`), grade level in the prior.

## 2. Where the remaining score is (train, 5-fold OOF, measured earlier)
- NONE ≈ "final answer equals the key": P(NONE | correct) 0.942, P(NONE | wrong) 0.019. A perfect gate + prior = 0.638.
- Wrong-answer rows (66%) sit near 0.45 MAP@3 with every CPU member. Top-10 needs roughly 0.93 on NONE rows and ~0.75 on wrong rows.
- Host research: fine-tuning open models on this exact task gives about +12 top-1 points; frontier models reach ~73% top-1 on gold text.

## 3. Levers, in order (each one gated on nested OOF before any submission)
1. **Fine-tuned reader** (Qwen3-VL-8B LoRA, bf16): better transcripts + FINAL/MATCH → a stronger gate. Gate: CER mean ≤ 0.30 and
   MATCH accuracy ≥ 0.90 on the held-out thirds (`docs/gates.json`). Kaggle rf0 already measured CER 0.22 / MATCH 0.89.
2. **Fine-tuned text diagnoser** (Qwen3-8B LoRA classifier, gold + machine copies, candidate codes in the prompt). The main lever on
   wrong-answer rows. Larger variant: Qwen3-14B / Qwen3-32B (bf16 fits on the Spark) as a second member.
3. **Teacher pseudo-labels on the unlabelled pool** (allowed by the host for unlabelled/train rows, never test): Claude reads the photo
   with same-question expert exemplars, returns transcript + ranked codes. Used two ways, both fold-aware: stage-0 pre-training of the
   diagnoser and a much denser (question, answer) memory (the unlabelled set averages 176 rows per question vs 3.25 in train).
   **Gate (pre-registered):** on 300 train rows the teacher's wrong-row MAP@3 must beat stack A's nested wrong-row MAP@3 by > 0.02, or
   no money is spent on the unlabelled subset. Cost (estimate printed by the dry run): about $0.03-0.06 per row with
   `claude-opus-5-5` at batch prices; 300 eval rows ≈ $10-20; the default subset (≤ 40 rows per test question) is roughly $250-500.
   Pass `--model` to choose a cheaper teacher.
4. Second-order: second reader seed / 1024² pixels (TTA), pairwise stacker as the alternative final pick, grade level in the prior.

## 4. Submission ladder (5/day; never more than one LB read per change; differences < 0.012 are noise on 1,000 public rows)
| # | candidate | needs | rule to submit |
|---|---|---|---|
| 1 | **A0**: prior + reader head + qamem + TF-IDF (reader text) + reader gate (`SKIP_DIAG=1`) | reader stages | nested OOF > 0.62 (beats sub03's 0.604) |
| 2 | **A**: A0 + Qwen3-8B diagnoser | + diagnoser | nested OOF ≥ A0 + 0.01 |
| 3 | **B**: A + teacher pseudo-labels (qamem_ps, diagnoser with stage 0) | teacher GO | nested OOF ≥ A + 0.01 |
| 4 | **C**: best of A/B + a second diagnoser (`DIAG=Qwen/Qwen3-14B`) | + 5-7 h | nested OOF ≥ previous + 0.005 |
| 5 | hedge: the best member set with `src/stack_pairwise.py` (different stacker) | CPU | only as a final-pick hedge |

Final picks (Nov 16): the highest nested OOF, plus the best candidate with a *different* member set (not the LB-best of near-identical
files). Fixed rule from `docs/gates.json`: if a public score falls below its nested OOF − 0.03, shrink the gate strength and diagnoser
weights 25% toward the prior; no LB search.

## 5. Honest expectations
The earlier plan's estimates (unmeasured): 0.63 → 0.66 with the reader gate → 0.72-0.76 with a fine-tuned diagnoser → 0.78-0.82 only with
a member that is much stronger on wrong-answer rows (teacher pseudo-labels or a bigger diagnoser). Top 10 is possible but not assured;
nothing here has been measured on the real data yet. The core run needs about 15-20 GPU-hours on a DGX Spark (estimate), so the first new
submission comes after the first full run, not on the day the code is written.
