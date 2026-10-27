# Misconception Detection in K-12 Student Math Workings — approach & code

Kaggle community competition by CoLearn Lab (deadline 2026-11-17). Input: a phone photo of an Indonesian student's handwritten maths
working plus the question and answer key; target: the ROOT misconception code (75-code taxonomy or `NONE`), scored by MAP@3.
Rules that shape everything here: the final solution must run **offline** (no API calls at test time), hand-labelling test is banned,
and the host reproduces top-10 solutions by inference only. All compute is Kaggle's free GPU T4 x2 (fp16, 30 GPU-h/week).

## Where the score lives (measured on train, 5-fold OOF)
| component | MAP@3 |
|---|---|
| all-NONE | 0.337 |
| smoothed question->topic->global prior | 0.522 |
| prior + PERFECT "final answer equals key" gate | 0.638 |
| TF-IDF + LR on GOLD transcripts (text-route yardstick) | 0.559 |
| candidate list prior top-16 + same-question codes + NONE | contains the truth for 0.919 of rows |

`P(NONE | final answer correct) = 0.942`, `P(NONE | wrong) = 0.019`: deciding NONE is almost entirely an answer check.
Everything above 0.64 has to come from reading the handwriting and diagnosing wrong-answer rows.

## Pipeline
1. **Reader** (`kernels/reader_train`): Qwen3-VL-8B-Instruct, QLoRA (nf4 language model, fp16 vision tower, plain HF + PEFT, fp16 autocast),
   trained on the 1,500 gold line transcriptions to emit `L# | ...` lines + `FINAL | <student answer>` + `MATCH | YES/NO`.
   3-fold "rfold" split so every train row gets a machine transcript from a model that never saw it; R* on all rows for test.
   Held-out / test transcription runs in vLLM (TP=2) with the LoRA adapter; `p_match` = P(YES) at the MATCH token.
2. **Answer gate** (`src/answers.py`, `src/stack.py`): 3-state symbolic matcher (exact form / same value / none) on the reader's FINAL line
   (P(correct | exact) = 0.977 on gold), reader `p_match`, prior P(NONE | question) -> nested logistic regression -> log-odds of NONE.
3. **Diagnoser members** (each an aligned 1500x76 OOF matrix + 3498x76 test matrix):
   - `src/tfidf_member.py`: TF-IDF word+char LR on transcript + question context (trained on gold + machine copies, scored on machine).
   - `kernels/textclf_train`: Qwen3-4B LoRA + 76-way head on question/key/transcript/answer-check text (gold + machine copies).
   - `kernels/diag_runner`: vLLM diagnoser (Qwen3.8-27B-AWQ-INT4 or Qwen3.5-9B) with same-question gold exemplars and a prior-derived
     candidate list; letter log-prob or budget-forced reasoning mode.
   - hierarchical prior (`src/common.py`).
4. **Stack** (`src/stack.py`): `s_c = sum_m w_m log P_m(c) + [c==NONE](b0 + beta * logit p_none)`, COBYLA on MAP@3, evaluated nested
   (fit on 4 folds of OOF rows, scored on the 5th), refit on all rows for test. Pre-registered gates in `docs/gates.json`.

## Measured so far
- Smoke 1 (Qwen3.5-9B zero-shot, vLLM fp16 T4x2): OCR 1.0 s/img, CER mean 0.22 / median 0.14; yes/no answer check 0.833;
  letter-log-prob diagnosis without thinking = 0.528 on gold text (flat vs the prior).
- Smoke 2: Qwen3.5-9B thinking never finishes within 1,400 tokens (100% truncated) -> reasoning mode needs budget forcing.
- Reader smoke (Qwen3-VL-8B nf4, HF): zero-shot CER 0.35 but MATCH flag already 0.88 accurate; QLoRA trains at 5.2 s/sample, 9.6 GB, no NaN.

## Submissions so far
| file | content | nested OOF | public LB |
|---|---|---|---|
| `submissions/sub01_prior.csv` | smoothed question->topic prior (`src/submission_prior.py`) | 0.522 | 0.53249 |
| `submissions/sub02_public_stack.csv` | CPU stack: public-baseline probs + prior + (question, OCR-answer) memory + TF-IDF on the public OCR + symbolic answer gate (`analysis/public_stack.py` -> `src/stack.py`) | 0.595 | 0.60800 |

| `submissions/sub03_public_stack_v5.csv` | sub02 + the public 9B rerank letter-probs as a member + numeric-keyed (question, answer) memory bagged over folds + fold-averaged blend weights | 0.604 (0.588 test-question-weighted) | 0.62266 |

Checked and found NOT to help on nested OOF (kept in the repo as rejected ideas): multilingual-e5 embedding LR/kNN members (`analysis/embed_member.py`),
extra gate features (key anywhere in the OCR, lengths), pairwise-ranking stacker (`src/stack_pairwise.py`), within-question score pooling of
test rows with identical OCR answers (`--pool`). An independent leakage review of the stacking code found no label leak; the known optimism
(public baseline's blend weights tuned on all OOF rows) is bounded at about 0.01.

Also tested under a 10-minute-per-run GPU cap (`kernels/textclf_e5`): a fine-tuned multilingual-e5-base classifier on question/key/transcript
text (3 rfold models + full, ~9 min per run). OOF 0.532 alone (0.540 on the reader's transcripts vs 0.518 on the public OCR), nested stack
unchanged (0.600 vs 0.604). And the vision reader cannot be chunked at that cap: pip + vLLM engine start cost ~13 min per run before the
first image (`outputs/reader_infer` log), so a 10-minute run transcribes nothing.

CPU-only / short-run ceiling with the public zero-shot OCR is therefore ~0.62 public. The plateau is OCR quality on wrong-answer rows. The week-by-week GPU plan to get towards 0.80 is in `docs/NEXT_WEEK.md`.

## DGX Spark route (2026-10-26): end-to-end Qwen3-VL-8B diagnoser (`dgx/`)
Local NVIDIA GB10 (128 GB unified, bf16) instead of Kaggle T4s.
- `dgx/train_vlm.py`: bf16 LoRA (r=32, all LM linear layers) on Qwen3-VL-8B-Instruct. Input = student photo (+ question diagram), question,
  key, grade/topic, and the codes other students got on the same question (leave-one-out for train rows). Target = gold transcription +
  `MATCH | YES/NO` + `ERROR | step: expert explanation` + `ROOT |`; LM loss on the target plus a 76-way head (CE, label smoothing 0.05) on the
  hidden state of the final `ROOT |` token. 2 epochs, ~2.9 s/sample.
- GB10 fix: Qwen3-VL's patch-embed Conv3d (stride == kernel) takes ~5 s/image through cuDNN on sm_121; `fast_patch_embed` replaces it with the
  identical matmul -> 7x faster training.
- Inference: `merge_lora.py` -> `gen_vllm.py` (vLLM 0.27 greedy generation up to `ROOT |`, 3,498 test rows in 47 min) -> `infer_vlm.py --gen_csv`
  (HF prefill, head on the last token).
- `blend_vlm.py`: `w*log P_vlm + (1-w)*log softmax(stack) + g*MATCH*[NONE]`, w/g fitted on the 300 fold-0 held-out rows.

| run | held-out fold 0 (300 rows) MAP@3 |
|---|---|
| sub03 stack (nested OOF) | 0.6233 |
| VLM head alone | 0.5650 (answer-correct rows 0.814, wrong rows 0.437) |
| blend w=0.25, g=0.25 | 0.6522 |
| + TF-IDF kNN of generated ERROR text vs gold explanations | 0.6517 (no gain, dropped) |

| submission | content | public LB |
|---|---|---|
| `submissions/sub04_vlm_full_blend.csv` | sub03 stack + 0.25 x VLM (full-data run) + 0.25 MATCH gate | 0.65700 (rank 75/259) |
| `submissions/sub05_vlm_ens2_blend.csv` | same blend, VLM = mean log-probs of the full-data and fold-0 runs | 0.66316 (rank 74/259) |
| `submissions/sub06_vlm_ens3_blend.csv` | VLM = mean of full-data, fold-0 and fold-1 runs; w=0.22, g=0.20 fitted on 600 held-out rows (fold 0+1: stack 0.595 -> blend 0.609) | 0.66566 (rank 73/259) |

Finding: the fine-tuned 8B reads most workings well (generated MATCH 87% accurate) but its diagnosis on wrong-answer rows is weak
and over-confident (top-1 52%, mean max prob 0.78); 1,500 labels are not enough for the 75-way diagnosis. The leaders (0.83) are most likely
using many more training diagnoses (e.g. frontier-model pseudo-labels on the 50k unlabelled workings, which the rules allow).

## Layout
```
src/            common.py (metric, folds, priors)  answers.py (matcher)  prompts.py  vllm_utils.py  stack.py  tfidf_member.py  prepare.py
kernels/        one folder per Kaggle kernel: body.py + kernel-metadata.json (+ the bundled script built by tools/build_kernel.py)
tools/          kaggle_run.py (push/wait/fetch)  build_kernel.py  gh_push.py  nb_to_text.py
analysis/       CPU analyses (EDA, oracles, candidate recall, image stats, matcher dev)
docs/           PLAN.md, gates.json
public_kernels/ text dumps of the public notebooks that were studied
```
Competition data, images, transcripts and model weights are never committed (see `.gitignore`); the host's data terms forbid redistribution.

## Reproduction (host)
Run the Kaggle kernels with internet off in this order, attaching the referenced Kaggle Models / kernel outputs:
reader inference (`mis-reader-train`, task=infer, adapter from the training kernel) -> text classifier test inference -> diagnoser runner
on test -> `src/stack.py` (CPU). Exact kernel refs, versions and seeds are listed in `docs/PLAN.md` and the kernel metadata files.
