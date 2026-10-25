# Plan (v1, 2026-10-24) — Misconception Detection in K-12 Student Math Workings

Goal: top-10 public LB (bar 0.8125 on 2026-10-24, probably ~0.82 at the deadline) with at most two submissions, fully offline-reproducible
(no API at test time), one Kaggle notebook at a time, 30 GPU-h/week on T4 x2.

## Where the score lives (measured on train, 5-fold OOF)
| component | MAP@3 |
|---|---|
| all-NONE | 0.337 |
| smoothed question->topic prior (a_q=8, a_t=16) | 0.522 |
| prior + PERFECT answer-correct gate | 0.638 (0.954 on answer-correct rows, 0.472 on wrong rows) |
| candidate list prior top-16 + same-question codes + NONE | holds the true code for 0.919 of rows (0.88 of wrong rows) |

So the problem decomposes into (1) deciding NONE = "does the final answer equal the key" (P(NONE|correct)=0.942), (2) diagnosing wrong-answer
rows inside a short candidate list, (3) reading the handwriting faithfully.

## Smoke test 1 (Qwen3.5-9B zero-shot, vLLM fp16 on T4 x2, 150 train rows) — `kernels/smoke_qwen35_9b`
| measurement | value |
|---|---|
| OCR throughput | 1.18 s/img at 1024^2 (911 prompt tokens), 0.98 s/img at 768^2 |
| OCR CER vs gold (notes stripped) | mean 0.22 / median 0.14 (1024^2); mean 0.21 / median 0.15 (768^2) |
| VLM yes/no answer check vs final_answer_correct | 0.833 accuracy (weak, under-confident) |
| text diagnosis, letter log-probs, no thinking, 6 same-question exemplars + prior top-8 candidates | MAP@3 0.528 on GOLD transcripts, 0.507 on its own OCR; top-1 0.43 / 0.39 |

Conclusion: zero-shot single-token diagnosis adds ~nothing over the prior; reading is already usable (CER ~0.2); the answer gate needs a
better mechanism than a yes/no prompt (explicit final-answer extraction + symbolic match, and/or fine-tuning).

## Architecture (from the multi-agent design + adversarial verification, adjusted by the smoke test)
1. **Reader (fine-tuned)**: Qwen3-VL-8B-Instruct QLoRA (Unsloth, nf4 on load from the Kaggle Model, fp16) on the 1,500 gold transcriptions,
   emitting `L# | ...` lines + `FINAL | <student answer>` + `MATCH | YES/NO`, with an fp32 76-way classification head on a trailing `ROOT:` marker
   (multi-task). 3-fold "rfold" split so every train row gets a machine transcript + head logits from a model that never saw it; R* on all rows for test.
2. **Answer gate**: logistic regression on symbolic match of FINAL vs key, MATCH log-prob, head P(NONE), prior P(NONE|q); nested OOF.
3. **Diagnosers** (members, each giving aligned OOF/test 76-column matrices):
   - D27: Qwen3.8-27B-AWQ-INT4 (same qwen3_5 engine path, Marlin W4A16 on sm75) text-only with same-question exemplars, candidate list, answer flag;
     **reasoning mode must be tested first** (smoke 2) because no-thinking letter scoring was flat on the 9B.
   - D9: Qwen3.5-9B image+text few-shot member (proven engine).
   - M6: noise-matched text LoRA classifier (gold + machine transcripts + synthetic rare-code rows).
   - TF-IDF LR on machine transcripts; hierarchical prior; NONE-conditional prior.
4. **Stack**: COBYLA log-space blend (or pairwise-LR stacker) maximising MAP@3, NONE bias/gate strength, nested 5-fold; pre-registered gates
   before each submission; public LB read once; Sub 2 chosen by nested OOF, never by LB search.

## Smoke tests 2 and 3 (2026-10-24/25)
| measurement | value |
|---|---|
| Qwen3.5-9B thinking mode, 1,400-token cap | 100% of rows truncated before answering; 5-10 s/row -> unusable without budget forcing |
| Qwen3.5-9B zero-shot FINAL extraction (image) + symbolic match | accuracy 0.807 vs final_answer_correct (13% empty) |
| Qwen3-VL-8B nf4 zero-shot reader (HF generate, bs 4) | 11.2 s/img; CER mean 0.354 / median 0.266; MATCH flag acc 0.880; symbolic acc 0.860 |
| Qwen3-VL-8B QLoRA training (768^2, ~900 tokens) | 5.2 s/sample, 9.6 GB peak, loss 0.74 -> 0.31 in 10 steps, no NaN; run later hung (vision tower had been quantized) |
| TF-IDF + LR on gold transcripts (CPU) | OOF MAP@3 0.559 (0.839 on answer-correct rows, 0.411 on wrong rows) |

Consequences: reader fine-tuning is the main lever and is feasible (~3 h per 1,000-row fold); held-out/test transcription must go through
vLLM (+LoRA) rather than HF generate; the zero-shot 9B is not a useful diagnoser; the 27B is tested with budget-forced thinking only.

## Decisive experiments before committing GPU hours (verifiers refuted A1/A2/A4/A5 as unmeasured)
- E1 `smoke2`: 9B diagnosis WITH thinking vs without, gold transcripts, candidate list vs full taxonomy; VLM final-answer extraction + symbolic match
  accuracy vs final_answer_correct; decode tok/s. Decides whether reasoning-mode diagnosis is a real lever and what it costs.
- E2 `reader_smoke`: Unsloth Qwen3-VL-8B QLoRA on T4: s/sample at 768^2 vs 1024^2, NaN check, zero-shot CER/MATCH, 1-epoch 300-row fine-tune
  -> CER/MATCH on 100 held-out rows, HF+bnb inference s/img. Decides the reader go/no-go and budget.
- E3 `engine_smoke`: Qwen3.8-27B-AWQ under vLLM 0.31 fp16 TP=2: loads? letter log-probs sane? prefill/decode tok/s? Decides D27.

## Schedule
- Week 1 (to Oct 31): E1-E3, reader folds rf0/rf1/rf2 + R*, OOF caches.
- Week 2 (to Nov 7): reader test inference, D27 train OOF + test, D9, stack -> **Submission 1 by Nov 8**.
- Week 3 (to Nov 14): M6, second D27 view / TTA, re-stack -> **Submission 2 by Nov 15**; final picks locked Nov 16.
- GitHub (private during the comp): code, configs, gates, notebooks, write-up; never data/transcripts; adapters released Apache-2.0 after the deadline.

Full machine-generated design (3 plans, 3 judges, synthesis, 14 verifier verdicts): `outputs/workflow_design_summary.txt` (local only).
