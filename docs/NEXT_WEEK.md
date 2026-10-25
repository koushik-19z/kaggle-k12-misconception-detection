# Plan for the week of 2026-10-31 (GPU quota resets Oct 31 00:00 UTC) — target: close the gap to ~0.80

Deadline 2026-11-17 23:59 UTC. Two final picks. One Kaggle notebook at a time. Everything below is offline-reproducible (Kaggle Models +
kernel outputs, internet off at inference).

## Where we stand (2026-10-25)
| submission | content | OOF (nested) | public LB |
|---|---|---|---|
| sub01 | smoothed question->topic prior | 0.522 | 0.53249 |
| sub02 | public-baseline probs + prior + (question, OCR-answer) memory + TF-IDF on public OCR + symbolic answer gate | 0.595 | 0.60800 |
| sub03 | sub02 + public 9B rerank member + numeric (question, answer) memory bagged over folds + fold-averaged weights | 0.604 | 0.62266 |
| public baseline (honghanhhh) | zero-shot Qwen3.5-9B OCR + TF-IDF LR + prior + 9B rerank | 0.558 | 0.597 |
| top 10 bar | | | 0.8125 (likely ~0.82 at the deadline) |

Assets already produced (kernel `koushikrudra/mis-reader-train`, output kept on Kaggle): fine-tuned reader adapters `adapter_star` (all 1,500 rows)
and `adapter_rf0` (1,000 rows), plus `reader_oof_rf0.csv` (500 held-out machine transcripts: CER 0.22 / median 0.12, MATCH flag 89% accurate).
Mirror of Qwen3.8-27B-AWQ-INT4 as kernel output `koushikrudra/mis-fetch-qwen38-27b-awq` (18.6 GB).

## Why the remaining gap is on wrong-answer rows
NONE rows (34%) are already at ~0.86-0.89 MAP@3 with the gate; a perfect gate caps them at 0.954. Wrong-answer rows (66%) sit at ~0.45 with
every CPU member; the leaders must be near 0.70 there. Only a model that reasons about the student's steps moves this: the host measured
+12 top-1 points from fine-tuning open models on this exact task, and nothing zero-shot/no-thinking did better than the prior in our tests.

## GPU sequence (about 16 GPU-hours, in order; each run writes resumable caches)
1. `mis-reader-infer` (task=infer, adapter_star, ~2.5 h): vLLM TP=2 + LoRA transcription of the 3,498 test images -> `reader_test.csv`
   (text, FINAL, MATCH, p_match). Gate on reader output instead of public OCR; expected +0.02-0.03 alone.
2. `mis-reader-train-b` (jobs rf1, rf2, ~5 h): completes machine transcripts for all 1,500 train rows (noise-matched OOF for every member).
3. `mis-textclf-train` (Qwen3-4B LoRA + 76-way head, 5 folds + full, ~3 h): trained on gold + machine transcripts of the other folds, scored
   on machine transcripts; the fine-tuned diagnoser member. Acceptance: nested gain >= 0.01 over the stack without it.
4. `mis-engine-smoke-27b` (~1.5 h): Qwen3.8-27B-AWQ in vLLM fp16 TP=2 with budget-forced thinking (700/1500 tokens) on 150 gold rows vs the 9B.
   Go only if wrong-row MAP@3 on gold text >= 0.55; then `mis-diag-runner` on train OOF (4 h) and test (5 h) with reader transcripts.
5. CPU: `src/stack.py` with members prior + pubbase + qamem + tfidf (reader text) + textclf (+ d27) and the reader gate -> submission 3;
   pre-registered gates in `docs/gates.json` (nested OOF >= 0.74 before upload, test NONE share 0.29-0.39).
6. Week of Nov 7: second textclf seed / reversed-order 27B view / image+text 9B member; final re-stack -> submission 4; lock final picks Nov 16.

Expected trajectory if each step delivers its measured range: 0.63 (sub02) -> 0.66 (reader gate) -> 0.72-0.76 (textclf) -> 0.78-0.82 (27B member).
If the 27B gate fails, 0.74-0.77 is the realistic ceiling of this pipeline.

## Rules to keep
No LLM/API touches test; all pseudo-labelling (if any) stays on train/unlabelled; no competition data in the repo; Apache-2.0 release of code
and adapters after the deadline; the host reproduces by running the inference kernels with internet off.
