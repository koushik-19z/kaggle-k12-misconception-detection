# DGX pipeline (v3)

One command (or one notebook, `dgx/pipeline.ipynb`) that turns the competition data into nested-OOF-validated submissions on a DGX
(DGX Spark GB10 with 128 GB unified memory, or any bf16 GPU with ≥ 80 GB). Everything at inference time is open weights + LoRA adapters,
so the solution is offline-reproducible as the host requires. Strategy, gates and the submission ladder: `docs/PLAN_DGX.md`.

**Status (2026-10-26):** every script below has run end to end on CPU with tiny random Qwen3-VL / Qwen3 checkpoints and synthetic
competition-shaped data (`run_all.sh` full pass + idempotent re-run, the notebook, the teacher flow against a mocked Batches client).
Nothing has been run on the real data or on a GPU yet. The vLLM path (`reader_infer.py --engine vllm`) could not be exercised on CPU;
if it fails on the DGX it falls back to HF generation automatically (same output, ~10x slower).

## 0. Setup (once)
```bash
git clone https://github.com/acco-cyber/kaggle-k12-misconception-detection.git ~/k12 && cd ~/k12
# recommended: NVIDIA's vLLM container (torch + vLLM built for the GPU), see dgx/setup.sh for the docker line
bash dgx/setup.sh                       # pip deps + env check (expects a CUDA device)
export KAGGLE_API_TOKEN=...             # data download + submissions (never commit it)
hf auth login                           # model weights; also the host's gated data mirror
python dgx/fetch_data.py --source hf    # or: --source kaggle --kaggle-user <you>   (CSVs + private image-pack kernel)
```

## 1. Run
```bash
nohup bash dgx/run_all.sh > logs/nohup.out 2>&1 &          # core pipeline -> submissions/dgx_A/submission.csv
tail -f logs/run_all.log
TEACHER=1 bash dgx/run_all.sh                              # + paid teacher stage (ANTHROPIC_API_KEY) -> submissions/dgx_B/
DIAG=Qwen/Qwen3-14B bash dgx/run_all.sh                    # a second, larger diagnoser member (new tag, previous ones kept)
```
Every stage skips when its outputs exist; after a crash or reboot re-run the same command. Extra flags pass through
`READER_ARGS`, `INFER_ARGS`, `DIAG_ARGS` (e.g. `READER_ARGS="--epochs 2"`).

| stage | script | output | rough DGX Spark time (estimate, unmeasured) |
|---|---|---|---|
| reader rf0/rf1/rf2: LoRA on 2/3, transcribe the held-out 1/3 | `reader_train.py`, `reader_infer.py` | `results/reader_oof_rf*.csv`, `head_oof_rf*.npy` | 3 × (1.5–2.5 h train + 0.2–0.5 h infer) |
| reader star (all rows) → test | same | `results/reader_test.csv`, `head_test.npy` | 2–3 h + 0.5–1 h |
| merge + reader report | `merge_reader.py` | `reader_oof_all.csv`, `reader_test_gate.csv`, `members/head_*` | 1 min |
| CPU members | `members.py` (+ `src/tfidf_member.py`) | `members/qamem_*`, `members/tfidf_*` | 5 min |
| text diagnoser (5 folds, test = fold average) | `diag_cls.py` | `members/diag_qwen3_8b_*` | 4–6 h |
| stack A | `src/stack.py` | `submissions/dgx_A/` | 2 min |
| teacher (optional, paid) | `teacher_label.py` | `results/teacher_eval_report.json`, `teacher_label.csv` | Batches API: usually < 1 h, max 24 h |
| reader on unlabelled subset, pseudo members, diagnoser with stage 0, stack B | | `submissions/dgx_B/` | 1 h + 5–7 h |

## 2. What each piece does
- **Reader** (`reader_lib.py`): Qwen3-VL-8B-Instruct + bf16 LoRA (r 16, language model only, vision tower frozen), trained on the 1,500 gold
  transcriptions to emit `L# | ...` lines, `FINAL | <answer>`, `MATCH | YES/NO`, plus a 76-way head on the last prompt token. Same prompt
  and target format as the Kaggle reader. Inference: vLLM + LoRA (P(YES) at the MATCH token → `p_match`), HF fallback.
- **Gate** (`src/stack.py`): logistic regression on the symbolic final-answer match (`src/answers.py`), `p_match`, head P(NONE), prior
  P(NONE) → log-odds of NONE, nested over the 5 folds.
- **Members** (each an aligned train-OOF / test matrix, 76 columns): question→topic prior; reader head; (question, final answer) memory;
  TF-IDF LR on the machine transcript; Qwen3-8B LoRA sequence classifier on question + key + transcript + answer check + candidate codes,
  trained on gold AND machine copies (noise-matched) and scored on machine transcripts.
- **Teacher** (`teacher_label.py`, optional): Claude via the Message Batches API (50% price), structured JSON output with the codes as an
  enum, prompt-cached taxonomy. **Train / unlabelled rows only**; the script refuses test (host rule). Dry run by default (prints the
  cost); `--yes` spends money. Exemplars are fold-aware (`efold`): a pseudo row only feeds the fold-k models if its teacher never saw
  fold k's labels, so OOF scores stay honest.
- **Stack**: COBYLA log-space blend + NONE gate, fitted on 4 folds and scored on the 5th (nested), fold-averaged weights for test.

## 3. Files
`setup.sh` · `env_check.py` · `fetch_data.py` · `reader_lib.py` · `reader_train.py` · `reader_infer.py` · `merge_reader.py` ·
`members.py` · `diag_cls.py` · `teacher_label.py` · `run_all.sh` · `pipeline.ipynb` · `../kernels/pack_images_v2/` (private Kaggle
CPU kernel that tars the images for the kaggle data route).
Run directories `results/ members/ members_sets/ adapters/ logs/ submissions/dgx_*/` are git-ignored: they are derived from
competition data, which must not be redistributed.
