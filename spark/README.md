# Running the pipeline on the DGX Spark

Everything here is offline-reproducible (open weights, no API calls): a bf16 LoRA **reader** (Qwen3-VL-8B-Instruct) that turns the photo
into the gold-style transcript + `FINAL | …` + `MATCH | YES/NO` and carries a 76-way image-aware head, a LoRA **text diagnoser**
(Qwen3-8B sequence classifier, noise-matched on the reader's own OOF transcripts), the hierarchical question prior and a NONE gate,
stacked with nested OOF (`src/stack.py`) into `submission.csv`.

## 0. One-time setup (DGX OS 7, CUDA 13, aarch64)
```bash
# option A: NGC container (recommended)
docker run --gpus all -it --rm -v $HOME/k12:/work -w /work nvcr.io/nvidia/pytorch:25.12-py3 bash
# option B: venv with cu130 wheels
python3 -m venv ~/k12env && source ~/k12env/bin/activate && pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -U "transformers>=5.5" peft accelerate pandas scikit-learn scipy pillow huggingface_hub
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas   # Triton on sm_121
```
Do **not** install flash-attn or any cu12 wheel (SDPA is used everywhere). Keep `swapoff -a` and a memory cap (`run_all.sh` uses a
105 GB cgroup scope) so an OOM kills the job rather than the machine.

## 1. Code + data onto the Spark
```bash
git clone https://github.com/acco-cyber/kaggle-k12-misconception-detection.git ~/k12   # private repo, use your token
# competition data (never redistribute): copy from the PC where it already is
scp -r "E:\Claude code\misconception\data\competition_data" <user>@<spark>:~/k12/data/     # ~0.5 GB (train/test/questions images + csv)
```
Weights download automatically from the Hugging Face Hub on first use (Qwen/Qwen3-VL-8B-Instruct ≈ 17 GB, Qwen/Qwen3-8B ≈ 16 GB).

## 2. Sanity (5 minutes)
```bash
cd ~/k12 && python spark/env_check.py                      # expect capability (12, 1), ~100 TFLOP/s bf16
python spark/train_reader.py --job rf0 --smoke 8 --data data/competition_data --out results_smoke --adapters adapters_smoke
```
The smoke run trains 8 samples for 1 epoch and transcribes 2 held-out rows; it prints s/sample, peak memory and a tiny OOF report.
Expected on the Spark: 1–3 s/sample at 768² (if > 5 s/sample tell me; we drop to 640² or fewer epochs). Delete `results_smoke` afterwards.

## 3. The full run (one command, resumable)
```bash
nohup bash spark/run_all.sh $PWD/data/competition_data > logs/nohup.out 2>&1 &
tail -f logs/run_all.log
```
Stages and rough durations (3 epochs, 768²): reader rf0/rf1/rf2 ≈ 3 × (1,000 rows × 3 ep ≈ 1.5–2.5 h + 500-row OOF ≈ 0.5 h);
reader star (1,500 rows) ≈ 2–3 h; test inference (3,498 images) ≈ 1.5–2.5 h; diagnoser 6 models ≈ 1–2 h. **Total ≈ 12–18 h.**
Every stage skips when its outputs exist, so after a crash or reboot just re-run the same command.

## 4. Send the results back
```bash
cd ~/k12 && git add results && git commit -m "spark results" && git push      # text-only derived files, private repo
```
(or `scp -r results <pc>:...`). I then run `src/stack.py` locally, validate nested OOF, and submit with the Kaggle API.

## 5. Optional upgrades (if time allows after the first full run)
* Stronger diagnoser: `bash spark/run_all.sh data/competition_data Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-32B` (bf16 32B fits the 128 GB; ≈ 6–10× slower).
* Second reader seed / 1024² pixels for TTA: `python spark/train_reader.py --job star --max-pixels 1048576 --adapters adapters_1024 …`.

## Files produced in `results/`
| file | content |
|---|---|
| `reader_oof_rf{0,1,2}.csv`, `reader_oof_all.csv` | machine transcripts of every train row from a reader that never saw it (text, final, match_flag, p_match) |
| `head_oof_rf*.npy`, `head_train.npy` | image-aware 76-way head probabilities (OOF) |
| `reader_test.csv`, `head_test.npy` | the same for the 3,498 test rows (adapter `star`) |
| `diag_<model>_train.npy`, `_train_gold.npy`, `_test.npy` | text diagnoser OOF (machine / gold transcripts) and test probabilities |
| `*_report.json` | CER, MATCH accuracy, head MAP@3, fold MAP@3 |
