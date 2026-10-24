# BRIEF — Misconception Detection in K-12 Student Math Workings (Kaggle)

Competition slug: `misconception-detection-in-k-12-student-math-workings` (CoLearn Lab, Community comp, $6k).
Deadline: 2026-11-17 23:59 UTC (today is 2026-10-24, ~24 days left). 233 teams. 5 submissions/day, 2 final picks.
Our goal: finish top 10 on the leaderboard with at most TWO submissions. Current public LB: #1 0.8330, #5 0.8243, #10 0.8125, #20 0.7980.
Best public notebook: 0.597 (two-stage prior + Qwen3.5-9B zero-shot OCR + TF-IDF LR + Qwen rerank).

## Task
Each row = one trace: phone photo (JPEG ~1024x1024) of an Indonesian student's handwritten working for one practice question
(grades 4–12, Bahasa Indonesia, question text contains LaTeX). Predict `root_code`: the ROOT misconception (one of 75 taxonomy codes)
or `NONE` (no major misconception, ~1/3 of rows). Metric: MAP@3 (1 / 0.5 / 0.333 credit for rank 1/2/3). Submission: `trace_id,root_code`
with up to 3 space-separated codes.

## Data (local copy of CSVs at `E:\Claude code\misconception\data\competition_data\`; images NOT yet local)
- train.csv 1,500 rows: trace_id, question_id, grade, topic_name, question_text, question_image_file, correct_answer, image_file,
  transcription_steps (gold line-by-line "L1 | ..." transcription, annotator notes in [brackets]), final_answer_correct, clean,
  root_code, misconceptions (JSON list of all findings: step, span, category, severity, root flag, explanation text).
- test.csv 3,498 rows (1,000 public / 2,498 private, unknown which): same columns WITHOUT transcription/labels. Image + question context only.
- unlabelled.csv 50,000 rows (same columns as test), images ~4.7 GB; only 284 unique questions, 176 rows/question avg.
- taxonomy_v1.csv 75 codes: id, name, description, nature (conceptual/procedural/careless/meta), default_severity, grade_band, section.
- images/train, images/test (JPEG), images/questions (119 PNG diagrams; 18% of train rows have one), images/unlabelled.
- Kaggle bulk download is broken (22-byte zip) and per-file API downloads get 429 rate-limited. Host mirror on Hugging Face
  (gated, needs Kaggle username): https://huggingface.co/datasets/colearnlab/misconception-detection . Inside Kaggle notebooks the data
  is attached normally at /kaggle/input/misconception-detection-in-k-12-student-math-workings/competition_data/...

## EDA facts (train)
- 74 distinct codes present (NOT-02, PRO-03 absent). NONE 33.7%. Top capped classes ~57 each: ANS-01, WOP-01, CAL-01, OTH-00, FRM-01.
  Then EXP-04 47, VIS-01 41, INT-04 39, OOO-01 30, WOP-02 28, ANG-01 28 ... 13 singleton codes, 22 codes with <=3 rows.
- final_answer_correct: 517 True / 983 False. P(NONE | answer correct) = 0.942; P(NONE | answer wrong) = 0.019. => Deciding whether the
  final answer matches the key nearly decides NONE. Non-NONE with correct answer: OTH-00, INT-04, FRA-05, INV-01, STA-04 ...
- Questions: 462 unique in train, 492 in test; 95.7% of test rows have their question in train; train has 3.25 rows/question (max 12),
  test 7.1 rows/question (max 26). Within a question, the majority code covers 65.6% of train rows on average.
- Grades 4–12, 60 topics. Transcriptions: mean 6.4 lines, 202 chars (max 1,061).
- Splits are disjoint by student, stratified on root code and grade. Label noise acknowledged by host (close neighbours e.g. WOP-01 vs ANS-01).

## Rules & host clarifications (binding)
- NO external APIs in the final solution; it must be reproducible OFFLINE (Kaggle notebook with internet off is the recommended form).
  APIs (incl. commercial LLMs) MAY be used for fine-tuning / pseudo-labelling the unlabelled or train data — never on test.
- Hand-labelling or manual transcription of test is prohibited. Pipeline must run without human intervention.
- Model size: anything <= Nemotron 550B (~512 GB in 8-bit). Compute: no restriction; host will reproduce top-10 by running inference only
  and asks people to be careful about overfitting the public LB.
- External data/models allowed if freely accessible. Winners open-source under Apache-2.0 and provide full training+inference code.
- Data: competition use only, no redistribution (do NOT upload the images as a public Kaggle dataset).
- Team size <= 5. Multiple accounts forbidden.

## Host research (CoLearn blog, Aug/Sep 2026) — text-only diagnosis with FROZEN gold transcriptions on a 400-item benchmark
- Best proprietary (Gemini 3.5 Flash) 73% top-1 misconception accuracy, 10% false-positive rate; frontier models barely move across generations.
- Open-weight zero-shot: Nemotron Ultra 550B 59%, Gemma 4 31B 52%, Nemotron Super 120B 45%.
- Fine-tuned on ~3,400 expert-checked workings (Tinker API): Nemotron Super 120B 45->63%, Gemma 4 31B 52->64%, Nemotron Ultra 550B 59->66%.
  False-positive rates fell to ~9–11%. => fine-tuning a mid-size open model on this domain is worth ~+12 points top-1.
- Answer-checking (is the final answer right?) is "largely solved": >90% for most models.

## Compute we have
- Kaggle free tier only: GPU T4 x2 (2x16 GB, fp16, no bf16, compute capability 7.5), or P100 16 GB, or TPU v5e-8; 30 GPU-hours/week,
  sessions up to 12 h, 20 GB output. The user wants exactly ONE Kaggle notebook running at a time.
- Local Windows machine: no NVIDIA GPU, 31 GB RAM — CPU-only analysis.
- Kaggle Models hub (attachable offline inside notebooks) has: google/gemma-4 (official; 31B is multimodal dense 30.7B, E2B/E4B/12B/26B-A4B
  variants exist), qwen-lm/qwen-3-5 (official Qwen3.5), shelterw/qwen3.5 (qwen3.5-9b Transformers, used by the public baseline),
  boristown/qwen3-5-27b-awq-4bit, awooooo/qwen3-5-35b-a3b-gptq-int4, wukeneth/qwen3-5-35b-a3b-fp8, dineshkumar0705/gemma-4-31b-it-qat-w4a16,
  jasonthird/qwen3-5-122b-a10b-int4-autoround, qwen-lm/qwen-3-vl (official Qwen3-VL), dangkhoa2016/qwen-qwen3-vl-8b-instruct,
  jyuec54/qwen3-vl-32b-instruct-q4-k-m-gguf. Qwen also publishes Qwen/Qwen3.5-27B-GPTQ-Int4 on HF.
- Claude (the orchestrating agent) can read images and reason, but only for development / train-set analysis / enriching unlabelled or
  synthetic TRAINING data — never for test predictions (rule above) and its image budget is small (hundreds of images at most).

## Findings so far (2026-10-24, from local analysis + research agents)
- Local CSV analysis (`analysis/`): question prior CV MAP@3 0.522 (a_q=8, a_t=16), recall@8 0.86 / @16 0.92; oracle "perfect answer check + prior" = 0.638
  (0.954 on answer-correct rows, 0.472 on wrong rows) => ~0.2 MAP@3 must come from diagnosing wrong-answer rows. LOO same-question memory on wrong
  rows: top1 0.31 / top3 0.46. Candidate list = prior top-16 + same-question codes + NONE holds the true code for 0.919 of rows (0.88 of wrong rows).
- Every non-NONE row has exactly one root finding (category == root_code); NONE = 449 clean + 57 minor-only rows. Transcriptions: "L# | ..." format,
  53% carry [bracket notes], 21% mention crossed-out work. All images have EXIF orientation 1 but some are physically rotated 90° (rotation is baked in).
  Sizes mostly 768x1024 / 1024x768 (max side 1024), ~2.5% up to 3072 px. 25 test topics (872 rows) have no unlabelled rows.
- Kaggle image (Oct 2026): Python 3.13, torch 2.13.0+cu130, transformers 5.16.1, driver CUDA 13.0; `pip install vllm==0.31.0` works (~5 min).
  Competition path inside notebooks: /kaggle/input/competitions/misconception-detection-in-k-12-student-math-workings/competition_data/.
  Script kernels (kernel_type "script") MUST guard top-level code with `if __name__ == "__main__":` because vLLM spawns workers that re-import the script.
- Engines on T4 x2 (sm75, fp16): vLLM 0.31 runs Qwen3.5-family VLMs (TP=2, dtype half, mamba_ssm_cache_dtype float32; baseline proves 9B). Marlin W4A16
  kernels support Turing since vLLM 0.13 => AWQ/GPTQ int4 27B checkpoints that quantize attention/GDN projections fit (~9 GB/card); the OFFICIAL
  Qwen3.5-27B-GPTQ-Int4 does NOT fit (30 GB, attention left in bf16). Gemma 4 (any size) cannot start in stock vLLM on T4 (head_dim 512 shared-memory
  limit, PR #39018 unmerged); llama.cpp static sm75 binaries exist instead. fp16 GDN overflow risks exist (issues #54308/#62116): monitor for NaN/
  repeated-token outputs; TP=2 CUDA-graph assertion => set max_cudagraph_capture_size <= max_num_seqs or enforce_eager.
- Qwen3.8-27B (Aug 2026, Apache-2.0, model_type qwen3_5, same engine path) beats Qwen3.6-27B on OmniDocBench 91.1 vs 89.4 and MathVision 90.0 vs 85.1;
  avyukth/Qwen3.8-27B-AWQ-INT4 (18 GB, W4A16 g128, vision tower bf16) is the ready checkpoint; not on Kaggle Models => mirror via a notebook output.
- Fine-tuning on T4: Qwen3.5 is NOT a good training target (GDN layers NaN in fp16, unsloth forces fp32, slow Triton compiles); Qwen3-VL-8B QLoRA via
  Unsloth is proven on one T4 (~8.2 GB peak, ~0.9 s/sample on short samples); Gemma 4 E4B QLoRA also works on T4; Gemma 4 12B vision embedder overflows
  fp16 on sm75 in vLLM.
- Prior-competition lessons (Eedi 2024, MAP 2025): retrieve/candidate -> rerank with letter log-probs or suffix classification, soft labels across
  teacher models, synthetic data for rare labels, multi-seed ensembles for noisy labels; reranking matters more than retrieval; candidate recall bounds it.
- Host blog (Sep 2026) states LB leaders (0.815-0.823 on Oct 17) use open-weight models on Kaggle free GPUs.

## Public notebooks (text dumps at E:\Claude code\misconception\public_kernels\<slug>\<slug>.txt)
- honghanhhh/k-12-first-baseline-lb-0-597 (LB 0.597, 24 votes): hierarchical smoothed prior question->topic->global (CV ~?), Qwen3.5-9B
  zero-shot OCR via vLLM on T4x2 (fp16, mamba_ssm_cache_dtype fp32, max_pixels 768^2, ~1k prompt tokens/img), TF-IDF word+char LR on
  OCR text + answer-match feature + grade, blend weights grid-searched on OOF MAP@3, then Qwen3.5-9B rerank of blend top-8 via letter
  log-probs (image + OCR text), alpha tuned on OOF. (question, student-answer) prior HURT LB (0.597 -> 0.555) with noisy OCR.
  Saves OOF/test probabilities for blending; mentions a companion `misconception_lora.ipynb` (Qwen3-VL + LoRA + classification head, 5-fold).
- anthiendinh/k-12-misconception-smoothed-question-prior: CPU-only question/topic/global Dirichlet prior (a_q=8, a_t=16), 5-fold CV.
- avikdas567/multimodal-neural-empirical-bayes-math-diagnosis (13 votes), zaouiyassine/misconception-which-baselines-subs (7 votes),
  chaitanyajamble/...-1 and -2, niloyswe/misconception-detection-k12-baseline-eda: NOT yet read.
