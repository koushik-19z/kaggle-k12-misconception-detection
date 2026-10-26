#!/usr/bin/env bash
# Full pipeline on the DGX. Idempotent: every stage skips when its outputs exist, so re-run the same command after any interruption.
#   bash dgx/run_all.sh                      # core: reader (3 OOF folds + star) -> test transcripts -> members -> diagnoser -> stack A
#   TEACHER=1 bash dgx/run_all.sh            # + paid teacher stage (ANTHROPIC_API_KEY): eval gate, unlabelled pseudo-labels, stack B
# Env overrides: DATA, READER, DIAG, DIAG_TAG, TEACHER_MODEL, TEACHER_N, PER_Q, SKIP_DIAG=1, CHECK_DATA=0,
#                READER_ARGS / INFER_ARGS / DIAG_ARGS (extra flags, e.g. READER_ARGS="--epochs 2 --max-pixels 1048576")
# Never submits by itself: the last lines print the submit commands (5 submissions/day; pick deliberately, see docs/PLAN_DGX.md).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/competition_data}
READER=${READER:-Qwen/Qwen3-VL-8B-Instruct}
DIAG=${DIAG:-Qwen/Qwen3-8B}
DIAG_TAG=${DIAG_TAG:-diag_$(basename "$DIAG" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9\n' '_')}
TEACHER=${TEACHER:-0}
TEACHER_MODEL=${TEACHER_MODEL:-claude-opus-5-5}
TEACHER_N=${TEACHER_N:-300}
PER_Q=${PER_Q:-40}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}
mkdir -p results members logs adapters submissions
# cgroup memory cap so an OOM kills the job instead of freezing the machine (DGX Spark: 128 GB unified memory)
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -p MemoryMax=110G --quiet true 2>/dev/null; then
  RUN="systemd-run --user --scope -p MemoryMax=110G --quiet"; else RUN=""; fi
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/run_all.log; }
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,memory.used --format=csv -l 60 > logs/smi.csv 2>&1 &
  SMI=$!; trap 'kill $SMI 2>/dev/null || true' EXIT
fi
READER_ARGS=${READER_ARGS:-}; INFER_ARGS=${INFER_ARGS:-}; DIAG_ARGS=${DIAG_ARGS:-}
# infer_text LOG args... : vLLM transcription; if it fails (exit != 0) retry with HF generation in a FRESH process (the CSV resumes)
infer_text() { local LOG=$1; shift
  $RUN python dgx/reader_infer.py "$@" --mode text --data "$DATA" $INFER_ARGS 2>&1 | tee "$LOG" && return 0
  log "  vLLM transcription failed -> HF generate"; $RUN python dgx/reader_infer.py "$@" --mode text --data "$DATA" $INFER_ARGS --engine hf 2>&1 | tee -a "$LOG"; }
# complete CSV SPLIT [RFOLD] [IDS_CSV]: exit 0 when every expected row of the split has a transcript in CSV
complete() { python - "$DATA" "$@" <<'PY'
import sys, pathlib, pandas as pd
sys.path.insert(0, "dgx"); from reader_lib import rfold_split
data, csv, split = sys.argv[1:4]; rf = sys.argv[4] if len(sys.argv) > 4 else ""; ids = sys.argv[5] if len(sys.argv) > 5 else ""
if not pathlib.Path(csv).exists(): sys.exit(1)
df = pd.read_csv(f"{data}/{split}.csv")
if rf != "": df = df[rfold_split(df) == int(rf)]
if ids: df = df[df.trace_id.isin(set(pd.read_csv(ids).trace_id))]
got = set(pd.read_csv(csv).dropna(subset=["text"]).trace_id)
sys.exit(0 if set(df.trace_id) <= got else 1)
PY
}

log "env + data check"; python dgx/env_check.py | tee -a logs/run_all.log
[ "${CHECK_DATA:-1}" = 0 ] || python dgx/fetch_data.py --check --out "$DATA" | tee -a logs/run_all.log

# ---------------------------------------------------------------- 1. reader: 3 OOF folds (train on 2/3, transcribe the held-out 1/3)
for K in 0 1 2; do
  J=rf$K
  [ -f adapters/$J/train_log.json ] || { log "reader train $J"; $RUN python dgx/reader_train.py --job $J --data "$DATA" --model "$READER" $READER_ARGS 2>&1 | tee logs/reader_$J.log; }
  complete results/reader_oof_$J.csv train $K || { log "reader OOF transcription $J"; infer_text logs/infer_oof_$J.log --adapter adapters/$J --split train --rfold $K --name oof_$J; }
  [ -f results/head_oof_$J.npy ] || { log "reader OOF head $J"; $RUN python dgx/reader_infer.py --adapter adapters/$J --split train --rfold $K --name oof_$J --mode head --data "$DATA" $INFER_ARGS 2>&1 | tee -a logs/infer_oof_$J.log; }
done
# ---------------------------------------------------------------- 2. reader star (all 1,500 rows) -> test
[ -f adapters/star/train_log.json ] || { log "reader train star"; $RUN python dgx/reader_train.py --job star --data "$DATA" --model "$READER" $READER_ARGS 2>&1 | tee logs/reader_star.log; }
complete results/reader_test.csv test || { log "reader test transcription"; infer_text logs/infer_test.log --adapter adapters/star --split test --name test; }
[ -f results/head_test.npy ] || { log "reader test head (star)"; $RUN python dgx/reader_infer.py --adapter adapters/star --split test --name test --mode head --data "$DATA" $INFER_ARGS 2>&1 | tee -a logs/infer_test.log; }
for K in 0 1 2; do   # cheap prefill-only passes: test head from the same rf models as the OOF head (merge_reader averages them)
  [ -f results/head_test_rf$K.npy ] || { log "reader test head (rf$K)"; $RUN python dgx/reader_infer.py --adapter adapters/rf$K --split test --name test_rf$K --mode head --data "$DATA" $INFER_ARGS 2>&1 | tee -a logs/infer_test.log; }
done
log "merge reader outputs"; python dgx/merge_reader.py --data "$DATA" 2>&1 | tee -a logs/run_all.log

# ---------------------------------------------------------------- 3. CPU members + fine-tuned text diagnoser
[ -f members/qamem_test.npy ] && [ -f members/tfidf_test.npy ] || { log "CPU members"; python dgx/members.py --data "$DATA" 2>&1 | tee logs/members.log; }
if [ "${SKIP_DIAG:-0}" != 1 ] && [ ! -f members/${DIAG_TAG}_test.npy ]; then
  log "diagnoser $DIAG"; $RUN python dgx/diag_cls.py --model "$DIAG" --tag "$DIAG_TAG" --data "$DATA" $DIAG_ARGS 2>&1 | tee logs/diag_$DIAG_TAG.log
fi

# ---------------------------------------------------------------- 4. stacks A0 (no diagnoser) and A (+ every finished diagnoser)
stack_set() {  # stack_set NAME member-tags... : symlink the chosen members into members_sets/NAME and run the nested-OOF stack.
  # A previous submissions/dgx_NAME with a different member list is archived as dgx_NAME.prevK (nothing is overwritten).
  local NAME=$1; shift; local HAVE=()
  for T in "$@"; do
    if [ -f members/${T}_train.npy ] && [ -f members/${T}_test.npy ]; then HAVE+=("$T"); else log "  ($NAME: member $T not available, skipped)"; fi
  done
  local LIST; LIST=$(printf '%s\n' "${HAVE[@]}" | LC_ALL=C sort | tr '\n' ' ' | sed 's/ *$//'); local OUT=submissions/dgx_$NAME
  local SIG; SIG=$(for T in $LIST; do md5sum members/${T}_train.npy members/${T}_test.npy; done; md5sum results/reader_oof_all.csv results/reader_test_gate.csv)
  SIG="$LIST | $(echo "$SIG" | md5sum | cut -c1-16)"     # members AND their contents: a rebuilt member re-runs the stack, a rewrite with equal bytes does not
  if [ -f $OUT/members.txt ] && [ "$(cat $OUT/members.txt)" = "$SIG" ] && [ -f $OUT/submission.csv ]; then log "stack $NAME up to date: $LIST"; return; fi
  if [ -d $OUT ]; then local K=1; while [ -e $OUT.prev$K ]; do K=$((K + 1)); done; mv $OUT $OUT.prev$K; log "  archived old $OUT -> $OUT.prev$K"; fi
  rm -rf members_sets/$NAME; mkdir -p members_sets/$NAME $OUT
  for T in "${HAVE[@]}"; do ln -s "$PWD/members/${T}_train.npy" "$PWD/members/${T}_test.npy" members_sets/$NAME/; done
  log "stack $NAME: $LIST"
  python src/stack.py "$DATA" members_sets/$NAME $OUT --gate results/reader_oof_all.csv results/reader_test_gate.csv 2>&1 | tee logs/stack_$NAME.log
  echo "$SIG" > $OUT/members.txt
}
diag_tags() {  # every finished diagnoser member; $1 = "ps" to include the pseudo-label variants
  for f in members/diag_*_test.npy; do [ -e "$f" ] || continue; T=$(basename "$f" _test.npy)
    case "$T" in *_ps) if [ "${1:-}" = ps ]; then echo "$T"; fi;; *) echo "$T";; esac; done
}
stack_set A0 head qamem tfidf
stack_set A head qamem tfidf $(diag_tags)

# ---------------------------------------------------------------- 5. optional teacher (paid API, train-side only) -> stack B
if [ "$TEACHER" = 1 ]; then
  [ -f results/unlabelled_subset.csv ] || python dgx/teacher_label.py subset --per-question "$PER_Q" --data "$DATA"
  complete results/reader_unlabelled.csv unlabelled "" results/unlabelled_subset.csv || { log "reader transcription of the unlabelled subset"; infer_text logs/infer_unlabelled.log --adapter adapters/star --split unlabelled --ids results/unlabelled_subset.csv --name unlabelled; }
  [ -f results/teacher_eval_report.json ] || { log "teacher eval ($TEACHER_N train rows)"; python dgx/teacher_label.py run --mode eval --n "$TEACHER_N" --model "$TEACHER_MODEL" --data "$DATA" --yes 2>&1 | tee logs/teacher_eval.log; }
  # pre-registered gate: the teacher must beat stack A on wrong-answer rows, otherwise its labels would only add noise
  if python - <<'PY'
import json, sys
t = json.load(open("results/teacher_eval_report.json")); s = json.load(open("submissions/dgx_A/stack_report.json"))
ok = t["teacher_map3_wrong_rows"] > s["nested_wrong_rows"] + 0.02
print(f"teacher wrong-row MAP@3 {t['teacher_map3_wrong_rows']:.4f} vs stack A nested wrong-row {s['nested_wrong_rows']:.4f} -> {'GO' if ok else 'NO-GO'}")
sys.exit(0 if ok else 1)
PY
  then
    [ -f results/teacher_label.csv ] || { log "teacher labels on the unlabelled subset"; python dgx/teacher_label.py run --mode label --model "$TEACHER_MODEL" --data "$DATA" --yes 2>&1 | tee logs/teacher_label.log; }
    [ -f members/qamem_ps_test.npy ] || python dgx/members.py --data "$DATA" --pseudo results/teacher_label.csv --skip-tfidf 2>&1 | tee logs/members_ps.log
    if [ "${SKIP_DIAG:-0}" != 1 ] && [ ! -f members/${DIAG_TAG}_ps_test.npy ]; then
      log "diagnoser with pseudo-label pre-training"; $RUN python dgx/diag_cls.py --model "$DIAG" --tag "${DIAG_TAG}_ps" --pseudo results/teacher_label.csv --data "$DATA" $DIAG_ARGS 2>&1 | tee logs/diag_${DIAG_TAG}_ps.log
    fi
    stack_set B head qamem_ps tfidf $(diag_tags ps)
  else
    log "teacher gate NO-GO: skipping pseudo-labels (no money spent on the unlabelled subset)"
  fi
fi

log "ALL DONE. Reports: results/reader_report.json, results/*_report.json, submissions/dgx_*/stack_report.json"
python dgx/pick_final.py --data "$DATA" 2>&1 | tee -a logs/run_all.log      # -> submissions/FINAL_submission.csv (manual upload)
for S in submissions/dgx_*/submission.csv; do
  case "$S" in *.prev*) continue;; esac
  [ -f "$S" ] && echo "  submit: KAGGLE_API_TOKEN=... python tools/submit.py $S \"$(dirname $S | xargs basename)\""
done
