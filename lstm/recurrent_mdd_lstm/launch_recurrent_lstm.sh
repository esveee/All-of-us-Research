#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-start}"
if [[ "$MODE" != start && "$MODE" != resume ]]; then
  echo "Usage: ./launch_recurrent_lstm.sh {start|resume}" >&2; exit 2
fi
if [[ ! -f .last_recurrent_mdd_job.json ]]; then
  echo 'Run rebuild_recurrent_mdd.py --mode run and --mode status first.' >&2; exit 2
fi
python rebuild_recurrent_mdd.py --mode status | tee last_recurrent_export_status.log
if ! grep -q 'EXPORT COMPLETED SUCCESSFULLY' last_recurrent_export_status.log; then
  echo 'Dataset export not finished. Do not start training.' >&2; exit 1
fi
ROOT="$(python -c 'import json;print(json.load(open(".last_recurrent_mdd_job.json"))["output_root"])')"
OUTPUT="${ROOT}/lstm_model_runs"
RUN_ID="${MDD_RUN_ID:-recurrent_mdd_lstm_180d_90d_v1}"
export MDD_CACHE_DIR="${MDD_CACHE_DIR:-/home/jupyter/mdd_lstm_cache_recurrent}"
RUNNER="${PYTHON_BIN:-python}"
if [[ "$MODE" == start && -f "${RUN_ID}.pid" ]]; then
  PREVIOUS="$(cat "${RUN_ID}.pid")"
  if kill -0 "$PREVIOUS" 2>/dev/null; then
    echo "Another process with PID $PREVIOUS appears active; refusing duplicate start" >&2; exit 1
  fi
fi
"$RUNNER" -u train_recurrent_mdd_lstm.py \
   --root "$ROOT" --output "$OUTPUT" --run-id "$RUN_ID" --preflight-only
ARGS=()
if [[ "$MODE" == resume ]]; then ARGS+=(--resume); fi
LOG="${RUN_ID}.log"
nohup "$RUNNER" -u train_recurrent_mdd_lstm.py \
  --root "$ROOT" --output "$OUTPUT" --run-id "$RUN_ID" \
  --window 180 --horizon 90 \
  --input-mode values_masks_gaps_relative_recorded \
  --train-neg-ratio "${MDD_TRAIN_NEG_RATIO:-10}" \
  --epochs 20 --patience 4 --val-every 2 \
  --batch-size 128 --num-workers 2 --pos-weight 1.0 \
  --daily-cache sqlite --cache-dir "$MDD_CACHE_DIR" \
  "${ARGS[@]}" > "$LOG" 2>&1 </dev/null &
echo "$!" > "${RUN_ID}.pid"
echo "LSTM PID $(cat "${RUN_ID}.pid"), log: $(pwd)/${LOG}"
echo "Dataset: ${ROOT}"
echo "Aggregate stats: ${OUTPUT}/${RUN_ID}/cohort_stats.json"
echo "Checkpoint: ${OUTPUT}/${RUN_ID}/latest.pt"
echo "Participant splits: ${OUTPUT}/${RUN_ID}/participant_splits.parquet (PROTECTED)"
echo "tail -f ${LOG}"
echo 'Workbench VM autostop kills nohup; extend autostop before unattended training.'
