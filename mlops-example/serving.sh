#!/usr/bin/env bash
# Run with the ClearML virtual environment active and SERVING_ID exported.
set -euo pipefail
cd "$(dirname "$0")"
: "${SERVING_ID:?Export SERVING_ID from clearml-serving create first}"
cli=(clearml-serving --id "$SERVING_ID")

case "${1:-}" in
  register)
    "${cli[@]}" config --triton-grpc-server 127.0.0.1:19001
    for name in sentiment_v1 sentiment_v2; do
      config="../docker/triton/models/$name/config.pbtxt"
      id=$(awk -F'"' '/string_value:/ {print $2}' "$config")
      [[ "$id" =~ ^[0-9a-f]{32}$ ]] || { echo "Invalid MODEL_ID in $config" >&2; exit 1; }
      if [[ "$name" == sentiment_v2 ]]; then
        "${cli[@]}" model add --engine sklearn --endpoint sentiment \
          --model-id "$id" --preprocess 4.preprocessing.py
      fi
      "${cli[@]}" model add --engine triton --endpoint "$name" --model-id "$id" \
        --preprocess 6.triton_preprocessing.py --input-name TEXT --input-type int32 \
        --input-size -1 --output-name PREDICTION --output-type int64 --output-size 1
    done
    exit 0 ;;
  blue) weights=(1.0 0.0) ;;
  green) weights=(0.0 1.0) ;;
  canary) weights=(0.9 0.1) ;;
  *) echo "Usage: $0 register|blue|green|canary" >&2; exit 2 ;;
esac
"${cli[@]}" model canary --endpoint production \
  --input-endpoints sentiment_v1 sentiment_v2 --weights "${weights[@]}"
