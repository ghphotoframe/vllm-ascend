#!/usr/bin/env bash
set -u
label=${1:?A2 or A3}
for ((i=0; i<200; i++)); do
    if curl --silent -f --max-time 4 http://127.0.0.1:8000/health; then break; fi
    if [[ -f server.pid ]] && ! kill -0 "$(cat server.pid)" 2>/dev/null; then echo 'server terminated';exit 1;fi
    sleep 4
done
curl -sf --max-time 5 http://127.0.0.1:8000/health || exit 1
date -u
media=(--text-only)
if [[ ${2:-vl} = vl ]]; then
    python - <<'PY' || exit 1
import cv2
import numpy as np
w = cv2.VideoWriter("red-blue.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (224, 224))
assert w.isOpened()
for bgr in ((0,0,255),(255,0,0)):
    for _ in range(8):
        w.write(np.full((224,224,3),bgr, dtype=np.uint8))
w.release()
PY
    media=(--video red-blue.mp4)
fi
python -u smoke.py --output smoke.json "${media[@]}"; smoke_rc=$?
echo "smoke $smoke_rc";date -u
curl -sf --max-time 5 http://127.0.0.1:8000/health || exit 1
python -u accuracy.py --label "$label-pr1" --output accuracy.json; prob_rc=$?
echo "probabilities $prob_rc";date -u
curl -sf --max-time 5 http://127.0.0.1:8000/health || exit 1
python -u gsm8k_sample.py --data jsonl --output gsm8k.json; gsm_rc=$?
echo "GSM8K $gsm_rc";date -u
exit "$((smoke_rc || prob_rc || gsm_rc))"
