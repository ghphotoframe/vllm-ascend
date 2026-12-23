#!/usr/bin/env bash
set -u
cd /tmp/ling-pr1
soc=$1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VLLM_VERSION VLLM_USE_V2_MODEL_RUNNER VLLM_USE_V1
for version in 30 31;do
    [[ "$version" == 30 ]] && export MODEL_PATH=/home/admin/model || export MODEL_PATH=/home/admin/draft-model
    folder="$PWD/$version"
    mkdir -p "$folder"
    if [[ ! -r "$MODEL_PATH/config.json" ]]; then echo no-model > "$folder/issue";continue;fi
    date -u
    echo "loading $version"
    python inspect_shards.py "$MODEL_PATH" > "$folder/headers.json" &
    header_pid=$!
    LING_TRACE_NAMES=1 PYTHONPATH="$PWD/observe:${PYTHONPATH:-}" setsid bash setup.sh </dev/null >server.log 2>&1 &
    server=$!
    echo "$server" >server.pid
    for ((i=0; i<180; i++));do
        if ! kill -0 "$server" 2>/dev/null;then break;fi
        if curl -fs --max-time 4 http://127.0.0.1:8000/health >/dev/null;then break;fi
        sleep 5
    done
    if curl -fs --max-time 5 http://127.0.0.1:8000/health >/dev/null;then
        page=$(sed -nE 's/.*Setting attention block size to ([0-9]+) tokens.*/\1/p' server.log |head -1)
        echo "$version actual_page=${page:-128}"
        (
          cd "$folder"
          python -u ../smoke.py --text-only --output smoke.json;echo "smoke $?"
          python -u ../accuracy.py --label "$soc-$version" --output accuracy.json;echo "probs $?"
          python -u ../extra.py --label "$soc-$version" --text-only --page "${page:-128}";echo "extra $?"
          python -u ../gsm8k_sample.py --data ../jsonl --output gsm8k.json --limit 16;echo "gsm $?"
          python -u ../accuracy.py --label "$soc-$version-repeat" --output repeat.json;echo "repeat $?"
        ) >"$folder/client.log" 2>&1
    else
        echo failed > "$folder/issue"
    fi
    wait "$header_pid"
    cp -f server.log server.pid init-npu.txt "$folder/"
    if kill -0 "$server" 2>/dev/null;then
        kill -TERM "$server"
        for ((i=0; i<40; i++));do
            if ! kill -0 "$server" 2>/dev/null; then break; fi
            sleep 2
        done
        if kill -0 "$server" 2>/dev/null;then echo shutdown-pending;exit 2;fi
    fi
    wait "$server"
    sleep 4
    echo done-"$version"
    date -u
done
echo ready > finished
