# make.sh: the drafter's second weight set (tool calls), from nothing: data, the target's streams, training, packing. Every stage that is done is skipped.
#   MODEL=<float Qwen4-35B-A3B> PACKED=<its packed dir> DRAFTER=<float DFlash2 drafter> BASE=<the drafter packed> SERVER=<serve-q4.exe> Q4=<q4.exe>
#   OUT=<work dir, 40 GB> [PY=python] [PORT=8297] [STEPS=3000] [CAP=900000] [AVOID=dir] [SMALL=n] [CHAT=1506 prompts at most] bash tools/drafter/make.sh
# PY needs PyTorch with CUDA. WSL=1: PY is a Linux path and training runs there. The card has to be free: the server takes 25 GB, training about as much.
set -e; : "${MODEL:?}" "${PACKED:?}" "${DRAFTER:?}" "${BASE:?}" "${SERVER:?}" "${Q4:?}" "${OUT:?}"; PORT=${PORT:-8297}; PY=${PY:-python}; PK=${PACKPY:-python}; T=$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; })
ls "$T"/../trellis_enc* | grep -qv "\.cu$" || { echo "build tools/trellis_enc.cu first: nvcc -O3 -std=c++17 -o tools/trellis_enc.exe tools/trellis_enc.cu"; exit 1; }
mkdir -p "$OUT/chat" "$OUT/tools"; trap '[ -z "$p" ] || kill $p 2>/dev/null' EXIT
up() { env -u ENGINE_DRAFTER ENGINE_CTX=$1 ENGINE_IDLOG="$2" "$SERVER" "$PACKED" s4 16 $PORT > "$OUT/server.log" 2>&1 & p=$!
  until curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null; do kill -0 $p || { tail -3 "$OUT/server.log"; exit 1; }; sleep 1; done; }
down() { kill $p; wait $p 2>/dev/null || true; p=; sleep 3; }
taps() { for f in "$1"/*.in; do b=${f%.in}; [ -f "$b.taps.pick" ] && continue; n=$(awk -F, '{ if (NF > m) m = NF } END { print m }' "$f")
  "$Q4" "$PACKED" s4 --taps "$b.taps" --docs "$f" --ctx $(( (n + 64) / 64 * 64 )) 2>&1 | grep "^taps"; done; }
if [ ! -f "$OUT/chat/g000.docs" ]; then rm -f "$OUT/chat-ids.txt"; $PK -I "$T/chat_prompts.py" "$OUT/chat.jsonl"; [ -z "$CHAT" ] || { head -$CHAT "$OUT/chat.jsonl" > "$OUT/c.tmp"; mv "$OUT/c.tmp" "$OUT/chat.jsonl"; }
  up 2048 "$OUT/chat-ids.txt"; $PK -I "$T/collect.py" $PORT "$OUT/chat.jsonl" 16 1024; down; $PK -I "$T/docs.py" chat "$OUT/chat-ids.txt" "$OUT/chat"; fi
if [ ! -f "$OUT/tools/g000.docs" ]; then rm -f "$OUT/tool-ids.txt"; up 4096 "$OUT/tool-ids.txt"
  IDLOG="$OUT/tool-ids.txt" $PK -I "$T/toolcalls.py" $PORT "$OUT/tools" ${AVOID:+--avoid "$AVOID"} ${SMALL:+--small $SMALL}; down; $PK -I "$T/docs.py" tools "$OUT/tool-ids.txt" "$OUT/tools/marks.json" "$OUT/tools" ${CAP:-900000}; fi
taps "$OUT/chat"; taps "$OUT/tools"
if [ ! -f "$OUT/float/model.safetensors" ]; then mkdir -p "$OUT/float"; cp "$DRAFTER/config.json" "$OUT/float/"
  if [ -n "$WSL" ]; then w() { echo "$1" | sed -E 's|^([A-Za-z]):|/mnt/\L\1|'; }; R="wsl -e"; else w() { echo "$1"; }; R=; fi
  MSYS_NO_PATHCONV=1 $R $PY -I -u "$(w "$T")/train.py" "$(w "$DRAFTER")/model.safetensors" "$(w "$MODEL")" "$(w "$OUT")/tools" "$(w "$OUT")/chat" "$(w "$OUT")/float/new.safetensors" --steps ${STEPS:-3000} ${EVERY:+--eval-every $EVERY}
  mv "$OUT/float/new.safetensors" "$OUT/float/model.safetensors"; fi
$PK -I "$T/../pack_dflash.py" "$OUT/float" "$OUT/packed" t4; cp "$BASE/hot-sets.bin" "$OUT/packed/"; echo "done: copy $OUT/packed to $BASE-tools"
