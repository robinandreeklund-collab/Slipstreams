#!/bin/bash
# usage (from the repo root, Git Bash): [STREAMS=n] bench/ab-interleave.sh <label> <rounds> "ENV=VAL ..." ...
# Runs every configuration once per round, round-robin, so drift hits all alike; prints min / median us/step, and
# whether the token line equals the first configuration's (DIFF otherwise). STREAMS defaults to 1.
# EXE and MODEL pick the binary and the packed directory (default engine/v2.exe and packed-2b).
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/x64:$PATH"
LABEL=$1; R=$2; shift 2; S=${STREAMS:-1}; IDS="248045 846 198 7734 1206 4838 264 2716 6160 13 248046 198 248045 74455 198"
declare -A V T
for r in $(seq $R); do i=0; for cfg in "$@"; do
  out=$(env V2_Q=s3p5h $cfg ${EXE:-./engine/v2.exe} ${MODEL:-packed-2b} 200 $S $IDS 2>&1)
  v=$(echo "$out" | grep -o '= [0-9.]* us/step' | grep -o '[0-9.]*'); [ -z "$v" ] && v=ERR
  V[$i]="${V[$i]} $v"; T[$i]=$(echo "$out" | grep TOKENS | md5sum | cut -c1-8); i=$((i+1)); done; done
i=0; for cfg in "$@"; do
  if [[ "${V[$i]}" == *ERR* ]]; then printf '%s | %-46s | error\n' "$LABEL" "${cfg:-default}"; else
  s=$(echo ${V[$i]} | tr ' ' '\n' | sort -g)
  printf '%s | %-46s | min %7.1f  med %7.1f  %s\n' "$LABEL" "${cfg:-default}" $(echo "$s"|head -1) $(echo "$s"|sed -n "$(( (R+1)/2 ))p") $([ "${T[$i]}" = "${T[0]}" ] && echo same || echo DIFF); fi
  i=$((i+1)); done
