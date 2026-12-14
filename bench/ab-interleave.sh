#!/bin/bash
# usage (from the repo root, Git Bash): bench/ab-interleave.sh <label> <rounds> "ENV=VAL ..." ...
# Runs every configuration once per round, round-robin, so drift hits all alike; prints min / median us/step at one stream.
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/x64:$PATH"
LABEL=$1; R=$2; shift 2; IDS="248045 846 198 7734 1206 4838 264 2716 6160 13 248046 198 248045 74455 198"
declare -A V; n=$#
for r in $(seq $R); do i=0; for cfg in "$@"; do
  v=$(env V2_Q=s3p5h $cfg ./engine/v2.exe packed-2b 200 1 $IDS 2>&1 | grep -o '= [0-9.]* us/step' | grep -o '[0-9.]*'); V[$i]="${V[$i]} $v"; i=$((i+1)); done; done
i=0; for cfg in "$@"; do s=$(echo ${V[$i]} | tr ' ' '\n' | sort -g); printf '%s | %-46s | min %7.1f  med %7.1f\n' "$LABEL" "${cfg:-default}" $(echo "$s"|head -1) $(echo "$s"|sed -n "$(( (R+1)/2 ))p"); i=$((i+1)); done
