#!/bin/bash
# usage (repo root, Git Bash): bench/pair-interleave.sh <label> <rounds> <tokens> "<prompt ids>" "ENV=VAL ..." ...
# Pass-mode runs (V2_PAIR...) at one stream, configurations round-robin; prints best tok/s, its us/pass and tokens/pass,
# and whether every run printed "tokens equal to plain decoding".
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/x64:$PATH"
LABEL=$1; R=$2; N=$3; IDS=$4; shift 4
declare -A BEST LINE EQ; n=$#
for r in $(seq $R); do i=0; for cfg in "$@"; do
  l=$(env V2_Q=s3p5h $cfg ./engine/v2.exe packed-2b $N 1 $IDS 2>&1 | grep 'PAIR: drafts right')
  t=$(echo "$l" | grep -o '[0-9.]* tok/s' | grep -o '[0-9.]*'); u=$(echo "$l" | grep -o '[0-9.]* us/pass' | grep -o '[0-9.]*'); k=$(echo "$l" | grep -o '[0-9.]* tokens per pass' | grep -o '^[0-9.]*')
  echo "$l" | grep -q 'tokens equal' || EQ[$i]=NOT-EQUAL
  if [ -z "${BEST[$i]}" ] || awk -v a="$t" -v b="${BEST[$i]}" 'BEGIN{exit !(a>b)}'; then BEST[$i]=$t; LINE[$i]="$u us/pass  $k tok/pass"; fi
  i=$((i+1)); done; done
i=0; for cfg in "$@"; do printf '%s | %-52s | %7.1f tok/s  %s  %s\n' "$LABEL" "$cfg" ${BEST[$i]} "${LINE[$i]}" "${EQ[$i]:-equal}"; i=$((i+1)); done
