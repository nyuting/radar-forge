#!/usr/bin/env bash
# build_copies.sh <unit> <round> <path-to-page> <opening-end-regex> <segment-start-regex> <segment-end-regex>
# Makes the three cold-read copies of check.md: whole, opening, and opening plus one section.
set -euo pipefail
S=/Users/yuting/repos/radar-forge-readability-scratch
unit=$1; round=$2; src=$3; open_end=$4; seg_start=$5; seg_end=$6
name=$(basename "$src"); base=$S/work/$unit/read-$round
rm -rf "$base"; mkdir -p "$base/whole" "$base/opening" "$base/segment"
cp "$src" "$base/whole/$name"
awk -v e="$open_end" '$0 ~ e {exit} {print}' "$src" > "$base/opening/$name"
{ cat "$base/opening/$name"; awk -v s="$seg_start" -v e="$seg_end" '$0 ~ s {f=1} f && $0 ~ e && $0 !~ s {exit} f {print}' "$src"; } > "$base/segment/$name"
wc -l "$base"/*/"$name"
