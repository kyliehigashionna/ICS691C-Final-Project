#!/usr/bin/env bash
# Download the Tatoeba English-Japanese pairs (ManyThings.org) into data/jpn.txt.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data
if [ -f data/jpn.txt ]; then
  echo "data/jpn.txt already exists"; exit 0
fi

tmp="$(mktemp -d)"
# ManyThings.org refuses requests without a browser-like User-Agent.
curl -fL -A "Mozilla/5.0" -o "$tmp/jpn-eng.zip" https://www.manythings.org/anki/jpn-eng.zip
unzip -o -q "$tmp/jpn-eng.zip" jpn.txt -d data
rm -rf "$tmp"

echo "Saved data/jpn.txt ($(wc -l < data/jpn.txt) lines; the notebook expects 117,022)"
