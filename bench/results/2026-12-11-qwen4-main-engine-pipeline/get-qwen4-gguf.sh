#!/bin/sh
# get-qwen4-gguf.sh [DEST]: downloads Qwen4-35B-A3B UD-Q4_K_M (all shards) and the MTP draft file from unsloth/Qwen4-35B-A3B-GGUF,
# then checks every file's SHA-256 against Hugging Face's record. Safe to re-run: finished files are skipped, partial ones resumed.
# Needs: curl, python3, sha256sum. About 23 GB (exact total printed before the download starts).
# When everything checks out it writes DEST/.complete; the conversions inside the sandbox wait for that file.
set -eu
REPO=unsloth/Qwen4-35B-A3B-GGUF
DEST=${1:-/Strata/Strata-data/models/qwen4-gguf}
mkdir -p "$DEST"
cd "$DEST"
rm -f .complete

echo "== listing $REPO"
curl -sSf --retry 5 "https://huggingface.co/api/models/$REPO/tree/main?recursive=1" -o .tree.json

# pick: every UD-Q4_K_M shard, and the MTP file (Q8_0 preferred); prints "path size sha256" lines
python3 - .tree.json > .files.txt <<'PY'
import json, re, sys
items = [i for i in json.load(open(sys.argv[1])) if i.get("type") == "file"]
def sha(i): return (i.get("lfs") or {}).get("oid", "-")
q4 = sorted(i for i in (x["path"] for x in items) if re.search(r"UD-Q4_K_M.*\.gguf$", i))
mtp = [x["path"] for x in items if re.match(r"mtp-.*\.gguf$", x["path"].rsplit("/", 1)[-1], re.I)]   # MTP/mtp-*.gguf; the same folder also holds dflash-*.gguf
mtp = sorted(mtp, key=lambda p: (0 if "Q8_0" in p else 1, p))[:1]
if not q4: sys.exit("no UD-Q4_K_M gguf in the repo listing")
if not mtp: sys.exit("no MTP gguf in the repo listing")
by = {x["path"]: x for x in items}
for p in q4 + mtp:
    print(p, by[p].get("size", 0), sha(by[p]))
PY
cat .files.txt
awk '{s+=$2} END {printf "== total %.1f GB\n", s/1e9}' .files.txt

while read -r path size sum; do
  out=$(basename "$path")
  case "$path" in *[Mm][Tt][Pp]*) mkdir -p MTP; out="MTP/$out";; esac
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then
    echo "== have $out"
  else
    echo "== get $out ($size bytes)"
    until curl -fL -C - --retry 5 --connect-timeout 30 -o "$out" "https://huggingface.co/$REPO/resolve/main/$path"; do echo "retrying in 20 s"; sleep 20; done
  fi
  if [ "$sum" != "-" ]; then
    echo "== checking $out"
    echo "$sum  $out" | sha256sum -c -
  fi
done < .files.txt

date > .complete
echo "== all files present and checked in $DEST"
