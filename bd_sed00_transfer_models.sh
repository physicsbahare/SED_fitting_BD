#!/usr/bin/env bash
# SED00 transfer supplement. Run on vertecs; old server is read-only.
set -euo pipefail
export LC_ALL=C
OLD=bahareh@140.114.94.230
DEST=/mnt/E_202/Brown_Dwarf_Models
if [[ "$(hostname -s)" != vertecs ]]; then
  echo "STOP: run on vertecs." >&2; exit 1
fi
test -d "$DEST" && test -w "$DEST" || { echo "STOP: destination absent or not writable"; exit 1; }
command -v ssh >/dev/null && command -v rsync >/dev/null
if [[ $# -gt 1 ]]; then echo "Usage: $0 [verified absolute source root]"; exit 2; fi
if [[ $# -eq 1 ]]; then
  SRC=$1
else
  echo "Locating model roots on NTHUCG230..."
  ROOTS=$(ssh "$OLD" 'for d in "$HOME" /mnt /media /data /srv; do
    [ -d "$d" ] || continue
    find "$d" -maxdepth 4 -type d \( -iname Brown_Dwarf_Models -o -iname Brown_Dwarf_Model \) -print -prune -o -type d \( -name .git -o -name .cache -o -name miniforge3 -o -name anaconda3 -o -name miniconda3 \) -prune
  done; true' | sort -u)
  printf 'Discovered source roots:\n%s\n' "$ROOTS"
  count=$(printf '%s\n' "$ROOTS" | awk 'NF {n++} END {print n+0}')
  if [[ "$count" != 1 ]]; then
    echo "STOP: no unique source root. Report the discovered paths; do not guess." >&2
    exit 2
  fi
  SRC=$ROOTS
fi
# Restrict remote path characters; no shell metacharacters in an SSH command.
[[ "$SRC" =~ ^/[A-Za-z0-9_./\ -]+$ ]] && [[ "$SRC" != *"/../"* ]] || { echo "STOP: unsupported source path"; exit 2; }
[[ "$(basename "$SRC" | tr '[:upper:]' '[:lower:]')" =~ ^brown_dwarf_models?$ ]] || { echo "STOP: source is not a model root"; exit 2; }
SRC=$(ssh "$OLD" "test -d '$SRC' && readlink -f '$SRC'")
[[ -n "$SRC" && "$SRC" =~ ^/[A-Za-z0-9_./\ -]+$ ]] || exit 2
echo "SOURCE=$OLD:$SRC/"
echo "DEST=$DEST/"
echo "Source top-level directories:"
ssh "$OLD" "find '$SRC' -mindepth 1 -maxdepth 1 -type d -print"
echo "Destination filesystem:"
df -h "$DEST"
echo "Dry run: missing files only."
plan=$(rsync -rtsn --ignore-existing --partial-dir=.sed00-rsync-partial --stats "$OLD:$SRC/" "$DEST/")
printf '%s\n' "$plan"
need=$(printf '%s\n' "$plan" | awk -F': ' '/^Total transferred file size:/ {gsub(/[^0-9]/,"",$2); print $2}')
free=$(df -PB1 "$DEST" | awk 'NR==2 {print $4}')
[[ "$need" =~ ^[0-9]+$ && "$free" =~ ^[0-9]+$ ]] || { echo "STOP: cannot calculate disk requirement"; exit 3; }
(( free > need + 1073741824 )) || { echo "STOP: insufficient free space (+1 GiB margin)"; exit 3; }
echo "Copying only missing regular files; no deletes or overwrites."
rsync -rts --ignore-existing --partial-dir=.sed00-rsync-partial --info=progress2,stats2 "$OLD:$SRC/" "$DEST/"
echo
echo "Post-transfer missing-file check (nonempty itemized file output needs review):"
rsync -rtsn --ignore-existing --partial-dir=.sed00-rsync-partial --out-format='%i %n' "$OLD:$SRC/" "$DEST/"
echo "Post-transfer existing-size mismatch check (nonempty itemized file output needs review; no writes):"
rsync -rsn --existing --size-only --out-format='%i %n' "$OLD:$SRC/" "$DEST/"
echo "TRANSFER COMMANDS FINISHED; inspect audit output. No checksum equivalence or model validation claimed."
