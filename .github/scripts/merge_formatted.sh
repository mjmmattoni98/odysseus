#!/usr/bin/env bash
# Git merge driver: format all three versions before merging, so upstream's
# unformatted code only conflicts with the fork where the code really differs.
# Usage: merge_formatted.sh BASE OURS THEIRS PATH
set -euo pipefail

base=$1 ours=$2 theirs=$3 path=$4

for file in "$base" "$ours" "$theirs"; do
  # A version that cannot be formatted is merged as it is.
  if bun fmt --no-script --stdin-filepath "$path" <"$file" >"$file.formatted"; then
    cat "$file.formatted" >"$file"
  fi
  rm -f "$file.formatted"
done

# Both sides rename the service worker cache on every release. Use upstream's
# new name with a suffix, so browsers drop caches from either side.
if [ "$path" = static/sw.js ]; then
  cache_name() { sed -nE "s/^const CACHE_NAME = '([a-z0-9-]+)';$/\1/p" "$1"; }
  base_name=$(cache_name "$base") name=$(cache_name "$ours") theirs_name=$(cache_name "$theirs")
  if [ -n "$base_name" ] && [ -n "$name" ] && [ -n "$theirs_name" ]; then
    if [ "$theirs_name" != "$base_name" ]; then name="$theirs_name-fork"; fi
    sed -i -E "s/^const CACHE_NAME = '[a-z0-9-]+';$/const CACHE_NAME = '$name';/" "$base" "$ours" "$theirs"
  fi
fi

git merge-file -L fork -L base -L upstream "$ours" "$base" "$theirs"
