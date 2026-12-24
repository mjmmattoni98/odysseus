#!/usr/bin/env bash
# Merge an upstream ref into the current branch and commit the result.
# Usage: sync_upstream.sh UPSTREAM_REF
set -euo pipefail

upstream=$1
scripts=$(mktemp -d)
trap 'rm -rf "$scripts"' EXIT

# Run a copy, because the merge can change the files in the working tree.
cp .github/scripts/merge_formatted.sh "$scripts/driver.sh"
for extension in js mjs cjs ts css html json yml yaml toml md; do
  echo "*.$extension merge=formatted"
done >"$scripts/attributes"

if ! git -c core.attributesFile="$scripts/attributes" \
  -c merge.formatted.driver="bash '$scripts/driver.sh' %O %A %B %P" \
  merge --no-ff --no-commit "$upstream"; then
  # The fork has no package-lock.json; take upstream's versions into bun.lock.
  if git ls-files --unmerged --error-unmatch package-lock.json >/dev/null 2>&1; then
    git show "$upstream:package-lock.json" >package-lock.json
    rm -f bun.lock
    bun install --lockfile-only --ignore-scripts
    git rm --quiet --force package-lock.json
    git add bun.lock
  fi
  # Accept upstream's deletion of a file that the fork only reformatted.
  mapfile -t unmerged < <(git diff --name-only --diff-filter=U)
  for path in "${unmerged[@]}"; do
    if git cat-file -e ":2:$path" 2>/dev/null && ! git cat-file -e ":3:$path" 2>/dev/null \
      && git show ":1:$path" | bun fmt --no-script --stdin-filepath "$path" >"$scripts/base" \
      && git show ":2:$path" | bun fmt --no-script --stdin-filepath "$path" >"$scripts/ours" \
      && cmp -s "$scripts/base" "$scripts/ours"; then
      git rm --quiet --force -- "$path"
    fi
  done
  conflicts=$(git diff --name-only --diff-filter=U)
  if [ -n "$conflicts" ]; then
    echo "::error::Merge conflicts with upstream. Resolve these files by hand:"
    echo "$conflicts"
    exit 1
  fi
fi

# Files that only upstream changed arrive unformatted.
bun fmt --no-script
git add --all
git commit --quiet --no-edit
