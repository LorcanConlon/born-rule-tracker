#!/bin/bash
# Publishes finished results: copies them into results/, commits results/, docs/ and contributions/, and pushes.
# Called by tick_all.sh when `git config kappa.publish true` is set in this clone; safe to run by hand.
# Working folders (data*/) hold state and logs and are never committed; results/ is the public copy.
cd "$(dirname "$0")"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
[ -d .git ] || { echo "not a git repository; nothing published"; exit 0; }
for d in data data_iqm data_quandela data_compare; do
  for f in runs.jsonl history.csv config.json; do
    [ -f $d/$f ] && { mkdir -p results/$d; cp $d/$f results/$d/$f; }
  done
done
for p in results docs contributions; do [ -e $p ] && git add -A $p; done
if git diff --cached --quiet; then echo "nothing new to publish"; exit 0; fi
git commit -q -m "Results update $(date -u +%Y-%m-%d)" || exit 1
git remote get-url origin >/dev/null 2>&1 || { echo "committed locally; no remote is set"; exit 0; }
branch="$(git rev-parse --abbrev-ref HEAD)"
git pull -q --rebase origin "$branch" || { git rebase --abort 2>/dev/null; echo "could not merge remote changes; resolve by hand"; exit 1; }
git push -q origin "$branch" || { echo "push failed; it is retried at the next daily check"; exit 1; }
echo "published"
