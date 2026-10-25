#!/usr/bin/env bash
# Guard checks on the commits between BASE and HEAD. Everyone pushes to main (Leonardo's decision,
# 2026-10-25), so these run before each push (the hook .githooks/pre-push) and again in CI on
# every branch push, tag push and pull request (.github/workflows/tests.yml). Both run the copy of
# this script in BASE when BASE has one, so a push cannot weaken its own check.
#
# Usage: bash .github/guards.sh BASE HEAD
#   BASE: the commit the push or PR starts from (for a push to main: the old tip of main).
#   HEAD: the commit that is pushed.
#
# Fails (exit 1) if, in the end result or in any one of those commits,
#   1) one of the six hashed third_party/ modules changes,
#   2) an existing per-epoch test log under results/third_party/ (train_log_*.csv,
#      history_*.json, q_*.log) changes in any way or is deleted; new ones are allowed, or
#   3) a file over 10 MB is added,
# or if 4) a commit message asks GitHub to skip CI ([skip ci] and the like).
# 5) It warns, but does not fail, when the guard files themselves change: those changes need
#    Leonardo's OK (see "Git" in AGENTS.md).
# It prints file names only, never file content.
set -eo pipefail

base=$1
head=$2
if [ -z "$base" ] || [ -z "$head" ]; then
  echo "usage: bash .github/guards.sh BASE HEAD" >&2
  exit 2
fi
for c in "$base" "$head"; do
  if ! git cat-file -e "$c^{commit}" 2>/dev/null; then
    echo "::error::guards: commit $c is not in this clone. Run git fetch origin first."
    exit 1
  fi
done

fail=0
g() { git -c core.quotePath=false "$@"; }   # file names as they are, also non-ASCII ones
# Files changed from where the commits left BASE, plus the files each commit changes on its
# own (merge commits list none), so a change that a later commit undoes is still seen.
# Renames count as delete + add.
changed=$( (g diff --name-only --no-renames "$base...$head";
            g log --format= --name-only --no-renames "$base..$head") | sort -u)
# The same, without added files: every other change (edit, delete, type change such as a
# symlink, ...) of a file that existed before.
modified=$( (g diff --name-only --no-renames --diff-filter=a "$base...$head";
             g log --format= --name-only --no-renames --diff-filter=a "$base..$head") | sort -u)

# 1) The six modules whose SHA-256 the third-party runners check before a run.
for f in third_party/run_graphage.py third_party/run_relage.py \
         third_party/run_graphage_seq.py third_party/local_patches.py \
         third_party/relage_patches.py third_party/run_graphage_seq_lso.py; do
  if grep -qxF "$f" <<< "$changed"; then
    echo "::error::$f is a hashed module. Do not change it."
    fail=1
  fi
done

# 2) Per-epoch logs of the third-party runs (they hold test MAE). Existing ones must not change.
#    Only file names are printed, never content.
if grep -E '^results/third_party/(.*/)?(train_log_[^/]*\.csv|history_[^/]*\.json|q_[^/]*\.log)$' <<< "$modified"; then
  echo "::error::These commits change or delete per-epoch test logs under results/third_party/."
  fail=1
fi

# 3) No file over 10 MB in any of the commits (a merge keeps every commit of the merged branch).
big=$(git rev-list --objects "$base..$head" \
      | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
      | awk '$1 == "blob" && $2 > 10485760')
if [ -n "$big" ]; then
  echo "$big"
  echo "::error::These commits add a file over 10 MB. Put data in the shared Data folder instead."
  fail=1
fi

# 4) GitHub skips the whole CI run for a push whose commit message has one of these markers.
msgs=$(git log --format=%B "$base..$head")
if grep -qiE '\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|^skip-checks: *true' <<< "$msgs"; then
  echo "::error::A commit message has [skip ci] or a similar marker. Reword it before you push."
  fail=1
fi

# 5) The guard files: allowed, but they need Leonardo's OK.
for f in .github/guards.sh .githooks/pre-push .github/workflows/tests.yml; do
  if grep -qxF "$f" <<< "$changed"; then
    echo "::warning::$f changes. Changes to the guard files need Leonardo's OK (AGENTS.md, Git)."
  fi
done

if [ "$fail" = 0 ]; then
  echo "guards: ok ($(git rev-list --count "$base..$head") commits checked)"
fi
exit $fail
