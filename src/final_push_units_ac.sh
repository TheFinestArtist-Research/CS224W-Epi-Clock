#!/bin/bash
# Run one final-push track (1, 2 or 3) one inner unit (fold seed, outer fold) per process.
#
# Why: the track runners write most tables only at the end of the whole run and refuse a
# non-empty output folder. With one process per unit, every unit leaves a complete folder
# of its own and a crash loses at most one unit. Units are independent and every fit sets
# its own seed, so this changes no fit and no comparison. All arms and reps of a unit run in
# one process on one host.
#
# A unit counts as finished only when its folder holds DONE.json. That file is written by
# `src/final_push_merge_ac.py --validate-unit` after the runner exits with status 0 and the
# folder passes the checks there (valid config.json, every table present and readable, finite
# errors and predictions). A rerun of this script skips finished units (resume). An attempt
# that did not finish is left untouched; the next attempt writes to a fresh folder with the
# suffix _r1, _r2, ... Merge the finished units with src/final_push_merge_ac.py.
#
# Usage (from the repo root, inside tmux):
#   bash src/final_push_units_ac.sh <track: t1|t2|t3> <tag-prefix> "<seeds>" "<folds>" [extra runner args]
# Example:
#   bash src/final_push_units_ac.sh t3 _ac_20261207 "0 1 2" "0 1 2 3 4"
# writes results/support_tune_blend_ac_20261207_s0f0/, ..._s0f1/, ...
#
# Environment: PYTHON (default: python on PATH), CS224W_DATA (must be set),
# FINAL_PUSH_LOG_DIR (default: ~/final_push_logs; kept out of git on purpose),
# FINAL_PUSH_MAX_ATTEMPTS (default 3 folders per unit, over all runs of this script).
set -u

track="$1"; prefix="$2"; seeds="$3"; folds="$4"; shift 4
case "$track" in
  t1) script=src/cross_platform_prop_ac.py; base=cross_platform_prop ;;
  t2) script=src/bio_module_deconf_ac.py;   base=bio_module_deconf ;;
  t3) script=src/support_tune_blend_ac.py;  base=support_tune_blend ;;
  *) echo "unknown track $track (use t1, t2 or t3)" >&2; exit 2 ;;
esac
: "${CS224W_DATA:?set CS224W_DATA to the Data folder}"
py="${PYTHON:-python}"
max_attempts="${FINAL_PUSH_MAX_ATTEMPTS:-3}"
logdir="${FINAL_PUSH_LOG_DIR:-$HOME/final_push_logs}"
mkdir -p "$logdir"
status="$logdir/${base}${prefix}.status.tsv"   # one line per event: time, unit, event, seconds, folder

# One launcher per track and prefix on a host: a second one would start the same units again.
exec 9> "$logdir/${base}${prefix}.lock"
if ! flock -n 9; then
  echo "another final_push_units_ac.sh already runs ${base}${prefix} on this host" >&2
  exit 3
fi

note() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "$3" "$4" >> "$status"; }

n_fail=0
for s in $seeds; do
  for f in $folds; do
    unit="s${s}f${f}"
    # Finished already (in any attempt folder)?  Otherwise take the first unused attempt folder.
    done_dir=""; tag=""
    for a in $(seq 0 $((max_attempts - 1))); do
      t="${prefix}_${unit}"; [ "$a" -gt 0 ] && t="${t}_r${a}"
      d="results/${base}${t}"
      if [ -f "$d/DONE.json" ]; then done_dir="$d"; break; fi
      if [ ! -e "$d" ] && [ -z "$tag" ]; then tag="$t"; fi
    done
    if [ -n "$done_dir" ]; then note "$unit" skip_done 0 "$done_dir"; continue; fi
    if [ -z "$tag" ]; then
      note "$unit" FAILED_no_attempt_left 0 "-"; n_fail=$((n_fail + 1)); continue
    fi
    out="results/${base}${tag}"
    log="$logdir/${base}${tag}.log"
    t0=$(date +%s)
    note "$unit" start 0 "$out"
    "$py" "$script" --seeds "$s" --folds "$f" --out-tag "$tag" "$@" > "$log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      "$py" src/final_push_merge_ac.py --validate-unit "$out" >> "$log" 2>&1
      vrc=$?
    else
      vrc=-1
    fi
    dt=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ] && [ $vrc -eq 0 ] && [ -f "$out/DONE.json" ]; then
      note "$unit" done "$dt" "$out"
    else
      note "$unit" "FAILED_rc${rc}_validate${vrc}" "$dt" "$out"
      n_fail=$((n_fail + 1))
    fi
  done
done
note all "finished_with_${n_fail}_failures" 0 "-"
exit $n_fail
