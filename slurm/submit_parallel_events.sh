#!/bin/bash
# ==================================================================
# MAIN ENTRY POINT -- the ONE script to run the pipeline on ALL events.
# ==================================================================
# For every event in data/strain/events/ it submits one GPU job that runs
# slurm/submit_pipeline.sh (single event: setup -> nested sampling -> posterior).
# You do not need to call submit_pipeline.sh yourself, except to test one event.
#
# Run from the repo's top folder:   bash slurm/submit_parallel_events.sh
# Optional:  N_EVENTS=5 OUTPUT_DIR=results_5events bash slurm/submit_parallel_events.sh
#            (first 5 events only, into results_5events/; defaults: all events, results_final/)
# Results:  $OUTPUT_DIR/posteriors/<EVENT>_posterior.pkl   (default results_final/)
# Events that already have a posterior there are skipped, so it is safe to re-run.
# Then combine all events:  PYTHONPATH=pipeline python combine/combine_nuisance_free.py

mkdir -p logs
LOGFILE="logs/submit_parallel_events_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOGFILE") 2>&1

echo "Log for this submission run -> $LOGFILE"
echo "Started: $(date)"
echo "Running from: $(pwd)"
echo ""

# output folder for this run (keep the same name to skip finished events)
OUTPUT_DIR="${OUTPUT_DIR:-results_final}"

EVENTS=$(for d in data/strain/events/*/; do
    name=$(basename "$d")
    [ -f "$d/metadata.json" ] && echo "$name"
done | head -n "${N_EVENTS:-100000}")

if [ -z "$EVENTS" ]; then
    echo "ERROR: no events found under data/strain/events/ (looking for data/strain/events/*/metadata.json)."
    exit 1
fi

echo "Events found: $EVENTS"
echo "Output dir:   $OUTPUT_DIR"
echo ""

n_submitted=0
n_skipped=0

for EVENT_NAME in $EVENTS; do
    posterior_path="${OUTPUT_DIR}/posteriors/${EVENT_NAME}_posterior.pkl"
    if [ -f "$posterior_path" ]; then
        echo "  $EVENT_NAME -> SKIPPED (already have $posterior_path)"
        n_skipped=$((n_skipped + 1))
        continue
    fi

    jobid=$(sbatch --parsable \
        --job-name="$EVENT_NAME" \
        --export=ALL,EVENT_NAME="$EVENT_NAME",OUTPUT_DIR="$OUTPUT_DIR" \
        slurm/submit_pipeline.sh 2>&1)
    sbatch_status=$?
    if [ $sbatch_status -ne 0 ]; then
        echo "  $EVENT_NAME -> SBATCH FAILED: $jobid"
    else
        echo "  $EVENT_NAME -> job $jobid"
        n_submitted=$((n_submitted + 1))
    fi
done

echo ""
echo "Submitted: $n_submitted, Skipped (already done): $n_skipped"
echo "Finished: $(date)"
echo "Track with: squeue -u \$USER"
