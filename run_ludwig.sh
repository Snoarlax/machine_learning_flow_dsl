#!/usr/bin/env bash
#
# run_ludwig.sh - a CLI wrapper around `uv run ludwig` for arbitrary
# datasets and configs, so you don't have to remember the exact
# ludwig flags every time.
#
# Usage:
#   ./run_ludwig.sh train    -c CONFIG (-d DATASET | --train-set FILE [--val-set FILE] --test-set FILE) [-o OUTDIR]
#   ./run_ludwig.sh lazy     -p DIR [-o OUTDIR]
#   ./run_ludwig.sh evaluate -m MODEL_PATH -d DATASET [-o OUTDIR]
#   ./run_ludwig.sh predict  -m MODEL_PATH -d DATASET [-o OUTDIR]
#   ./run_ludwig.sh visualize -t TEST_STATS_JSON [-v VIZ_TYPE] [-o OUTDIR]
#
# Examples:
#   ./run_ludwig.sh train -c nsl_kdd_config.yaml --train-set nsl_kdd_train.csv --test-set nsl_kdd_test.csv -o results_nsl_kdd
#   ./run_ludwig.sh train -c mnist_config.yaml -d mnist_full.csv -o results_mnist
#   ./run_ludwig.sh lazy -p ./nsl_kdd_data -o results_nsl_kdd
#   ./run_ludwig.sh evaluate -m results_nsl_kdd/experiment_run/model -d nsl_kdd_test.csv -o results_nsl_kdd_eval
#   ./run_ludwig.sh predict  -m results_nsl_kdd/experiment_run/model -d nsl_kdd_test.csv -o results_nsl_kdd_predictions
#   ./run_ludwig.sh visualize -t results_nsl_kdd/experiment_run/test_statistics.json -v confusion_matrix -o viz_output
#
# Flags:
#   -c, --config FILE       Ludwig YAML config (train only, required)
#   -d, --dataset FILE      Single dataset file - Ludwig auto-splits (train/evaluate/predict)
#       --train-set FILE    Explicit training set (train only, alternative to -d)
#       --val-set FILE      Explicit validation set (train only, optional)
#       --test-set FILE     Explicit test set (train only, used with --train-set)
#   -p, --dir DIR           Directory to search for config/train/test files (lazy only)
#   -m, --model DIR         Path to a trained model directory (evaluate/predict)
#   -t, --test-stats FILE   test_statistics.json path (visualize only)
#   -v, --viz-type TYPE     Visualization type (visualize only, default: confusion_matrix)
#   -o, --output DIR        Output directory (default: auto-timestamped)
#   -n, --dry-run           Print the ludwig command without running it
#   -h, --help              Show this help and exit
#
set -euo pipefail

SCRIPT_NAME="$(basename "$0")"

# ---------- colors (only if stdout is a terminal) ----------
if [[ -t 1 ]]; then
    C_RED=$'\033[0;31m'; C_GREEN=$'\033[0;32m'; C_YELLOW=$'\033[0;33m'
    C_BLUE=$'\033[0;34m'; C_BOLD=$'\033[1m'; C_RESET=$'\033[0m'
else
    C_RED=""; C_GREEN=""; C_YELLOW=""; C_BLUE=""; C_BOLD=""; C_RESET=""
fi

log_info()  { echo "${C_BLUE}[info]${C_RESET} $*"; }
log_ok()    { echo "${C_GREEN}[ok]${C_RESET} $*"; }
log_warn()  { echo "${C_YELLOW}[warn]${C_RESET} $*"; }
log_err()   { echo "${C_RED}[error]${C_RESET} $*" >&2; }

print_help() {
    sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

# ---------- defaults ----------
COMMAND=""
CONFIG=""
DATASET=""
TRAIN_SET=""
VAL_SET=""
TEST_SET=""
LAZY_DIR=""
MODEL_PATH=""
TEST_STATS=""
VIZ_TYPE="confusion_matrix"
OUTPUT_DIR=""
DRY_RUN=false

# ---------- helper: require a file to exist ----------
require_file() {
    local path="$1" label="$2"
    if [[ -z "$path" ]]; then
        log_err "Missing required argument: $label"
        exit 1
    fi
    if [[ ! -f "$path" ]]; then
        log_err "$label not found: $path"
        exit 1
    fi
}

require_dir() {
    local path="$1" label="$2"
    if [[ -z "$path" ]]; then
        log_err "Missing required argument: $label"
        exit 1
    fi
    if [[ ! -d "$path" ]]; then
        log_err "$label not found (or not a directory): $path"
        exit 1
    fi
}

# ---------- helper: find exactly one file in a dir matching a case-insensitive
# regex pattern (non-recursive). Errors out on zero or multiple matches. ----------
find_one_match() {
    local dir="$1" pattern="$2" label="$3"
    local matches=()
    local f base

    while IFS= read -r -d '' f; do
        base="$(basename "$f")"
        if [[ "$base" =~ $pattern ]]; then
            matches+=("$f")
        fi
    done < <(find "$dir" -maxdepth 1 -type f -print0 | sort -z)

    if [[ ${#matches[@]} -eq 0 ]]; then
        log_err "lazy: no file matching /$pattern/i found for $label in $dir"
        exit 1
    elif [[ ${#matches[@]} -gt 1 ]]; then
        log_err "lazy: multiple files matching /$pattern/i found for $label in $dir:"
        printf '  %s\n' "${matches[@]}" >&2
        exit 1
    fi

    printf '%s' "${matches[0]}"
}

# ---------- parse subcommand ----------
if [[ $# -eq 0 ]]; then
    print_help
    exit 1
fi

COMMAND="$1"
shift

case "$COMMAND" in
    train|lazy|evaluate|predict|visualize|-h|--help)
        ;;
    *)
        log_err "Unknown command: $COMMAND"
        echo "Valid commands: train, lazy, evaluate, predict, visualize"
        exit 1
        ;;
esac

if [[ "$COMMAND" == "-h" || "$COMMAND" == "--help" ]]; then
    print_help
    exit 0
fi

# ---------- parse flags ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config)      CONFIG="$2"; shift 2 ;;
        -d|--dataset)      DATASET="$2"; shift 2 ;;
        --train-set)       TRAIN_SET="$2"; shift 2 ;;
        --val-set)         VAL_SET="$2"; shift 2 ;;
        --test-set)        TEST_SET="$2"; shift 2 ;;
        -p|--dir)          LAZY_DIR="$2"; shift 2 ;;
        -m|--model)        MODEL_PATH="$2"; shift 2 ;;
        -t|--test-stats)   TEST_STATS="$2"; shift 2 ;;
        -v|--viz-type)     VIZ_TYPE="$2"; shift 2 ;;
        -o|--output)       OUTPUT_DIR="$2"; shift 2 ;;
        -n|--dry-run)      DRY_RUN=true; shift ;;
        -h|--help)         print_help; exit 0 ;;
        *)
            log_err "Unknown flag: $1"
            exit 1
            ;;
    esac
done

# ---------- lazy: resolve config/train/test/val from a directory ----------
if [[ "$COMMAND" == "lazy" ]]; then
    require_dir "$LAZY_DIR" "--dir"

    CONFIG="$(find_one_match "$LAZY_DIR" '.*config.*\.ya?ml$' "config")"
    TRAIN_SET="$(find_one_match "$LAZY_DIR" '.*train.*\.csv$' "train set")"
    TEST_SET="$(find_one_match "$LAZY_DIR" '.*test.*\.csv$' "test set")"

    log_info "lazy: matched config -> $CONFIG"
    log_info "lazy: matched train set -> $TRAIN_SET"
    log_info "lazy: matched test set -> $TEST_SET"

    # optional: pick up a validation set if one is present, but don't
    # require it - a missing val set is fine for lazy mode.
    VAL_MATCHES=()
    while IFS= read -r -d '' f; do
        base="$(basename "$f")"
        if [[ "$base" =~ .*val.*\.csv$ ]]; then
            VAL_MATCHES+=("$f")
        fi
    done < <(find "$LAZY_DIR" -maxdepth 1 -type f -print0 | sort -z)

    if [[ ${#VAL_MATCHES[@]} -eq 1 ]]; then
        VAL_SET="${VAL_MATCHES[0]}"
        log_info "lazy: matched val set -> $VAL_SET"
    elif [[ ${#VAL_MATCHES[@]} -gt 1 ]]; then
        log_err "lazy: multiple files matching /.*val.*\\.csv/i found for val set in $LAZY_DIR:"
        printf '  %s\n' "${VAL_MATCHES[@]}" >&2
        exit 1
    fi

    COMMAND="train"
fi

# ---------- default output dir ----------
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="results_${COMMAND}_$(date +%Y%m%d_%H%M%S)"
fi

# ---------- check uv + ludwig are available ----------
if ! command -v uv &>/dev/null; then
    log_err "uv not found on PATH. Install it first: https://docs.astral.sh/uv/"
    exit 1
fi

# ---------- build the ludwig command per subcommand ----------
CMD=(uv run ludwig)

case "$COMMAND" in
    train)
        require_file "$CONFIG" "--config"
        CMD+=(train --config "$CONFIG")

        if [[ -n "$DATASET" ]]; then
            require_file "$DATASET" "--dataset"
            CMD+=(--dataset "$DATASET")
        elif [[ -n "$TRAIN_SET" ]]; then
            require_file "$TRAIN_SET" "--train-set"
            require_file "$TEST_SET" "--test-set"
            CMD+=(--training_set "$TRAIN_SET" --test_set "$TEST_SET")
            if [[ -n "$VAL_SET" ]]; then
                require_file "$VAL_SET" "--val-set"
                CMD+=(--validation_set "$VAL_SET")
            fi
        else
            log_err "train requires either -d/--dataset, or --train-set + --test-set"
            exit 1
        fi

        CMD+=(--output_directory "$OUTPUT_DIR")
        ;;

    evaluate)
        require_dir "$MODEL_PATH" "--model"
        require_file "$DATASET" "--dataset"
        CMD+=(evaluate --model_path "$MODEL_PATH" --dataset "$DATASET" --output_directory "$OUTPUT_DIR")
        ;;

    predict)
        require_dir "$MODEL_PATH" "--model"
        require_file "$DATASET" "--dataset"
        CMD+=(predict --model_path "$MODEL_PATH" --dataset "$DATASET" --output_directory "$OUTPUT_DIR")
        ;;

    visualize)
        require_file "$TEST_STATS" "--test-stats"
        CMD+=(visualize --visualization "$VIZ_TYPE" --test_statistics "$TEST_STATS" --output_directory "$OUTPUT_DIR")
        ;;
esac

# ---------- run (or print) ----------
log_info "Command: ${C_BOLD}${CMD[*]}${C_RESET}"
log_info "Output directory: $OUTPUT_DIR"

if $DRY_RUN; then
    log_warn "Dry run - not executing."
    exit 0
fi

mkdir -p "$OUTPUT_DIR"
START_TIME=$(date +%s)

if "${CMD[@]}"; then
    ELAPSED=$(( $(date +%s) - START_TIME ))
    log_ok "$COMMAND finished in ${ELAPSED}s. Output in: $OUTPUT_DIR"
else
    STATUS=$?
    log_err "$COMMAND failed (exit code $STATUS). See output above."
    exit "$STATUS"
fi
