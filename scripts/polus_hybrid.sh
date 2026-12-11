set -e

REPS_SMALL=${REPS_SMALL:-3}
REPS_BIG=${REPS_BIG:-3}
DRY=${DRY:-0}
ONLY=${ONLY:-}
LOGDIR=${LOGDIR:-logs_hyb}
TPC=${TPC:-8}

mkdir -p "$LOGDIR"

job() {
    local m=$1 n=$2 p=$3 t=$4 r=$5
    local name="hybrid_${m}x${n}_p${p}_t${t}_r${r}"
    if [ -n "$ONLY" ] && ! [[ $name =~ $ONLY ]]; then
        return 0
    fi
    local cores=$(( (t + TPC - 1) / TPC ))
    local cmd="bsub -n $p -W 00:15 -R \"affinity[core($cores)]\" -J $name -oo $LOGDIR/$name.out -eo $LOGDIR/$name.err env OMP_NUM_THREADS=$t mpiexec ./hybrid $m $n -t $t"
    if [ "$DRY" = "1" ]; then
        echo "$cmd"
    else
        eval "$cmd"
    fi
}

runs() {
    local m=$1 n=$2 p=$3 reps=$4
    shift 4
    local t r
    for t in "$@"; do
        for ((r = 1; r <= reps; r++)); do
            job "$m" "$n" "$p" "$t" "$r"
        done
    done
}

runs 80 80 1 "$REPS_SMALL" 4
runs 80 80 2 "$REPS_SMALL" 4
runs 400 600 2 "$REPS_BIG" 1 2 4 8
runs 800 1200 4 "$REPS_BIG" 1 2 4 8
