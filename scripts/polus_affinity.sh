set -e

REPS_SMALL=${REPS_SMALL:-3}
REPS_BIG=${REPS_BIG:-3}
DRY=${DRY:-0}
ONLY=${ONLY:-}
LOGDIR=${LOGDIR:-logs_omp}
LAUNCH=${LAUNCH:-/polusfs/lsf/openmp/launchOpenMP.py}
TPC=${TPC:-8}

mkdir -p "$LOGDIR"

job() {
    local bin=$1 m=$2 n=$3 t=$4 r=$5
    local name="${bin}_${m}x${n}_p1_t${t}_r${r}"
    if [ -n "$ONLY" ] && ! [[ $name =~ $ONLY ]]; then
        return 0
    fi
    local cores=$(( (t + TPC - 1) / TPC ))
    local cmd="bsub -n 1 -W 00:15 -R \"affinity[core($cores)]\" -J $name -oo $LOGDIR/$name.out -eo $LOGDIR/$name.err env OMP_NUM_THREADS=$t OMP_DISPLAY_ENV=true $LAUNCH ./$bin $m $n -t $t"
    if [ "$DRY" = "1" ]; then
        echo "$cmd"
    else
        eval "$cmd"
    fi
}

runs() {
    local bin=$1 m=$2 n=$3 reps=$4
    shift 4
    local t r
    for t in "$@"; do
        for ((r = 1; r <= reps; r++)); do
            job "$bin" "$m" "$n" "$t" "$r"
        done
    done
}

runs omp 80 80 "$REPS_SMALL" 16
runs omp 400 600 "$REPS_BIG" 16
runs omp 800 1200 "$REPS_BIG" 16 32
