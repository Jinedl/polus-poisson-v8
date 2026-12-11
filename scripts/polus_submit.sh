set -e

REPS_SMALL=${REPS_SMALL:-3}
REPS_BIG=${REPS_BIG:-3}
SUBMIT=${SUBMIT:-mpisubmit.pl}
DRY=${DRY:-0}
ONLY=${ONLY:-}

mkdir -p logs out

sub() {
    local name=$1 p=$2 t=$3 bin=$4 m=$5 n=$6
    shift 6
    if [ -n "$ONLY" ] && ! [[ $name =~ $ONLY ]]; then
        return 0
    fi
    local opts=""
    [ "$p" -gt 1 ] && opts="$opts -p $p"
    [ "$t" -gt 1 ] && opts="$opts -t $t"
    local ext=out
    case $name in *_jcheck) ext=txt ;; esac
    local cmd="$SUBMIT$opts --stdout logs/$name.$ext --stderr logs/$name.err ./$bin -- $m $n -t $t $*"
    if [ "$DRY" = "1" ]; then
        echo "$cmd"
    else
        eval "$cmd"
    fi
}

run() {
    local bin=$1 m=$2 n=$3 p=$4 t=$5 reps=$6
    local r
    for ((r = 1; r <= reps; r++)); do
        sub "${bin}_${m}x${n}_p${p}_t${t}_r${r}" "$p" "$t" "$bin" "$m" "$n"
    done
}

for g in 20 40; do
    run seq $g $g 1 1 "$REPS_SMALL"
done

sub "seq_80x80_p1_t1_sol" 1 1 seq 80 80 -o out/seq_80.bin
run seq 80 80 1 1 "$REPS_SMALL"
sub "seq_80x80_p1_t1_jcheck" 1 1 seq 80 80 -j

for t in 1 4; do run omp 80 80 1 $t "$REPS_SMALL"; done
for p in 1 2 4; do run mpi 80 80 $p 1 "$REPS_SMALL"; done

run seq 400 600 1 1 "$REPS_BIG"
run seq 800 1200 1 1 "$REPS_BIG"

for t in 2 4 8; do run omp 400 600 1 $t "$REPS_BIG"; done
for t in 4 8; do run omp 800 1200 1 $t "$REPS_BIG"; done

for p in 2 4 8 16; do run mpi 400 600 $p 1 "$REPS_BIG"; done
for p in 4 8 16 32; do run mpi 800 1200 $p 1 "$REPS_BIG"; done
