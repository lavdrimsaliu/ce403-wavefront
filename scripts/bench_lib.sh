# bench_lib.sh - helpers for the benchmark scripts (source this file).
# Every measurement becomes one line of key=value pairs in logs/<name>.log:
#   version=omp_tiled threads=8 T=512 N=50000 M=50000 id=... run=3 best=... time=...
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ID=${ID:-1006646}          # personal ID
RUNS=${RUNS:-5}            # the report uses the median of these
SWEEP=${SWEEP:-50000}      # N = M for parameter sweeps
FULL=${FULL:-100000}       # N = M for the summary table (graded size)
MPIRUN="mpirun --use-hwthread-cpus --bind-to none"

start_log() { LOG=logs/$1.log; echo "# $1  $(date -u +%FT%TZ)  $(uname -r)" > "$LOG"; echo "== $1"; }
# rec "<key=value labels>" command...   (append one measurement to the log)
rec() { local label=$1; shift; echo "$label $("$@" 2>>"$LOG.err" | tail -1)" >> "$LOG"; }
finish() { [ -s "$LOG.err" ] && { echo "stderr output in $LOG.err"; head -3 "$LOG.err"; } || rm -f "$LOG.err"; }
