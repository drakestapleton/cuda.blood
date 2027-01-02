#!/bin/sh
# SPDX-License-Identifier: MIT
# run.sh stats|check|time|facts|sanitize DIR. DIR holds the programs built by ../mk/bench.mk.
set -eu
mode=$1
cd "$2"
N=${BENCH_N:-256}
CHECK_STEPS=3
HEAT_STEPS=${BENCH_HEAT_STEPS:-20}
REDUCE_STEPS=${BENCH_REDUCE_STEPS:-20}
ROUNDS=${BENCH_ROUNDS:-3}
PASSES=${BENCH_PASSES:-4}
BATCHES=${BENCH_BATCHES:-3}
heat_sides="blood cuda_sep cuda_fused"
reductions="reduce_sum reduce_max dot_product"

fail() { echo "FAIL: $*" >&2; exit 1; }

# Run one GPU process. Other jobs share the chip, so a start that runs out of
# device memory is retried and counted. Any other failure stops the run.
gpu() { # stdout-file command...
  file=$1
  shift
  tries=0
  while ! "$@" > "$file" 2> process.err; do
    grep -Eqi 'out of memory|failed with error 2([^0-9]|$)' process.err || { cat process.err >&2; fail "$*"; }
    tries=$((tries + 1))
    echo "$(date -u +%FT%TZ) out of device memory: $*" >> retries.log
    [ "$tries" -lt 120 ] || fail "no device memory after $tries tries: $*"
    sleep 5
  done
}

run_side() { # side row steps batches out
  case $1 in
    blood) gpu process.out ./blood "$2" field.bin "$N" "$3" "$4" "$5" ;;
    *) gpu process.out "./$1" field.bin "$N" "$3" "$4" "$5" ;;
  esac
}

xid_cursor() {
  journalctl -k -n 1 --show-cursor > start.log || fail "cannot read the kernel log"
  sed -n 's/^-- cursor: //p' start.log
}
xid_delta() {
  [ -n "$1" ] || fail "missing kernel cursor"
  journalctl -k --after-cursor "$1" > kernel.log || fail "cannot read the kernel log"
  delta=$(grep -c Xid kernel.log) || [ "$?" -eq 1 ] || fail "cannot count Xid lines"
  echo "XID_DELTA=$delta"
  [ "$delta" -eq 0 ] || { grep Xid kernel.log >&2; fail "new Xid lines in kernel.log"; }
}

state() { # label
  echo "== $1 $(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv
  echo "compute processes: pid, memory, program"
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
  printf '%s\n' "$apps" | sed 's|, /.*/|, |'
}

check_outputs() {
  : > retries.log
  ./gen field "$N" > field.bin
  ./gen heat "$N" "$CHECK_STEPS" > heat.ref
  [ "$(wc -c < heat.ref)" -eq "$((8 * N * N * N))" ] || fail "wrong heat reference size"
  for side in blood cuda_sep; do
    run_side "$side" heat_step "$CHECK_STEPS" 1 "heat.$side"
    cmp heat.ref "heat.$side" || fail "heat_step: $side differs from the Omega reference"
    echo "PASS heat_step $side: byte-identical to the Omega reference, $N cubed, $CHECK_STEPS steps"
  done
  run_side cuda_bad heat_step "$CHECK_STEPS" 1 heat.cuda_bad
  [ "$(wc -c < heat.cuda_bad)" -eq "$(wc -c < heat.ref)" ] || fail "wrong control size"
  status=0
  cmp -s heat.blood heat.cuda_bad || status=$?
  [ "$status" -eq 1 ] || fail "coefficient control: cmp status $status"
  echo "PASS control: the twin with one changed coefficient is rejected by cmp"
  run_side cuda_fused heat_step "$CHECK_STEPS" 1 heat.cuda_fused
  ./gen near heat.ref heat.cuda_fused || fail "heat_step: invalid fused output or tolerance exceeded"
  if cmp -s heat.ref heat.cuda_fused; then
    echo "NOTE heat_step cuda_fused: byte-identical to the separate result"
  else
    [ "$?" -eq 1 ] || fail "cannot compare fused output"
    echo "PASS heat_step cuda_fused: differs in bits, all values within 1e-12 * max(1, abs(reference))"
  fi
  ./gen reduce "$N" > reduce.ref
  offset=0
  for row in $reductions; do
    run_side blood "$row" 1 1 "$row.blood"
    [ "$(wc -c < "$row.blood")" -eq 8 ] || fail "$row: wrong result size"
    cmp -i "$offset:0" -n 8 reduce.ref "$row.blood" || fail "$row differs from the Omega reference"
    echo "PASS $row blood: byte-identical to the Omega reference, $N cubed elements"
    offset=$((offset + 8))
  done
  rm -f heat.ref heat.blood heat.cuda_sep heat.cuda_fused heat.cuda_bad
}

check_stats() {
  {
    echo "plan k a 1 1 2"
    echo "s k a 1 1 1 1 5"
    echo "s k a 1 1 2 1 7"
  } > good.samples
  ./stats < good.samples > /dev/null || fail "stats rejects a complete file"
  {
    cat good.samples
    echo "plan k b 1 1 1"
    echo "s k b 1 1 1 1 8"
    echo "ratio k a b"
  } > equal.samples
  ./stats < equal.samples > equal.results
  grep -q 'verdict=inconclusive$' equal.results || fail "stats chose a winner at the spread boundary"
  sed 's/ [578]$/ 999999999999999999/' equal.samples > tie.samples
  ./stats < tie.samples > tie.results
  grep -q 'medians=1.000 paired_median=1.000 .*verdict=inconclusive$' tie.results || fail "stats misreported a tie"
  sed '$d' good.samples > missing.samples
  status=0
  ./stats < missing.samples > /dev/null 2>&1 || status=$?
  [ "$status" -eq 3 ] || fail "stats did not reject a missing sample (status $status)"
  for value in 0 -7; do
    sed "\$s/ 7\$/ $value/" good.samples > bad.samples
    status=0
    ./stats < bad.samples > /dev/null 2>&1 || status=$?
    [ "$status" -eq 4 ] || fail "stats did not reject the value $value (status $status)"
  done
  rm -f good.samples missing.samples bad.samples
  echo "PASS control: stats rejects a missing sample and a nonpositive sample"
}

sample() { # side row steps round pass
  run_side "$1" "$2" "$3" "$((BATCHES + 1))" -
  got=0
  while read -r batch steps ns; do
    [ "$steps" = "$3" ] && [ "$batch" = "$got" ] || fail "unexpected batch or step count"
    echo "s $2 $1 $4 $5 $batch $steps $ns" >> samples.txt
    got=$((got + 1))
  done < process.out
  [ "$got" -eq "$((BATCHES + 1))" ] || fail "$1 $2 printed $got batches"
}

timing() {
  [ -f field.bin ] || fail "run the check first"
  : > retries.log
  : > state.log
  {
    echo "# date $(date -u +%FT%TZ)"
    echo "# n $N rounds $ROUNDS passes $PASSES batches $BATCHES heat_steps $HEAT_STEPS reduce_steps $REDUCE_STEPS"
    for side in $heat_sides; do echo "plan heat_step $side $ROUNDS $PASSES $BATCHES"; done
    for row in $reductions; do echo "plan $row blood $ROUNDS $PASSES $BATCHES"; done
    echo "ratio heat_step blood cuda_sep"
    echo "ratio heat_step blood cuda_fused"
  } > samples.txt
  cursor=$(xid_cursor)
  [ -n "$cursor" ] || fail "cannot read the kernel log"
  round=1
  while [ "$round" -le "$ROUNDS" ]; do
    state "before round $round" >> state.log
    pass=1
    while [ "$pass" -le "$PASSES" ]; do
      if [ $(((round + pass) % 2)) -eq 0 ]; then
        sides="blood cuda_sep cuda_fused"; rows=$reductions
      else
        sides="cuda_fused cuda_sep blood"; rows="dot_product reduce_max reduce_sum"
      fi
      for side in $sides; do sample "$side" heat_step "$HEAT_STEPS" "$round" "$pass"; done
      for row in $rows; do sample blood "$row" "$REDUCE_STEPS" "$round" "$pass"; done
      echo "round $round pass $pass done"
      pass=$((pass + 1))
    done
    { state "after round $round"; xid_delta "$cursor"; } >> state.log
    round=$((round + 1))
  done
  ./stats < samples.txt > results.txt
  cat results.txt
  xid_delta "$cursor"
  echo "retries: $(grep -c . retries.log || true)"
}

# Registers, spills, code bytes and instructions (NOP padding excluded) per kernel.
facts() {
  echo "build kernel registers spill_store_bytes spill_load_bytes code_bytes instructions"
  for build in blood bloodgpu cuda_sep cuda_fused; do
    case $build in bloodgpu) kernels=$reductions ;; *) kernels=heat_step ;; esac
    for k in $kernels; do
      log=$(sed -n "/Function properties for $k\$/,/Used /p" "$build.ptxas")
      regs=$(echo "$log" | sed -n 's/.*Used \([0-9]*\) registers.*/\1/p')
      stores=$(echo "$log" | sed -n 's/.* \([0-9]*\) bytes spill stores.*/\1/p')
      loads=$(echo "$log" | sed -n 's/.* \([0-9]*\) bytes spill loads.*/\1/p')
      readelf -SW "$build.cubin" > "$build.sections"
      size=$(sed -n "s/.* \.text\.$k  *PROGBITS  *[0-9a-f]*  *[0-9a-f]*  *\([0-9a-f]*\) .*/\1/p" "$build.sections")
      count=$(sed -n "/Function : $k\$/,/Function : /p" "$build.sass" | grep -E '/\* *[0-9a-f]{4} *\*/ ' | grep -vcw NOP)
      [ -n "$regs" ] && [ -n "$stores" ] && [ -n "$loads" ] && [ -n "$size" ] || fail "missing facts for $build $k"
      bytes=$(printf '%d' "0x$size")
      echo "$build $k $regs $stores $loads $bytes $count"
    done
  done
}

# Memory, race and synchronization checks of every timed program at a small size.
sanitize() {
  ./gen field 32 > small.bin
  for tool in memcheck racecheck synccheck; do
    extra=""
    [ "$tool" != memcheck ] || extra="--leak-check full"
    for job in "blood heat_step" "blood reduce_sum" "blood reduce_max" "blood dot_product" "cuda_sep" "cuda_fused"; do
      set -- $job
      if [ "$1" = blood ]; then set -- ./blood "$2"; else set -- "./$1"; fi
      log="$tool.$(echo "$job" | tr ' ' .).log"
      gpu process.out compute-sanitizer --tool "$tool" $extra --error-exitcode 93 --log-file "$log" "$@" small.bin 32 2 1 -
      grep -E 'LEAK SUMMARY|ERROR SUMMARY|RACECHECK SUMMARY' "$log" | sed "s|^|$tool $job: |"
      case $tool in
        memcheck) grep -q 'ERROR SUMMARY: 0 errors' "$log" && grep -q 'LEAK SUMMARY: 0 bytes leaked' "$log" || fail "$tool $job" ;;
        racecheck) grep -q 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$log" || fail "$tool $job" ;;
        synccheck) grep -q 'ERROR SUMMARY: 0 errors' "$log" || fail "$tool $job" ;;
      esac
    done
  done
}

case $mode in
  stats) check_stats ;;
  check)
    cursor=$(xid_cursor)
    [ -n "$cursor" ] || fail "cannot read the kernel log"
    check_stats
    check_outputs
    xid_delta "$cursor"
    echo "retries: $(grep -c . retries.log || true)"
    ;;
  sanitize)
    : > retries.log
    cursor=$(xid_cursor)
    sanitize
    xid_delta "$cursor"
    ;;
  time) timing ;;
  facts) facts ;;
  *) fail "unknown mode $mode" ;;
esac
