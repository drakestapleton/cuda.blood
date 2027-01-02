#!/bin/sh
# SPDX-License-Identifier: MIT
# Shell glue for mk/euler.mk. Every calculation on results is in oracle.om.
# Usage: test.sh MODE RUNDIR, with MODE one of check test memcheck racecheck
# synccheck large, and BLOOD, OMC, ARCH and HOST_TARGET in the environment.
set -eu
mode=$1
run=$2
src=$(cd "$(dirname "$0")" && pwd)
fail() { echo "FAIL: $*" >&2; exit 1; }
different() {
    rc=0
    cmp -s "$@" || rc=$?
    test "$rc" -eq 1
}
reject() {
    expected=$1
    shift
    rc=0
    "$oracle" "$@" || rc=$?
    test "$rc" -eq "$expected"
}
: "${BLOOD:?}" "${OMC:?}" "${ARCH:?}" "${HOST_TARGET:?}"

mkdir -p "$(dirname "$run")"
mkdir "$run"

# Build the package in directory $1 into directory $2.
build_solver() {
    (cd "$1" && BLOOD_NVPTX_DUMP_PTX="$2/embedded.ptx" "$BLOOD" build euler.main -o "$2/euler") > "$2/build.log" 2>&1 ||
        { cat "$2/build.log"; fail "build of $1"; }
}

(cd "$src" && "$BLOOD" check . && "$BLOOD" lint .) > "$run/check.log" 2>&1 || { cat "$run/check.log"; fail "blood check or lint"; }
(cd "$src" && "$BLOOD" build euler --emit=ptx --gpu-arch="$ARCH" -o "$run/euler.ptx" &&
    "$BLOOD" build euler --emit=cubin --gpu-arch="$ARCH" -o "$run/euler.cubin") > "$run/device-build.log" 2>&1 ||
    { cat "$run/device-build.log"; fail "device code build"; }
build_solver "$src" "$run"
cuobjdump --dump-sass "$run/euler.cubin" > "$run/euler.sass"
"$OMC" --target "$HOST_TARGET" --out "$run/oracle" < "$src/oracle.om"
chmod +x "$run/oracle"
oracle=$run/oracle
solver=$run/euler

# The arithmetic contract, read from PTX: correctly rounded square root, every
# f64 operation with an explicit rounding mode (which also forbids the assembler
# to contract it), no fused or approximate instruction and no f32.
ptx_ok() {
    grep -q 'sqrt\.rn\.f64' "$1" || return 1
    for op in add sub mul div; do grep -q "$op\.rn\.f64" "$1" || return 1; done
    ! grep -Eq '\b(add|sub|mul|div|sqrt|rcp)\.f64' "$1" || return 1
    ! grep -Eq '\b(fma|mad)[.a-z]*\.f(32|64)\b|rsqrt|\.approx\.|\.f32\b' "$1" || return 1
}

host_checks() {
    for ptx in "$run/euler.ptx" "$run/embedded.ptx"; do
        ptx_ok "$ptx" || fail "arithmetic contract in $ptx"
        grep -Fq 'atom.relaxed.gpu.global.cas.b64' "$ptx" || fail "missing atomic failure tag"
        for k in primitives stage_first stage_second; do
            grep -Fq ".entry $k(" "$ptx" || fail "no entry $k in $ptx"
        done
    done
    # Control: one fused instruction or one unrounded operation must be caught.
    sed '0,/mul\.rn\.f64 [^;]*, \([^;]*\);/s/mul\.rn\.f64 \(.*\), \([^;]*\);/fma.rn.f64 \1, \2, \2;/' "$run/euler.ptx" > "$run/control-fma.ptx"
    ! ptx_ok "$run/control-fma.ptx" || fail "PTX check accepted an fma"
    sed '0,/add\.rn\.f64/s//add.f64/' "$run/euler.ptx" > "$run/control-add.ptx"
    ! ptx_ok "$run/control-add.ptx" || fail "PTX check accepted an unrounded add"
    grep -Eq "code for $ARCH\$" "$run/euler.sass" || fail "no $ARCH machine code"
    # Divide and square root expand into fused steps inside the assembler. Take
    # them out of the PTX and no fused instruction may remain.
    without_div() {
        sed 's/div\.rn\.f64/add.rn.f64/g; s/sqrt\.rn\.f64/mov.f64/g' "$1" > "$2.ptx"
        "${BLOOD_PTXAS:-ptxas}" -m64 --gpu-name "$ARCH" "$2.ptx" -o "$2.cubin" > "$2.log" 2>&1 ||
            { cat "$2.log"; fail "assembling $2.ptx"; }
        cuobjdump --dump-sass "$2.cubin" > "$2.sass"
        grep -q DMUL "$2.sass" || fail "no f64 code in $2.sass"
    }
    without_div "$run/euler.ptx" "$run/nodiv"
    ! grep -q DFMA "$run/nodiv.sass" || fail "fused multiply-add outside divide and square root"
    without_div "$run/control-fma.ptx" "$run/nodiv-control"
    grep -q DFMA "$run/nodiv-control.sass" || fail "fused control not seen in machine code"

    # H100: code generation only.
    (cd "$src" && BLOOD_GPU_ARCH=sm_90a "$BLOOD" build euler --emit=ptx --gpu-arch=sm_90a -o "$run/h100.ptx" &&
        BLOOD_GPU_ARCH=sm_90a "$BLOOD" build euler --emit=cubin --gpu-arch=sm_90a -o "$run/h100.cubin") > "$run/h100.log" 2>&1 ||
        { cat "$run/h100.log"; fail "sm_90a code generation"; }
    ptx_ok "$run/h100.ptx" || fail "arithmetic contract in the sm_90a PTX"
    cuobjdump --dump-sass "$run/h100.cubin" > "$run/h100.sass"
    grep -Eq 'code for sm_90a$' "$run/h100.sass" || fail "no sm_90a machine code"

    "$oracle" selfcheck || fail "exact Sod star state"
    reject 64 ref 0 0 1 1 1 100 0 || fail "reference accepted an empty grid"
    reject 64 ref 0 1 1 1 0 100 0 || fail "reference accepted zero DT"

    # Refusals happen before the device is opened, so no device is visible here.
    refuse() {
        want=$1
        shift
        if CUDA_VISIBLE_DEVICES= "$solver" "$@" > "$run/refuse.out" 2> "$run/refuse.log"; then
            fail "accepted: $*"
        fi
        grep -Fq "$want" "$run/refuse.log" || { cat "$run/refuse.log"; fail "wrong message for: $*"; }
        ! grep -q 'CUDA driver' "$run/refuse.log" || fail "reached the driver: $*"
        test ! -e "$run/refused.bin" || fail "wrote output for: $*"
    }
    o=$run/refused.bin
    refuse 'usage:'
    refuse 'usage:' sod-x 8 8 8 0.001 1
    refuse 'unknown scenario' sod-w 8 8 8 0.001 1 "$o"
    refuse 'whole numbers' sod-x 0 8 8 0.001 1 "$o"
    refuse 'whole numbers' sod-x 8 -8 8 0.001 1 "$o"
    refuse 'whole numbers' sod-x 8 8 4294967296 0.001 1 "$o"
    refuse 'more than 4294967040 cells' sod-x 65536 65536 1 0.001 1 "$o"
    refuse 'more than 4294967040 cells' sod-x 4294967295 4294967295 4294967295 0.001 1 "$o"
    refuse 'DT must be' sod-x 8 8 8 0 1 "$o"
    refuse 'DT must be' sod-x 8 8 8 -0.001 1 "$o"
    refuse 'DT must be' sod-x 8 8 8 nan 1 "$o"
    refuse 'DT must be' sod-x 8 8 8 inf 1 "$o"
    refuse 'DT must be' sod-x 8 8 8 fast 1 "$o"
    refuse 'DT is too large' sod-x 8 8 8 1e308 1 "$o"
    refuse 'STEPS must be' sod-x 8 8 8 0.001 -1 "$o"
    refuse 'STEPS must be' sod-x 8 8 8 0.001 two "$o"
    refuse 'OUTPUT must' sod-x 8 8 8 0.001 1 ""
    # Control: valid input with no visible device gets as far as the driver.
    if CUDA_VISIBLE_DEVICES= "$solver" sod-x 8 8 8 0.001 1 "$o" 2> "$run/nodevice.log"; then
        fail "ran without a device"
    fi
    grep -q 'CUDA' "$run/nodevice.log" || fail "valid input did not reach the driver"
    echo "PASS host checks (no GPU opened)"
}

# Run a GPU command. The device is shared: opening a context can fail while
# other programs hold memory. Only that failure, before any work has started,
# is waited out, and every wait is reported and logged.
gpu() {
    tries=0
    while :; do
        status=0
        "$@" 2> "$run/gpu.err" || status=$?
        if test "$status" -ne 0 &&
            grep -Eq 'cuDevicePrimaryCtxRetain failed with error 2$' "$run/gpu.err" &&
            test "$tries" -lt 60; then
            tries=$((tries + 1))
            echo "waiting: no memory to open a GPU context (attempt $tries)" | tee -a "$run/waits.log" >&2
            sleep 5
            continue
        fi
        cat "$run/gpu.err" >> "$run/device.log"
        return "$status"
    done
}

xid_start() {
    journalctl -k -n 1 --show-cursor > "$run/start.log"
    sed -n 's/^-- cursor: //p' "$run/start.log" > "$run/xid.cursor"
    test -s "$run/xid.cursor" || fail "cannot read the kernel log"
}

xid_end() {
    journalctl -k --after-cursor="$(cat "$run/xid.cursor")" > "$run/kernel.log"
    n=$(grep -c 'Xid' "$run/kernel.log") || test "$?" -eq 1 || fail "cannot count Xid lines"
    echo "XID_DELTA=$n"
    test "$n" -eq 0 || { grep Xid "$run/kernel.log" >&2; fail "new Xid lines in $run/kernel.log"; }
}

# Solver and reference on the same case must give the same file.
# Arguments: scenario name, scenario number, nx ny nz, dt, dt as num den, steps.
same() {
    rm -f "$run/gpu.bin" "$run/ref.bin"
    gpu "$solver" "$1" "$3" "$4" "$5" "$6" "$9" "$run/gpu.bin" || { cat "$run/gpu.err"; fail "solver: $*"; }
    "$oracle" ref "$2" "$3" "$4" "$5" "$7" "$8" "$9" > "$run/ref.bin" || fail "reference: $*"
    cmp "$run/gpu.bin" "$run/ref.bin" || fail "solver and reference differ: $*"
    "$oracle" valid < "$run/gpu.bin" || fail "invalid state: $*"
}

out() {
    name=$1
    shift
    rm -f "$run/$name"
    gpu "$solver" "$@" "$run/$name" || { cat "$run/gpu.err"; fail "solver: $*"; }
}

reference_checks() {
    n=0
    for s in sod-x sod-y sod-z smooth ball uniform; do
        same "$s" "$n" 17 9 5 0.01 1 100 6
        same "$s" "$n" 8 13 11 0.01 1 100 4
        n=$((n + 1))
    done
    same ball 4 16 16 16 0.005 5 1000 7
    same smooth 3 33 1 7 0.004 4 1000 9
    same sod-y 1 2 3 1 0.02 2 100 5
    same ball 4 1 1 1 0.5 1 2 3
    same smooth 3 17 9 5 0.01 1 100 0
    echo "PASS bit-exact against the CPU reference (17 cases, finite and positive)"
}

uniform_checks() {
    out u0.bin uniform 17 9 5 0.01 0
    out u40.bin uniform 17 9 5 0.01 40
    "$oracle" valid < "$run/u0.bin"
    "$oracle" valid < "$run/u40.bin"
    cmp -i 40 "$run/u0.bin" "$run/u40.bin" || fail "uniform state changed"
    # Control: the same comparison on a state that moves.
    out s0.bin smooth 17 9 5 0.01 0
    out s40.bin smooth 17 9 5 0.01 40
    different -i 40 "$run/s0.bin" "$run/s40.bin" || fail "comparison cannot see a change"
    echo "PASS uniform moving state preserved bit for bit over 40 steps"
}

symmetry_checks() {
    out px.bin sod-x 33 5 3 0.005 20
    out py.bin sod-y 5 33 3 0.005 20
    out pz.bin sod-z 5 3 33 0.005 20
    "$oracle" perm 102 < "$run/px.bin" 3< "$run/py.bin" || fail "Sod y is not Sod x permuted"
    "$oracle" perm 120 < "$run/px.bin" 3< "$run/pz.bin" || fail "Sod z is not Sod x permuted"
    for size in 16 17; do
        out b.bin ball "$size" "$size" "$size" 0.005 7
        "$oracle" mirror < "$run/b.bin" || fail "ball $size mirror symmetry"
        for p in 021 102 120 201 210; do
            "$oracle" perm "$p" < "$run/b.bin" 3< "$run/b.bin" || fail "ball $size axis permutation $p"
        done
    done
    out ba.bin ball 17 9 5 0.005 7
    out bb.bin ball 9 17 5 0.005 7
    "$oracle" perm 102 < "$run/ba.bin" 3< "$run/bb.bin" || fail "non-cubic ball permutation"
    "$oracle" mirror < "$run/ba.bin" || fail "non-cubic ball mirror symmetry"
    # Controls: a wrong permutation and a state that is not symmetric.
    reject 6 perm 102 < "$run/px.bin" 3< "$run/pz.bin" || fail "wrong permutation control"
    reject 6 mirror < "$run/px.bin" || fail "Sod mirror control"
    echo "PASS Sod x, y, z and pressure ball mirror and axis-permutation symmetry"
}

failure_checks() {
    # Control for the validity check: a state with one negative density.
    out v.bin uniform 4 4 4 0.01 0
    "$oracle" valid < "$run/v.bin" || fail "valid state refused"
    printf '\277' | dd of="$run/v.bin" bs=1 seek=47 conv=notrunc status=none
    reject 3 valid < "$run/v.bin" || fail "negative density control"

    # dt, dt as a fraction, steps, reference report, solver report.
    while read -r dt num den steps stage step cell; do
        rm -f "$run/bad.bin"
        if gpu "$solver" sod-x 64 1 1 "$dt" "$steps" "$run/bad.bin"; then fail "accepted dt=$dt"; fi
        test ! -e "$run/bad.bin" || fail "wrote a nonphysical state"
        if test "$stage" -eq 0; then when="after $step steps"; else when="in stage 1 of step $((step + 1))"; fi
        grep -F "nonphysical state $when at cell x=$cell y=0 z=0 index $cell:" "$run/gpu.err" ||
            { cat "$run/gpu.err"; fail "dt=$dt: expected $when at cell $cell"; }
        status=0
        "$oracle" ref 0 64 1 1 "$num" "$den" "$steps" > "$run/ref.bin" 2> "$run/ref.err" || status=$?
        test "$status" -eq 3 && grep -Fx "nonphysical step stage cell: $step $stage $cell" "$run/ref.err" > /dev/null ||
            { cat "$run/ref.err"; fail "reference disagrees for dt=$dt"; }
    done <<'CASES'
0.04 4 100 50 1 0 31
0.02 2 100 50 1 1 32
CASES
    echo "PASS nonphysical states stop the run and name the first bad cell"
}

# Sod along x to t = 0.2 at dt * n = 0.2, with the solver in $1, into $2.
sod_series() {
    for case in '64 0.003125' '128 0.0015625' '256 0.00078125' '512 0.000390625'; do
        set -- "$1" "$2" $case
        rm -f "$run/$2-$3.bin"
        gpu "$1" sod-x "$3" 1 1 "$4" "$3" "$run/$2-$3.bin" || { cat "$run/gpu.err"; fail "Sod $3"; }
    done
    "$oracle" conv < "$run/$2-64.bin" 3< "$run/$2-128.bin" 4< "$run/$2-256.bin" 5< "$run/$2-512.bin"
}

convergence_checks() {
    sod_series "$solver" sod > "$run/convergence.txt" || { cat "$run/convergence.txt"; fail "Sod error does not decrease"; }
    cat "$run/convergence.txt"
    echo "PASS Sod L1 density error decreases with resolution"
}

# Build a deliberately wrong solver. Arguments: name, sed script.
mutant() {
    m=$run/mutant-$1
    mkdir "$m"
    cp "$src/package.blood" "$src/main.blood" "$m/"
    sed "$2" "$src/kernels.blood" > "$m/kernels.blood"
    different "$src/kernels.blood" "$m/kernels.blood" || fail "mutant $1 changed nothing"
    build_solver "$m" "$m"
}

# The mutant must run and must differ from the reference.
differs() {
    name=$1
    rm -f "$run/gpu.bin" "$run/ref.bin"
    gpu "$run/mutant-$name/euler" "$2" "$4" "$5" "$6" "$7" "${10}" "$run/gpu.bin" || { cat "$run/gpu.err"; fail "mutant $name did not run"; }
    "$oracle" ref "$3" "$4" "$5" "$6" "$8" "$9" "${10}" > "$run/ref.bin" || fail "reference"
    "$oracle" valid < "$run/gpu.bin" || fail "invalid mutant output: $name"
    different "$run/gpu.bin" "$run/ref.bin" || fail "mutant $name matches the reference on $2"
    echo "caught: mutant $name differs from the reference on $2 $4x$5x$6"
}

mutant_checks() {
    mutant flux-sign 's/e: q\.un \* (u\.e + q\.p),/e: q.un * (q.p - u.e),/'
    mutant swapped-momentum 's/mt1: u\.mn \* q\.ut1,/mt1: u.mn * q.ut2,/; s/mt2: u\.mn \* q\.ut2,/mt2: u.mn * q.ut1,/'
    mutant first-order 's|return (2\.0 \* ab) / (a + b) }|return 0.0 * ab }|'
    mutant one-sided-sum 's|0\.5 \* (((first + middle) + last) + ((last + middle) + first))|(first + middle) + last|'

    # A wrong flux sign either differs from the reference or goes nonphysical.
    rm -f "$run/gpu.bin"
    if gpu "$run/mutant-flux-sign/euler" smooth 17 9 5 0.01 6 "$run/gpu.bin"; then
        differs flux-sign smooth 3 17 9 5 0.01 1 100 6
    else
        grep -F 'nonphysical state' "$run/gpu.err" > /dev/null || { cat "$run/gpu.err"; fail "mutant flux-sign"; }
        echo "caught: mutant flux-sign goes nonphysical on smooth 17x9x5"
    fi
    differs swapped-momentum smooth 3 17 9 5 0.01 1 100 6
    differs first-order sod-x 0 64 1 1 0.003125 3125 1000000 64
    differs first-order smooth 3 17 9 5 0.01 1 100 6
    sod_series "$run/mutant-first-order/euler" first > "$run/convergence-first-order.txt" || fail "first-order series"
    echo "first-order variant, same series:"
    cat "$run/convergence-first-order.txt"

    # Without the second pass of the sum, mirroring is no longer exact.
    rm -f "$run/m.bin"
    gpu "$run/mutant-one-sided-sum/euler" ball 17 17 17 0.005 7 "$run/m.bin" || fail "mutant one-sided-sum did not run"
    reject 6 mirror < "$run/m.bin" || fail "one-sided sum mirror control"
    echo "caught: mutant one-sided-sum breaks mirror symmetry of the pressure ball"
    echo "PASS all mutants caught"
}

# Fail closed unless the sanitizer reports a clean run and the output still
# matches the reference.
sanitize() {
    options=
    if test "$mode" = memcheck; then options='--leak-check full'; fi
    n=0
    for c in 'sod-x 0 17 9 5' 'smooth 3 8 13 11' 'ball 4 9 8 7' 'uniform 5 2 3 1'; do
        set -- $c
        rm -f "$run/gpu.bin"
        gpu compute-sanitizer --tool "$mode" $options --error-exitcode 93 --log-file "$run/$mode-$1.log" \
            "$solver" "$1" "$3" "$4" "$5" 0.01 3 "$run/gpu.bin" || { cat "$run/gpu.err"; fail "$mode: $c"; }
        "$oracle" ref "$2" "$3" "$4" "$5" 1 100 3 > "$run/ref.bin" || fail "reference: $c"
        cmp "$run/gpu.bin" "$run/ref.bin" || fail "$mode run differs from the reference: $c"
        if test "$mode" = racecheck; then
            grep -F 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$run/$mode-$1.log" || fail "$mode: $c"
        else
            grep -F 'ERROR SUMMARY: 0 errors' "$run/$mode-$1.log" || fail "$mode: $c"
        fi
        if test "$mode" = memcheck; then
            grep -F 'LEAK SUMMARY: 0 bytes leaked' "$run/$mode-$1.log" || fail "leak check: $c"
        fi
        ! grep -Eq 'LEAK SUMMARY: [1-9]|Leaked [0-9]' "$run/$mode-$1.log" || fail "leak: $c"
    done
}

# 256 cubed for three steps, compared with the reference.
large() {
    free -b > "$run/memory-before.txt"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv > "$run/apps-before.txt"
    rm -f "$run/gpu.bin" "$run/ref.bin"
    gpu /usr/bin/time -f 'seconds=%e max_rss_kib=%M' -o "$run/large.time" \
        "$solver" ball 256 256 256 0.0005 3 "$run/gpu.bin" || { cat "$run/gpu.err"; fail "256 cubed run"; }
    grep -F 'device=' "$run/gpu.err"
    cat "$run/large.time"
    ls -l "$run/gpu.bin"
    "$oracle" valid < "$run/gpu.bin" || fail "invalid state"
    "$oracle" mirror < "$run/gpu.bin" || fail "mirror symmetry"
    "$oracle" ref 4 256 256 256 5 10000 3 > "$run/ref.bin" || fail "reference"
    cmp "$run/gpu.bin" "$run/ref.bin" || fail "solver and reference differ at 256 cubed"
    sha256sum "$run/gpu.bin" "$run/ref.bin"
    rm "$run/gpu.bin" "$run/ref.bin"
    echo "PASS FULL_WORKLOAD_GPU_PASS 256x256x256, 3 steps, equal to the reference bit for bit"
}

if test "$mode" = check; then
    host_checks
    exit 0
fi

host_checks
xid_start
case $mode in
    test)
        reference_checks
        uniform_checks
        symmetry_checks
        failure_checks
        convergence_checks
        mutant_checks
        rm -f "$run"/*.bin
        xid_end
        echo "PASS FULL_WORKLOAD_GPU_PASS euler-test on $ARCH. Artifacts in $run"
        ;;
    memcheck | racecheck | synccheck)
        sanitize
        rm -f "$run"/*.bin
        xid_end
        echo "PASS euler-$mode on $ARCH. Artifacts in $run"
        ;;
    large)
        large
        xid_end
        ;;
    *) fail "unknown mode $mode" ;;
esac
