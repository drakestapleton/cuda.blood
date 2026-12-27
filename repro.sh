#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
#
# One-command POSIX /bin/sh reproducer for omega.blood vs blood.cpp on Apple Silicon
# (and cross-compile verification on Linux aarch64). Zero bashisms: runs under /bin/sh or zsh.
#
# Usage:
#   ./repro.sh
#   ./repro.sh --bench --model /path/to/l32-3b-q4_0.gguf
#   ./repro.sh --bench --download-model
#
# Options:
#   --omc PATH         Explicit Omega 2.1 compiler binary (a64macos on macOS, a64linux on Linux)
#   --blood-dir PATH   Use an existing Heman10x-NGU/blood.cpp checkout (must match commit b725c792)
#   --out PATH         Where to write omega_blood (default: <work>/omega_blood)
#   --work DIR         Working directory (default: temporary directory, kept if --keep-work)
#   --keep-work        Do not delete temporary working directory on exit
#   --bench            On Apple Silicon macOS, run Llama-3.2-3B Q4_0 parity & throughput checks
#   --model PATH       Path to Llama-3.2-3B-Instruct-Q4_0.gguf (for --bench)
#   --download-model   Download Llama-3.2-3B-Instruct-Q4_0.gguf (~1.83 GiB) if --model is missing
#   --agents-n N       Decode tokens per agent in --bench (default: 64)
#   --help             Show this help text

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT="$SCRIPT_DIR"

UPSTREAM_REPO="https://github.com/Heman10x-NGU/blood.cpp.git"
UPSTREAM_COMMIT="b725c792a00561ce2406c39f865bef27572a77e1"
GGUF_DIR="$SCRIPT_DIR/upstream_gguf"
MANIFEST="$SCRIPT_DIR/UPSTREAM_SHA256.txt"

EXPECTED_OMC_MACOS_SHA="45650adbf0f81c2b1c3b28a7130e57d1db5382ba46a2acaf2d15e698e6bdf364"
EXPECTED_OMC_LINUX_SHA="17410cfee6b1e65bfea3e255132af1c236488a3875a52ae4d4b528e1211170ef"
EXPECTED_OMEGA_BLOOD_BYTES="330432"
EXPECTED_OMEGA_BLOOD_SHA="62267f746e3a47a4a5b4a85faae059cc26faa99472dcc36723748225a68aeb93"

GH_REL_BASE="${OMEGA_BLOOD_RELEASE_BASE:-https://github.com/drakestapleton/omega.blood/releases/download/v2.1.0}"
HF_BASE="${BIGCHONGUS_HF_BASE:-https://huggingface.co/datasets/drakestapleton/bigchongus-billion-lines/resolve/main}"
MODEL_URL="https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf"

OMC_BIN="${OMC:-}"
BLOOD_DIR="${BLOOD_CPP_DIR:-}"
OUT_BIN=""
WORK_DIR=""
KEEP_WORK=0
DO_BENCH=0
MODEL_PATH="${MODEL_PATH:-}"
DOWNLOAD_MODEL=0
AGENTS_N=64

usage() {
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --omc)
            [ $# -ge 2 ] || { echo "FAIL: --omc requires a path" >&2; exit 2; }
            OMC_BIN="$2"; shift 2 ;;
        --blood-dir)
            [ $# -ge 2 ] || { echo "FAIL: --blood-dir requires a path" >&2; exit 2; }
            BLOOD_DIR="$2"; shift 2 ;;
        --out)
            [ $# -ge 2 ] || { echo "FAIL: --out requires a path" >&2; exit 2; }
            OUT_BIN="$2"; shift 2 ;;
        --work)
            [ $# -ge 2 ] || { echo "FAIL: --work requires a directory" >&2; exit 2; }
            WORK_DIR="$2"; KEEP_WORK=1; shift 2 ;;
        --keep-work)
            KEEP_WORK=1; shift ;;
        --bench)
            DO_BENCH=1; shift ;;
        --model)
            [ $# -ge 2 ] || { echo "FAIL: --model requires a path" >&2; exit 2; }
            MODEL_PATH="$2"; shift 2 ;;
        --download-model)
            DOWNLOAD_MODEL=1; shift ;;
        --agents-n)
            [ $# -ge 2 ] || { echo "FAIL: --agents-n requires an integer" >&2; exit 2; }
            AGENTS_N="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "FAIL: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "FAIL: neither sha256sum nor shasum found" >&2
        exit 1
    fi
}

file_size_bytes() {
    wc -c < "$1" | tr -d '[:space:]'
}

run_timed_ms() {
    if command -v python3 >/dev/null 2>&1; then
        python3 - "$@" <<'PY'
import subprocess, sys, time
t0 = time.perf_counter()
rc = subprocess.run(sys.argv[1:]).returncode
elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
if rc != 0:
    sys.exit(rc)
print(elapsed_ms)
PY
    else
        _t0=$(date +%s)
        "$@"
        _t1=$(date +%s)
        echo $(( (_t1 - _t0) * 1000 ))
    fi
}

HOST_OS=$(uname -s)
HOST_ARCH=$(uname -m)

case "$HOST_OS:$HOST_ARCH" in
    Darwin:arm64)
        HOST_KIND="a64macos"
        EXPECTED_OMC_SHA="$EXPECTED_OMC_MACOS_SHA"
        GH_OMC_URL="$GH_REL_BASE/omc-macos"
        HF_OMC_URL="$HF_BASE/tools/omega-2.1-blood/a64macos/omc-macos"
        CACHE_OMC_PATH="$REPO_ROOT/tools/omega-2.1-blood/a64macos/omc-macos"
        ;;
    Linux:aarch64|Linux:arm64)
        HOST_KIND="a64linux"
        EXPECTED_OMC_SHA="$EXPECTED_OMC_LINUX_SHA"
        GH_OMC_URL="$GH_REL_BASE/omc-linux-aarch64"
        HF_OMC_URL="$HF_BASE/tools/omega-2.1-blood/a64linux/omc"
        CACHE_OMC_PATH="$REPO_ROOT/tools/omega-2.1-blood/a64linux/omc"
        ;;
    *)
        echo "FAIL: unsupported host $HOST_OS/$HOST_ARCH (expected Darwin/arm64 or Linux/aarch64)" >&2
        exit 1 ;;
esac

if [ -z "$WORK_DIR" ]; then
    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/omega-blood-repro.XXXXXX")
else
    mkdir -p "$WORK_DIR"
fi

cleanup() {
    if [ "$KEEP_WORK" -eq 0 ] && [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

if [ -z "$OUT_BIN" ]; then
    OUT_BIN="$WORK_DIR/omega_blood"
fi

echo "=== omega.blood One-Command Reproducer ($HOST_OS $HOST_ARCH) ==="

# 1. Resolve or fetch SHA-256 verified Omega 2.1 (--mode blood) compiler
resolve_omc() {
    if [ -n "$OMC_BIN" ]; then
        [ -x "$OMC_BIN" ] || { echo "FAIL: --omc not executable: $OMC_BIN" >&2; exit 1; }
        return 0
    fi

    if [ "$HOST_KIND" = "a64macos" ]; then
        for cand in \
            "$REPO_ROOT/seed/out/omc-macos" \
            "$CACHE_OMC_PATH" \
            "$REPO_ROOT/../omega-mv/seed/out/omc-macos"
        do
            if [ -x "$cand" ]; then
                got=$(sha256_file "$cand")
                if [ "$got" = "$EXPECTED_OMC_SHA" ]; then
                    OMC_BIN="$cand"
                    return 0
                fi
            fi
        done
    else
        for cand in \
            "$REPO_ROOT/seed/out/omc" \
            "$CACHE_OMC_PATH" \
            "$REPO_ROOT/../omega-mv/seed/out/omc"
        do
            if [ -x "$cand" ]; then
                got=$(sha256_file "$cand")
                if [ "$got" = "$EXPECTED_OMC_SHA" ]; then
                    OMC_BIN="$cand"
                    return 0
                fi
            fi
        done
        if [ -f "$REPO_ROOT/seed/omega-from-seed.sh" ]; then
            echo "[1/5] Cold-bootstrapping Omega 2.1 from 408-byte seed..."
            (cd "$REPO_ROOT" && sh seed/omega-from-seed.sh)
            if [ -x "$REPO_ROOT/seed/out/omc" ]; then
                OMC_BIN="$REPO_ROOT/seed/out/omc"
                return 0
            fi
        fi
    fi

    echo "[1/5] Fetching verified Omega 2.1 ($HOST_KIND) compiler from omega.blood v2.1.0 release..."
    mkdir -p "$(dirname "$CACHE_OMC_PATH")"
    tmp_omc="$CACHE_OMC_PATH.tmp.$$"
    if ! curl -fsSL -o "$tmp_omc" "$GH_OMC_URL"; then
        echo "      GitHub release fetch failed; falling back to Hugging Face mirror..."
        if ! curl -fsSL -o "$tmp_omc" "$HF_OMC_URL"; then
            rm -f "$tmp_omc"
            echo "FAIL: could not download compiler from $GH_OMC_URL or $HF_OMC_URL" >&2
            exit 1
        fi
    fi
    got=$(sha256_file "$tmp_omc")
    if [ "$got" != "$EXPECTED_OMC_SHA" ]; then
        rm -f "$tmp_omc"
        echo "FAIL: downloaded compiler SHA-256 mismatch (got $got, expected $EXPECTED_OMC_SHA)" >&2
        exit 1
    fi
    chmod +x "$tmp_omc"
    mv -f "$tmp_omc" "$CACHE_OMC_PATH"
    OMC_BIN="$CACHE_OMC_PATH"
}

resolve_omc
OMC_ACTUAL_SHA=$(sha256_file "$OMC_BIN")
echo "[1/5] Compiler: $OMC_BIN (sha256=$OMC_ACTUAL_SHA)"
if [ "$OMC_ACTUAL_SHA" != "$EXPECTED_OMC_SHA" ]; then
    echo "NOTE: custom --omc digest differs from pinned $EXPECTED_OMC_SHA (continuing)"
fi

# 2. Fetch or verify upstream Heman10x-NGU/blood.cpp at pinned commit b725c792
if [ -z "$BLOOD_DIR" ]; then
    BLOOD_DIR="$WORK_DIR/blood.cpp"
    echo "[2/5] Cloning Heman10x-NGU/blood.cpp at pinned commit $UPSTREAM_COMMIT..."
    git clone --quiet "$UPSTREAM_REPO" "$BLOOD_DIR"
    git -C "$BLOOD_DIR" checkout --quiet "$UPSTREAM_COMMIT"
else
    echo "[2/5] Using existing blood.cpp checkout: $BLOOD_DIR"
fi

# 3. Verify all 22 upstream .blood files against UPSTREAM_SHA256.txt
echo "[3/5] Verifying all 22 upstream .blood files (0 edits allowed)..."
checked=0
while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
        ""|\#*) continue ;;
    esac
    want_sha=$(printf '%s\n' "$line" | awk '{print $1}')
    rel_path=$(printf '%s\n' "$line" | awk '{print $2}')
    case "$rel_path" in
        src/*)
            target_file="$BLOOD_DIR/$rel_path" ;;
        pkg/gguf/*)
            base_name=$(basename "$rel_path")
            target_file="$GGUF_DIR/$base_name" ;;
        *)
            echo "FAIL: unexpected manifest path: $rel_path" >&2
            exit 1 ;;
    esac
    if [ ! -f "$target_file" ]; then
        echo "FAIL: missing upstream file: $target_file" >&2
        exit 1
    fi
    got_sha=$(sha256_file "$target_file")
    if [ "$got_sha" != "$want_sha" ]; then
        echo "FAIL: SHA-256 mismatch on $rel_path (got $got_sha, expected $want_sha)" >&2
        exit 1
    fi
    checked=$((checked + 1))
done < "$MANIFEST"

if [ "$checked" -ne 22 ]; then
    echo "FAIL: expected 22 verified upstream files, got $checked" >&2
    exit 1
fi
echo "      UPSTREAM_SHA256: 22/22 OK (zero edits to Heman10x-NGU/blood.cpp + pkg/gguf)"

# 4. Compile unmodified blood.cpp CLI sources into native arm64 Mach-O via Omega 2.1
echo "[4/5] Compiling 17 src/*.blood + package.blood + pkg/gguf/*.blood -> $OUT_BIN..."
compile_ms=$(run_timed_ms "$OMC_BIN" --mode blood --target a64macos \
    --blood-pkg "$BLOOD_DIR/src/package.blood" \
    "$BLOOD_DIR/src/chat.blood" \
    "$BLOOD_DIR/src/demo.blood" \
    "$BLOOD_DIR/src/enc_attn.blood" \
    "$BLOOD_DIR/src/enc_attn_tail.blood" \
    "$BLOOD_DIR/src/enc_matmul.blood" \
    "$BLOOD_DIR/src/enc_matmul_pre.blood" \
    "$BLOOD_DIR/src/enc_ops.blood" \
    "$BLOOD_DIR/src/gguf_loader.blood" \
    "$BLOOD_DIR/src/graph.blood" \
    "$BLOOD_DIR/src/kernel_api.blood" \
    "$BLOOD_DIR/src/main.blood" \
    "$BLOOD_DIR/src/metal.blood" \
    "$BLOOD_DIR/src/model.blood" \
    "$BLOOD_DIR/src/sampler.blood" \
    "$BLOOD_DIR/src/scheduler.blood" \
    "$BLOOD_DIR/src/tokenizer.blood" \
    "$BLOOD_DIR/src/unicode_tables.blood" \
    "$GGUF_DIR/gguf.blood" \
    "$GGUF_DIR/gguf_kv.blood" \
    --out "$OUT_BIN")
chmod +x "$OUT_BIN"

got_bytes=$(file_size_bytes "$OUT_BIN")
got_sha=$(sha256_file "$OUT_BIN")
echo "      Built in ${compile_ms} ms: $got_bytes bytes (sha256=$got_sha)"

if [ "$got_bytes" -ne "$EXPECTED_OMEGA_BLOOD_BYTES" ]; then
    echo "FAIL: binary size $got_bytes != expected $EXPECTED_OMEGA_BLOOD_BYTES" >&2
    exit 1
fi
if [ "$got_sha" != "$EXPECTED_OMEGA_BLOOD_SHA" ]; then
    echo "FAIL: binary SHA-256 $got_sha != expected $EXPECTED_OMEGA_BLOOD_SHA" >&2
    exit 1
fi
echo "      BIT_EXACT_MATCH: PASS ($got_bytes B, matches Spark cross-compile & M2 native SHA-256)"

# 5. Binary seal + live Metal selfcheck on Apple Silicon macOS
if [ "$HOST_KIND" = "a64macos" ]; then
    echo "[5/5] Verifying Mach-O seal (otool -L, nm -u) and live Apple Metal selfcheck..."
    dylibs=$(otool -L "$OUT_BIN" | tail -n +2 | awk '{print $1}')
    dylib_count=$(printf '%s\n' "$dylibs" | grep -c . || true)
    if [ "$dylib_count" -ne 1 ] || [ "$dylibs" != "/usr/lib/libSystem.B.dylib" ]; then
        echo "FAIL: unexpected linked dylibs: $dylibs" >&2
        exit 1
    fi
    nm_syms=$(nm -u "$OUT_BIN" 2>/dev/null | grep -c . || true)
    if [ "$nm_syms" -ne 0 ]; then
        echo "FAIL: expected 0 undefined symbols (0 network symbols), got $nm_syms" >&2
        exit 1
    fi
    echo "      SEAL: PASS (1 dylib: /usr/lib/libSystem.B.dylib only; 0 nm -u symbols; 0 network symbols)"
    sc_out=$("$OUT_BIN" selfcheck 2>&1)
    echo "      SELFCHECK: $sc_out"
else
    echo "[5/5] Linux aarch64 cross-compile verified (Mach-O execution requires Apple Silicon macOS)."
fi

# Optional --bench on Apple Silicon macOS
if [ "$DO_BENCH" -eq 1 ]; then
    if [ "$HOST_KIND" != "a64macos" ]; then
        echo "FAIL: --bench requires Apple Silicon macOS (Metal)" >&2
        exit 1
    fi
    if [ -z "$MODEL_PATH" ]; then
        for mcand in \
            "$REPO_ROOT/models/l32-3b-q4_0.gguf" \
            "$BLOOD_DIR/models/l32-3b-q4_0.gguf" \
            "$HOME/work/blood-challenge/models/l32-3b-q4_0.gguf"
        do
            if [ -f "$mcand" ]; then
                MODEL_PATH="$mcand"
                break
            fi
        done
    fi
    if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
        if [ "$DOWNLOAD_MODEL" -eq 1 ]; then
            MODEL_PATH="$WORK_DIR/l32-3b-q4_0.gguf"
            echo "[bench] Downloading Llama-3.2-3B-Instruct-Q4_0.gguf (~1.83 GiB)..."
            curl -fSL -o "$MODEL_PATH.part" "$MODEL_URL"
            mv -f "$MODEL_PATH.part" "$MODEL_PATH"
        else
            echo "FAIL: --bench requires --model /path/to/l32-3b-q4_0.gguf (or pass --download-model)" >&2
            exit 1
        fi
    fi

    echo "=== Apple Silicon Metal Benchmark ($MODEL_PATH) ==="
    echo "[bench] Running greedy generate -n $AGENTS_N..."
    "$OUT_BIN" generate "$MODEL_PATH" --prompt "The capital of France is" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/omega_gen.jsonl"

    PREFIX_TXT="$BLOOD_DIR/tests/prompts/shared_3072.txt"
    SUF_8="$WORK_DIR/suffixes_8.json"
    SUF_16="$WORK_DIR/suffixes_16.json"
    printf '[" A"," B"," C"," D"," E"," F"," G"," H"]\n' > "$SUF_8"
    printf '[" A"," B"," C"," D"," E"," F"," G"," H"," I"," J"," K"," L"," M"," N"," O"," P"]\n' > "$SUF_16"

    echo "[bench] Running 8 concurrent agents (3,072 shared KV, -n $AGENTS_N)..."
    "$OUT_BIN" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_8" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/omega_ag8.jsonl"

    echo "[bench] Running 16 concurrent agents (3,072 shared KV, -n $AGENTS_N)..."
    "$OUT_BIN" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_16" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/omega_ag16.jsonl"

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$WORK_DIR" <<'PY'
import json, sys, os
w = sys.argv[1]
def load_row(path):
    rows = [json.loads(l) for l in open(path) if l.strip().startswith("{")]
    if not rows:
        sys.exit(f"FAIL: empty JSONL in {path}")
    return rows[-1]
for label, fname, n_agents in (("GEN", "omega_gen.jsonl", 1), ("AG8", "omega_ag8.jsonl", 8), ("AG16", "omega_ag16.jsonl", 16)):
    r = load_row(os.path.join(w, fname))
    toks = r.get("tokens")
    if not toks:
        sys.exit(f"FAIL: missing tokens in {fname}")
    dec_ms = float(r.get("decode_ms", 0.0))
    if n_agents == 1:
        total_tok = len(toks)
        tps = (total_tok * 1000.0 / dec_ms) if dec_ms > 0 else 0.0
        print(f"      OMEGA_{label}: {total_tok} tok, prefill={r.get('prefill_ms',0):.1f} ms, decode={dec_ms:.1f} ms ({tps:.1f} tok/s)")
    else:
        steps = int(r.get("steps", len(toks[0]) if toks else 0))
        total_tok = len(toks) * steps
        tps = (total_tok * 1000.0 / dec_ms) if dec_ms > 0 else 0.0
        print(f"      OMEGA_{label}: {len(toks)}x{steps}={total_tok} tok, step={r.get('step_ms',0):.2f} ms, decode={dec_ms:.1f} ms ({tps:.1f} tok/s)")
PY
    fi

    if [ ! -x "$BLOOD_DIR/blood_cpp" ]; then
        BLOOD_CLI=""
        if command -v blood >/dev/null 2>&1; then
            BLOOD_CLI=$(command -v blood)
        elif [ -x "$HOME/.blood/bin/blood" ]; then
            BLOOD_CLI="$HOME/.blood/bin/blood"
        fi
        if [ -n "$BLOOD_CLI" ]; then
            echo "[bench] Found blood compiler ($BLOOD_CLI); building reference blood_cpp side-by-side..."
            (cd "$BLOOD_DIR" && "$BLOOD_CLI" build bcpp.main --release -o blood_cpp >/dev/null 2>&1) || true
        fi
    fi

    if [ -x "$BLOOD_DIR/blood_cpp" ]; then
        echo "[bench] Found $BLOOD_DIR/blood_cpp -> running side-by-side parity check..."
        "$BLOOD_DIR/blood_cpp" generate "$MODEL_PATH" --prompt "The capital of France is" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/blood_gen.jsonl"
        "$BLOOD_DIR/blood_cpp" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_8" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/blood_ag8.jsonl"
        "$BLOOD_DIR/blood_cpp" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_16" -n "$AGENTS_N" --temp 0 --seed 1 --json > "$WORK_DIR/blood_ag16.jsonl"
        if command -v python3 >/dev/null 2>&1; then
            python3 - "$WORK_DIR" <<'PY'
import json, sys, os
w = sys.argv[1]
def load_tokens(path):
    rows = [json.loads(l) for l in open(path) if l.strip().startswith("{")]
    for r in reversed(rows):
        if "tokens" in r and r["tokens"]:
            return r["tokens"], r
    return None, rows[-1] if rows else {}
for name, n_agents in (("gen", 1), ("ag8", 8), ("ag16", 16)):
    ot, om = load_tokens(os.path.join(w, f"omega_{name}.jsonl"))
    bt, bm = load_tokens(os.path.join(w, f"blood_{name}.jsonl"))
    if ot is None or bt is None or ot != bt:
        sys.exit(f"FAIL: token parity mismatch on {name}")
    o_dec = float(om.get("decode_ms", 0.0))
    b_dec = float(bm.get("decode_ms", 0.0))
    if n_agents == 1:
        tot = len(ot)
    else:
        tot = sum(len(x) for x in ot)
    o_tps = (tot * 1000.0 / o_dec) if o_dec > 0 else 0.0
    b_tps = (tot * 1000.0 / b_dec) if b_dec > 0 else 0.0
    print(f"      PARITY_{name.upper()}: EXACT ({tot}/{tot} tokens; omega {o_tps:.1f} vs blood_cpp {b_tps:.1f} tok/s)")
PY
        fi
    else
        echo "[bench] Note: $BLOOD_DIR/blood_cpp not built; skipping blood_cpp side-by-side diff."
    fi
fi

echo "OMEGA_BLOOD_REPRO PASS (bytes=$got_bytes sha256=$got_sha compile_ms=$compile_ms)"
