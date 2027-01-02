#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
#
# One-command POSIX /bin/sh reproducer for omega.blood vs blood.cpp on Apple Silicon
# (and cross-compile verification on Linux aarch64). Pure POSIX sh: runs under /bin/sh or zsh.
#
# Usage:
#   ./repro.sh
#   ./repro.sh --bench --model /path/to/l32-3b-q4_0.gguf
#   ./repro.sh --bench --download-model
#
# Options:
#   --omc PATH         Explicitly trust this compiler even if it differs from Omega 2.1
#   --blood-dir PATH   Use an existing Heman10x-NGU/blood.cpp checkout (must match commit b725c792)
#   --out PATH         Where to write omega_blood (default: <work>/omega_blood)
#   --work DIR         Keep a fresh run subdirectory under DIR (created if missing)
#   --keep-work        Do not delete temporary working directory on exit
#   --bench            Apple Silicon throughput (requires python3), parity if blood is installed
#   --model PATH       Path to Llama-3.2-3B-Instruct-Q4_0.gguf (for --bench)
#   --download-model   Download the pinned Q4_0 model (~1.79 GiB) if not found locally
#   --agents-n N       Decode tokens per agent in --bench (default: 64)
#   --help             Show this help text

set -eu
export LC_ALL=C
unset CDPATH

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT="$SCRIPT_DIR"

UPSTREAM_REPO="https://github.com/Heman10x-NGU/blood.cpp.git"
UPSTREAM_COMMIT="b725c792a00561ce2406c39f865bef27572a77e1"
GGUF_DIR="$SCRIPT_DIR/upstream_gguf"
MANIFEST="$SCRIPT_DIR/UPSTREAM_SHA256.txt"
EXPECTED_MANIFEST_SHA=0ae5dec5f6a6d508fb96e04ea57db76c2d223b4fbc0ef0c50d7e6abe8955b1a4
EXPECTED_MODEL_SHA=4d491003bf6b470e4d04233824c5c939b76d6c81974ba17a3ff207343e1d8e85

EXPECTED_OMC_MACOS_SHA="45650adbf0f81c2b1c3b28a7130e57d1db5382ba46a2acaf2d15e698e6bdf364"
EXPECTED_OMC_LINUX_SHA="17410cfee6b1e65bfea3e255132af1c236488a3875a52ae4d4b528e1211170ef"
EXPECTED_SEED_OMC_MACOS_SHA="949ac58c18e09f97d6b92ad684146c409ccc06b0ceb8e32d0318145479877040"
EXPECTED_SEED_OMC_LINUX_SHA="3ad487a632775d95db1a1fea7b5147c08c792b46378dc75bec0dfec64f916857"
EXPECTED_OMEGA_BLOOD_BYTES="330432"
EXPECTED_OMEGA_BLOOD_SHA="62267f746e3a47a4a5b4a85faae059cc26faa99472dcc36723748225a68aeb93"

GH_REL_BASE="${OMEGA_BLOOD_RELEASE_BASE:-https://github.com/drakestapleton/cuda.blood/releases/download/v2.1.0}"
HF_BASE="${BIGCHONGUS_HF_BASE:-https://huggingface.co/datasets/drakestapleton/bigchongus-billion-lines/resolve/93c8ee7417ef253a2903ebe244369336d16a995d}"
MODEL_URL="https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/5ab33fa94d1d04e903623ae72c95d1696f09f9e8/Llama-3.2-3B-Instruct-Q4_0.gguf"

OMC_BIN="${OMC:-}"
CUSTOM_OMC=0
CUSTOM_MODEL=0
PARITY=NOT_RUN
BLOOD_DIR="${BLOOD_CPP_DIR:-}"
OUT_BIN=""
WORK_DIR=""
KEEP_WORK=0
DO_BENCH=0
MODEL_PATH="${MODEL_PATH:-}"
DOWNLOAD_MODEL=0
AGENTS_N=64
BENCH_OPTION=""

usage() {
    sed -n '2,23s/^# \{0,1\}//p' "$0"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --omc|--blood-dir|--out|--work|--model|--agents-n)
            case "${2:-}" in
                ""|--*) echo "FAIL: $1 requires a value" >&2; exit 2 ;;
            esac ;;
    esac
    case "$1" in
        --omc)
            CUSTOM_OMC=1
            OMC_BIN="$2"; shift 2 ;;
        --blood-dir)
            BLOOD_DIR="$2"; shift 2 ;;
        --out)
            OUT_BIN="$2"; shift 2 ;;
        --work)
            WORK_DIR="$2"; KEEP_WORK=1; shift 2 ;;
        --keep-work)
            KEEP_WORK=1; shift ;;
        --bench)
            DO_BENCH=1; shift ;;
        --model)
            CUSTOM_MODEL=1
            BENCH_OPTION=$1
            MODEL_PATH="$2"; shift 2 ;;
        --download-model)
            BENCH_OPTION=$1
            DOWNLOAD_MODEL=1; shift ;;
        --agents-n)
            BENCH_OPTION=$1
            case "$2" in
                0*|*[!0-9]*) echo "FAIL: --agents-n requires a positive decimal without leading zeros" >&2; exit 2 ;;
            esac
            AGENTS_N="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "FAIL: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

if [ -n "$BENCH_OPTION" ] && [ "$DO_BENCH" -eq 0 ]; then
    echo "FAIL: $BENCH_OPTION requires --bench" >&2
    exit 2
fi
case "$OMC_BIN" in ""|/*) ;; *) OMC_BIN="$PWD/$OMC_BIN" ;; esac
case "$BLOOD_DIR" in ""|/*) ;; *) BLOOD_DIR="$PWD/$BLOOD_DIR" ;; esac
case "$WORK_DIR" in ""|/*) ;; *) WORK_DIR="$PWD/$WORK_DIR" ;; esac
case "$OUT_BIN" in ""|/*) ;; *) OUT_BIN="$PWD/$OUT_BIN" ;; esac
if [ -n "$BLOOD_DIR" ] && [ ! -d "$BLOOD_DIR" ]; then
    echo "FAIL: not a directory: $BLOOD_DIR" >&2
    exit 2
fi

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        digest=$(sha256sum < "$1") || exit 1
    elif command -v shasum >/dev/null 2>&1; then
        digest=$(shasum -a 256 < "$1") || exit 1
    else
        echo "FAIL: neither sha256sum nor shasum found" >&2
        exit 1
    fi
    printf '%s\n' "${digest%% *}"
}

run_timed_ms() {
    if command -v python3 >/dev/null 2>&1; then
        python3 -I - "$@" <<'PY'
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
        "$@" || return $?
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
        EXPECTED_SEED_OMC_SHA="$EXPECTED_SEED_OMC_MACOS_SHA"
        GH_OMC_URL="$GH_REL_BASE/omc-macos"
        HF_OMC_URL="$HF_BASE/tools/omega-2.1-blood/a64macos/omc-macos"
        CACHE_OMC_PATH="$REPO_ROOT/tools/omega-2.1-blood/a64macos/omc-macos"
        ;;
    Linux:aarch64|Linux:arm64)
        HOST_KIND="a64linux"
        EXPECTED_OMC_SHA="$EXPECTED_OMC_LINUX_SHA"
        EXPECTED_SEED_OMC_SHA="$EXPECTED_SEED_OMC_LINUX_SHA"
        GH_OMC_URL="$GH_REL_BASE/omc-linux-aarch64"
        HF_OMC_URL="$HF_BASE/tools/omega-2.1-blood/a64linux/omc"
        CACHE_OMC_PATH="$REPO_ROOT/tools/omega-2.1-blood/a64linux/omc"
        ;;
    *)
        echo "FAIL: unsupported host $HOST_OS/$HOST_ARCH (expected Darwin/arm64 or Linux/aarch64)" >&2
        exit 1 ;;
esac

if [ "$DO_BENCH" -eq 1 ]; then
    [ "$HOST_KIND" = a64macos ] || { echo "FAIL: --bench requires Apple Silicon macOS (Metal)" >&2; exit 1; }
    command -v python3 >/dev/null || { echo "FAIL: --bench requires python3 for JSON checks" >&2; exit 1; }
    if [ -n "$MODEL_PATH" ] && [ ! -f "$MODEL_PATH" ]; then
        echo "FAIL: model not found: $MODEL_PATH" >&2
        exit 2
    fi
fi
if [ -z "$WORK_DIR" ]; then
    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/omega-blood-repro.XXXXXX")
    case "$WORK_DIR" in /*) ;; *) WORK_DIR="$PWD/$WORK_DIR" ;; esac
else
    mkdir -p -m 700 "$WORK_DIR"
    WORK_DIR=$(mktemp -d "$WORK_DIR/omega-blood-repro.XXXXXX")
fi

cleanup() {
    if [ -n "$model_part" ]; then rm -f "$model_part"; fi
    if [ -n "$unverified" ]; then rm -f "$unverified"; fi
    if [ -n "${tmp_omc:-}" ]; then rm -f "$tmp_omc"; fi
    if [ -n "${tmp_export:-}" ]; then rm -f "$tmp_export"; fi
    if [ "$KEEP_WORK" -eq 0 ] && [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
        rm -rf "$WORK_DIR"
    fi
}
tmp_omc=""
tmp_export=""
model_part=""
unverified=""
trap cleanup 0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$KEEP_WORK" -eq 1 ]; then echo "Keeping work directory: $WORK_DIR"; fi
EXPORT_BIN=$OUT_BIN
OUT_BIN="$WORK_DIR/omega_blood"

echo "=== omega.blood One-Command Reproducer ($HOST_OS $HOST_ARCH) ==="

# 1. Resolve or fetch SHA-256 verified Omega 2.1 (--mode blood) compiler
local_pin_matches() {
    [ "$1" = "$EXPECTED_OMC_SHA" ] || [ "$1" = "$EXPECTED_SEED_OMC_SHA" ]
}

required_sha=""
resolve_omc() {
    if [ -n "$OMC_BIN" ]; then
        [ -x "$OMC_BIN" ] || { echo "FAIL: --omc not executable: $OMC_BIN" >&2; exit 1; }
        return 0
    fi

    for cand in "$REPO_ROOT/seed/out/${CACHE_OMC_PATH##*/}" "$CACHE_OMC_PATH"; do
        [ -f "$cand" ] || continue
        got=$(sha256_file "$cand")
        if ! local_pin_matches "$got"; then
            echo "NOTE: skipping stale compiler $cand (got $got, expected $EXPECTED_OMC_SHA or $EXPECTED_SEED_OMC_SHA)" >&2
        elif [ -x "$cand" ]; then
            OMC_BIN="$cand"
            return 0
        fi
    done
    if [ "$HOST_KIND" = "a64linux" ] && [ -f "$REPO_ROOT/seed/omega-from-seed.sh" ]; then
        echo "[1/5] Cold-bootstrapping Omega 2.1 from 408-byte seed..."
        grep '  seed/' "$REPO_ROOT/SHA256SUMS.txt" > "$WORK_DIR/seed.sha256"
        if command -v sha256sum >/dev/null 2>&1; then
            (cd "$REPO_ROOT" && sha256sum -c "$WORK_DIR/seed.sha256" >/dev/null)
        else
            (cd "$REPO_ROOT" && shasum -a 256 -c "$WORK_DIR/seed.sha256" >/dev/null)
        fi
        (cd "$REPO_ROOT" && sh seed/omega-from-seed.sh)
        OMC_BIN="$REPO_ROOT/seed/out/omc"
        [ -x "$OMC_BIN" ] || { echo "FAIL: missing bootstrap compiler" >&2; exit 1; }
        required_sha=$EXPECTED_SEED_OMC_SHA
        return 0
    fi

    echo "[1/5] Fetching verified Omega 2.1 ($HOST_KIND) compiler..."
    mkdir -p "$(dirname "$CACHE_OMC_PATH")"
    tmp_omc=$(mktemp "$CACHE_OMC_PATH.tmp.XXXXXX")
    if ! curl -q -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 180 -o "$tmp_omc" "$HF_OMC_URL"; then
        if ! curl -q -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 180 -o "$tmp_omc" "$GH_OMC_URL"; then
            rm -f "$tmp_omc"
            echo "FAIL: could not download compiler from $HF_OMC_URL or $GH_OMC_URL" >&2
            exit 1
        fi
    fi
    got=$(sha256_file "$tmp_omc")
    if [ "$got" != "$EXPECTED_OMC_SHA" ]; then
        rm -f "$tmp_omc"
        echo "FAIL: compiler SHA-256 mismatch (got $got, expected $EXPECTED_OMC_SHA)" >&2
        exit 1
    fi
    chmod +x "$tmp_omc"
    mv -f "$tmp_omc" "$CACHE_OMC_PATH"
    tmp_omc=""
    OMC_BIN="$CACHE_OMC_PATH"
    required_sha=$EXPECTED_OMC_SHA
}

resolve_omc
OMC_ACTUAL_SHA=$(sha256_file "$OMC_BIN")
echo "[1/5] Compiler: $OMC_BIN (sha256=$OMC_ACTUAL_SHA)"
if [ -n "$required_sha" ] && [ "$OMC_ACTUAL_SHA" != "$required_sha" ]; then
    echo "FAIL: compiler SHA-256 mismatch (got $OMC_ACTUAL_SHA, expected $required_sha)" >&2
    exit 1
fi
if ! local_pin_matches "$OMC_ACTUAL_SHA"; then
    if [ "$CUSTOM_OMC" -ne 1 ]; then
        echo "FAIL: compiler SHA-256 mismatch (got $OMC_ACTUAL_SHA, expected $EXPECTED_OMC_SHA or $EXPECTED_SEED_OMC_SHA)" >&2
        exit 1
    fi
    echo "NOTE: explicitly trusted --omc differs from both pinned compilers" >&2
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
manifest_sha=$(sha256_file "$MANIFEST")
[ "$manifest_sha" = "$EXPECTED_MANIFEST_SHA" ] || {
    echo "FAIL: SHA-256 mismatch on UPSTREAM_SHA256.txt (got $manifest_sha, expected $EXPECTED_MANIFEST_SHA)" >&2; exit 1
}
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
echo "      UPSTREAM_SHA256: 22/22 OK (unmodified Heman10x-NGU/blood.cpp + pkg/gguf)"
if [ "$(git -C "$BLOOD_DIR" rev-parse HEAD)" != "$UPSTREAM_COMMIT" ]; then
    echo "FAIL: expected blood.cpp commit $UPSTREAM_COMMIT" >&2
    exit 1
fi

# 4. Compile unmodified blood.cpp CLI sources into native arm64 Mach-O via Omega 2.1
echo "[4/5] Compiling 17 src/*.blood + package.blood + pkg/gguf/*.blood -> $OUT_BIN..."
unverified="$WORK_DIR/omega_blood.unverified"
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
    --out "$unverified")

got_bytes=$(wc -c < "$unverified")
got_bytes=$(printf '%s' "$got_bytes" | tr -d '[:space:]')
got_sha=$(sha256_file "$unverified")
echo "      Built in ${compile_ms} ms: $got_bytes bytes (sha256=$got_sha)"

if [ "$got_bytes" -ne "$EXPECTED_OMEGA_BLOOD_BYTES" ]; then
    echo "FAIL: binary size $got_bytes != expected $EXPECTED_OMEGA_BLOOD_BYTES" >&2
    exit 1
fi
if [ "$got_sha" != "$EXPECTED_OMEGA_BLOOD_SHA" ]; then
    echo "FAIL: binary SHA-256 $got_sha != expected $EXPECTED_OMEGA_BLOOD_SHA" >&2
    exit 1
fi
chmod +x "$unverified"
mv "$unverified" "$OUT_BIN"
unverified=""
echo "      BIT_EXACT_MATCH: PASS ($got_bytes B, matches Spark cross-compile & M2 native SHA-256)"

# 5. Binary seal + live Metal selfcheck on Apple Silicon macOS
if [ "$HOST_KIND" = "a64macos" ]; then
    echo "[5/5] Verifying Mach-O seal (otool -L, nm -u) and live Apple Metal selfcheck..."
    links=$(otool -L "$OUT_BIN")
    dylibs=$(printf '%s\n' "$links" | awk 'NR > 1 {print $1}')
    if [ "$dylibs" != "/usr/lib/libSystem.B.dylib" ]; then
        echo "FAIL: unexpected linked dylibs: $dylibs" >&2
        exit 1
    fi
    nm_syms=$(nm -u "$OUT_BIN") || { echo "FAIL: nm failed" >&2; exit 1; }
    if [ -n "$nm_syms" ]; then
        echo "FAIL: unexpected undefined symbols: $nm_syms" >&2
        exit 1
    fi
    echo "      SEAL: PASS (1 dylib: /usr/lib/libSystem.B.dylib only; 0 nm -u symbols; 0 network symbols)"
    sc_out=$("$OUT_BIN" selfcheck 2>&1) || { echo "FAIL: selfcheck: $sc_out" >&2; exit 1; }
    echo "      SELFCHECK: $sc_out"
    case "$sc_out" in
        *"shaders ok, max buffer "*"page size "*) ;;
        *) echo "FAIL: missing shader selfcheck confirmation" >&2; exit 1 ;;
    esac
else
    echo "[5/5] Linux aarch64 cross-compile verified (Mach-O execution requires Apple Silicon macOS)."
fi

# Optional --bench on Apple Silicon macOS
if [ "$DO_BENCH" -eq 1 ]; then
    if [ -z "$MODEL_PATH" ]; then
        for mcand in \
            "$REPO_ROOT/models/l32-3b-q4_0.gguf" \
            "$BLOOD_DIR/models/l32-3b-q4_0.gguf"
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
            echo "[bench] Downloading Llama-3.2-3B-Instruct-Q4_0.gguf (~1.79 GiB)..."
            model_part="$MODEL_PATH.part"
            curl -q -fSL --proto '=https' --proto-redir '=https' --connect-timeout 15 -o "$model_part" "$MODEL_URL"
            [ "$(sha256_file "$model_part")" = "$EXPECTED_MODEL_SHA" ] || {
                echo "FAIL: model SHA-256 mismatch" >&2; exit 1
            }
            mv "$model_part" "$MODEL_PATH"
            model_part=""
        else
            echo "FAIL: --bench requires --model /path/to/l32-3b-q4_0.gguf (or pass --download-model)" >&2
            exit 1
        fi
    else
        model_sha=$(sha256_file "$MODEL_PATH")
        if [ "$model_sha" != "$EXPECTED_MODEL_SHA" ]; then
            [ "$CUSTOM_MODEL" -eq 1 ] || { echo "FAIL: model SHA-256 mismatch" >&2; exit 1; }
            echo "NOTE: --model differs from the study; results are not directly comparable" >&2
        fi
    fi
    echo "=== Apple Silicon Metal Benchmark ($MODEL_PATH) ==="
    echo "[bench] Running greedy generate -n $AGENTS_N..."
    "$OUT_BIN" generate "$MODEL_PATH" --prompt "The capital of France is" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/omega_gen.jsonl"

    PREFIX_TXT="$BLOOD_DIR/tests/prompts/shared_3072.txt"
    SUF_8="$WORK_DIR/suffixes_8.json"
    SUF_16="$WORK_DIR/suffixes_16.json"
    printf '[" A"," B"," C"," D"," E"," F"," G"," H"]\n' > "$SUF_8"
    printf '[" A"," B"," C"," D"," E"," F"," G"," H"," I"," J"," K"," L"," M"," N"," O"," P"]\n' > "$SUF_16"

    echo "[bench] Running 8 concurrent agents (3,072 shared KV, -n $AGENTS_N)..."
    "$OUT_BIN" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_8" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/omega_ag8.jsonl"

    echo "[bench] Running 16 concurrent agents (3,072 shared KV, -n $AGENTS_N)..."
    "$OUT_BIN" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_16" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/omega_ag16.jsonl"

    python3 -I - "$WORK_DIR" "$AGENTS_N" <<'PY'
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
    agents = [toks] if n_agents == 1 else toks
    if not isinstance(agents, list) or len(agents) != n_agents or any(
        not isinstance(a, list) or len(a) != int(sys.argv[2]) for a in agents
    ):
        sys.exit(f"FAIL: unexpected token count in {fname}")
    dec_ms = float(r["decode_ms"])
    if n_agents == 1:
        total_tok = len(toks)
        tps = (total_tok * 1000.0 / dec_ms) if dec_ms > 0 else 0.0
        print(f"      OMEGA_{label}: {total_tok} tok, prefill={r.get('prefill_ms',0):.1f} ms, decode={dec_ms:.1f} ms ({tps:.1f} tok/s)")
    else:
        steps = len(toks[0])
        total_tok = sum(len(a) for a in toks)
        tps = (total_tok * 1000.0 / dec_ms) if dec_ms > 0 else 0.0
        print(f"      OMEGA_{label}: {len(toks)}x{steps}={total_tok} tok, step={r.get('step_ms',0):.2f} ms, decode={dec_ms:.1f} ms ({tps:.1f} tok/s)")
PY

    BLOOD_CLI=""
    if command -v blood >/dev/null 2>&1; then
        BLOOD_CLI=$(command -v blood)
    elif [ -n "${HOME:-}" ] && [ -x "$HOME/.blood/bin/blood" ]; then
        BLOOD_CLI="$HOME/.blood/bin/blood"
    fi
    if [ -n "$BLOOD_CLI" ]; then
        case "$BLOOD_CLI" in /*) ;; *) BLOOD_CLI="$PWD/$BLOOD_CLI" ;; esac
        echo "[bench] Found blood compiler ($BLOOD_CLI); building reference blood_cpp side-by-side..."
        (cd "$BLOOD_DIR" && "$BLOOD_CLI" build bcpp.main --release -o "$WORK_DIR/blood_cpp") || {
            echo "FAIL: reference build failed" >&2; exit 1
        }
        [ -x "$WORK_DIR/blood_cpp" ] || { echo "FAIL: reference build produced no executable" >&2; exit 1; }
        echo "[bench] Running side-by-side parity check..."
        "$WORK_DIR/blood_cpp" generate "$MODEL_PATH" --prompt "The capital of France is" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/blood_gen.jsonl"
        "$WORK_DIR/blood_cpp" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_8" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/blood_ag8.jsonl"
        "$WORK_DIR/blood_cpp" agents "$MODEL_PATH" --prefix "$PREFIX_TXT" --suffixes "$SUF_16" -n "$AGENTS_N" --ignore-eos --json > "$WORK_DIR/blood_ag16.jsonl"
        python3 -I - "$WORK_DIR" <<'PY'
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
        PARITY=EXACT
    else
        echo "[bench] PARITY: NOT_RUN (blood compiler not installed)"
    fi
fi

if [ -n "$EXPORT_BIN" ] && [ "$EXPORT_BIN" != "$OUT_BIN" ]; then
    [ ! -d "$EXPORT_BIN" ] || { echo "FAIL: --out expects a file" >&2; exit 2; }
    tmp_export=$(mktemp "$EXPORT_BIN.tmp.XXXXXX")
    cp "$OUT_BIN" "$tmp_export"
    chmod +x "$tmp_export"
    mv -f "$tmp_export" "$EXPORT_BIN"
    tmp_export=""
fi
echo "OMEGA_BLOOD_REPRO PASS (bytes=$got_bytes sha256=$got_sha compile_ms=$compile_ms) PARITY: $PARITY"
