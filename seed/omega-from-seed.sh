#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Cold-bootstrap the full Omega 2.1 unified compiler (omc) from source only.
# Zero prebuilt binaries, zero C compiler, zero network access.
#
# Supported native Linux hosts:
#   - Linux aarch64: 408-byte seed/rung0/seed0.hex -> hex1 -> asm2 -> om4 -> omc (3-stage fixpoint) -> Rung-6 omc (3-stage fixpoint)
#   - Linux x86_64 : 328-byte seed/x86_64/seed0_x86_64.hex -> hex1 -> asm2 -> om4 -> omc (3-stage fixpoint) -> Rung-6 omc (3-stage fixpoint)
#
# Options:
#   --arch a64|x86_64   Override target bootstrap arch (x86_64 on aarch64 uses qemu-x86_64 if installed, labeled EMULATED)
#   --cross-macos       Also cross-emit seed/out/omc-macos (+ .sha256) from the cold-born host omc
set -eu
export LC_ALL=C TZ=UTC

R=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$R"

HOST_OS=$(uname -s)
HOST_ARCH=$(uname -m)
ARCH=""
CROSS_MACOS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --arch)
      case "${2-}" in
        a64|x86_64) ARCH="$2"; shift 2 ;;
        *) echo "Invalid --arch '${2-}': expected a64 or x86_64" >&2; exit 2 ;;
      esac
      ;;
    --cross-macos) CROSS_MACOS=1; shift ;;
    -h|--help)
      echo "Usage: sh seed/omega-from-seed.sh [--arch a64|x86_64] [--cross-macos]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

# Verify the source tree before executing anything from it. Generated
# compilers in seed/out are outputs, not bootstrap inputs.
mkdir -p build/seed
B=$(mktemp -d build/seed/cold.XXXXXXXX)
trap 'rm -rf "$B"' EXIT
trap 'exit 1' INT TERM
awk '$2 ~ /^seed\// {
  if (NF != 2 || length($1) != 64 || $1 ~ /[^0-9a-fA-F]/) exit 1
  print $1 "  " $2
}' SHA256SUMS.txt > "$B/sums"
find seed -path seed/out -prune -o -type f ! -name "._*" ! -name .DS_Store -print > "$B/files"
awk '{print $2}' "$B/sums" > "$B/listed"
sort "$B/files" > "$B/actual"
sort "$B/listed" > "$B/expected"
cmp -s "$B/actual" "$B/expected" || {
  echo "FAIL: seed files do not match SHA256SUMS.txt inventory" >&2
  exit 1
}
sha256 -c "$B/sums" > "$B/check" || {
  grep -v ": OK$" "$B/check" >&2 || :
  echo "FAIL: seed SHA-256 verification failed" >&2
  exit 1
}

if [ -z "$ARCH" ]; then
  if [ "$HOST_OS" = "Linux" ] && [ "$HOST_ARCH" = "aarch64" ]; then
    ARCH="a64"
  elif [ "$HOST_OS" = "Linux" ] && [ "$HOST_ARCH" = "x86_64" ]; then
    ARCH="x86_64"
  elif [ "$HOST_OS" = "Darwin" ] && [ "$HOST_ARCH" = "arm64" ]; then
    echo "NOT_RUN: seed0 emits Linux ELF syscalls; macOS arm64 cannot execute Linux ELF directly." >&2
    echo "To build omc-macos from the 408-byte seed with zero prebuilt binaries:" >&2
    echo "  Run 'sh seed/omega-from-seed.sh --cross-macos' inside any Linux aarch64/x86_64 host or container," >&2
    echo "  then copy seed/out/omc-macos to macOS." >&2
    exit 3
  else
    echo "NOT_RUN: unsupported host ${HOST_OS}-${HOST_ARCH}" >&2
    exit 3
  fi
fi

RUNNER=""
SCOPE="PHYSICAL"
if [ "$ARCH" = "x86_64" ] && [ "$HOST_ARCH" != "x86_64" ]; then
  if command -v qemu-x86_64 >/dev/null 2>&1; then
    RUNNER="qemu-x86_64"
    SCOPE="EMULATED_QEMU_X86_64"
  else
    echo "NOT_RUN: --arch x86_64 on $HOST_ARCH requires qemu-x86_64" >&2
    exit 3
  fi
elif [ "$ARCH" = "a64" ] && [ "$HOST_ARCH" != "aarch64" ]; then
  if command -v qemu-aarch64 >/dev/null 2>&1; then
    RUNNER="qemu-aarch64"
    SCOPE="EMULATED_QEMU_AARCH64"
  else
    echo "NOT_RUN: --arch a64 on $HOST_ARCH requires qemu-aarch64" >&2
    exit 3
  fi
fi

hash_file() {
  digest=$(sha256 "$1") || return 1
  printf '%s\n' "${digest%% *}"
}

run_bin() {
  if [ -n "$RUNNER" ]; then
    "$RUNNER" "$@"
  else
    "$@"
  fi
}

mkdir -p seed/out

if [ "$ARCH" = "a64" ]; then
  # --- AArch64 Linux 408-byte seed ladder ---
  sh seed/rung0/load0.sh seed/rung0/seed0.hex "$B/seed0"
  chmod 755 "$B/seed0"
  S0_SZ=$(wc -c < "$B/seed0")
  [ "$S0_SZ" -eq 408 ] || { echo "FAIL: seed0 size $S0_SZ != 408" >&2; exit 1; }
  run_bin "$B/seed0" < seed/rung0/seed0.hex > "$B/seed0.self"
  cmp -s "$B/seed0" "$B/seed0.self" || { echo "FAIL: seed0 did not reproduce itself" >&2; exit 1; }
  echo "PASS [$SCOPE] seed0 408 bytes, reproduces itself bit-exact"

  run_bin "$B/seed0" < seed/rung1/hex1.hex > "$B/hex1"
  chmod 755 "$B/hex1"
  run_bin "$B/hex1" < seed/rung1/hex1.hex1 > "$B/hex1.self"
  cmp -s "$B/hex1" "$B/hex1.self" || { echo "FAIL: hex1 did not reproduce itself" >&2; exit 1; }
  SZ=$(wc -c < "$B/hex1")
  echo "PASS [$SCOPE] hex1 $SZ bytes, born from seed0 and reproduces itself"

  run_bin "$B/hex1" < seed/rung2/asm2.hex1 > "$B/asm2"
  chmod 755 "$B/asm2"
  SZ=$(wc -c < "$B/asm2")
  echo "PASS [$SCOPE] asm2 $SZ bytes, born from hex1"

  cat seed/rung2/table.s2 seed/rung3/table3.s2 seed/rung4/table4.s2 seed/rung4/om4.s > "$B/om4.src"
  run_bin "$B/asm2" < "$B/om4.src" > "$B/om4"
  chmod 755 "$B/om4"
  SZ=$(wc -c < "$B/om4")
  echo "PASS [$SCOPE] om4 $SZ bytes, born from asm2"

  run_bin "$B/om4" < seed/omc/omc.om > "$B/stage1"
  chmod 755 "$B/stage1"
  run_bin "$B/stage1" < seed/omc/omc.om > "$B/stage2"
  chmod 755 "$B/stage2"
  run_bin "$B/stage2" < seed/omc/omc.om > "$B/stage3"
  chmod 755 "$B/stage3"
  cmp -s "$B/stage2" "$B/stage3" || { echo "FAIL: Rung-5 omc_boot fixpoint mismatch" >&2; exit 1; }
  BOOT_SHA=$(hash_file "$B/stage3")
  echo "PASS [$SCOPE] omc_boot Rung-5 3-stage fixpoint $BOOT_SHA"

  run_bin "$B/stage3" < seed/omc/uni/omc_compose.om > "$B/omc_compose"
  chmod 755 "$B/omc_compose"
  run_bin "$B/omc_compose" --manifest seed/omc/uni/omc-uni.units --target a64linux > "$B/omc_uni.om"
  echo "PASS [$SCOPE] omc_compose composed seed/omc/uni/omc-uni.units (a64linux)"

  run_bin "$B/stage3" < "$B/omc_uni.om" > "$B/uni_stage1"
  chmod 755 "$B/uni_stage1"
  run_bin "$B/uni_stage1" < "$B/omc_uni.om" > "$B/uni_stage2"
  chmod 755 "$B/uni_stage2"
  run_bin "$B/uni_stage2" < "$B/omc_uni.om" > "$B/uni_stage3"
  chmod 755 "$B/uni_stage3"
  cmp -s "$B/uni_stage2" "$B/uni_stage3" || { echo "FAIL: Rung-6 omc fixpoint mismatch" >&2; exit 1; }

  UNI_SHA=$(hash_file "$B/uni_stage3")
  UNI_SZ=$(wc -c < "$B/uni_stage3")
  cp "$B/uni_stage3" seed/out/omc.tmp
  chmod 755 seed/out/omc.tmp
  mv -f seed/out/omc.tmp seed/out/omc
  printf '%s  seed/out/omc\n' "$UNI_SHA" > seed/out/omc.sha256
  echo "PASS [$SCOPE] omc Rung-6 3-stage bit-exact fixpoint $UNI_SHA ($UNI_SZ B -> seed/out/omc)"
  HOST_OMC="$B/uni_stage3"
  HOST_COMPOSE="$B/omc_compose"
else
  # --- x86-64 Linux 328-byte seed ladder ---
  sh seed/rung0/load0.sh seed/x86_64/seed0_x86_64.hex "$B/seed0"
  chmod 755 "$B/seed0"
  S0_SZ=$(wc -c < "$B/seed0")
  [ "$S0_SZ" -eq 328 ] || { echo "FAIL: seed0_x86_64 size $S0_SZ != 328" >&2; exit 1; }
  run_bin "$B/seed0" < seed/x86_64/seed0_x86_64.hex > "$B/seed0.self"
  cmp -s "$B/seed0" "$B/seed0.self" || { echo "FAIL: seed0_x86_64 did not reproduce itself" >&2; exit 1; }
  echo "PASS [$SCOPE] seed0_x86_64 328 bytes, reproduces itself bit-exact"

  run_bin "$B/seed0" < seed/x86_64/hex1_x86_64.hex > "$B/hex1"
  chmod 755 "$B/hex1"
  run_bin "$B/hex1" < seed/x86_64/hex1_x86_64.hex1 > "$B/hex1.self"
  cmp -s "$B/hex1" "$B/hex1.self" || { echo "FAIL: hex1_x86_64 did not reproduce itself" >&2; exit 1; }
  SZ=$(wc -c < "$B/hex1")
  echo "PASS [$SCOPE] hex1_x86_64 $SZ bytes, born from seed0 and reproduces itself"

  run_bin "$B/hex1" < seed/x86_64/asm2_x86_64.hex1 > "$B/asm2"
  chmod 755 "$B/asm2"
  SZ=$(wc -c < "$B/asm2")
  echo "PASS [$SCOPE] asm2_x86_64 $SZ bytes, born from hex1"

  cat seed/x86_64/table_x86_64.s2 seed/x86_64/om4_x86_64.s > "$B/om4.src"
  run_bin "$B/asm2" < "$B/om4.src" > "$B/om4"
  chmod 755 "$B/om4"
  SZ=$(wc -c < "$B/om4")
  echo "PASS [$SCOPE] om4_x86_64 $SZ bytes, born from asm2"

  run_bin "$B/om4" < seed/omc/omc.om > "$B/stage1"
  chmod 755 "$B/stage1"
  { printf 'target x86linux\n'; cat seed/omc/omc.om; } > "$B/omc_x86.om"
  run_bin "$B/stage1" < "$B/omc_x86.om" > "$B/stage2"
  chmod 755 "$B/stage2"
  run_bin "$B/stage2" < "$B/omc_x86.om" > "$B/stage3"
  chmod 755 "$B/stage3"
  cmp -s "$B/stage2" "$B/stage3" || { echo "FAIL: Rung-5 x86_64 omc_boot fixpoint mismatch" >&2; exit 1; }
  BOOT_SHA=$(hash_file "$B/stage3")
  echo "PASS [$SCOPE] omc_boot_x86_64 Rung-5 3-stage fixpoint $BOOT_SHA"

  { printf 'target x86linux\n'; cat seed/omc/uni/omc_compose.om; } > "$B/compose_x86.om"
  run_bin "$B/stage3" < "$B/compose_x86.om" > "$B/omc_compose"
  chmod 755 "$B/omc_compose"
  run_bin "$B/omc_compose" --manifest seed/omc/uni/omc-uni.units --target x86linux > "$B/omc_uni.om"
  echo "PASS [$SCOPE] omc_compose composed seed/omc/uni/omc-uni.units (x86linux)"

  run_bin "$B/stage3" < "$B/omc_uni.om" > "$B/uni_stage1"
  chmod 755 "$B/uni_stage1"
  run_bin "$B/uni_stage1" < "$B/omc_uni.om" > "$B/uni_stage2"
  chmod 755 "$B/uni_stage2"
  run_bin "$B/uni_stage2" < "$B/omc_uni.om" > "$B/uni_stage3"
  chmod 755 "$B/uni_stage3"
  cmp -s "$B/uni_stage2" "$B/uni_stage3" || { echo "FAIL: Rung-6 x86_64 omc fixpoint mismatch" >&2; exit 1; }

  UNI_SHA=$(hash_file "$B/uni_stage3")
  UNI_SZ=$(wc -c < "$B/uni_stage3")
  cp "$B/uni_stage3" seed/out/omc-x86_64.tmp
  chmod 755 seed/out/omc-x86_64.tmp
  mv -f seed/out/omc-x86_64.tmp seed/out/omc-x86_64
  printf '%s  seed/out/omc-x86_64\n' "$UNI_SHA" > seed/out/omc-x86_64.sha256
  if [ "$HOST_ARCH" = "x86_64" ]; then
    cp seed/out/omc-x86_64 seed/out/omc.tmp
    chmod 755 seed/out/omc.tmp
    mv -f seed/out/omc.tmp seed/out/omc
    printf '%s  seed/out/omc\n' "$UNI_SHA" > seed/out/omc.sha256
  fi
  echo "PASS [$SCOPE] omc-x86_64 Rung-6 3-stage bit-exact fixpoint $UNI_SHA ($UNI_SZ B -> seed/out/omc-x86_64)"
  HOST_OMC="$B/uni_stage3"
  HOST_COMPOSE="$B/omc_compose"
fi

if [ "$CROSS_MACOS" -eq 1 ]; then
  run_bin "$HOST_COMPOSE" --manifest seed/omc/uni/omc-uni.units --target a64macos > "$B/omc_uni_macos.om"
  run_bin "$HOST_OMC" < "$B/omc_uni_macos.om" > seed/out/omc-macos.tmp
  chmod 755 seed/out/omc-macos.tmp
  mv -f seed/out/omc-macos.tmp seed/out/omc-macos
  MAC_SHA=$(hash_file seed/out/omc-macos)
  MAC_SZ=$(wc -c < seed/out/omc-macos)
  printf '%s  seed/out/omc-macos\n' "$MAC_SHA" > seed/out/omc-macos.sha256
  echo "PASS [$SCOPE] omc-macos cross-emitted $MAC_SHA ($MAC_SZ B -> seed/out/omc-macos)"
fi
echo "RC=0"
