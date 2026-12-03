#!/usr/bin/env bash
# Native input hash for one published overlay (llama-cpp#33).
#
# The hash covers what goes into the overlay's binaries: the llama.cpp sha,
# the shim + ABI header, the build scripts the overlay runs, and the toolchain
# keys from scripts/native-inputs.env it uses. The package version and the
# Lisp sources are not in it, so a Lisp-only release keeps the hash and
# publish-oci.yml reuses the last published natives.
#
# Files are hashed as git blobs (git hash-object), so a Windows checkout with
# CRLF endings hashes the same as a Linux one. git hash-object works outside
# a repository too.
#
#   native-inputs.sh list   OVERLAY        canonical input listing
#   native-inputs.sh hash   OVERLAY        sha256 of the listing
#   native-inputs.sh get    KEY            a value from native-inputs.env
#   native-inputs.sh stamp  OVERLAY DIR    write DIR/native-inputs.txt
#   native-inputs.sh verify OVERLAY DIR    exit 0 when DIR was built from the
#                                          current inputs and its files are
#                                          intact; 1 (with a reason) otherwise
#
# OVERLAY: linux-amd64 | windows-amd64 | linux-arm64 | darwin-arm64.
# Bump RECIPE when the listing format or the meaning of an input changes.
set -euo pipefail

RECIPE=1
STAMP=native-inputs.txt
ROOT="${NATIVE_INPUTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
ENV_FILE="$ROOT/scripts/native-inputs.env"

die() { echo "native-inputs: $*" >&2; exit 2; }

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@" | awk '{print $1}'
  else
    shasum -a 256 "$@" | awk '{print $1}'
  fi
}

env_get() {
  local v
  v="$(tr -d '\r' < "$ENV_FILE" | sed -n "s/^$1=//p" | tail -n 1)"
  [[ -n "$v" ]] || die "$1 not set in $ENV_FILE"
  printf '%s\n' "$v"
}

abi_version() {
  local v
  v="$(tr -d '\r' < "$ROOT/include/llama-stack.h" \
       | sed -nE 's/^#define[[:space:]]+LLAMA_STACK_ABI_VERSION[[:space:]]+([0-9]+).*/\1/p')"
  [[ -n "$v" ]] || die "no LLAMA_STACK_ABI_VERSION in include/llama-stack.h"
  printf '%s\n' "$v"
}

# Per overlay: flavor, env keys, files (relative to ROOT).
overlay_spec() {
  local common="include/llama-stack.h native/llama-stack.cpp"
  case "$1" in
    linux-amd64)
      FLAVOR=gpu
      KEYS="LLAMA_CPP_REF CUDA_ARCHITECTURES CUDA_LINUX_IMAGE"
      FILES="$common scripts/build-llama.sh scripts/stage-cuda-runtime.sh" ;;
    windows-amd64)
      FLAVOR=gpu
      KEYS="LLAMA_CPP_REF CUDA_ARCHITECTURES VULKAN_VERSION"
      FILES="$common scripts/build-llama.ps1 scripts/stage-cuda-runtime.ps1 scripts/install-cuda-windows.ps1" ;;
    linux-arm64|darwin-arm64)
      FLAVOR=cpu
      KEYS="LLAMA_CPP_REF"
      FILES="$common scripts/build-llama.sh" ;;
    *) die "unknown overlay: $1" ;;
  esac
}

list() {
  local ov="$1" k f
  overlay_spec "$ov"
  echo "recipe $RECIPE"
  echo "overlay $ov"
  echo "flavor $FLAVOR"
  echo "abi $(abi_version)"
  for k in $KEYS; do
    echo "env $k=$(env_get "$k")"
  done
  for f in $FILES; do
    [[ -f "$ROOT/$f" ]] || die "missing input $f"
    echo "file $(git hash-object -- "$ROOT/$f") $f"
  done
}

input_hash() { list "$1" | sha256; }

stamp() {
  local ov="$1" dir="$2" f h
  [[ -d "$dir" ]] || die "no directory $dir"
  h="$(input_hash "$ov")"
  {
    echo "# llama-cpp native inputs (scripts/native-inputs.sh, llama-cpp#33)"
    echo "inputs-hash $h"
    list "$ov" | sed 's/^/input /'
    ( cd "$dir"
      find . -type f ! -name "$STAMP" | sed 's|^\./||' | LC_ALL=C sort \
        | while IFS= read -r f; do echo "artifact $(sha256 "$f") $f"; done )
  } > "$dir/$STAMP"
  echo "stamped $dir/$STAMP: $ov inputs-hash $h"
}

verify() {
  local ov="$1" dir="$2" want got abi_got name sum
  local stamp_file="$dir/$STAMP"
  if [[ ! -f "$stamp_file" ]]; then
    echo "miss: $ov has no $STAMP (built before llama-cpp#33?)"; return 1
  fi
  want="$(input_hash "$ov")"
  got="$(tr -d '\r' < "$stamp_file" | sed -n 's/^inputs-hash //p')"
  if [[ "$got" != "$want" ]]; then
    echo "miss: $ov inputs-hash ${got:-none}, current $want"
    echo "  inputs that differ (< stored, > current):"
    diff <(tr -d '\r' < "$stamp_file" | sed -n 's/^input //p') <(list "$ov") \
      | sed -n 's/^[<>] /  &/p' || true
    return 1
  fi
  abi_got="$(tr -d '\r' < "$stamp_file" | sed -n 's/^input abi //p')"
  if [[ "$abi_got" != "$(abi_version)" ]]; then
    echo "miss: $ov ABI $abi_got, header says $(abi_version)"; return 1
  fi
  # Every listed file present with its digest, and nothing unlisted.
  local listed actual
  listed="$(tr -d '\r' < "$stamp_file" | sed -n 's/^artifact [0-9a-f]* //p' | LC_ALL=C sort)"
  actual="$(cd "$dir" && find . -type f ! -name "$STAMP" | sed 's|^\./||' | LC_ALL=C sort)"
  if [[ -z "$listed" || "$listed" != "$actual" ]]; then
    echo "miss: $ov file set differs from $STAMP"
    diff <(printf '%s\n' "$listed") <(printf '%s\n' "$actual") | sed -n 's/^[<>] /  &/p' || true
    return 1
  fi
  while read -r _ sum name; do
    if [[ "$(sha256 "$dir/$name")" != "$sum" ]]; then
      echo "miss: $ov $name sha256 differs from $STAMP"; return 1
    fi
  done < <(tr -d '\r' < "$stamp_file" | grep '^artifact ')
  echo "hit: $ov inputs-hash $want, $(wc -l <<<"$listed" | tr -d ' ') files verified"
}

cmd="${1:-}"
case "$cmd" in
  list) [[ $# -eq 2 ]] || die "usage: $0 list OVERLAY"; list "$2" ;;
  hash) [[ $# -eq 2 ]] || die "usage: $0 hash OVERLAY"; input_hash "$2" ;;
  get) [[ $# -eq 2 ]] || die "usage: $0 get KEY"; env_get "$2" ;;
  stamp|verify) [[ $# -eq 3 ]] || die "usage: $0 $cmd OVERLAY DIR"; "$cmd" "$2" "$3" ;;
  *) die "usage: $0 list|hash|get|stamp|verify ..." ;;
esac
