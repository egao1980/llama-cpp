#!/usr/bin/env bash
# Find natives that publish-oci.yml can reuse instead of building (llama-cpp#33).
#
# For each overlay, take the candidate natives from the last published
# version on the registry (its native-library layer), or from the
# native-<overlay> artifact of a given workflow run, and keep them when
# scripts/native-inputs.sh verify passes: same input hash, same ABI, every
# file's sha256 as stamped at build time. A missing candidate, a missing
# stamp, a different hash or any fetch error is a miss, and the overlay is
# built.
#
# Env:
#   OVERLAYS      overlays to consider (default: all four)
#   OCI_REPO      e.g. ghcr.io/egao1980/cl-systems/llama-cpp
#   OCI_VERSION   version to reuse from (default: highest X.Y.Z tag)
#   SOURCE_RUN    workflow run id: use its native-* artifacts, not the registry
#   GH_REPO       owner/repo of SOURCE_RUN (gh run download)
#   TRUST_RUN     true: a SOURCE_RUN artifact without a stamp (built before
#                 llama-cpp#33) is taken as is and stamped with the current
#                 inputs. The operator vouches that its inputs match.
#   FORCE         true: reuse nothing
#   OUT_DIR       hits go to OUT_DIR/native-<overlay>/ (default: reuse-out)
#   REGISTRY_CONFIG  optional oras --registry-config file
#   GITHUB_OUTPUT hit_<overlay with _>=true|false, cpu_build=<matrix JSON>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INPUTS="$ROOT/scripts/native-inputs.sh"
OVERLAYS="${OVERLAYS:-linux-amd64 windows-amd64 linux-arm64 darwin-arm64}"
OUT_DIR="${OUT_DIR:-reuse-out}"
WORK="$(mktemp -d "${RUNNER_TEMP:-/tmp}/reuse-natives.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
OUTPUT="${GITHUB_OUTPUT:-/dev/null}"

oras_() {
  if [[ -n "${REGISTRY_CONFIG:-}" ]]; then
    oras "$@" --registry-config "$REGISTRY_CONFIG"
  else
    oras "$@"
  fi
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

INDEX=""
resolve_registry_source() {
  [[ -n "${OCI_REPO:-}" ]] || { echo "OCI_REPO not set" >&2; return 1; }
  if [[ -z "${OCI_VERSION:-}" ]]; then
    OCI_VERSION="$(oras_ repo tags "$OCI_REPO" \
      | grep -E '^[0-9]+(\.[0-9]+)*$' | sort -V | tail -n 1)" || true
  fi
  [[ -n "${OCI_VERSION:-}" ]] || { echo "no published version of $OCI_REPO" >&2; return 1; }
  INDEX="$WORK/index.json"
  oras_ manifest fetch "$OCI_REPO:$OCI_VERSION" > "$INDEX" || return 1
  echo "candidates: $OCI_REPO:$OCI_VERSION"
}

# Fetch OVERLAY's natives into DIR. Return 1 when there are none.
fetch_registry() {
  local ov="$1" dir="$2" mdig ldig tgz src
  mdig="$(jq -r --arg ov "$ov" \
    '.manifests[] | select(.annotations["dev.common-lisp.overlay.name"] == $ov) | .digest' \
    "$INDEX" | head -n 1)"
  [[ -n "$mdig" ]] || { echo "no $ov overlay in $OCI_VERSION"; return 1; }
  ldig="$(oras_ manifest fetch "$OCI_REPO@$mdig" | jq -r \
    '.layers[] | select(.annotations["org.opencontainers.image.title"] == "native-library.tar.gz") | .digest' \
    | head -n 1)"
  [[ -n "$ldig" ]] || { echo "no native-library layer in $ov overlay"; return 1; }
  tgz="$WORK/$ov.tar.gz"
  oras_ blob fetch --output "$tgz" "$OCI_REPO@$ldig" || return 1
  if [[ "sha256:$(sha256 "$tgz")" != "$ldig" ]]; then
    echo "$ov layer digest mismatch (want $ldig)"; return 1
  fi
  mkdir -p "$WORK/$ov.x"
  tar xzf "$tgz" -C "$WORK/$ov.x" || return 1
  rm -f "$tgz"
  # The layer holds <package>-<version>/native/<files>.
  src="$(find "$WORK/$ov.x" -mindepth 2 -maxdepth 2 -type d -name native | head -n 1)"
  [[ -n "$src" ]] || { echo "$ov layer has no */native/ directory"; return 1; }
  mv "$src" "$dir" || return 1
  rm -rf "$WORK/$ov.x"
  echo "fetched $ov from $OCI_VERSION ($ldig)"
}

fetch_run() {
  local ov="$1" dir="$2"
  gh run download "$SOURCE_RUN" -R "$GH_REPO" -n "native-$ov" -D "$dir" \
    || { echo "run $SOURCE_RUN has no native-$ov artifact"; return 1; }
  echo "fetched $ov from run $SOURCE_RUN"
}

source_ok=true
if [[ "${FORCE:-false}" == true ]]; then
  echo "rebuild forced: reusing nothing"
  source_ok=false
elif [[ -n "${SOURCE_RUN:-}" ]]; then
  echo "candidates: run $SOURCE_RUN"
elif ! resolve_registry_source; then
  echo "no registry candidates: building every overlay"
  source_ok=false
fi

cpu_build=()
for ov in $OVERLAYS; do
  hit=false
  cand="$WORK/cand-$ov"
  if $source_ok; then
    echo "::group::$ov"
    if [[ -n "${SOURCE_RUN:-}" ]]; then got=fetch_run; else got=fetch_registry; fi
    if "$got" "$ov" "$cand"; then
      if "$INPUTS" verify "$ov" "$cand"; then
        hit=true
      elif [[ -n "${SOURCE_RUN:-}" && "${TRUST_RUN:-false}" == true \
              && ! -f "$cand/native-inputs.txt" ]]; then
        echo "::warning::$ov: trusting unstamped natives of run $SOURCE_RUN (TRUST_RUN)"
        "$INPUTS" stamp "$ov" "$cand"
        hit=true
      fi
    fi
    echo "::endgroup::"
  fi
  if $hit; then
    mkdir -p "$OUT_DIR"
    rm -rf "${OUT_DIR:?}/native-$ov"
    mv "$cand" "$OUT_DIR/native-$ov"
    echo "reuse $ov"
  else
    rm -rf "$cand"
    echo "build $ov"
    case "$ov" in
      linux-arm64) cpu_build+=('{"os":"linux","arch":"arm64","runner":"ubuntu-24.04-arm"}') ;;
      darwin-arm64) cpu_build+=('{"os":"darwin","arch":"arm64","runner":"macos-latest"}') ;;
    esac
  fi
  echo "hit_${ov//-/_}=$hit" >> "$OUTPUT"
done

json="[$(IFS=,; echo "${cpu_build[*]+${cpu_build[*]}}")]"
echo "cpu_build=$json" >> "$OUTPUT"
echo "cpu_build=$json"
