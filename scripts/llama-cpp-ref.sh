#!/usr/bin/env bash
# The pinned llama.cpp commit in scripts/native-inputs.env (llama-cpp#38).
# bump-llama-cpp.yml runs this weekly; it works the same by hand.
#
#   llama-cpp-ref.sh resolve [REF]   print "TAG SHA" for REF (a tag, branch or
#                                    sha); no REF = the latest upstream
#                                    release (GitHub "latest", vX.Y.Z)
#   llama-cpp-ref.sh ahead SHA       exit 0 when SHA is strictly newer than
#                                    the pin (the pin is its ancestor)
#   llama-cpp-ref.sh set TAG SHA     write LLAMA_CPP_REF=SHA and
#                                    LLAMA_CPP_TAG=TAG into native-inputs.env
#
# LLAMA_CPP_TAG only labels the pin for people; the build and the native
# input hash (scripts/native-inputs.sh) use LLAMA_CPP_REF alone.
# resolve / ahead call the GitHub API through gh (GH_TOKEN in CI).
set -euo pipefail

UPSTREAM="${LLAMA_CPP_UPSTREAM:-ggml-org/llama.cpp}"
ROOT="${NATIVE_INPUTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
ENV_FILE="$ROOT/scripts/native-inputs.env"

die() { echo "llama-cpp-ref: $*" >&2; exit 2; }

pinned() { tr -d '\r' < "$ENV_FILE" | sed -n 's/^LLAMA_CPP_REF=//p' | tail -n 1; }

resolve() {
  local ref="${1:-}" tag sha
  if [[ -z "$ref" ]]; then
    ref="$(gh api "repos/$UPSTREAM/releases/latest" --jq .tag_name)"
    [[ -n "$ref" ]] || die "no latest release in $UPSTREAM"
  fi
  sha="$(gh api "repos/$UPSTREAM/commits/$ref" --jq .sha)"
  [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || die "cannot resolve $ref in $UPSTREAM"
  if [[ "$ref" =~ ^[0-9a-f]{7,40}$ ]]; then tag=none; else tag="$ref"; fi
  echo "$tag $sha"
}

ahead() {
  local sha="$1" pin status
  pin="$(pinned)"
  [[ -n "$pin" ]] || die "LLAMA_CPP_REF not set in $ENV_FILE"
  status="$(gh api "repos/$UPSTREAM/compare/$pin...$sha" --jq .status)"
  echo "upstream $sha vs pin $pin: $status"
  [[ "$status" == ahead ]]
}

set_ref() {
  local tag="$1" sha="$2" tmp
  [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || die "not a full sha: $sha"
  [[ "$tag" =~ ^[A-Za-z0-9._/-]+$ ]] || die "bad tag: $tag"
  grep -q '^LLAMA_CPP_REF=' "$ENV_FILE" || die "LLAMA_CPP_REF not set in $ENV_FILE"
  tmp="$(mktemp)"
  # Rewrite both keys in place; a missing LLAMA_CPP_TAG goes after the ref.
  awk -v sha="$sha" -v tag="$tag" '
    /^LLAMA_CPP_TAG=/ { next }
    /^LLAMA_CPP_REF=/ { print "LLAMA_CPP_REF=" sha; print "LLAMA_CPP_TAG=" tag; next }
    { print }
  ' "$ENV_FILE" > "$tmp"
  cat "$tmp" > "$ENV_FILE"
  rm -f "$tmp"
}

cmd="${1:-}"
case "$cmd" in
  resolve) [[ $# -le 2 ]] || die "usage: $0 resolve [REF]"; resolve "${2:-}" ;;
  ahead) [[ $# -eq 2 ]] || die "usage: $0 ahead SHA"; ahead "$2" ;;
  set) [[ $# -eq 3 ]] || die "usage: $0 set TAG SHA"; set_ref "$2" "$3" ;;
  *) die "usage: $0 resolve [REF] | ahead SHA | set TAG SHA" ;;
esac
