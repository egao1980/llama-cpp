#!/usr/bin/env bash
# scripts/native-inputs.sh: which changes rebuild which overlay (llama-cpp#33).
# Works on a copy of the tree; touches nothing here.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0

fresh() {
  rm -rf "$T/root" "$T/bundle"
  mkdir -p "$T/root"
  cp -R "$HERE/include" "$HERE/native" "$HERE/scripts" "$HERE/src" \
        "$HERE/llama-cpp.asd" "$T/root/"
  mkdir -p "$T/bundle"
  printf 'lib\n' > "$T/bundle/libllama.so"
  printf 'shim\n' > "$T/bundle/libllamastack.so"
  NATIVE_INPUTS_ROOT="$T/root" "$HERE/scripts/native-inputs.sh" stamp "$1" "$T/bundle" >/dev/null
}

expect() {  # expect hit|miss OVERLAY WHAT
  local want="$1" ov="$2" what="$3" got out
  if out="$(NATIVE_INPUTS_ROOT="$T/root" "$HERE/scripts/native-inputs.sh" verify "$ov" "$T/bundle" 2>&1)"; then
    got=hit
  else
    got=miss
  fi
  if [[ "$got" == "$want" ]]; then
    echo "ok   $ov $want: $what"
  else
    echo "FAIL $ov expected $want, got $got: $what"; printf '     %s\n' "$out"
    fails=$((fails + 1))
  fi
}

# edit FILE SED-EXPR on the copy
edit() { sed -i.bak "$2" "$T/root/$1" && rm -f "$T/root/$1.bak"; }

for ov in linux-amd64 windows-amd64 linux-arm64 darwin-arm64; do
  fresh "$ov"; expect hit "$ov" "fresh stamp"
  fresh "$ov"; echo ';; lisp only' >> "$T/root/src/api.lisp"; expect hit "$ov" "Lisp source change"
  fresh "$ov"; edit llama-cpp.asd 's/:version "[^"]*"/:version "9.9.9"/'; expect hit "$ov" "package version bump"
  fresh "$ov"; echo '// x' >> "$T/root/native/llama-stack.cpp"; expect miss "$ov" "shim source change"
  fresh "$ov"; edit include/llama-stack.h 's/LLAMA_STACK_ABI_VERSION [0-9]*/LLAMA_STACK_ABI_VERSION 999/'; expect miss "$ov" "ABI version bump"
  fresh "$ov"; edit scripts/native-inputs.env 's/^LLAMA_CPP_REF=.*/LLAMA_CPP_REF=0000000000000000000000000000000000000000/'; expect miss "$ov" "llama.cpp revision"
  fresh "$ov"; printf 'tampered\n' > "$T/bundle/libllama.so"; expect miss "$ov" "artifact file changed"
  fresh "$ov"; printf 'x\n' > "$T/bundle/extra.so"; expect miss "$ov" "unlisted artifact file"
  fresh "$ov"; rm "$T/bundle/native-inputs.txt"; expect miss "$ov" "no stamp"
done

# Per-overlay inputs: a change only rebuilds the overlays that use it.
fresh windows-amd64; echo '# x' >> "$T/root/scripts/build-llama.ps1"; expect miss windows-amd64 "build-llama.ps1"
fresh linux-amd64;   echo '# x' >> "$T/root/scripts/build-llama.ps1"; expect hit linux-amd64 "build-llama.ps1"
fresh linux-amd64;   echo '# x' >> "$T/root/scripts/build-llama.sh"; expect miss linux-amd64 "build-llama.sh"
fresh darwin-arm64;  echo '# x' >> "$T/root/scripts/build-llama.sh"; expect miss darwin-arm64 "build-llama.sh"
fresh windows-amd64; echo '# x' >> "$T/root/scripts/build-llama.sh"; expect hit windows-amd64 "build-llama.sh"
fresh linux-amd64;   edit scripts/native-inputs.env 's/^CUDA_ARCHITECTURES=.*/CUDA_ARCHITECTURES=89/'; expect miss linux-amd64 "CUDA architectures"
fresh windows-amd64; edit scripts/native-inputs.env 's/^CUDA_ARCHITECTURES=.*/CUDA_ARCHITECTURES=89/'; expect miss windows-amd64 "CUDA architectures"
fresh linux-arm64;   edit scripts/native-inputs.env 's/^CUDA_ARCHITECTURES=.*/CUDA_ARCHITECTURES=89/'; expect hit linux-arm64 "CUDA architectures"
fresh linux-amd64;   edit scripts/native-inputs.env 's|^CUDA_LINUX_IMAGE=.*|CUDA_LINUX_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04|'; expect miss linux-amd64 "CUDA image"
fresh windows-amd64; edit scripts/native-inputs.env 's/^VULKAN_VERSION=.*/VULKAN_VERSION=1.5.0.0/'; expect miss windows-amd64 "Vulkan SDK"
fresh linux-amd64;   edit scripts/native-inputs.env 's/^VULKAN_VERSION=.*/VULKAN_VERSION=1.5.0.0/'; expect hit linux-amd64 "Vulkan SDK (Windows only)"
fresh windows-amd64; echo '# x' >> "$T/root/scripts/install-cuda-windows.ps1"; expect miss windows-amd64 "CUDA redist (Windows)"
fresh linux-amd64;   echo '# x' >> "$T/root/scripts/stage-cuda-runtime.sh"; expect miss linux-amd64 "CUDA runtime staging"

# The listing hashes files as committed blobs, so a CRLF checkout (Windows
# autocrlf) stamps the same hash as Linux. Checked on a clean checkout.
if git -C "$HERE" rev-parse HEAD >/dev/null 2>&1 && git -C "$HERE" diff --quiet HEAD; then
  for ov in linux-amd64 windows-amd64 linux-arm64 darwin-arm64; do
    while read -r _ blob f; do
      if [[ "$blob" == "$(git -C "$HERE" rev-parse "HEAD:$f")" ]]; then
        echo "ok   $ov $f hashes as its committed blob"
      else
        echo "FAIL $ov $f: $blob is not HEAD:$f"; fails=$((fails + 1))
      fi
    done < <("$HERE/scripts/native-inputs.sh" list "$ov" | grep '^file ')
  done
fi

if ((fails)); then echo "$fails failed"; exit 1; fi
echo "all passed"
