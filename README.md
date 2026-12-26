# llama-cpp

CFFI + native overlays for [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Not the LLM protocol. Current pin: llama.cpp **v1.2.0** (llama-cpp 0.3.2).

Lisp binds **`include/llama-stack.h`** (`libllamastack`), a small stable ABI. `llama.h` structs are not imported — they churn. Loading checks the shim's ABI (`llama_stack_abi_version`): an older shim than `+llama-stack-abi-version+` signals `llama-not-loaded`, a newer one warns. Overlay also stages `libllama` + `libggml*`.

| Overlay | Backends |
|---|---|
| `linux/amd64` | **CUDA + Vulkan** (`-DGGML_CUDA=ON -DGGML_VULKAN=ON`, archs `80;86;89;90a`) |
| `linux/arm64` | CPU |
| `darwin/arm64` | Metal + Accelerate BLAS. One dylib per library (`@rpath` / `@loader_path`); no `lib*.<SONAME>.dylib` twin. |
| `windows/amd64` | **CUDA + Vulkan** |

`arrange-native-artifacts` keys **os-arch only**, so the published linux/amd64 and windows/amd64 overlays **are** the GPU builds. CPU (or cuda-only / vulkan-only) on those pairs is local: `LLAMA_CPP_FLAVOR=cpu|cuda|vulkan` → `lib/<os>-<arch>-<flavor>/`.

llama.cpp is independent of `vllm-cpp`. Windows CUDA is a first-class overlay here.

User-mode CUDA (`libcudart` / `libcublas` / `libcublasLt`, or `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll`) is staged next to the engine with `$ORIGIN` / same-dir load. The NVIDIA **driver** (`libcuda` / `nvcuda.dll`) and the Vulkan **ICD** are never shipped — the host must provide them. No `LD_LIBRARY_PATH`.

```
scripts/build-llama.sh          # Unix; default linux/amd64 flavor=gpu
scripts/build-llama.ps1         # Windows; default flavor=gpu
# LLAMA_CPP_FLAVOR=cpu|cuda|vulkan|gpu
# LLAMA_CPP_SKIP_CMAKE=1        # restage + relink shim only
# or: LLAMA_CPP_NATIVE=/path/with/libllamastack.dylib
```

OCI: tag `v*` or `gh workflow run publish-oci.yml`. Packager takes the artifact dir; `.asd` `:cl-repo` overlays are the inventory.

Publish rebuilds an overlay only when its native inputs change: the llama.cpp commit and toolchain in `scripts/native-inputs.env`, the shim and ABI header, the build scripts. Each overlay carries `native-inputs.txt` (input hash + file digests); `scripts/native-inputs.sh hash <overlay>` prints the current hash. A Lisp-only release reuses the last published natives. `-f rebuild_natives=true` builds everything. To move to a newer llama.cpp, bump `LLAMA_CPP_REF` there.

The pin moves through a PR. `bump-llama-cpp.yml` runs every Monday: when the latest upstream release (vX.Y.Z) is newer than `LLAMA_CPP_REF`, it pushes the bump to the fixed branch `bot/llama-cpp-ref`, opens a PR (or updates the open one) and dispatches `test.yml` on the branch, since a PR opened with `GITHUB_TOKEN` starts no workflows. Those checks build the CPU natives for all three platforms at the new commit and run the tests, SmolLM2 chat template included. Green and pin-only: merge, bump the version, publish (every overlay rebuilds). Red: upstream changed something the shim uses; fix it on the branch, and the bot stops rewriting a branch that has commits from people. The bot never merges. By hand: `gh workflow run bump-llama-cpp.yml -R egao1980/llama-cpp [-f ref=<tag|sha>]`, or locally `scripts/llama-cpp-ref.sh resolve [REF]` then `scripts/llama-cpp-ref.sh set TAG SHA`. Opening the PR needs the repository setting "Allow GitHub Actions to create and approve pull requests"; without it the job pushes the branch, runs the tests, and fails with a link to open the PR by hand.

SBCL masks float traps around FFI — ggml/Metal/CUDA inexact/denormals otherwise become `FLOATING-POINT-OVERFLOW`.

```lisp
(asdf:load-system "llama-cpp")
(llama-cpp:llama-available-p)
(let ((e (llama-cpp:load-engine :model-path "/models/bge.gguf" :n-ctx 512)))
  (unwind-protect
       (llama-cpp:embed e "hello")
    (llama-cpp:free-engine e)))
```

`embed` is the GGUF path that matches LM Studio (llama.cpp archs: `bert`, `qwen3`, …). `load-engine`'s `:n-ctx` is the context and the logical batch (one `llama_decode` per prompt). A causal model decodes it in ubatches of 512, so the compute buffer stays small at large contexts; a non-causal one (an encoder, or a GGUF with `<arch>.attention.causal = false`, e.g. BERT embedders) takes the whole input in one ubatch (0.2.6, llama-cpp#41). `complete` is greedy / temperature sampling. Optional `:grammar` / `:grammar-root` (GBNF, ABI 2 `llama_stack_complete_ex`) goes first on the sampler chain. `parse-grammar` (ABI 4) compiles GBNF once via `llama_sampler_init_grammar`; pass the handle as `:parsed` — complete clones it. `:on-token` is called with each detok delta; a non-NIL return stops. Since 0.3.0 (ABI 7) `complete` steps the completion from Lisp (`llama_stack_stream_*`), so `:on-token` runs with no C frame below it: it may signal, `throw` or `return-from`, and the native completion is freed on the way out (llama-cpp#22). Pieces hold whole UTF-8 characters: a character cut by a token boundary waits for the next token, and ill-formed or cut-off bytes at the end become U+FFFD, in the pieces and in the returned text alike. The pieces always join to the text (llama-cpp#24). `n-gpu-layers` -1 = all (CUDA or Vulkan device, whichever ggml picks).

Grammar-constrained `complete` ends when the grammar is complete (llama.cpp only allows end-of-generation then), so the text is a sentence of the grammar unless `:max-tokens` cuts it short. The shim applies the grammar itself and drops the tokens it rules out before greedy / temp+dist picks, so the pick is always a token the grammar accepts. When the grammar rules out every token (a dead end) `complete` signals `llama-error` `:runtime` (`grammar dead end: ...`) instead of picking one anyway: llama.cpp would then throw, or `GGML_ABORT` the process when that token is end-of-generation. A grammar cannot name an end-of-generation token (`<|im_end|>`, `</s>`, `<[2]>`): llama.cpp masks those until the grammar is complete, so such a grammar always ends in that dead end; end the grammar where the text ends. `libllamastack` is C++ behind the C ABI: a C++ exception from llama.cpp becomes status `:runtime` and a `llama-error` that carries it (`C++ exception: …`), never an abort of the Lisp image; `llama_stack_guard_selftest` throws one on purpose so tests check the guard of the library they load.

llama.cpp and ggml log through the shim (ABI 6, llama-cpp#44), and nothing reaches stderr by default: a host's console or TUI stays clean. `(setf (log-level) :info)` (or `:debug`, `:warn`, `:error`, `:none`) turns it back on; so does `LLAMA_STACK_LOG=info` in the environment before the library loads. Whatever the level, a failed model load carries llama.cpp's own error lines in its `llama-error` message. `(setf (log-function) (lambda (level text) ...))` sends the messages that pass the level to a Lisp function instead of stderr (0.3.0, ABI 7 `llama_stack_log_set`, llama-cpp#46); it may run on llama.cpp's own threads and must return normally. `nil` restores stderr.

One message gets past the log level and `log-function` (llama-cpp#54): when GBNF text does not parse, llama.cpp's own parser writes `error parsing grammar: <reason>`, followed by the grammar text, straight to stderr. llama.cpp's public API has no switch for it and no way to check a grammar without it. `complete` / `parse-grammar` signal `llama-error` as usual, but the reason is only in that stderr text. A TUI host that takes grammars from users should expect it on its terminal. Grammars that parse but are refused later (no root rule, left recursion) go through the log like everything else.

`model-chat-template` returns the GGUF's raw Jinja chat template (`tokenizer.chat_template`; `:name "tool_use"` for a named one), or NIL when the model has none. It calls libllama's `llama_model_chat_template` on the model from the shim's `llama_stack_model` (ABI 5, llama-cpp#31); rendering the template is up to the caller (llama-cpp#16).

`model-bos-token` and `model-eos-token` return the text of the vocabulary's BOS / EOS token (what a chat template reads as `bos_token` / `eos_token`), or NIL when it has none; `model-adds-bos-p` / `model-adds-eos-p` say whether tokenizing a prompt adds them, so a caller that renders a template can drop the BOS it wrote, as llama.cpp does. Also plain libllama calls (`llama_vocab_bos`, `llama_token_to_piece`, `llama_vocab_get_add_bos`, ...), no shim change.

Free engines with `free-engine` (grammars with `free-grammar`). A finalizer frees an engine that becomes garbage, and `free-live-handles` frees whatever is still live, grammars first; it runs from `process-protocol:add-exit-hook` on SBCL, CCL, ECL, ABCL and Miser and before an image dump, so exiting with an engine in a global ends with the exit code, not a Metal `GGML_ASSERT` in C `atexit`. The live-handle table is guarded by a `concurrency-protocol` lock, so finalizers and explicit frees may race on any Lisp.

Tests with a model: `LLAMA_CPP_TEST_MODEL=/path/stories260K.gguf LLAMA_CPP_NATIVE=$PWD/lib/<os>-<arch> cl-repo test` (the grammar and exit tests run in a child SBCL; without the variable they skip). `LLAMA_CPP_TEST_CHAT_MODEL` adds the tests on a vocabulary whose token 0 is end-of-generation, e.g. SmolLM2-135M-Instruct-Q4_0.gguf (see `tests/grammar-eog-test.lisp`).

llm-protocol lives in [`llm-backend-llama-cpp`](https://github.com/egao1980/llm-backend-llama-cpp).

## License

Lisp / this repo: MIT. Overlay `libllama` / `libggml*`: MIT ([NOTICE](NOTICE)). Staged CUDA user-mode runtime: NVIDIA CUDA EULA.
