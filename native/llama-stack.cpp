// libllamastack: the stable C ABI (include/llama-stack.h) over ggml-org/llama.cpp.
//
// C++ so that no C++ exception from llama.cpp (the grammar sampler throws
// std::runtime_error, allocations throw std::bad_alloc) unwinds into the
// caller's frames: a C caller (SBCL through CFFI) has no unwinder for it, so
// it ends in std::terminate -> abort() -> SIGABRT. Every exported function
// runs its body through guard(), which turns an exception into a status code
// and llama_stack_last_error(). llama-cpp#17.
//
// Resources are owned by RAII holders, so an exception (or an early error
// return) frees what was allocated so far.

#include "llama-stack.h"

#include "llama.h"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct llama_stack_engine {
    llama_model *model;
    llama_context *ctx;
    int32_t n_ctx;
};

struct llama_stack_grammar {
    llama_sampler *smpl;
};

namespace {

constexpr size_t ERR_MAX = 1024;

// Per thread: a status and its message are read by the thread that made the call.
thread_local char g_last_error[ERR_MAX] = "";
bool g_backend_ready = false;

void set_error(const char *msg) {
    std::snprintf(g_last_error, ERR_MAX, "%s", msg ? msg : "unknown error");
}

void set_errorf(const char *fmt, int code) {
    std::snprintf(g_last_error, ERR_MAX, fmt, code);
}

// llama.cpp and ggml log through one callback (llama_log_set also sets
// ggml's). Without it every model load writes thousands of lines to stderr,
// i.e. into the host's console (llama-cpp#44). Messages at g_log_level or
// above go to stderr, or to the llama_stack_log_set callback;
// LLAMA_STACK_LOG_NONE (the default) drops them all.
// Error messages since the last clear are kept whatever the level, for
// llama_stack_load.
std::atomic<int32_t> g_log_level{LLAMA_STACK_LOG_NONE};
std::atomic<int32_t> g_log_prev{GGML_LOG_LEVEL_NONE};  // level CONT continues
std::mutex g_log_mutex;
char g_log_error[ERR_MAX] = "";  // guarded by g_log_mutex
// Where messages at g_log_level or above go: stderr while null (llama-cpp#46).
std::mutex g_log_sink_mutex;
llama_stack_log_cb g_log_sink = nullptr;  // guarded by g_log_sink_mutex
void *g_log_sink_user = nullptr;          // guarded by g_log_sink_mutex

void log_callback(ggml_log_level level, const char *text, void *) {
    if (!text) {
        return;
    }
    const bool cont = level == GGML_LOG_LEVEL_CONT;
    const int32_t lv = cont ? g_log_prev.load() : static_cast<int32_t>(level);
    if (!cont) {
        g_log_prev.store(lv);
    }
    if (lv == GGML_LOG_LEVEL_ERROR) {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        const size_t used = std::strlen(g_log_error);  // every error since the last clear
        std::snprintf(g_log_error + used, ERR_MAX - used, "%s", text);
    }
    if (lv >= g_log_level.load()) {
        llama_stack_log_cb cb;
        void *user;
        {
            std::lock_guard<std::mutex> lock(g_log_sink_mutex);
            cb = g_log_sink;
            user = g_log_sink_user;
        }
        if (cb) {
            cb(lv, text, user);
        } else {
            std::fputs(text, stderr);
        }
    }
}

int32_t log_level_from_env() {
    const char *v = std::getenv("LLAMA_STACK_LOG");
    if (!v) {
        return LLAMA_STACK_LOG_NONE;
    }
    static const struct {
        const char *name;
        int32_t level;
    } names[] = {{"debug", LLAMA_STACK_LOG_DEBUG}, {"info", LLAMA_STACK_LOG_INFO},
                 {"warn", LLAMA_STACK_LOG_WARN},   {"error", LLAMA_STACK_LOG_ERROR},
                 {"none", LLAMA_STACK_LOG_NONE}};
    for (const auto &n : names) {
        if (std::strcmp(v, n.name) == 0) {
            return n.level;
        }
    }
    return LLAMA_STACK_LOG_NONE;
}

// Installed when the library loads: before any backend or model logs.
struct log_installer {
    log_installer() noexcept {
        g_log_level.store(log_level_from_env());
        llama_log_set(log_callback, nullptr);
    }
} g_log_installer;

void clear_log_error() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_error[0] = '\0';
}

// MSG, then ": " and the errors logged since clear_log_error, one per
// "; " (llama.cpp says why there).
void set_error_with_log(const char *msg) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    char joined[ERR_MAX];
    size_t n = 0;
    bool sep = false;
    for (const char *p = g_log_error; *p && n + 3 < ERR_MAX; ++p) {
        if (*p == '\n') {
            sep = n > 0;
        } else {
            if (sep) {
                joined[n++] = ';';
                joined[n++] = ' ';
                sep = false;
            }
            joined[n++] = *p;
        }
    }
    joined[n] = '\0';
    if (n > 0) {
        std::snprintf(g_last_error, ERR_MAX, "%s: %s", msg, joined);
    } else {
        set_error(msg);
    }
}

// Run BODY; an escaping C++ exception becomes LLAMA_STACK_RUNTIME.
template <typename F>
llama_stack_status guard(F &&body) noexcept {
    try {
        return body();
    } catch (const std::bad_alloc &) {
        std::snprintf(g_last_error, ERR_MAX, "out of memory");
    } catch (const std::exception &e) {
        std::snprintf(g_last_error, ERR_MAX, "C++ exception: %s", e.what());
    } catch (...) {
        std::snprintf(g_last_error, ERR_MAX, "unknown C++ exception");
    }
    return LLAMA_STACK_RUNTIME;
}

// Same for functions with no status: the error is only recorded.
template <typename F>
void guard_void(F &&body) noexcept {
    (void)guard([&]() {
        body();
        return LLAMA_STACK_OK;
    });
}

struct sampler_deleter {
    void operator()(llama_sampler *s) const { llama_sampler_free(s); }
};
using sampler_ptr = std::unique_ptr<llama_sampler, sampler_deleter>;

// llama.cpp's batch API (llama-cpp#23): llama_batch_ext + llama_process.
// llama_batch_init / llama_decode / llama_encode are deprecated upstream.
struct batch_deleter {
    void operator()(llama_batch_ext *b) const { llama_batch_ext_free(b); }
};
using batch_ptr = std::unique_ptr<llama_batch_ext, batch_deleter>;

batch_ptr make_batch(llama_context *ctx) {
    batch_ptr b(llama_batch_ext_init(ctx));
    if (!b) {
        throw std::bad_alloc();
    }
    return b;
}

// Clear B, then add TOKENS[0, N) of sequence 0 at positions POS0, POS0 + 1,
// ...; OUTPUT(i) says whether entry i has an output (logits / embedding).
// False (and the error set) when llama.cpp refuses an entry.
template <typename Output>
bool fill_batch(llama_batch_ext *b, const llama_token *tokens, int32_t n, int32_t pos0,
                Output output) {
    llama_batch_ext_clear(b);
    for (int32_t i = 0; i < n; i++) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, tokens[i]);
        if (idx < 0) {
            set_errorf("llama_batch_ext_add_token failed (%d)", idx);
            return false;
        }
        const llama_pos pos = pos0 + i;
        if (!llama_batch_ext_set_pos(b, idx, &pos) ||
            !llama_batch_ext_set_output_logits(b, idx, output(i))) {
            set_error("llama_batch_ext_set_pos / set_output_logits failed");
            return false;
        }
    }
    return true;
}

// A malloc'd C string handed to the caller (freed by llama_stack_string_free).
struct c_string_deleter {
    void operator()(char *s) const { std::free(s); }
};
using c_string = std::unique_ptr<char, c_string_deleter>;

void ensure_backend() {
    if (!g_backend_ready) {
        llama_backend_init();
        g_backend_ready = true;
    }
}

// The physical batch of a causal decoder. llama.cpp's own default (llama-server -ub).
constexpr int32_t CAUSAL_UBATCH = 512;

// Whether the model's attention is non-causal: an encoder (T5), or a GGUF
// that says <arch>.attention.causal = false (BERT-family embedders). Such a
// graph must see the whole input in one ubatch.
bool needs_full_ubatch(const llama_model *model) {
    if (llama_model_has_encoder(model)) {
        return true;
    }
    char arch[128];
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) {
        return false;
    }
    char key[192];
    std::snprintf(key, sizeof(key), "%s.attention.causal", arch);
    char val[16];
    if (llama_model_meta_val_str(model, key, val, sizeof(val)) < 0) {
        return false;
    }
    return std::strcmp(val, "false") == 0 || std::strcmp(val, "0") == 0;
}

llama_context *make_ctx(llama_model *model, int32_t n_ctx, int32_t n_threads,
                        bool embeddings) {
    llama_context_params cparams = llama_context_default_params();
    if (n_ctx > 0) {
        cparams.n_ctx = (uint32_t)n_ctx;
        // One llama_process takes the whole prompt; llama.cpp splits it into
        // ubatches. Non-causal graphs require n_ubatch == n_batch. A causal
        // model keeps a small ubatch: the compute buffer grows with it (a
        // 4B model at n_ubatch 32768 asks Metal for tens of GB and fails to
        // load, at 8192 it takes 4.6 GB; llama-cpp#41).
        cparams.n_batch = (uint32_t)n_ctx;
        cparams.n_ubatch = needs_full_ubatch(model)
                               ? (uint32_t)n_ctx
                               : (uint32_t)(n_ctx < CAUSAL_UBATCH ? n_ctx : CAUSAL_UBATCH);
    }
    if (n_threads > 0) {
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
    }
    cparams.embeddings = embeddings;
    if (embeddings) {
        cparams.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
        cparams.attention_type = LLAMA_ATTENTION_TYPE_UNSPECIFIED;
    }
    return llama_init_from_model(model, cparams);
}

// Tokens of TEXT, or false when tokenization fails.
bool tokenize(const llama_vocab *vocab, const char *text, std::vector<llama_token> &out) {
    const int32_t len = (int32_t)std::strlen(text);
    int32_t n = llama_tokenize(vocab, text, len, nullptr, 0, true, true);
    if (n == INT32_MIN) {
        return false;
    }
    if (n < 0) {
        n = -n;
    }
    out.assign((size_t)n, 0);
    if (n == 0) {
        return true;
    }
    const int32_t got = llama_tokenize(vocab, text, len, out.data(), n, true, true);
    if (got < 0) {
        return false;
    }
    out.resize((size_t)got);
    return true;
}

// Text of TOKENS as a malloc'd string, or null when detokenization fails.
c_string detok(const llama_vocab *vocab, const std::vector<llama_token> &tokens) {
    const int32_t n = (int32_t)tokens.size();
    if (n <= 0) {
        c_string empty((char *)std::malloc(1));
        if (!empty) {
            throw std::bad_alloc();
        }
        empty.get()[0] = 0;
        return empty;
    }
    int32_t need = llama_detokenize(vocab, tokens.data(), n, nullptr, 0, false, false);
    if (need == INT32_MIN) {
        return nullptr;
    }
    if (need < 0) {
        need = -need;
    }
    c_string buf((char *)std::malloc((size_t)need + 1));
    if (!buf) {
        throw std::bad_alloc();
    }
    const int32_t got = llama_detokenize(vocab, tokens.data(), n, buf.get(), need, false, false);
    if (got < 0) {
        return nullptr;
    }
    buf.get()[got] = 0;
    return buf;
}

llama_stack_status embed_one(llama_stack_engine *engine, const char *text, float *dest,
                             int32_t dim) {
    const llama_vocab *vocab = llama_model_get_vocab(engine->model);
    std::vector<llama_token> tokens;
    if (!tokenize(vocab, text, tokens)) {
        set_error("tokenize failed");
        return LLAMA_STACK_RUNTIME;
    }
    const int32_t n = (int32_t)tokens.size();
    if (n == 0) {
        std::memset(dest, 0, (size_t)dim * sizeof(float));
        return LLAMA_STACK_OK;
    }
    if (n > engine->n_ctx) {
        set_error("prompt longer than n_ctx");
        return LLAMA_STACK_INVALID;
    }
    llama_memory_clear(llama_get_memory(engine->ctx), true);
    const enum llama_pooling_type pooling = llama_pooling_type(engine->ctx);
    batch_ptr b = make_batch(engine->ctx);
    if (!fill_batch(b.get(), tokens.data(), n, 0, [&](int32_t i) {
            return pooling == LLAMA_POOLING_TYPE_NONE ? i == n - 1 : true;
        })) {
        return LLAMA_STACK_RUNTIME;
    }
    const bool encoder_only =
        llama_model_has_encoder(engine->model) && !llama_model_has_decoder(engine->model);
    const int32_t rc = llama_process(
        engine->ctx, encoder_only ? LLAMA_PROCESS_TYPE_ENCODE : LLAMA_PROCESS_TYPE_DECODE,
        b.get());
    if (rc != 0) {
        set_errorf("llama_process failed (%d)", rc);
        return LLAMA_STACK_RUNTIME;
    }
    const float *emb = llama_get_embeddings_seq(engine->ctx, 0);
    if (!emb) {
        emb = llama_get_embeddings_ith(engine->ctx, -1);
    }
    if (!emb) {
        set_error("no embedding output (not a pooling/embedding graph?)");
        return LLAMA_STACK_RUNTIME;
    }
    std::memcpy(dest, emb, (size_t)dim * sizeof(float));
    // Match llama.cpp examples/embedding default: L2 (OpenAI / LM Studio).
    double ss = 0.0;
    for (int32_t i = 0; i < dim; i++) {
        ss += (double)dest[i] * (double)dest[i];
    }
    if (ss > 0.0) {
        const float inv = (float)(1.0 / std::sqrt(ss));
        for (int32_t i = 0; i < dim; i++) {
            dest[i] *= inv;
        }
    }
    return LLAMA_STACK_OK;
}

llama_stack_status load_impl(const char *model_path, const llama_stack_load_params *params,
                             llama_stack_engine **out) {
    if (!model_path || !model_path[0] || !out) {
        set_error("model path and out are required");
        return LLAMA_STACK_INVALID;
    }
    *out = nullptr;
    clear_log_error();
    ensure_backend();
    llama_stack_load_params defaults;
    std::memset(&defaults, 0, sizeof(defaults));
    defaults.n_ctx = 2048;
    defaults.n_gpu_layers = -1;
    if (!params) {
        params = &defaults;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = params->n_gpu_layers ? params->n_gpu_layers : -1;
    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        set_error_with_log("llama_model_load_from_file failed");
        return LLAMA_STACK_MODEL_LOAD;
    }
    struct model_holder {
        llama_model *m;
        ~model_holder() {
            if (m) {
                llama_model_free(m);
            }
        }
    } model_guard{model};
    const int32_t n_ctx = params->n_ctx > 0 ? params->n_ctx : 2048;
    llama_context *ctx = make_ctx(model, n_ctx, params->n_threads, true);
    if (!ctx) {
        set_error("llama_init_from_model failed");
        return LLAMA_STACK_MODEL_LOAD;
    }
    llama_stack_engine *engine = (llama_stack_engine *)std::calloc(1, sizeof(*engine));
    if (!engine) {
        llama_free(ctx);
        set_error("out of memory");
        return LLAMA_STACK_RUNTIME;
    }
    model_guard.m = nullptr;
    engine->model = model;
    engine->ctx = ctx;
    engine->n_ctx = n_ctx;
    *out = engine;
    return LLAMA_STACK_OK;
}

llama_stack_status embed_impl(llama_stack_engine *engine, const char **texts, int32_t n_texts,
                              llama_stack_embedding_result *out) {
    if (!engine || !engine->ctx || !texts || n_texts <= 0 || !out) {
        set_error("embed requires engine, texts, and out");
        return LLAMA_STACK_INVALID;
    }
    std::memset(out, 0, sizeof(*out));
    llama_set_embeddings(engine->ctx, true);
    int32_t dim = llama_model_n_embd_out(engine->model);
    if (dim <= 0) {
        dim = llama_model_n_embd(engine->model);
    }
    if (dim <= 0) {
        set_error("model n_embd is 0");
        return LLAMA_STACK_RUNTIME;
    }
    std::unique_ptr<float, void (*)(void *)> values(
        (float *)std::calloc((size_t)n_texts * (size_t)dim, sizeof(float)), std::free);
    if (!values) {
        set_error("out of memory");
        return LLAMA_STACK_RUNTIME;
    }
    const llama_vocab *vocab = llama_model_get_vocab(engine->model);
    int32_t tokens = 0;
    std::vector<llama_token> tmp;
    for (int32_t i = 0; i < n_texts; i++) {
        const char *text = texts[i] ? texts[i] : "";
        if (tokenize(vocab, text, tmp)) {
            tokens += (int32_t)tmp.size();
        }
        const llama_stack_status st =
            embed_one(engine, text, values.get() + ((size_t)i * (size_t)dim), dim);
        if (st != LLAMA_STACK_OK) {
            return st;
        }
    }
    out->values = values.release();
    out->n_embeddings = n_texts;
    out->dim = dim;
    out->prompt_tokens = tokens;
    return LLAMA_STACK_OK;
}

// LLAMA_STACK_RUNTIME's message for a grammar dead end after GEN.
void dead_end_error(const llama_vocab *vocab, const std::vector<llama_token> &gen) {
    c_string so_far = detok(vocab, gen);
    const char *text = so_far ? so_far.get() : "";
    // At most 200 bytes of it, cut at a UTF-8 character boundary.
    size_t n = std::strlen(text);
    if (n > 200) {
        n = 200;
        while (n > 0 && (((unsigned char)text[n]) & 0xC0) == 0x80) {
            n--;
        }
    }
    std::snprintf(g_last_error, ERR_MAX,
                  "grammar dead end: the grammar allows no token after %d generated token(s)"
                  " \"%.*s%s\". llama.cpp masks end-of-generation tokens until the grammar is"
                  " complete, so a grammar that names one (<|im_end|>, </s>) cannot finish;"
                  " end the grammar where the text ends",
                  (int)gen.size(), (int)n, text, n < std::strlen(text) ? "..." : "");
}

enum class sample_result { sampled, dead_end, failed };

// The next token from the logits of the last decode. GRMR (or null) goes
// first, CHAIN (greedy, or temp + dist) picks among what it leaves. Unlike
// llama_sampler_sample this accepts nothing, and it notices a grammar dead
// end: the grammar rules out every token. llama_sampler_sample would pick one
// anyway (greedy keeps candidate 0) and accepting it fails in llama.cpp,
// with std::runtime_error, or with GGML_ABORT (abort(), which no guard
// catches) when that token is end-of-generation. llama-cpp#17.
sample_result sample_next(llama_sampler *grmr, llama_sampler *chain, llama_context *ctx,
                               int32_t n_vocab, std::vector<llama_token_data> &cur,
                               llama_token *out) {
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        set_error("no logits for the last token");
        return sample_result::failed;
    }
    cur.resize((size_t)n_vocab);
    for (llama_token t = 0; t < n_vocab; t++) {
        cur[(size_t)t] = llama_token_data{t, logits[t], 0.0f};
    }
    llama_token_data_array cur_p = {cur.data(), cur.size(), -1, false};
    if (grmr) {
        // The grammar marks the tokens it rules out with -inf (end-of-generation
        // tokens too, until the grammar is complete). Only the rest go on to
        // the chain, so whatever it picks is a token the grammar accepts.
        llama_sampler_apply(grmr, &cur_p);
        size_t kept = 0;
        for (size_t i = 0; i < cur_p.size; i++) {
            if (cur_p.data[i].logit > -INFINITY) {  // false for -inf and NaN
                cur_p.data[kept++] = cur_p.data[i];
            }
        }
        if (kept == 0) {
            return sample_result::dead_end;
        }
        cur_p.size = kept;
    }
    llama_sampler_apply(chain, &cur_p);
    if (cur_p.selected < 0 || cur_p.selected >= (int64_t)cur_p.size) {
        set_error("the sampler selected no token");
        return sample_result::failed;
    }
    *out = cur_p.data[cur_p.selected].id;
    return sample_result::sampled;
}

// UTF-8 of the generated text (llama-cpp#24). Tokens are byte pieces: one
// character can span several tokens (byte-fallback SPM, byte-level BPE), and
// a model can emit bytes that are not UTF-8 at all. Appends S[FROM, N) to OUT
// as valid UTF-8: each ill-formed sequence becomes one U+FFFD per maximal
// subpart (as llama-server, WHATWG and Python's errors="replace"). An
// incomplete sequence at the end stops the scan, unless FINAL: then it is one
// U+FFFD too. → the index of S where the scan stopped.
size_t utf8_append(const char *s, size_t from, size_t n, bool final, std::string &out) {
    static const char REPLACEMENT[] = "\xEF\xBF\xBD";
    size_t i = from;
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        size_t len;
        unsigned char lo = 0x80, hi = 0xBF;  // range of the second byte
        if (c < 0x80) {
            out.push_back((char)c);
            i++;
            continue;
        } else if (c >= 0xC2 && c <= 0xDF) {
            len = 2;
        } else if (c >= 0xE0 && c <= 0xEF) {
            len = 3;
            if (c == 0xE0) {
                lo = 0xA0;
            } else if (c == 0xED) {
                hi = 0x9F;
            }
        } else if (c >= 0xF0 && c <= 0xF4) {
            len = 4;
            if (c == 0xF0) {
                lo = 0x90;
            } else if (c == 0xF4) {
                hi = 0x8F;
            }
        } else {
            out.append(REPLACEMENT);
            i++;
            continue;
        }
        size_t k = 1;
        for (; k < len && i + k < n; k++) {
            const unsigned char b = (unsigned char)s[i + k];
            if (k == 1 ? (b < lo || b > hi) : (b < 0x80 || b > 0xBF)) {
                break;
            }
        }
        if (k == len) {
            out.append(s + i, len);
            i += len;
        } else if (i + k == n) {  // a valid start, cut off by the end
            if (!final) {
                return i;
            }
            out.append(REPLACEMENT);
            return n;
        } else {
            out.append(REPLACEMENT);
            i += k;
        }
    }
    return n;
}

// One completion, a token at a time (llama-cpp#22): llama_stack_stream_* and
// the complete functions. Owns its samplers and batch, so stream_free (or
// the destructor on an error) releases them whatever the caller did between
// steps.
struct stream_state {
    llama_stack_engine *engine = nullptr;
    const llama_vocab *vocab = nullptr;
    sampler_ptr grmr;
    sampler_ptr smpl;
    batch_ptr b;
    std::vector<llama_token_data> cur;
    std::vector<llama_token> gen;
    int32_t n_prompt = 0;
    int32_t pos = 0;
    int32_t max_tokens = 0;
    int32_t n_vocab = 0;
    bool done = false;     // generation ended by itself (end-of-generation, a limit)
    std::string text;      // valid UTF-8 of detok(gen)[0, raw_used)
    size_t raw_used = 0;
    size_t emitted = 0;    // bytes of TEXT handed out as pieces
    std::string piece;
};

llama_stack_status stream_begin(llama_stack_engine *engine, const char *prompt,
                                const llama_stack_complete_params *params,
                                std::unique_ptr<stream_state> &out) {
    if (!engine || !engine->ctx || !prompt) {
        set_error("complete requires engine and prompt");
        return LLAMA_STACK_INVALID;
    }
    llama_stack_complete_params defaults;
    std::memset(&defaults, 0, sizeof(defaults));
    defaults.max_tokens = 32;
    if (!params) {
        params = &defaults;
    }
    const float temperature = params->temperature;
    const char *grammar = (params->grammar && params->grammar[0]) ? params->grammar : nullptr;
    const char *grammar_root =
        (params->grammar_root && params->grammar_root[0]) ? params->grammar_root : "root";
    const llama_stack_grammar *parsed = params->parsed;
    std::unique_ptr<stream_state> st(new stream_state());
    st->engine = engine;
    st->max_tokens = params->max_tokens > 0 ? params->max_tokens : 32;
    llama_set_embeddings(engine->ctx, false);
    st->vocab = llama_model_get_vocab(engine->model);
    std::vector<llama_token> prompt_toks;
    if (!tokenize(st->vocab, prompt, prompt_toks)) {
        set_error("tokenize failed");
        return LLAMA_STACK_RUNTIME;
    }
    st->n_prompt = (int32_t)prompt_toks.size();
    if (st->n_prompt == 0) {
        set_error("empty prompt");
        return LLAMA_STACK_INVALID;
    }
    if (st->n_prompt >= engine->n_ctx) {
        set_error("prompt longer than n_ctx");
        return LLAMA_STACK_INVALID;
    }
    // The grammar is its own sampler, applied before the chain (sample_next).
    // Parse it before decoding: a bad grammar costs no decode.
    if (parsed && parsed->smpl) {
        st->grmr.reset(llama_sampler_clone(parsed->smpl));
        if (!st->grmr) {
            set_error("grammar clone failed");
            return LLAMA_STACK_RUNTIME;
        }
    } else if (grammar) {
        st->grmr.reset(llama_sampler_init_grammar(st->vocab, grammar, grammar_root));
        if (!st->grmr) {
            set_error("grammar parse failed");
            return LLAMA_STACK_INVALID;
        }
    }
    st->smpl.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!st->smpl) {
        set_error("sampler chain init failed");
        return LLAMA_STACK_RUNTIME;
    }
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(st->smpl.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(st->smpl.get(), llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(st->smpl.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    llama_memory_clear(llama_get_memory(engine->ctx), true);
    st->b = make_batch(engine->ctx);
    const int32_t n_prompt = st->n_prompt;
    if (!fill_batch(st->b.get(), prompt_toks.data(), n_prompt, 0,
                    [&](int32_t i) { return i == n_prompt - 1; })) {
        return LLAMA_STACK_RUNTIME;
    }
    const int32_t rc = llama_process(engine->ctx, LLAMA_PROCESS_TYPE_DECODE, st->b.get());
    if (rc != 0) {
        set_errorf("llama_process failed (%d)", rc);
        return LLAMA_STACK_RUNTIME;
    }
    st->n_vocab = llama_vocab_n_tokens(st->vocab);
    st->gen.reserve((size_t)st->max_tokens);
    st->pos = st->n_prompt;
    out = std::move(st);
    return LLAMA_STACK_OK;
}

// Adds the complete characters of detok(gen) since the last call to
// st.text (all of them, an incomplete tail as U+FFFD, once st.done).
llama_stack_status stream_sync_text(stream_state &st) {
    c_string now = detok(st.vocab, st.gen);
    if (!now) {
        set_error("detokenize failed");
        return LLAMA_STACK_RUNTIME;
    }
    const size_t n = std::strlen(now.get());
    if (st.raw_used <= n) {
        st.raw_used = utf8_append(now.get(), st.raw_used, n, st.done, st.text);
    }
    return LLAMA_STACK_OK;
}

// One token. With WANT_PIECE, st.piece is the text it adds: whole UTF-8
// characters only, so it may be empty; once st.done, also the rest.
llama_stack_status stream_step(stream_state &st, bool want_piece) {
    st.piece.clear();
    if (!st.done) {
        if ((int32_t)st.gen.size() >= st.max_tokens || st.pos >= st.engine->n_ctx) {
            st.done = true;
        } else {
            llama_token id = LLAMA_TOKEN_NULL;
            switch (sample_next(st.grmr.get(), st.smpl.get(), st.engine->ctx, st.n_vocab, st.cur,
                                &id)) {
            case sample_result::sampled:
                break;
            case sample_result::dead_end:
                dead_end_error(st.vocab, st.gen);
                return LLAMA_STACK_RUNTIME;
            case sample_result::failed:
                return LLAMA_STACK_RUNTIME;
            }
            // The grammar allows end-of-generation only once it is complete, so a
            // grammar-constrained completion stops here with a full sentence.
            // Accept once, on each sampler: the grammar advances by the piece.
            if (llama_vocab_is_eog(st.vocab, id)) {
                st.done = true;
            } else {
                if (st.grmr) {
                    llama_sampler_accept(st.grmr.get(), id);
                }
                llama_sampler_accept(st.smpl.get(), id);
                st.gen.push_back(id);
                if ((int32_t)st.gen.size() >= st.max_tokens || st.pos >= st.engine->n_ctx - 1) {
                    st.done = true;  // no decode for a token nothing will follow
                } else {
                    if (!fill_batch(st.b.get(), &id, 1, st.pos++, [](int32_t) { return true; })) {
                        return LLAMA_STACK_RUNTIME;
                    }
                    if (llama_process(st.engine->ctx, LLAMA_PROCESS_TYPE_DECODE, st.b.get()) != 0) {
                        st.done = true;
                    }
                }
            }
        }
    } else if (!want_piece) {
        return LLAMA_STACK_OK;
    }
    if (want_piece) {
        const llama_stack_status s = stream_sync_text(st);
        if (s != LLAMA_STACK_OK) {
            return s;
        }
        st.piece.assign(st.text, st.emitted, std::string::npos);
        st.emitted = st.text.size();
    }
    return LLAMA_STACK_OK;
}

// The text so far as a malloc'd string, and the token counts. A stream that
// ended by itself gives all of it; one stopped early gives what its pieces
// gave (an incomplete character at the end is left out).
llama_stack_status stream_finish(stream_state &st, char **out_text, int32_t *prompt_tokens,
                                 int32_t *completion_tokens) {
    const llama_stack_status s = stream_sync_text(st);
    if (s != LLAMA_STACK_OK) {
        return s;
    }
    char *copy = (char *)std::malloc(st.text.size() + 1);
    if (!copy) {
        throw std::bad_alloc();
    }
    std::memcpy(copy, st.text.data(), st.text.size());
    copy[st.text.size()] = 0;
    *out_text = copy;
    if (prompt_tokens) {
        *prompt_tokens = st.n_prompt;
    }
    if (completion_tokens) {
        *completion_tokens = (int32_t)st.gen.size();
    }
    return LLAMA_STACK_OK;
}

llama_stack_status complete_impl(llama_stack_engine *engine, const char *prompt,
                                 const llama_stack_complete_params *params,
                                 llama_stack_token_cb on_token, void *user, char **out_text,
                                 int32_t *prompt_tokens, int32_t *completion_tokens) {
    if (!engine || !engine->ctx || !prompt || !out_text) {
        set_error("complete requires engine, prompt, and out_text");
        return LLAMA_STACK_INVALID;
    }
    *out_text = nullptr;
    if (prompt_tokens) {
        *prompt_tokens = 0;
    }
    if (completion_tokens) {
        *completion_tokens = 0;
    }
    std::unique_ptr<stream_state> st;
    llama_stack_status s = stream_begin(engine, prompt, params, st);
    if (s != LLAMA_STACK_OK) {
        return s;
    }
    while (!st->done) {
        s = stream_step(*st, on_token != nullptr);
        if (s != LLAMA_STACK_OK) {
            return s;
        }
        if (on_token && !st->piece.empty() && on_token(st->piece.c_str(), user)) {
            break;
        }
    }
    return stream_finish(*st, out_text, prompt_tokens, completion_tokens);
}

llama_stack_status grammar_parse_impl(llama_stack_engine *engine, const char *grammar,
                                      const char *grammar_root, llama_stack_grammar **out) {
    if (!engine || !engine->model || !grammar || !grammar[0] || !out) {
        set_error("grammar parse requires engine, grammar, and out");
        return LLAMA_STACK_INVALID;
    }
    *out = nullptr;
    const char *root = (grammar_root && grammar_root[0]) ? grammar_root : "root";
    const llama_vocab *vocab = llama_model_get_vocab(engine->model);
    sampler_ptr smpl(llama_sampler_init_grammar(vocab, grammar, root));
    if (!smpl) {
        set_error("grammar parse failed");
        return LLAMA_STACK_INVALID;
    }
    llama_stack_grammar *g = (llama_stack_grammar *)std::calloc(1, sizeof(*g));
    if (!g) {
        set_error("out of memory");
        return LLAMA_STACK_RUNTIME;
    }
    g->smpl = smpl.release();
    *out = g;
    return LLAMA_STACK_OK;
}

}  // namespace

extern "C" {

int32_t llama_stack_abi_version(void) {
    return LLAMA_STACK_ABI_VERSION;
}

const char *llama_stack_version(void) {
    const char *v = "unknown";
    guard_void([&]() {
        const char *got = llama_version();
        if (got) {
            v = got;
        }
    });
    return v;
}

const char *llama_stack_last_error(void) {
    return g_last_error;
}

int32_t llama_stack_log_level(int32_t level) {
    if (level < LLAMA_STACK_LOG_DEBUG || level > LLAMA_STACK_LOG_NONE) {
        return g_log_level.load();
    }
    return g_log_level.exchange(level);
}

void llama_stack_log_set(llama_stack_log_cb cb, void *user) {
    std::lock_guard<std::mutex> lock(g_log_sink_mutex);
    g_log_sink = cb;
    g_log_sink_user = user;
}

llama_stack_status llama_stack_load(const char *model_path, const llama_stack_load_params *params,
                                    llama_stack_engine **out) {
    return guard([&]() { return load_impl(model_path, params, out); });
}

void llama_stack_free(llama_stack_engine *engine) {
    if (!engine) {
        return;
    }
    guard_void([&]() {
        if (engine->ctx) {
            llama_free(engine->ctx);
            engine->ctx = nullptr;
        }
        if (engine->model) {
            llama_model_free(engine->model);
            engine->model = nullptr;
        }
    });
    std::free(engine);
}

const llama_model *llama_stack_model(const llama_stack_engine *engine) {
    return engine ? engine->model : nullptr;
}

llama_stack_status llama_stack_embed(llama_stack_engine *engine, const char **texts,
                                     int32_t n_texts, llama_stack_embedding_result *out) {
    return guard([&]() { return embed_impl(engine, texts, n_texts, out); });
}

void llama_stack_embedding_result_free(llama_stack_embedding_result *out) {
    if (!out) {
        return;
    }
    std::free(out->values);
    out->values = nullptr;
    out->n_embeddings = 0;
    out->dim = 0;
    out->prompt_tokens = 0;
}

llama_stack_status llama_stack_complete(llama_stack_engine *engine, const char *prompt,
                                        int32_t max_tokens, float temperature, char **out_text,
                                        int32_t *prompt_tokens, int32_t *completion_tokens) {
    llama_stack_complete_params params;
    std::memset(&params, 0, sizeof(params));
    params.max_tokens = max_tokens;
    params.temperature = temperature;
    return guard([&]() {
        return complete_impl(engine, prompt, &params, nullptr, nullptr, out_text, prompt_tokens,
                             completion_tokens);
    });
}

llama_stack_status llama_stack_complete_ex(llama_stack_engine *engine, const char *prompt,
                                           const llama_stack_complete_params *params,
                                           char **out_text, int32_t *prompt_tokens,
                                           int32_t *completion_tokens) {
    return guard([&]() {
        return complete_impl(engine, prompt, params, nullptr, nullptr, out_text, prompt_tokens,
                             completion_tokens);
    });
}

llama_stack_status llama_stack_complete_stream(llama_stack_engine *engine, const char *prompt,
                                               const llama_stack_complete_params *params,
                                               llama_stack_token_cb on_token, void *user,
                                               char **out_text, int32_t *prompt_tokens,
                                               int32_t *completion_tokens) {
    return guard([&]() {
        return complete_impl(engine, prompt, params, on_token, user, out_text, prompt_tokens,
                             completion_tokens);
    });
}

llama_stack_status llama_stack_stream_begin(llama_stack_engine *engine, const char *prompt,
                                            const llama_stack_complete_params *params,
                                            llama_stack_stream **out) {
    if (!out) {
        set_error("stream_begin requires out");
        return LLAMA_STACK_INVALID;
    }
    *out = nullptr;
    return guard([&]() {
        std::unique_ptr<stream_state> st;
        const llama_stack_status s = stream_begin(engine, prompt, params, st);
        if (s == LLAMA_STACK_OK) {
            *out = reinterpret_cast<llama_stack_stream *>(st.release());
        }
        return s;
    });
}

llama_stack_status llama_stack_stream_next(llama_stack_stream *stream, const char **piece,
                                           int32_t *done) {
    if (!stream || !piece || !done) {
        set_error("stream_next requires stream, piece, and done");
        return LLAMA_STACK_INVALID;
    }
    stream_state &st = *reinterpret_cast<stream_state *>(stream);
    *piece = "";
    *done = 0;
    return guard([&]() {
        const llama_stack_status s = stream_step(st, true);
        if (s == LLAMA_STACK_OK) {
            *piece = st.piece.c_str();
            *done = st.done ? 1 : 0;
        }
        return s;
    });
}

llama_stack_status llama_stack_stream_finish(llama_stack_stream *stream, char **out_text,
                                             int32_t *prompt_tokens,
                                             int32_t *completion_tokens) {
    if (!stream || !out_text) {
        set_error("stream_finish requires stream and out_text");
        return LLAMA_STACK_INVALID;
    }
    *out_text = nullptr;
    return guard([&]() {
        return stream_finish(*reinterpret_cast<stream_state *>(stream), out_text, prompt_tokens,
                             completion_tokens);
    });
}

void llama_stack_stream_free(llama_stack_stream *stream) {
    guard_void([&]() { delete reinterpret_cast<stream_state *>(stream); });
}

void llama_stack_string_free(char *s) {
    std::free(s);
}

llama_stack_status llama_stack_guard_selftest(int32_t kind) {
    struct not_a_std_exception {
        int code;
    };
    return guard([&]() {
        switch (kind) {
        case 1:
            throw std::runtime_error("guard selftest");
        case 2:
            throw std::bad_alloc();
        case 3:
            throw not_a_std_exception{3};
        default:
            set_error("");
            return LLAMA_STACK_OK;
        }
    });
}

llama_stack_status llama_stack_grammar_parse(llama_stack_engine *engine, const char *grammar,
                                             const char *grammar_root,
                                             llama_stack_grammar **out) {
    return guard([&]() { return grammar_parse_impl(engine, grammar, grammar_root, out); });
}

void llama_stack_grammar_free(llama_stack_grammar *grammar) {
    if (!grammar) {
        return;
    }
    guard_void([&]() {
        if (grammar->smpl) {
            llama_sampler_free(grammar->smpl);
            grammar->smpl = nullptr;
        }
    });
    std::free(grammar);
}

}  // extern "C"
