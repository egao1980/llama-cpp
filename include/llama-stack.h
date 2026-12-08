/* Stable C ABI for the llama-cpp Lisp binding.
 * Implementation lives in native/llama-stack.cpp against ggml-org/llama.cpp.
 * No C++ exception crosses this ABI: each function returns a status instead.
 * Do not bind llama.h structs from Lisp — they churn. */
#ifndef LLAMA_STACK_H
#define LLAMA_STACK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LLAMA_STACK_API
#if defined(_WIN32)
#ifdef LLAMA_STACK_BUILD
#define LLAMA_STACK_API __declspec(dllexport)
#else
#define LLAMA_STACK_API __declspec(dllimport)
#endif
#else
#define LLAMA_STACK_API __attribute__((visibility("default")))
#endif
#endif

#define LLAMA_STACK_ABI_VERSION 7

typedef enum llama_stack_status {
    LLAMA_STACK_OK = 0,
    LLAMA_STACK_INVALID = 1,
    LLAMA_STACK_MODEL_LOAD = 2,
    LLAMA_STACK_RUNTIME = 3
} llama_stack_status;

typedef struct llama_stack_engine llama_stack_engine;
struct llama_model; /* llama.h; opaque here */
typedef struct llama_stack_grammar llama_stack_grammar;
typedef struct llama_stack_stream llama_stack_stream;

typedef struct llama_stack_load_params {
    int32_t n_ctx;
    int32_t n_gpu_layers; /* -1 = all */
    int32_t n_threads;    /* 0 = default */
} llama_stack_load_params;

typedef struct llama_stack_embedding_result {
    float *values;
    int32_t n_embeddings;
    int32_t dim;
    int32_t prompt_tokens;
} llama_stack_embedding_result;

LLAMA_STACK_API int32_t llama_stack_abi_version(void);
LLAMA_STACK_API const char *llama_stack_version(void);
LLAMA_STACK_API const char *llama_stack_last_error(void);

LLAMA_STACK_API llama_stack_status llama_stack_load(const char *model_path,
                                                    const llama_stack_load_params *params,
                                                    llama_stack_engine **out);
LLAMA_STACK_API void llama_stack_free(llama_stack_engine *engine);

/* ABI 5 (llama-cpp#31): ENGINE's llama_model, for libllama's model / vocab
 * queries (llama_model_chat_template, llama_model_get_vocab, ...). Owned by
 * ENGINE: valid until llama_stack_free. NULL for a NULL engine. */
LLAMA_STACK_API const struct llama_model *llama_stack_model(const llama_stack_engine *engine);

LLAMA_STACK_API llama_stack_status llama_stack_embed(llama_stack_engine *engine,
                                                     const char **texts,
                                                     int32_t n_texts,
                                                     llama_stack_embedding_result *out);
LLAMA_STACK_API void llama_stack_embedding_result_free(llama_stack_embedding_result *out);

typedef struct llama_stack_complete_params {
    int32_t max_tokens;
    float temperature;
    const char *grammar;      /* GBNF; NULL / empty = unconstrained */
    const char *grammar_root; /* NULL / empty = "root" */
    const llama_stack_grammar *parsed; /* ABI 4; wins over grammar string */
} llama_stack_complete_params;

/* Compile GBNF via llama_sampler_init_grammar. Engine must outlive the handle.
 * complete clones the sampler so one parse can be reused. */
LLAMA_STACK_API llama_stack_status llama_stack_grammar_parse(
    llama_stack_engine *engine,
    const char *grammar,
    const char *grammar_root,
    llama_stack_grammar **out);
LLAMA_STACK_API void llama_stack_grammar_free(llama_stack_grammar *grammar);

LLAMA_STACK_API llama_stack_status llama_stack_complete(llama_stack_engine *engine,
                                                        const char *prompt,
                                                        int32_t max_tokens,
                                                        float temperature,
                                                        char **out_text,
                                                        int32_t *prompt_tokens,
                                                        int32_t *completion_tokens);
LLAMA_STACK_API llama_stack_status llama_stack_complete_ex(llama_stack_engine *engine,
                                                           const char *prompt,
                                                           const llama_stack_complete_params *params,
                                                           char **out_text,
                                                           int32_t *prompt_tokens,
                                                           int32_t *completion_tokens);
/* on_token: each detok delta. Return 0 = continue, non-zero = stop (still OK).
 * NULL callback = same as complete_ex. A delta holds whole UTF-8 characters
 * only: one cut by a token boundary waits for the next token (ABI 7,
 * llama-cpp#24). Ill-formed bytes become U+FFFD, and so does a character
 * still incomplete when generation ends. The deltas join to out_text; when
 * on_token stops, out_text drops the incomplete tail it never saw.
 * The callback must return: a non-local exit through it skips the C++
 * frames (llama-cpp#22). From Lisp use llama_stack_stream_* instead. */
typedef int32_t (*llama_stack_token_cb)(const char *piece, void *user);
LLAMA_STACK_API llama_stack_status llama_stack_complete_stream(
    llama_stack_engine *engine,
    const char *prompt,
    const llama_stack_complete_params *params,
    llama_stack_token_cb on_token,
    void *user,
    char **out_text,
    int32_t *prompt_tokens,
    int32_t *completion_tokens);
LLAMA_STACK_API void llama_stack_string_free(char *s);

/* ABI 7 (llama-cpp#22): the same completion one token at a time, so the
 * caller runs its own code between tokens with no C frame below it.
 * begin tokenizes and decodes PROMPT. Each next samples one token and sets
 * *PIECE to the text it adds (same UTF-8 rules as on_token; "" while a
 * character is incomplete), owned by STREAM and valid until the next call;
 * *DONE = 1 once generation has ended (end-of-generation, max_tokens, n_ctx),
 * and then *PIECE holds the rest. next after done gives "" and 1.
 * finish gives the text so far (malloc'd, llama_stack_string_free) and the
 * token counts; it may be called before done (stop early). free releases
 * everything, at any point. A stream uses its engine's context: one stream
 * per engine at a time, and no other call on that engine until free. */
LLAMA_STACK_API llama_stack_status llama_stack_stream_begin(
    llama_stack_engine *engine,
    const char *prompt,
    const llama_stack_complete_params *params,
    llama_stack_stream **out);
LLAMA_STACK_API llama_stack_status llama_stack_stream_next(llama_stack_stream *stream,
                                                           const char **piece,
                                                           int32_t *done);
LLAMA_STACK_API llama_stack_status llama_stack_stream_finish(llama_stack_stream *stream,
                                                             char **out_text,
                                                             int32_t *prompt_tokens,
                                                             int32_t *completion_tokens);
LLAMA_STACK_API void llama_stack_stream_free(llama_stack_stream *stream);

/* Diagnostics: throw a C++ exception inside the ABI guard. KIND 1 =
 * std::runtime_error, 2 = std::bad_alloc, 3 = a non-std exception, anything
 * else throws nothing (LLAMA_STACK_OK). An exception becomes
 * LLAMA_STACK_RUNTIME and llama_stack_last_error(), as in every export; tests
 * use this to check the guard of the library they load (llama-cpp#17). */
LLAMA_STACK_API llama_stack_status llama_stack_guard_selftest(int32_t kind);

/* ABI 6 (llama-cpp#44): llama.cpp / ggml log output. Messages at LEVEL
 * or above are written to stderr, the rest are dropped. The default is
 * LLAMA_STACK_LOG_NONE (nothing), or LLAMA_STACK_LOG=debug|info|warn|error
 * from the environment when the library loads. A LEVEL outside DEBUG..NONE
 * only reads. Returns the previous level. Whatever the level, a failed
 * llama_stack_load appends the errors llama.cpp logged during it to
 * llama_stack_last_error(). */
#define LLAMA_STACK_LOG_DEBUG 1
#define LLAMA_STACK_LOG_INFO 2
#define LLAMA_STACK_LOG_WARN 3
#define LLAMA_STACK_LOG_ERROR 4
#define LLAMA_STACK_LOG_NONE 5
LLAMA_STACK_API int32_t llama_stack_log_level(int32_t level);

/* ABI 7 (llama-cpp#46): messages at the log level or above go to CB
 * instead of stderr. LEVEL is LLAMA_STACK_LOG_DEBUG..ERROR (a continued
 * message keeps the level it started with), TEXT one message or a piece of
 * one, often ending in a newline, valid during the call. CB may run on any
 * thread that logs, and must return. NULL = stderr again. */
typedef void (*llama_stack_log_cb)(int32_t level, const char *text, void *user);
LLAMA_STACK_API void llama_stack_log_set(llama_stack_log_cb cb, void *user);

#ifdef __cplusplus
}
#endif

#endif
