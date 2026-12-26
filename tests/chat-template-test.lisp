(in-package #:llama-cpp/tests)

;;; llama-cpp#16: MODEL-CHAT-TEMPLATE reads the GGUF's raw Jinja template
;;; through libllama's llama_model_chat_template, on the model from the
;;; shim's llama_stack_model (ABI 5, llama-cpp#31).

(deftest model-chat-template-symbol-exported
  (ok (llama-cpp:llama-available-p))
  (let ((p (cffi:foreign-symbol-pointer "llama_model_chat_template")))
    (ok (and p (not (cffi:null-pointer-p p)))
        "libllama exports llama_model_chat_template")))

(deftest model-chat-template-rejects-non-engine
  (ok (signals (llama-cpp:model-chat-template "not-an-engine")
               'llama-cpp:llama-error)))

(deffixture spm-engine ()
  "An engine on LLAMA_CPP_TEST_MODEL (stories260K), freed afterwards."
  (let ((engine (llama-cpp:load-engine :model-path (model-path) :n-ctx 256)))
    (yield engine)
    (llama-cpp:free-engine engine)))

(deffixture chat-engine ()
  "An engine on LLAMA_CPP_TEST_CHAT_MODEL (SmolLM2-135M-Instruct), freed afterwards."
  (let ((engine (llama-cpp:load-engine :model-path (chat-model-path) :n-ctx 256)))
    (yield engine)
    (llama-cpp:free-engine engine)))

;;; stories260K (LLAMA_CPP_TEST_MODEL, CI) has no tokenizer.chat_template.
(deftest model-chat-template-absent
  (if (not (model-path))
      (skip "LLAMA_CPP_TEST_MODEL not set")
      (with-fixture (engine spm-engine)
        (ok (null (llama-cpp:model-chat-template engine)))
        (ok (null (llama-cpp:model-chat-template engine :name "tool_use")))
        (llama-cpp:free-engine engine)
        (ok (signals (llama-cpp:model-chat-template engine)
                     'llama-cpp:llama-error)
            "freed engine"))))

;;; SmolLM2-135M-Instruct (LLAMA_CPP_TEST_CHAT_MODEL): its ChatML template,
;;; as in HuggingFaceTB/SmolLM2-135M-Instruct tokenizer_config.json.
(deftest model-chat-template-present
  (if (not (chat-model-path))
      (skip "LLAMA_CPP_TEST_CHAT_MODEL not set")
      (with-fixture (engine chat-engine)
        (let ((tmpl (llama-cpp:model-chat-template engine)))
          (ok (stringp tmpl))
          (ok (and tmpl (eql 0 (search "{% for message in messages %}" tmpl))))
          (ok (and tmpl (search "<|im_start|>" tmpl)))))))

;;; Special tokens (llama-cpp#16, step 2): bos_token / eos_token for a chat
;;; template and whether COMPLETE adds them, all through libllama.

(deftest vocab-symbols-exported
  (ok (llama-cpp:llama-available-p))
  (dolist (name '("llama_model_get_vocab" "llama_vocab_bos" "llama_vocab_eos"
                  "llama_vocab_get_add_bos" "llama_vocab_get_add_eos"
                  "llama_token_to_piece"))
    (let ((p (cffi:foreign-symbol-pointer name)))
      (ok (and p (not (cffi:null-pointer-p p)))
          (format nil "libllama exports ~a" name)))))

;;; stories260K: a Llama SPM vocabulary, <s> / </s>, BOS added.
(deftest model-special-tokens-spm
  (if (not (model-path))
      (skip "LLAMA_CPP_TEST_MODEL not set")
      (with-fixture (engine spm-engine)
        (ok (equal "<s>" (llama-cpp:model-bos-token engine)))
        (ok (equal "</s>" (llama-cpp:model-eos-token engine)))
        (ok (llama-cpp:model-adds-bos-p engine))
        (ok (not (llama-cpp:model-adds-eos-p engine)))
        (llama-cpp:free-engine engine)
        (ok (signals (llama-cpp:model-bos-token engine) 'llama-cpp:llama-error)
            "freed engine"))))

;;; SmolLM2-135M-Instruct: its GGUF names <|im_start|> / <|im_end|>, no BOS added.
(deftest model-special-tokens-chatml
  (if (not (chat-model-path))
      (skip "LLAMA_CPP_TEST_CHAT_MODEL not set")
      (with-fixture (engine chat-engine)
        (ok (equal "<|im_start|>" (llama-cpp:model-bos-token engine)))
        (ok (equal "<|im_end|>" (llama-cpp:model-eos-token engine)))
        (ok (not (llama-cpp:model-adds-bos-p engine))))))
