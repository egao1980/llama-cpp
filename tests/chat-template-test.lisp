(in-package #:llama-cpp/tests)

;;; llama-cpp#16: MODEL-CHAT-TEMPLATE reads the GGUF's raw Jinja template
;;; through libllama's llama_model_chat_template (no shim ABI change).

(deftest model-chat-template-symbol-exported
  (ok (llama-cpp:llama-available-p))
  (let ((p (cffi:foreign-symbol-pointer "llama_model_chat_template")))
    (ok (and p (not (cffi:null-pointer-p p)))
        "libllama exports llama_model_chat_template")))

(deftest model-chat-template-rejects-non-engine
  (ok (signals (llama-cpp:model-chat-template "not-an-engine")
               'llama-cpp:llama-error)))

(defun call-with-engine (path fn)
  (let ((engine (llama-cpp:load-engine :model-path path :n-ctx 256)))
    (unwind-protect (funcall fn engine)
      (llama-cpp:free-engine engine))))

;;; stories260K (LLAMA_CPP_TEST_MODEL, CI) has no tokenizer.chat_template.
(deftest model-chat-template-absent
  (let ((path (model-path)))
    (if (not path)
        (skip "LLAMA_CPP_TEST_MODEL not set")
        (call-with-engine
         path
         (lambda (engine)
           (ok (null (llama-cpp:model-chat-template engine)))
           (ok (null (llama-cpp:model-chat-template engine :name "tool_use")))
           (llama-cpp:free-engine engine)
           (ok (signals (llama-cpp:model-chat-template engine)
                        'llama-cpp:llama-error)
               "freed engine"))))))

;;; SmolLM2-135M-Instruct (LLAMA_CPP_TEST_CHAT_MODEL): its ChatML template,
;;; as in HuggingFaceTB/SmolLM2-135M-Instruct tokenizer_config.json.
(deftest model-chat-template-present
  (let ((path (chat-model-path)))
    (if (not path)
        (skip "LLAMA_CPP_TEST_CHAT_MODEL not set")
        (call-with-engine
         path
         (lambda (engine)
           (let ((tmpl (llama-cpp:model-chat-template engine)))
             (ok (stringp tmpl))
             (ok (and tmpl (eql 0 (search "{% for message in messages %}" tmpl))))
             (ok (and tmpl (search "<|im_start|>" tmpl)))))))))
