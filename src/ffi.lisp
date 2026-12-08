(in-package #:llama-cpp)

(defconstant +llama-stack-abi-version+ 7
  "The libllamastack ABI this binding needs (include/llama-stack.h). ABI 5
adds llama_stack_model (llama-cpp#31), ABI 6 llama_stack_log_level
\(llama-cpp#44), ABI 7 llama_stack_stream_* (llama-cpp#22, #24) and
llama_stack_log_set (llama-cpp#46). LOAD-LLAMA refuses an older shim.")

(defcenum llama-stack-status
  (:ok 0)
  (:invalid 1)
  (:model-load 2)
  (:runtime 3))

(defcstruct llama-stack-load-params
  (n-ctx :int32)
  (n-gpu-layers :int32)
  (n-threads :int32))

(defcstruct llama-stack-embedding-result
  (values :pointer)
  (n-embeddings :int32)
  (dim :int32)
  (prompt-tokens :int32))

(defcstruct llama-stack-complete-params
  (max-tokens :int32)
  (temperature :float)
  (grammar :pointer)
  (grammar-root :pointer)
  (parsed :pointer))

(defmacro %with-foreign-floats (&body body)
  "ggml/Metal + L2 produce denormals/inexacts; SBCL traps those as conditions.
The ggml backend registry initializes Metal on first use (LOAD-BACKENDS)."
  `(#+sbcl sb-int:with-float-traps-masked
    #+sbcl (:underflow :overflow :inexact :invalid :divide-by-zero)
    #-sbcl progn
    ,@body))

(defvar *llama-loaded* nil)

;;; ggml backend registry (libggml, loaded above as the "ggml" component).
(defcfun ("ggml_backend_reg_count" %backend-reg-count) :size)
(defcfun ("ggml_backend_reg_get" %backend-reg-get) :pointer
  (index :size))
(defcfun ("ggml_backend_reg_name" %backend-reg-name) :string
  (reg :pointer))
(defcfun ("ggml_backend_load_all_from_path" %backend-load-all-from-path) :void
  (dir-path :string))

(defun backend-names ()
  "Names of the registered ggml backends, e.g. (\"CUDA\" \"Vulkan\" \"CPU\")."
  (%with-foreign-floats
    (loop for i below (%backend-reg-count)
          collect (%backend-reg-name (%backend-reg-get i)))))

(defun load-backends ()
  "Register the ggml backends. Linux and Windows natives are built with
GGML_BACKEND_DL (llama-cpp#28): libggml links only ggml-base, and the CPU
variants, CUDA and Vulkan are modules next to it. Load every module from
libggml's directory; one whose driver is absent (libcuda, nvcuda, a Vulkan
loader) is skipped by ggml. darwin links its backends into libggml, so the
registry is already populated there and nothing is loaded. Signals
LLAMA-NOT-LOADED when no backend at all is registered."
  (%with-foreign-floats
    (when (zerop (%backend-reg-count))
      (let ((ggml (asdf-native:library-loaded-path "llama-cpp" "ggml")))
        (unless ggml
          (error 'llama-not-loaded :message "libggml not loaded; cannot load ggml backends"))
        (%backend-load-all-from-path
         (uiop:native-namestring (uiop:pathname-directory-pathname ggml)))))
    (when (zerop (%backend-reg-count))
      (error 'llama-not-loaded
             :message "no ggml backend loaded (no ggml-cpu module next to libggml)"))
    (backend-names)))

(defun %export-present-p (name)
  (let ((p (ignore-errors (foreign-symbol-pointer name))))
    (and p (not (null-pointer-p p)))))

(defun check-abi ()
  "Signal LLAMA-NOT-LOADED unless the loaded libllamastack speaks ABI
+LLAMA-STACK-ABI-VERSION+ or newer and exports llama_stack_model (ABI 5,
llama-cpp#31). A newer ABI only warns: the shim's ABI grows by additions.
→ the shim's ABI version."
  (let ((abi (and (%export-present-p "llama_stack_abi_version")
                  (%abi-version))))
    (cond ((null abi)
           (error 'llama-not-loaded
                  :message "libllamastack exports no llama_stack_abi_version"))
          ((< abi +llama-stack-abi-version+)
           (error 'llama-not-loaded
                  :message (format nil "libllamastack ABI ~a, this binding needs ~a ~
                                        (natives older than the Lisp side: reinstall ~
                                        llama-cpp or rebuild with scripts/build-llama.sh)"
                                   abi +llama-stack-abi-version+)))
          ((> abi +llama-stack-abi-version+)
           (warn "libllamastack ABI ~a is newer than the binding's ~a"
                 abi +llama-stack-abi-version+)))
    (unless (%export-present-p "llama_stack_model")
      (error 'llama-not-loaded
             :message (format nil "libllamastack ABI ~a exports no llama_stack_model" abi)))
    abi))

(defun load-llama ()
  "Load libllamastack and its ggml/CUDA dependencies, then the ggml backend
modules next to libggml (LOAD-BACKENDS), and check the shim's ABI
(CHECK-ABI). Idempotent.
ASDF load already ran the :native-library components (llama-cpp.asd); this
retries the missing ones, e.g. when LLAMA_CPP_NATIVE was set after load, and
signals LLAMA-NOT-LOADED while libllamastack is still absent or too old."
  (unless *llama-loaded*
    (dolist (c (asdf:component-children (asdf:find-system "llama-cpp")))
      (when (typep c 'asdf-native:native-library)
        (handler-bind ((asdf-native:native-library-missing #'muffle-warning))
          (asdf-native:load-native-library c))))
    (unless (asdf-native:library-loaded-path "llama-cpp" "llamastack")
      (error 'llama-not-loaded
             :message "libllamastack not found (LLAMA_CPP_NATIVE, native/, lib/<os>-<arch>/)"))
    (check-abi)
    (load-backends)
    (setf *llama-loaded* t))
  t)

(defun llama-available-p ()
  (or *llama-loaded*
      (handler-case (progn (load-llama) t)
        (llama-not-loaded () nil)
        (error () nil))))

(defun ensure-llama ()
  (or *llama-loaded* (load-llama)))

(defcfun ("llama_stack_abi_version" %abi-version) :int32)
(defcfun ("llama_stack_version" %version) :string)
(defcfun ("llama_stack_last_error" %last-error) :string)
(defcfun ("llama_stack_log_level" %log-level) :int32
  (level :int32))
(defcfun ("llama_stack_load" %load) llama-stack-status
  (model-path :string)
  (params :pointer)
  (out :pointer))
(defcfun ("llama_stack_free" %free) :void
  (engine :pointer))
(defcfun ("llama_stack_embed" %embed) llama-stack-status
  (engine :pointer)
  (texts :pointer)
  (n-texts :int32)
  (out :pointer))
(defcfun ("llama_stack_embedding_result_free" %embedding-result-free) :void
  (out :pointer))
(defcfun ("llama_stack_complete" %complete) llama-stack-status
  (engine :pointer)
  (prompt :string)
  (max-tokens :int32)
  (temperature :float)
  (out-text :pointer)
  (prompt-tokens :pointer)
  (completion-tokens :pointer))
(defcfun ("llama_stack_complete_ex" %complete-ex) llama-stack-status
  (engine :pointer)
  (prompt :string)
  (params :pointer)
  (out-text :pointer)
  (prompt-tokens :pointer)
  (completion-tokens :pointer))
(defcfun ("llama_stack_complete_stream" %complete-stream) llama-stack-status
  (engine :pointer)
  (prompt :string)
  (params :pointer)
  (on-token :pointer)
  (user :pointer)
  (out-text :pointer)
  (prompt-tokens :pointer)
  (completion-tokens :pointer))
(defcfun ("llama_stack_string_free" %string-free) :void
  (s :pointer))
(defcfun ("llama_stack_stream_begin" %stream-begin) llama-stack-status
  (engine :pointer)
  (prompt :string)
  (params :pointer)
  (out :pointer))
(defcfun ("llama_stack_stream_next" %stream-next) llama-stack-status
  (stream :pointer)
  (piece :pointer)
  (done :pointer))
(defcfun ("llama_stack_stream_finish" %stream-finish) llama-stack-status
  (stream :pointer)
  (out-text :pointer)
  (prompt-tokens :pointer)
  (completion-tokens :pointer))
(defcfun ("llama_stack_stream_free" %stream-free) :void
  (stream :pointer))
(defcfun ("llama_stack_log_set" %log-set) :void
  (cb :pointer)
  (user :pointer))
(defcfun ("llama_stack_grammar_parse" %grammar-parse) llama-stack-status
  (engine :pointer)
  (grammar :string)
  (grammar-root :string)
  (out :pointer))
(defcfun ("llama_stack_grammar_free" %grammar-free) :void
  (grammar :pointer))

(defcfun ("llama_stack_guard_selftest" %guard-selftest) llama-stack-status
  (kind :int32))

;;; ABI 5 (llama-cpp#31): the engine's llama_model *, for the libllama model
;;; and vocabulary calls below. CHECK-ABI makes sure it is exported.
(defcfun ("llama_stack_model" %stack-model) :pointer
  (engine :pointer))

;;; libllama (llama.h) on the model from %STACK-MODEL (llama-cpp#16, #31).
(defcfun ("llama_model_chat_template" %model-chat-template) :pointer
  (model :pointer)
  (name :pointer))
;;; libllama vocabulary (llama.h) (llama-cpp#16). C bool is one
;;; byte in every ABI we ship; it travels as :uint8 and the Lisp side masks it.
(defcfun ("llama_model_get_vocab" %model-get-vocab) :pointer
  (model :pointer))
(defcfun ("llama_vocab_bos" %vocab-bos) :int32
  (vocab :pointer))
(defcfun ("llama_vocab_eos" %vocab-eos) :int32
  (vocab :pointer))
(defcfun ("llama_vocab_get_add_bos" %vocab-get-add-bos) :uint8
  (vocab :pointer))
(defcfun ("llama_vocab_get_add_eos" %vocab-get-add-eos) :uint8
  (vocab :pointer))
(defcfun ("llama_token_to_piece" %token-to-piece) :int32
  (vocab :pointer)
  (token :int32)
  (buf :pointer)
  (length :int32)
  (lstrip :int32)
  (special :uint8))

(defvar *log-function* nil
  "Global (lambda (level text)) for llama.cpp / ggml log messages, or NIL.
See LOG-FUNCTION.")

(defcallback %log-cb :void ((level :int32) (text :pointer) (user :pointer))
  (declare (ignore user))
  ;; Runs under llama.cpp's C++ frames, maybe on a thread of its own: no
  ;; error or non-local exit may leave it.
  (let ((fn *log-function*))
    (when (and fn (not (null-pointer-p text)))
      (ignore-errors
       (funcall fn
                (case level (1 :debug) (2 :info) (3 :warn) (t :error))
                (foreign-string-to-lisp text))))))

(defun complete-ex-available-p ()
  "T when the loaded libllamastack exports llama_stack_complete_ex (ABI 2)."
  (and *llama-loaded*
       (let ((p (ignore-errors (foreign-symbol-pointer "llama_stack_complete_ex"))))
         (and p (not (null-pointer-p p))))))

(defun complete-stream-available-p ()
  "T when the loaded libllamastack exports llama_stack_complete_stream (ABI 3)."
  (and *llama-loaded*
       (let ((p (ignore-errors (foreign-symbol-pointer "llama_stack_complete_stream"))))
         (and p (not (null-pointer-p p))))))

(defun grammar-parse-available-p ()
  "T when the loaded libllamastack exports llama_stack_grammar_parse (ABI 4)."
  (and *llama-loaded*
       (let ((p (ignore-errors (foreign-symbol-pointer "llama_stack_grammar_parse"))))
         (and p (not (null-pointer-p p))))))

(defun guard-selftest-available-p ()
  "T when the loaded libllamastack exports llama_stack_guard_selftest."
  (and *llama-loaded*
       (let ((p (ignore-errors (foreign-symbol-pointer "llama_stack_guard_selftest"))))
         (and p (not (null-pointer-p p))))))

;;; Load at ASDF load: libllamastack and at least one ggml backend, or an error
;;; (llama-cpp#28: the natives are required, a broken overlay fails here).
(eval-when (:load-toplevel :execute)
  (load-llama))
