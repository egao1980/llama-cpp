(in-package #:llama-cpp)

(defun %env (name)
  (let ((v (uiop:getenv name)))
    (and v (plusp (length v)) v)))

(defun llama-version ()
  (ensure-llama)
  (%version))

(defun llama-abi-version ()
  (ensure-llama)
  (%abi-version))

(defun llama-last-error ()
  (when *llama-loaded*
    (%last-error)))

(defparameter +log-levels+
  '((:debug . 1) (:info . 2) (:warn . 3) (:error . 4) (:none . 5))
  "LOG-LEVEL keywords → LLAMA_STACK_LOG_* (include/llama-stack.h).")

(defun log-level ()
  "Lowest level of llama.cpp / ggml messages written to stderr: :DEBUG,
:INFO, :WARN, :ERROR or :NONE. Default :NONE (silent), or LLAMA_STACK_LOG
from the environment when libllamastack loads (llama-cpp#44)."
  (ensure-llama)
  (car (rassoc (%log-level 0) +log-levels+)))

(defun (setf log-level) (level)
  (let ((code (cdr (assoc level +log-levels+))))
    (unless code
      (error 'type-error :datum level :expected-type '(member :debug :info :warn :error :none)))
    (ensure-llama)
    (%log-level code)
    level))

(defun log-function ()
  "The function llama.cpp / ggml log messages go to instead of stderr, or
NIL (stderr). See (SETF LOG-FUNCTION)."
  *log-function*)

(defun (setf log-function) (fn)
  "Send llama.cpp / ggml messages at LOG-LEVEL or above to FN, a function
of (LEVEL TEXT): LEVEL is :DEBUG, :INFO, :WARN or :ERROR, TEXT one message or
a piece of one (often ending in a newline). NIL sends them to stderr again.
FN may run on any thread that logs and must return normally: an error in it
is dropped. LOG-LEVEL still filters, and its default :NONE passes nothing
\(llama-cpp#46)."
  (check-type fn (or null function symbol))
  (ensure-llama)
  (setf *log-function* fn)
  (%log-set (if fn (callback %log-cb) (null-pointer)) (null-pointer))
  fn)

(defun %check (status op)
  (unless (eq status :ok)
    (error 'llama-error
           :status status
           :message (format nil "~a: ~a" op (or (%last-error) status)))))

(defvar *live-pointers*
  (make-hash-table :test 'eql)
  "Address → (kind . weak pointer to the Lisp handle) for every native engine
   (:engine) and grammar (:grammar) not yet freed. Guarded by
   *LIVE-POINTERS-LOCK*.")

(defvar *live-pointers-lock*
  (concurrency-protocol:make-lock :name "llama-cpp-live-pointers"))

(defun %track-native (kind pointer handle)
  "Record POINTER (KIND :engine or :grammar) as live, owned by HANDLE."
  (concurrency-protocol:with-lock (*live-pointers-lock*)
    (setf (gethash (pointer-address pointer) *live-pointers*)
          (cons kind (tg:make-weak-pointer handle))))
  handle)

(defun %release-native (kind pointer)
  "Free POINTER once. Only the caller whose REMHASH removes its address frees
   it, so FREE-*, a finalizer and FREE-LIVE-HANDLES never double-free.
   → T when this call freed it."
  (when (and pointer (not (null-pointer-p pointer))
             (concurrency-protocol:with-lock (*live-pointers-lock*)
               (remhash (pointer-address pointer) *live-pointers*)))
    (%with-foreign-floats
      (ecase kind
        (:engine (%free pointer))
        (:grammar (%grammar-free pointer))))
    t))

(defclass llama-engine ()
  ((pointer :initarg :pointer :accessor engine-pointer)
   (model-path :initarg :model-path :accessor engine-model-path)
   (freed :initform nil :accessor engine-freed-p)))

(defun llama-engine-p (x)
  (typep x 'llama-engine))

(defun free-engine (engine)
  (when (and engine (not (engine-freed-p engine)))
    (tg:cancel-finalization engine)
    (%release-native :engine (engine-pointer engine))
    (setf (engine-pointer engine) (null-pointer)
          (engine-freed-p engine) t))
  engine)

(defun load-engine (&key model-path (n-ctx 2048) (n-gpu-layers -1) n-threads)
  "Load a GGUF. N-CTX keeps KV/embed batch small. N-GPU-LAYERS -1 = all.
   FREE-ENGINE frees it; otherwise a finalizer does once the engine is
   garbage, and FREE-LIVE-HANDLES does when the image exits."
  (ensure-llama)
  (let ((path (or model-path (%env "LLAMA_MODEL_PATH") (%env "LLAMA_CPP_MODEL"))))
    (unless (and path (plusp (length path)))
      (error 'llama-missing-model
             :message "pass :model-path or set LLAMA_MODEL_PATH"))
    (with-foreign-object (params '(:struct llama-stack-load-params))
      (dotimes (i (foreign-type-size '(:struct llama-stack-load-params)))
        (setf (mem-aref params :uint8 i) 0))
      (setf (foreign-slot-value params '(:struct llama-stack-load-params) 'n-ctx)
            (or n-ctx 2048)
            (foreign-slot-value params '(:struct llama-stack-load-params) 'n-gpu-layers)
            (or n-gpu-layers -1)
            (foreign-slot-value params '(:struct llama-stack-load-params) 'n-threads)
            (or n-threads 0))
      (with-foreign-object (out :pointer)
        (setf (mem-ref out :pointer) (null-pointer))
        (%with-foreign-floats
          (%check (%load path params out) "llama_stack_load"))
        (let* ((ptr (mem-ref out :pointer))
               (engine (make-instance 'llama-engine
                                      :pointer ptr
                                      :model-path path)))
          (%track-native :engine ptr engine)
          ;; The finalizer must not close over ENGINE, or ENGINE is never garbage.
          (tg:finalize engine (lambda () (%release-native :engine ptr)))
          engine)))))

(defun ensure-engine (engine)
  (cond
    ((llama-engine-p engine) engine)
    (t (error 'llama-error :message (format nil "not a llama-engine: ~s" engine)))))

(defun embed (engine texts)
  "Blocking embed. TEXTS is a string or sequence of strings.
   → (values list-of-single-float-vectors dim prompt-tokens)."
  (let* ((e (ensure-engine engine))
         (list (cond
                 ((stringp texts) (list texts))
                 ((or (listp texts) (vectorp texts))
                  (map 'list (lambda (x)
                               (if (stringp x) x (princ-to-string x)))
                       texts))
                 (t (list (princ-to-string texts)))))
         (n (length list)))
    (when (zerop n)
      (error 'llama-error :message "embed requires at least one text"))
    (with-foreign-objects ((arr :pointer n)
                           (out '(:struct llama-stack-embedding-result)))
      (dotimes (i (foreign-type-size '(:struct llama-stack-embedding-result)))
        (setf (mem-aref out :uint8 i) 0))
      (let ((owned '()))
        (unwind-protect
             (progn
               (loop for s in list for i from 0
                     for p = (foreign-string-alloc s)
                     do (push p owned)
                        (setf (mem-aref arr :pointer i) p))
               (%with-foreign-floats
                 (%check (%embed (engine-pointer e) arr n out) "llama_stack_embed")
                 (let* ((vals (foreign-slot-value out '(:struct llama-stack-embedding-result)
                                                  'values))
                        (n-emb (foreign-slot-value out '(:struct llama-stack-embedding-result)
                                                   'n-embeddings))
                        (dim (foreign-slot-value out '(:struct llama-stack-embedding-result)
                                                 'dim))
                        (tokens (foreign-slot-value out '(:struct llama-stack-embedding-result)
                                                    'prompt-tokens))
                        (vecs (loop for i from 0 below n-emb
                                    collect
                                    (let ((v (make-array dim :element-type 'single-float)))
                                      (dotimes (j dim)
                                        (setf (aref v j)
                                              (mem-aref vals :float (+ (* i dim) j))))
                                      v))))
                   (values vecs dim tokens))))
          (dolist (p owned)
            (foreign-string-free p))
          (unless (null-pointer-p
                   (foreign-slot-value out '(:struct llama-stack-embedding-result) 'values))
            (%embedding-result-free out)))))))

(defun %engine-model (engine)
  "ENGINE's llama_model *, from the shim's llama_stack_model (ABI 5,
   llama-cpp#31)."
  (let ((ptr (engine-pointer engine)))
    (if (or (engine-freed-p engine) (null-pointer-p ptr))
        (error 'llama-error :message "engine has been freed")
        (let ((model (%stack-model ptr)))
          (if (null-pointer-p model)
              (error 'llama-error :message "engine has no model")
              model)))))

(defun model-chat-template (engine &key name)
  "The Jinja chat template stored in ENGINE's GGUF: tokenizer.chat_template,
   or tokenizer.chat_template.NAME for a named one (e.g. \"tool_use\").
   → the raw template string, or NIL when the model has none.
   Bound to llama.cpp's llama_model_chat_template (libllama); rendering is
   left to the caller (llama-cpp#16)."
  (let* ((model (%engine-model (ensure-engine engine)))
         (src (if name
                  (with-foreign-string (n name)
                    (%model-chat-template model n))
                  (%model-chat-template model (null-pointer)))))
    (if (null-pointer-p src)
        nil
        (foreign-string-to-lisp src))))

;;; Special tokens (llama-cpp#16): what a chat template gets as bos_token /
;;; eos_token, and whether tokenizing a prompt adds them, so a caller that
;;; renders the template can drop a BOS the template already wrote (llama.cpp's
;;; common_chat_templates_init / common_chat_template_direct_apply do the same).
;;; libllama calls on the model from llama_stack_model (ABI 5, llama-cpp#31).

(defun %engine-vocab (engine)
  (%model-get-vocab (%engine-model (ensure-engine engine))))

(defun %token-piece (vocab token)
  "TOKEN's text with special tokens rendered (llama.cpp's common_token_to_piece
   with special = true), or NIL for LLAMA_TOKEN_NULL (-1)."
  (when (>= token 0)
    (flet ((try (size)
             (with-foreign-object (buf :char size)
               (let ((n (%token-to-piece vocab token buf size 0 1)))
                 (if (minusp n)
                     (- n)
                     (foreign-string-to-lisp buf :count n))))))
      (let ((r (try 64)))
        (if (integerp r) (try r) r)))))

(defun model-bos-token (engine)
  "The text of ENGINE's beginning-of-sequence token (\"<s>\",
   \"<|begin_of_text|>\", ...), or NIL when the vocabulary has none.
   libllama's llama_vocab_bos + llama_token_to_piece."
  (let ((vocab (%engine-vocab engine)))
    (%token-piece vocab (%vocab-bos vocab))))

(defun model-eos-token (engine)
  "The text of ENGINE's end-of-sequence token (\"</s>\", \"<|im_end|>\", ...),
   or NIL when the vocabulary has none. libllama's llama_vocab_eos."
  (let ((vocab (%engine-vocab engine)))
    (%token-piece vocab (%vocab-eos vocab))))

(defun model-adds-bos-p (engine)
  "True when tokenizing a prompt for ENGINE prepends BOS
   (llama_vocab_get_add_bos). COMPLETE tokenizes with add_special = true."
  (/= 0 (logand #xff (%vocab-get-add-bos (%engine-vocab engine)))))

(defun model-adds-eos-p (engine)
  "True when tokenizing a prompt for ENGINE appends EOS
   (llama_vocab_get_add_eos)."
  (/= 0 (logand #xff (%vocab-get-add-eos (%engine-vocab engine)))))

(defclass llama-grammar ()
  ((pointer :initarg :pointer :accessor grammar-pointer)
   (freed :initform nil :accessor grammar-freed-p)))

(defun llama-grammar-p (x)
  (typep x 'llama-grammar))

(defun free-grammar (grammar)
  (when (and grammar (not (grammar-freed-p grammar)))
    (tg:cancel-finalization grammar)
    (%release-native :grammar (grammar-pointer grammar))
    (setf (grammar-pointer grammar) (null-pointer)
          (grammar-freed-p grammar) t))
  grammar)

(defun parse-grammar (engine grammar &key (root "root"))
  "Compile GBNF via llama_sampler_init_grammar. ENGINE must outlive the handle.
   → llama-grammar. Reuse with COMPLETE :parsed."
  (let ((e (ensure-engine engine)))
    (unless (and grammar (plusp (length grammar)))
      (error 'llama-error :message "parse-grammar requires GBNF"))
    (unless (grammar-parse-available-p)
      (error 'llama-error
             :message "parse-grammar requires libllamastack ABI 4 (rebuild native)"))
    (with-foreign-object (out :pointer)
      (setf (mem-ref out :pointer) (null-pointer))
      (%with-foreign-floats
        (%check (%grammar-parse (engine-pointer e) grammar (or root "root") out)
                "llama_stack_grammar_parse"))
      (let* ((ptr (mem-ref out :pointer))
             (g (make-instance 'llama-grammar :pointer ptr)))
        (%track-native :grammar ptr g)
        (tg:finalize g (lambda () (%release-native :grammar ptr)))
        g))))

(defun %with-complete-params (max-tokens temperature grammar grammar-root parsed fn)
  (with-foreign-object (params '(:struct llama-stack-complete-params))
    (dotimes (i (foreign-type-size '(:struct llama-stack-complete-params)))
      (setf (mem-aref params :uint8 i) 0))
    (setf (foreign-slot-value params '(:struct llama-stack-complete-params)
                              'max-tokens)
          (or max-tokens 32)
          (foreign-slot-value params '(:struct llama-stack-complete-params)
                              'temperature)
          (float temperature 1f0))
    (when (and parsed (llama-grammar-p parsed) (not (grammar-freed-p parsed)))
      (setf (foreign-slot-value params '(:struct llama-stack-complete-params)
                                'parsed)
            (grammar-pointer parsed)))
    (let ((g-ptr (and grammar (foreign-string-alloc grammar)))
          (r-ptr (and grammar-root (foreign-string-alloc grammar-root))))
      (unwind-protect
           (progn
             (when g-ptr
               (setf (foreign-slot-value
                      params '(:struct llama-stack-complete-params) 'grammar)
                     g-ptr))
             (when r-ptr
               (setf (foreign-slot-value
                      params '(:struct llama-stack-complete-params)
                      'grammar-root)
                     r-ptr))
             (funcall fn params))
        (when g-ptr (foreign-string-free g-ptr))
        (when r-ptr (foreign-string-free r-ptr))))))

(defun %complete-stepwise (engine-ptr prompt params on-token out pt ct)
  "Run the completion with llama_stack_stream_*: ON-TOKEN runs between C
calls, so it may signal or exit non-locally and the stream is still freed
\(llama-cpp#22). Fills OUT / PT / CT like llama_stack_complete_ex."
  (with-foreign-objects ((stream :pointer)
                         (piece :pointer)
                         (done :int32))
    (setf (mem-ref stream :pointer) (null-pointer))
    (unwind-protect
         (progn
           (%check (%stream-begin engine-ptr prompt params stream) "llama_stack_stream_begin")
           (let ((s (mem-ref stream :pointer)))
             (loop
               (%check (%stream-next s piece done) "llama_stack_stream_next")
               (let ((p (foreign-string-to-lisp (mem-ref piece :pointer))))
                 (when (or (and (plusp (length p)) (funcall on-token p))
                           (/= 0 (mem-ref done :int32)))
                   (return))))
             (%check (%stream-finish s out pt ct) "llama_stack_stream_finish")))
      (let ((s (mem-ref stream :pointer)))
        (unless (null-pointer-p s)
          (%stream-free s))))))

(defun complete (engine prompt &key (max-tokens 32) (temperature 0.0)
                  grammar grammar-root parsed on-token)
  "Blocking completion. GRAMMAR is GBNF (GRAMMAR-ROOT defaults to \"root\").
   PARSED is a llama-grammar from PARSE-GRAMMAR (wins over GRAMMAR).
   ON-TOKEN is (lambda (piece)) per detok delta; non-NIL return stops.
   Pieces hold whole characters and join to TEXT; ill-formed or cut-off
   UTF-8 at the end becomes U+FFFD (llama-cpp#24). ON-TOKEN may signal or
   exit non-locally: the native completion is freed first (llama-cpp#22).
   → (values text prompt-tokens completion-tokens)."
  (let ((e (ensure-engine engine))
        (g (and grammar (plusp (length grammar)) grammar))
        (root (and grammar-root (plusp (length grammar-root)) grammar-root))
        (pg (and parsed (llama-grammar-p parsed) parsed)))
    (unless (and prompt (plusp (length prompt)))
      (error 'llama-error :message "complete requires a prompt"))
    (when (and pg (grammar-freed-p pg))
      (error 'llama-error :message "parsed grammar has been freed"))
    (when (and g (not (complete-ex-available-p)))
      (error 'llama-error
             :message "grammar requires libllamastack ABI 2 (rebuild native)"))
    (when (and pg (not (grammar-parse-available-p)))
      (error 'llama-error
             :message "parsed grammar requires libllamastack ABI 4 (rebuild native)"))
    (when (and on-token (not (complete-stream-available-p)))
      (error 'llama-error
             :message "streaming requires libllamastack ABI 3 (rebuild native)"))
    (with-foreign-objects ((out :pointer)
                           (pt :int32)
                           (ct :int32))
      (setf (mem-ref out :pointer) (null-pointer)
            (mem-ref pt :int32) 0
            (mem-ref ct :int32) 0)
      (%with-foreign-floats
        (cond
          (on-token
           (%with-complete-params max-tokens temperature g root pg
             (lambda (params)
               (%complete-stepwise (engine-pointer e) prompt params on-token out pt ct))))
          ((or g pg (complete-ex-available-p))
           (%with-complete-params max-tokens temperature g root pg
             (lambda (params)
               (%check (%complete-ex (engine-pointer e) prompt params out pt ct)
                       "llama_stack_complete_ex"))))
          (t
           (%check (%complete (engine-pointer e) prompt max-tokens
                              (float temperature 1f0) out pt ct)
                   "llama_stack_complete"))))
      (let ((ptr (mem-ref out :pointer)))
        (unwind-protect
             (values (if (or (null ptr) (null-pointer-p ptr))
                         ""
                         (foreign-string-to-lisp ptr))
                     (mem-ref pt :int32)
                     (mem-ref ct :int32))
          (unless (or (null ptr) (null-pointer-p ptr))
            (%string-free ptr)))))))

(defun free-live-handles ()
  "Free every engine and grammar not yet freed: grammars first, then engines.
   Their Lisp handles read as freed afterwards. Runs on exit (PROCESS-PROTOCOL
   ADD-EXIT-HOOK: SBCL, CCL, ECL, ABCL and Miser) and before an image dump, so
   C atexit never destroys ggml's statics under a live model (llama-cpp#18).
   → the number of handles freed."
  (let ((grammars '())
        (engines '()))
    (concurrency-protocol:with-lock (*live-pointers-lock*)
      (maphash (lambda (address entry)
                 (if (eq (car entry) :grammar)
                     (push (cons address (cdr entry)) grammars)
                     (push (cons address (cdr entry)) engines)))
               *live-pointers*))
    (flet ((release (kind items)
             (loop for (address . weak) in items
                   for handle = (tg:weak-pointer-value weak)
                   when (%release-native kind (make-pointer address))
                     count t
                   when handle
                     do (tg:cancel-finalization handle)
                        (if (eq kind :grammar)
                            (setf (grammar-pointer handle) (null-pointer)
                                  (grammar-freed-p handle) t)
                            (setf (engine-pointer handle) (null-pointer)
                                  (engine-freed-p handle) t)))))
      (+ (release :grammar grammars)
         (release :engine engines)))))

(defun %free-live-handles-hook ()
  (ignore-errors (free-live-handles)))

(progn
  ;; Exit: free native handles before C atexit tears ggml/Metal down (#18).
  (process-protocol:add-exit-hook '%free-live-handles-hook))

(uiop:register-image-dump-hook '%free-live-handles-hook)
