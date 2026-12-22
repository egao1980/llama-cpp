(in-package #:llama-cpp/tests)

(deftest exit-hook-is-registered-portably
  ;; llama-cpp#48: the exit hook goes through process-protocol, so CCL, ECL,
  ;; ABCL and Miser register it too (not only SBCL's sb-ext:*exit-hooks*).
  (ok (process-protocol:exit-hooks-supported-p))
  (ok (= 1 (count 'llama-cpp::%free-live-handles-hook
                  (process-protocol:exit-hooks)))
      "one FREE-LIVE-HANDLES hook in the portable exit-hook list")
  (ok (functionp (symbol-function 'llama-cpp::%free-live-handles-hook))))

(deftest abi-pin
  (ok (= 7 llama-cpp:+llama-stack-abi-version+)))

;;; llama-cpp#31: the loaded shim passes the load-time ABI check and exports
;;; llama_stack_model, which MODEL-CHAT-TEMPLATE and the vocabulary calls use.
(deftest abi-check-passes
  (ok (llama-cpp:llama-available-p))
  (ok (= llama-cpp:+llama-stack-abi-version+ (llama-cpp:llama-abi-version)))
  (ok (= (llama-cpp:llama-abi-version) (llama-cpp::check-abi)))
  (let ((p (cffi:foreign-symbol-pointer "llama_stack_model")))
    (ok (and p (not (cffi:null-pointer-p p)))
        "libllamastack exports llama_stack_model")))

(deftest available-p-does-not-crash
  (ok (member (llama-cpp:llama-available-p) '(t nil))))

;;; llama-cpp#28: natives are required, and the CPU backend registers on a host
;;; with no GPU driver (Linux / Windows load it as a GGML_BACKEND_DL module).
(deftest natives-loaded-with-cpu-backend
  (ok (llama-cpp:llama-available-p))
  (ok (member "CPU" (llama-cpp:backend-names) :test #'string-equal)
      (format nil "backends: ~s" (llama-cpp:backend-names))))

(deftest load-engine-without-model
  (if (llama-cpp:llama-available-p)
      (ok (signals (llama-cpp:load-engine :model-path nil)
                   'llama-cpp:llama-missing-model))
      (skip "libllamastack not present")))

(deftest embed-rejects-non-engine
  (ok (signals (llama-cpp:embed "not-an-engine" "hi")
               'llama-cpp:llama-error)))

(deftest complete-rejects-non-engine
  (ok (signals (llama-cpp:complete "not-an-engine" "hi")
               'llama-cpp:llama-error)))

(deftest complete-rejects-grammar-without-engine
  (ok (signals (llama-cpp:complete "not-an-engine" "hi"
                                  :grammar "root ::= \"x\"")
               'llama-cpp:llama-error)))

(deftest complete-rejects-on-token-without-engine
  (ok (signals (llama-cpp:complete "not-an-engine" "hi"
                                  :on-token (lambda (p) (declare (ignore p)) nil))
               'llama-cpp:llama-error)))

(deftest complete-stream-available-p-does-not-crash
  (ok (member (llama-cpp:complete-stream-available-p) '(t nil))))

(deftest grammar-parse-available-p-does-not-crash
  (ok (member (llama-cpp:grammar-parse-available-p) '(t nil))))

(deftest parse-grammar-rejects-non-engine
  (ok (signals (llama-cpp:parse-grammar "not-an-engine" "root ::= \"x\"")
               'llama-cpp:llama-error)))

(deftest parse-grammar-rejects-empty
  (ok (signals (llama-cpp:parse-grammar "not-an-engine" "")
               'llama-cpp:llama-error)))

(deftest complete-rejects-parsed-without-engine
  (ok (signals (llama-cpp:complete "not-an-engine" "hi"
                                  :parsed (make-instance 'llama-cpp:llama-grammar
                                                         :pointer (cffi:null-pointer)))
               'llama-cpp:llama-error)))

;;; llama-cpp#44: llama.cpp / ggml logs are silent unless asked for.
(deftest log-level-default-and-setf
  (if (llama-cpp:llama-available-p)
      (let ((old (llama-cpp:log-level)))
        (unwind-protect
             (progn
               (ok (eq (if (uiop:getenv "LLAMA_STACK_LOG") old :none) old)
                   "default :none without LLAMA_STACK_LOG")
               (ok (eq :warn (setf (llama-cpp:log-level) :warn)))
               (ok (eq :warn (llama-cpp:log-level)))
               (ok (signals (setf (llama-cpp:log-level) :loud) 'type-error)))
          (setf (llama-cpp:log-level) old)))
      (skip "libllamastack not present")))

;;; Quiet logs lose nothing: a failed load carries llama.cpp's own reason.
(deftest load-failure-carries-log-error
  (if (llama-cpp:llama-available-p)
      (let ((c (handler-case (llama-cpp:load-engine
                              :model-path "/nonexistent/llama-cpp-44.gguf")
                 (llama-cpp:llama-error (e) e))))
        (ok (typep c 'llama-cpp:llama-error))
        (ok (search "failed: " (llama-cpp:llama-error-message c))
            (llama-cpp:llama-error-message c)))
      (skip "libllamastack not present")))
