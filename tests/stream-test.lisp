(in-package #:llama-cpp/tests)

;;; llama-cpp#24, #22, #46 on LLAMA_CPP_TEST_MODEL, each in a child SBCL
;;; (RUN-IN-CHILD, grammar-test.lisp). Non-ASCII text crosses the child's
;;; command line and stdout as char codes.
;;; #24: a token can end inside a UTF-8 character (byte-fallback SPM in
;;;      stories260K, byte-level BPE in SmolLM2). 0.2.7 signals
;;;      END-OF-INPUT-IN-CHARACTER from :on-token and from a text cut by
;;;      :max-tokens.
;;; #22: a non-local exit from :on-token unwound through the shim's C++
;;;      frames. COMPLETE now steps the completion from Lisp.
;;; #46: LOG-FUNCTION gets llama.cpp / ggml messages.

(defmacro with-model-child* (&body body)
  `(cond
     ((not (llama-cpp:llama-available-p)) (skip "libllamastack not present"))
     ((not (model-path)) (skip "set LLAMA_CPP_TEST_MODEL to a GGUF (see tests/grammar-test.lisp)"))
     #-sbcl (t (skip "child-image test is SBCL-only"))
     #+sbcl (t ,@body)))

(defun codes-string-form (codes)
  "Source text that builds the string of char CODES in the child."
  (format nil "(map 'string #'code-char '~s)" codes))

(defun utf8-case-form (prompt-codes max-tokens grammar-codes)
  "Child source: COMPLETE twice, plain and with :on-token. → (plain-codes
   streamed-codes joined-pieces-codes), or (:error type) for either call."
  (let ((g (if grammar-codes
               (format nil ":grammar (concatenate 'string \"root ::= \" ~a)"
                       (codes-string-form grammar-codes))
               "")))
    (format nil "(flet ((codes (s) (map 'list #'char-code s))) (handler-case (let* ((plain (llama-cpp:complete e ~a :max-tokens ~d ~a)) (pieces '()) (streamed (llama-cpp:complete e ~a :max-tokens ~d ~a :on-token (lambda (p) (push p pieces) nil)))) (list (codes plain) (codes streamed) (codes (apply #'concatenate 'string (reverse pieces))))) (error (c) (list :error (type-of c)))))"
            (codes-string-form prompt-codes) max-tokens g
            (codes-string-form prompt-codes) max-tokens g)))

(defun quoted-codes (string)
  "Char codes of STRING in double quotes (a GBNF literal)."
  (map 'list #'char-code (format nil "\"~a\"" string)))

(defparameter *nihongo* (map 'string #'code-char '(#x65E5 #x672C #x8A9E)))

(defun check-utf8-case (prompt max-tokens grammar-codes &optional want)
  (multiple-value-bind (result code err)
      (run-in-child (utf8-case-form (map 'list #'char-code prompt) max-tokens grammar-codes))
    (let ((value (and (eq (first result) :ok) (second result))))
      (ok (and value
               (not (eq (first value) :error))
               ;; same text with and without :on-token, and the pieces join to it
               (equal (first value) (second value))
               (equal (second value) (third value))
               (or (null want) (funcall want (map 'string #'code-char (first value)))))
          (format nil "want plain = streamed = joined pieces, got ~s (child exit ~a~@[: ~a~])"
                  result code (and (null result) (abort-reason err)))))))

(deftest utf8-grammar-pieces-join-to-whole-characters
  ;; root ::= "日本語": every piece decodes and the text is the sentence.
  (with-model-child*
    (check-utf8-case "The cat" 48 (quoted-codes *nihongo*)
                     (lambda (text) (string= text *nihongo*)))))

(deftest utf8-max-tokens-cut-becomes-a-replacement-character
  ;; One token of an emoji: a whole emoji when the vocabulary has it, else
  ;; the cut-off bytes as U+FFFD. Never a decoding error.
  (with-model-child*
    (check-utf8-case "The cat" 1
                     (map 'list #'char-code "[\\U0001F600-\\U0001F64F]")
                     (lambda (text)
                       (and (= (length text) 1)
                            (or (char= (char text 0) (code-char #xFFFD))
                                (<= #x1F600 (char-code (char text 0)) #x1F64F)))))))

(deftest utf8-unconstrained-cjk-streams
  ;; No grammar, a CJK prompt: the model's own multibyte output.
  (with-model-child*
    (check-utf8-case (format nil "~a~a" *nihongo* (code-char #x306E)) 20 nil)
    (check-utf8-case (format nil "~a~a" *nihongo* (code-char #x306E)) 1 nil)))

(deftest on-token-may-exit-non-locally
  ;; RETURN, THROW and an error from :on-token leave COMPLETE, again and
  ;; again, and the engine then completes as before.
  (with-model-child*
    (multiple-value-bind (result code err)
        (run-in-child
         "(let ((before (llama-cpp:complete e \"The cat\" :max-tokens 8))) (list (loop repeat 50 count (block nil (llama-cpp:complete e \"The cat\" :max-tokens 8 :on-token (lambda (p) (declare (ignore p)) (return t))) nil)) (loop repeat 50 count (catch 'out (llama-cpp:complete e \"The cat\" :max-tokens 8 :on-token (lambda (p) (declare (ignore p)) (throw 'out t))) nil)) (handler-case (llama-cpp:complete e \"The cat\" :max-tokens 8 :on-token (lambda (p) (declare (ignore p)) (error \"boom\"))) (simple-error (c) (princ-to-string c))) (string= before (llama-cpp:complete e \"The cat\" :max-tokens 8))))")
      (ok (equal result '(:ok (50 50 "boom" t)))
          (format nil "got ~s (child exit ~a~@[: ~a~])"
                  result code (and (null result) (abort-reason err)))))))

(deftest on-token-stop-keeps-the-pieces-it-saw
  ;; A non-NIL return stops; the text is what the pieces gave.
  (with-model-child*
    (multiple-value-bind (result code err)
        (run-in-child
         "(let* ((pieces '()) (text (llama-cpp:complete e \"The cat\" :max-tokens 16 :on-token (lambda (p) (push p pieces) (= (length pieces) 2))))) (list (length pieces) (string= text (apply #'concatenate 'string (reverse pieces)))))")
      (ok (equal result '(:ok (2 t)))
          (format nil "got ~s (child exit ~a~@[: ~a~])"
                  result code (and (null result) (abort-reason err)))))))

(deftest log-function-gets-native-messages
  ;; :info messages of a model load go to LOG-FUNCTION, as (level text).
  (with-model-child*
    (multiple-value-bind (result code err)
        (run-in-child
         (format nil "(let ((msgs '()) (lock (sb-thread:make-mutex))) (setf (llama-cpp:log-level) :info (llama-cpp:log-function) (lambda (level text) (sb-thread:with-mutex (lock) (push (cons level text) msgs)))) (llama-cpp:free-engine (llama-cpp:load-engine :model-path ~s :n-ctx 256)) (setf (llama-cpp:log-function) nil (llama-cpp:log-level) :none) (list (and (plusp (length msgs)) t) (every (lambda (m) (and (member (car m) '(:info :warn :error)) (stringp (cdr m)))) msgs) (llama-cpp:log-function)))"
                 (namestring (model-path))))
      (ok (equal result '(:ok (t t nil)))
          (format nil "got ~s (child exit ~a~@[: ~a~])"
                  result code (and (null result) (abort-reason err)))))))

(deftest embed-then-complete-on-one-engine
  ;; llama_process (llama-cpp#23) on both paths: embed gives unit vectors,
  ;; one per text, the same for the same text; complete still works after.
  (with-model-child*
    (multiple-value-bind (result code err)
        (run-in-child
         "(flet ((dot (a b) (loop for x across a for y across b sum (* x y)))) (let ((vs (llama-cpp:embed e '(\"The cat\" \"The cat\" \"A dog ran home\")))) (list (length vs) (every (lambda (v) (< (abs (- 1 (dot v v))) 1e-3)) vs) (< (abs (- 1 (dot (first vs) (second vs)))) 1e-4) (format nil \"~,4f\" (dot (first vs) (third vs))) (plusp (length (llama-cpp:complete e \"The cat\" :max-tokens 4))))))")
      (let ((v (and (eq (first result) :ok) (second result))))
        (ok (and v (equal (subseq v 0 3) '(3 t t)) (fifth v)
                 ;; different texts give different vectors
                 (string/= (fourth v) "1.0000"))
            (format nil "got ~s (child exit ~a~@[: ~a~])"
                    result code (and (null result) (abort-reason err))))))))
