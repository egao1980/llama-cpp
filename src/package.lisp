(defpackage #:llama-cpp
  (:use #:cl #:cffi)
  (:local-nicknames (#:tg #:trivial-garbage))
  (:nicknames #:stack-llama)
  (:export #:+llama-stack-abi-version+
           #:llama-error
           #:llama-error-status
           #:llama-error-message
           #:llama-not-loaded
           #:llama-missing-model

           #:load-llama
           #:llama-available-p
           #:llama-version
           #:llama-abi-version
           #:llama-last-error
           #:log-level
           #:log-function

           #:llama-engine
           #:llama-engine-p
           #:engine-pointer
           #:engine-model-path
           #:load-engine
           #:free-engine
           #:ensure-engine

           #:complete
           #:complete-ex-available-p
           #:complete-stream-available-p
           #:grammar-parse-available-p
           #:llama-grammar
           #:llama-grammar-p
           #:parse-grammar
           #:free-grammar
           #:embed
           #:free-live-handles
           #:backend-names
           #:model-chat-template
           #:model-bos-token
           #:model-eos-token
           #:model-adds-bos-p
           #:model-adds-eos-p))

(in-package #:llama-cpp)
