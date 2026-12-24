(defsystem "llama-cpp"
  :version "0.3.1"
  :description "CFFI + native overlays for ggml-org/llama.cpp (linux/amd64 and windows/amd64 are CUDA+Vulkan)"
  :author "Nikolai Matiushev"
  :license "MIT"
  :defsystem-depends-on ("asdf-native")
  :depends-on ((:version "concurrency-protocol" "0.2.0")
               "cffi"
               (:version "process-protocol" "0.8.0")
               "trivial-garbage")
  :serial t
  :pathname "src"
  :components ((:file "package")
               (:file "conditions")
               ;; $LLAMA_CPP_NATIVE, lib/<os>-<arch>-$LLAMA_CPP_FLAVOR/, native/ (overlay),
               ;; lib/<os>-<arch>/ (checkout). Dependencies first, each by absolute path.
               ;; CUDA user-mode runtime (GPU overlays only). Never libcuda / nvcuda (driver).
               ;; Not on darwin: no CUDA there, the optional misses only warn (llama-cpp#44).
               (:native-library "cudart" :if-feature (:not :darwin) :versions ("12") :names (:windows ("cudart64_12.dll"))
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/") :optional t)
               (:native-library "cublasLt" :if-feature (:not :darwin) :versions ("12") :names (:windows ("cublasLt64_12.dll"))
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/") :optional t)
               (:native-library "cublas" :if-feature (:not :darwin) :versions ("12") :names (:windows ("cublas64_12.dll"))
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/") :optional t)
               ;; ggml core. Linux / Windows backends (ggml-cpu-<variant>, ggml-cuda,
               ;; ggml-vulkan) are GGML_BACKEND_DL modules, not components: LOAD-BACKENDS
               ;; (ffi.lisp) loads them from libggml's directory at run time, and one
               ;; whose driver is missing is skipped (llama-cpp#28). darwin links
               ;; Metal + BLAS + CPU into libggml.
               (:native-library "ggml-base"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/"))
               (:native-library "ggml-metal"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/") :optional t)
               (:native-library "ggml-blas"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/") :optional t)
               (:native-library "ggml"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/"))
               ;; Required: a broken overlay fails at load, not at first use.
               (:native-library "llama"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/"))
               (:native-library "llamastack"
                :env "LLAMA_CPP_NATIVE" :directories ("lib/{pair}-{env:LLAMA_CPP_FLAVOR}/")
                :system t)
               (:file "ffi")
               (:file "api"))
  :in-order-to ((test-op (test-op "llama-cpp/tests")))
  ;; Overlays: lib/<os>-<arch>/ per platform, every file in it (backend modules too).
  :properties (:cl-repo (:provides ("llama-cpp"))))

(defsystem "llama-cpp/tests"
  :depends-on ("llama-cpp" (:version "rove" "0.15.1") (:version "rove-fixtures" "0.1.2"))
  :pathname "tests"
  :serial t
  :components ((:file "package")
               (:file "api-test")
               ;; llama-cpp#17: COMPLETE :grammar in a child SBCL (LLAMA_CPP_TEST_MODEL).
               (:file "grammar-test")
               (:file "grammar-eog-test")
               ;; llama-cpp#18: exit with a live engine (same child SBCL).
               (:file "exit-test")
               ;; llama-cpp#16: the GGUF's raw chat template.
               (:file "chat-template-test")
               ;; llama-cpp#24 / #22 / #46: UTF-8 pieces, step-wise COMPLETE, LOG-FUNCTION.
               (:file "stream-test"))
  :perform (test-op (o c)
             (unless (symbol-call :rove :run c)
               (error "tests failed for ~A" (component-name c)))))
