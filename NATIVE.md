# Local CPU embeddings

The host supplies an absolute `runtime_path` and `embeddings_dir`. Each attachment has a lazy tokenizer and a CPU session shared across its indexes. The first successful native load selects one library for the process. An attachment choosing a different binary fails on first semantic use. Restart the application to change binaries. Lexical indexes and help work without either dependency.

## Package the runtime

Use PowerShell 7.2 or later in the release job before signing and archiving the host. Agent packages the library and both notices under `runvil-runtime/` next to its executable, keeping generic library names out of shared binary directories.

```powershell
./scripts/install-runtime.ps1 -Destination ./dist/runvil-runtime
```

The script verifies the archive SHA-256 against the [official 1.31.1 release](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.1) and stages the CPU library, its MIT license and third-party notices. For an offline build, use `-Archive` with an already downloaded release file. Keep the two notices with the executable. The packaged library must reside in a trusted application location, outside of writable prompt workspaces and the model cache.

| Package target | Path relative to the Agent executable directory |
|---|---|
| Windows x64 | `runvil-runtime/onnxruntime.dll` |
| Linux glibc x64 | `runvil-runtime/libonnxruntime.so` |
| macOS arm64 | `runvil-runtime/libonnxruntime.dylib` |

Native CI tests a fresh model install, opens the installed pair in a separate process with downloads disabled, then checks the Linux package in Debian with networking disabled and a read-only cache. Windows needs a compatible Visual C++ runtime. macOS packaging needs library signing and validation under the application's actual release identity. CI uses an ad hoc signature and cannot establish release signing or notarization. Other platforms can still use lexical retrieval.

## Model and cache

The [compiled manifest](crates/plugin-rag/src/embedding/model.rs) pins the English [BAAI BGE-small-en-v1.5 model](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT, Beijing Academy of Artificial Intelligence), using [Xenova's quantized ONNX conversion](https://huggingface.co/Xenova/bge-small-en-v1.5/tree/ea104dacec62c0de699686887e3f920caeb4f3e3) and tokenizer. Preserve upstream model attribution and licensing if you redistribute the files. The application does not bundle weights.

Place both files inside the host's `embeddings_dir`, preserving the paths below. The model cache contains downloadable assets only. It never stores indexed documents or embeddings.

```text
bge-small-en-v1.5-int8/ea104dacec62c0de699686887e3f920caeb4f3e3/
    onnx/model_quantized.onnx
    tokenizer.json
```

The total is 34,725,822 bytes. For automatic installation, the trusted application passes `{"ragPrefetch":"/absolute/cache/path"}` in the startup document to `Plugin::load_with`. Agent does this for a fresh online run or daemon. The loaded Plugin starts one worker, shared by all Hosts using that directory. Loading, attaching and lexical work can proceed immediately. A live semantic or hybrid worker waits for acquisition. The CPU session is still lazy.

The Plugin checks each file's pinned length and SHA-256 before publishing the pair. Sessions verify the exact bytes they load. A read-only preinstalled cache needs no lock file. An interrupted install keeps its progress under `.<revision>.partial` beside the final directory. Unload cancels and joins the worker. The next acquisition rechecks complete files and requests the remaining bytes of partial files with HTTP Range. Unsupported ranges or a failed digest after resuming trigger a fresh full transfer. Only verified pairs become visible to readers.

Omit `ragPrefetch` for offline startup, help, checks and recorded playback. The separate attachment setting `download_policy = "on_demand"` lets live semantic work install missing files or retry a failed startup. The default `cache_only` never starts a transfer. Replay cannot authorize a download. A trusted host may pass `{"rag":{"base_url":"https://mirror.example/hub","token":"..."}}` in startup credentials. The optional token is never forwarded outside the approved root. Omit `rag` for anonymous access to the public Hub.

## Native acceptance

Run these tests separately from the network-independent suite. PowerShell example for an empty cache and the public Hub follows.

```powershell
$env:RUNVIL_TEST_RUNTIME = ./scripts/install-runtime.ps1 -Destination ./target/native/runvil-runtime
$env:RUNVIL_TEST_CACHE = Join-Path $PWD "target/model-cache"
$env:RUNVIL_TEST_ONLINE = "1"
cargo test --release --locked -p plugin-rag embedding::tests::native_smoke -- --ignored --nocapture
Remove-Item Env:RUNVIL_TEST_ONLINE
cargo test --release --locked -p plugin-rag embedding:: -- --include-ignored --nocapture --test-threads=1
```

The benchmark measures 25 batches of eight 900-character passages with four intra-op threads and one inter-op thread. Set `RUNVIL_TEST_SPIN=1` for a comparison against the default idle-friendly configuration. Results are machine specific. Dynamic quantization can couple adjacent inputs, so every document starts its own batch and every query runs alone. The journal preserves original query results across runtime and machine changes.
