# Runvil RAG

Collect text in a named, in-memory index and search across sections of one Runvil prompt. Each index has its own worker. On replay, the Pack rebuilds documents from saved writes and the Harness returns saved query answers. A live query waits for earlier writes.

```lua
rag.create("sources", {method = "lexical"})
rag.add("sources", "The board appoints the CEO.", {id = "minutes"})
local hits = rag.query("sources", "Who appoints the CEO?", {id = "minutes"})
return hits[1].text
```

Declare `uses: [rag]`. The [Pack reference](crates/plugin-rag/docs/plugin-rag.md) covers all six functions and limits. The default hybrid method combines BM25 with local CPU embeddings. See [native setup](NATIVE.md) for the runtime and verified model cache. Lexical retrieval works without either asset. Journal records retain full source text and returned passages, including after clearing an index.

Link `plugin-rag` with default features disabled and register `runvil_plugin_sdk::entry::<plugin_rag::Rag>` on a Host using Plugin contract 0.15. Pass startup and attachment configuration through the `runvil/rag` entry in `HostResources` (`prefetch_dir`, `hub`, `embeddings_dir`, `runtime_path`, and `download_policy`). Attachment reads only its own `HostResources` and never inherits load-time `hub` credentials. Never place a token in prompt input.

Run `cargo test --locked --workspace --all-features` for the offline suite. The native workflow also exercises real model downloads, replay, and offline use.
