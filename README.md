# Runvil RAG

Collect text in a named, in-memory index and search across sections of one Runvil prompt. Each index has its own worker. On replay, the Pack rebuilds documents from saved writes and the Harness returns saved query answers. A live query waits for earlier writes.

```lua
rag.create("sources", {method = "lexical"})
rag.add("sources", "The board appoints the CEO.", {id = "minutes"})
local hits = rag.query("sources", "Who appoints the CEO?", {id = "minutes"})
return hits[1].text
```

Declare `uses: [rag]`. The [Pack reference](crates/plugin-rag/docs/plugin-rag.md) covers all six functions and limits. The default hybrid method combines BM25 with local CPU embeddings. See [native setup](NATIVE.md) for the runtime and verified model cache. Lexical retrieval works without either asset. Journal records retain full source text and returned passages, including after clearing an index.

Link `plugin-rag` with default features disabled and register `runvil_plugin_sdk::entry::<plugin_rag::Rag>` on a Host using Plugin contract 0.14. Pass settings through the Host attachment and credentials through the trusted startup document. Never place a token in prompt input or attachment settings.

Run `cargo test --locked --workspace --all-features` for the offline suite. The native workflow also exercises real model downloads, replay, and offline use.
