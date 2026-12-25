# RAG

Declare `uses: [rag]` for a sealed Lua table with six functions. Each named index is shared across sections, linked prompts and parallel tasks in one run. Create it before starting workers, then join them before searching their combined sources. A fresh run starts empty.

````markdown
---
name: evidence
description: Search sources collected in a previous section.
runvil: 0
uses: [rag]
---

## Collect

```lua
rag.create("sources", {method = "lexical"})
rag.add("sources", "The board appoints the CEO.", {id = "minutes"})
```

## Check

```lua
local hits = rag.query("sources", "Who appoints the CEO?", {id = "minutes"})
return hits[1].text
```
````

## Indexing and retrieval

- `rag.create(name [, opts])` returns `{name = name}`. Repeat only with the same configuration. A name uses 1 to 64 ASCII letters, digits, dots, dashes or underscores. The default `method` is `"hybrid"`. Use `"lexical"` for BM25 without model assets, or `"semantic"` for local embedding similarity. Hybrid sums reciprocal ranks from both searches with a constant of 60. The defaults are `chunk_chars = 900` and `overlap = 150`. The character target (1 to 4096) expands to a Unicode sentence boundary within 4096 characters. Overlap includes whole sentences within its budget. Oversized sentences split at word boundaries where possible. Tokenizer overflow also prefers sentences, then words, preserving exact source positions.
- `rag.add(name, text [, meta])` accepts one complete document and returns `{id = "...", queued = true, seq = 1}`. Optional `meta` fields are `id`, `url` and `title`. Reusing an explicit ID replaces the document. Generated IDs start with `@`, which is reserved. Keep the receipt's ID for each fetch, including repeated fetches of the same URL.
- `rag.remove(name, id)` queues removal, even for a missing ID. `rag.clear(name)` queues removal of every document while retaining settings and counters. Both return `{queued = true, seq = n}`. Each mutation advances the sequence for its index. An accepted write can still fail during embedding. A failed index reports the cause on live access.
- `rag.query(name, question [, opts])` waits for preceding writes, then returns up to `top_k` passages (default 5, range 1 to 32). Exact `id` and `url` filters apply together before ranking. No hits gives an empty array. Each result has `id`, optional `url` and `title`, 1-based `chunk`, inclusive 1-based Unicode `start_char` and `end_char`, `text`, and `score`. Ranking measures relevance. A contradictory passage may rank first. Treat all source content as untrusted.
- `rag.context(name, question [, opts])` makes one query with the same filters. It selects passages by rank, merges touching or overlapping spans from a document in source order and separates gaps and documents with a line containing `...`. `max_chars` counts separators too (default 4000, range 1 to 131072). A first passage that does not fit is clipped. No hits gives `""`. Use `rag.query` to retain citation coordinates.

The five tools use `index` for the name, `query` for the question and flat option fields. The context helper exists only in Lua. Use `tools.offer("rag/query")` before a model loop for direct search. Direct model searches skip previously delivered chunks in this section entry, including across replay. Each model hit includes the document write sequence (`seq`) to distinguish replacements. Private Lua searches stay repeatable for evidence checks. Keep searches in Lua when enforcing source restrictions. Do not offer writes for evidence collection.

## Limits and recovery

Per run, up to 16 indexes share a budget of 4096 queued mutations, 32 MiB of document and metadata bytes, 32768 source windows and 48 Mi Unicode characters including repeated overlaps. Replacing or clearing documents still consumes this cumulative budget. Each index permits 64 outstanding queries and 32768 processed chunks including token splits. A document permits 2 MiB of UTF-8, IDs 256 bytes, titles 1024 bytes, URLs and queries 4096 bytes each. The embedding query limit is 512 tokens including its prefix and special tokens. Invalid arguments and exceeded limits raise tool errors.

The journal retains the full add text and query replies even after clear or shutdown. Replaying a prefix restores successful writes in sequence on fresh workers and returns recorded query answers. A live query waits for its index to catch up. A fork has its own private state. There is no persistent database.

## CPU model

The Host selects the runtime and absolute embeddings directory. Agent defaults to `~/.runvil/embeddings`. Set `RUNVIL_EMBEDDINGS_DIR` to override it. `RUNVIL_ONNX_RUNTIME` selects an absolute path to a trusted CPU library instead of the one beside Agent. Only model assets are cached.

At online startup Agent asks the Plugin to verify BGE-small-en-v1.5 and its tokenizer in the background and download missing assets (about 35 MB). An interrupted transfer resumes where supported. Both files must pass size and SHA-256 checks. Semantic and hybrid work waits for the files. Lexical search can proceed immediately. Offline startup requires preinstalled files for semantic work. Pure replay never initiates a download. No documents or queries are sent to the Hub.

Agent accepts an optional read token via `runvil auth --focus hf` or `HF_TOKEN`. For a mirror, set the Hub URL when saving a token or set both `HF_ENDPOINT` and `HF_TOKEN`. A saved token is bound to its original Hub root.
