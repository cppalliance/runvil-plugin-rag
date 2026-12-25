# Create an index

Call `rag.create("sources", {method = "lexical"})` before fanout. The index is shared throughout the run. The default hybrid method requires the local embedding model on first use. Use the same options when repeating a creation.

Chunk size is a Unicode character target. Windows grow to finish a sentence within 4096 characters. Only whole sentences within the overlap budget repeat. Very long inputs split at sentence boundaries, then word boundaries when possible, including when the embedding token limit applies.
