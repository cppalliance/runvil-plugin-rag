# Create an index

Call `rag.create("sources", {method = "lexical"})` before fanout. The index is shared throughout the run. The default hybrid method requires the local embedding model on first use. Use the same options when repeating a creation.
