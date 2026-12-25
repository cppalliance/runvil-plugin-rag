# Search the collected sources

`rag.query("sources", claim, {id = receipt.id, top_k = 3})` restricts results to one fetch. Use both ID and URL when both must match. Offsets are inclusive, 1-based Unicode character positions. Scores measure relevance, including to contradictory evidence. The result of a replayed query is the original answer.

Direct model calls share a history for each index and section entry. They skip previously delivered chunks before filling the requested count. An empty array means there are no new matching chunks. Model hits include the add sequence to distinguish document replacements. Replay restores the history. Lua lookups remain repeatable for internal checks.
