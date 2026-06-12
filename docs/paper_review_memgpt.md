# Paper Review: MemGPT — Towards LLMs as Operating Systems

**Paper:** Packer, C., et al. (2023). "MemGPT: Towards LLMs as Operating Systems." arXiv:2310.08560.  
**Reviewer:** ML Engineer, Mindly  
**Style:** DS Talks Siberia

---

## The One-Liner

LLMs are good at reasoning but terrible at managing their own context window. MemGPT treats the context window like a memory hierarchy (fast/slow, hot/cold) and gives the LLM OS-like interrupts to manage it.

---

## What Problem Does It Solve?

LLMs have a fixed context window (4k–128k tokens). If a conversation exceeds that window, the model forgets the middle — literally the "lost in the middle" problem (Liu et al., 2023). Existing solutions either:
- Stuff everything (expensive, hits context limits)
- Summarize periodically (loses detail, summaries get re-summarized into blur)
- Use RAG on everything (no structure, no concept of "this is important, that's not")

MemGPT says: LLMs need an **operating system** for their own memory.

---

## The Core Idea

MemGPT introduces a **hierarchical memory system**:

```
┌─────────────────────────────────────┐
│         Main Context (LLM)           │  ← "RAM" — what the LLM sees
│  ┌──────────┐  ┌──────────────────┐  │
│  │ System   │  │  Working Context │  │
│  │(persona, │  │  (recent chat    │  │
│  │  rules)  │  │   history)       │  │
│  └──────────┘  └──────────────────┘  │
├─────────────────────────────────────┤
│         External Context             │  ← "Disk" — stored outside
│  ┌──────────┐  ┌──────────────────┐  │
│  │ Archival  │  │ Recall Storage   │  │
│  │ Storage   │  │ (conversation    │  │
│  │(core      │  │  history,        │  │
│  │  facts)   │  │  searchable)     │  │
│  └──────────┘  └──────────────────┘  │
└─────────────────────────────────────┘
```

The LLM doesn't just generate text — it also emits **function calls** (OS-like system calls) to manage memory:
- `heartbeat()`: "I'm idle, do I need to recall something?"
- `conversation_search()`: "Find that thing the user said 3 weeks ago"
- `archival_memory_insert()`: "This is important, save it permanently"
- `archival_memory_search()`: "What do I know about X?"

This is the key insight: **let the LLM decide when to remember, what to remember, and when to retrieve**. Don't guess with embedding similarity alone.

---

## Why This Matters for Mindly

| Mindly Requirement | MemGPT Approach | Our Approach |
|--------------------|----------------|--------------|
| Cross-session recall | LLM calls `conversation_search()` proactively | Embedding-based retrieval on every turn |
| Do-not-probe | Archival memory with metadata filters | SQLite DNP table + filtering in context builder |
| Forgetting | Delete from archival storage | Hard delete from ChromaDB + SQLite |
| Persona switching | System prompt swap + shared archival storage | Same — system prompt swap + shared vector store |

**What MemGPT does better:** The LLM can *decide* when to look up memories, rather than us always stuffing top-5 embeddings into context. This could reduce noise and cost.

**What our approach does better:** Simpler, more predictable, no function-calling overhead, works with any LLM (not just those with tool-use support), easier to debug.

---

## The "Aha" Moment

The paper's key demonstration is the "memorize and recall" game: the user says 100 facts, then asks about fact #97. Vanilla GPT-4 fails (context overflow). MemGPT stores facts in archival memory, retrieves the right one, answers correctly. This is exactly the Mindly use case — a client shares facts over months, then asks "remember what I said about my mother's health?"

---

## Limitations

1. **Requires tool-use capable LLM.** The function-calling loop needs an LLM that can emit structured tool calls. Not all models support this (yet).
2. **Latency overhead.** Each memory operation adds 1-2 LLM calls. For real-time chat, this might be too slow.
3. **Complexity.** The OS metaphor is elegant but the implementation is non-trivial. For an MVP, it's overkill.
4. **Consolidation is hand-waved.** The paper talks about memory consolidation but doesn't give a concrete algorithm.

---

## What We Borrowed

Even without implementing MemGPT wholesale, we borrowed several ideas:

1. **Hierarchical memory**: Our `Chromadb` (vector) + `SQLite` (structured) mimics the archival/recall distinction.
2. **Importance weighting**: MemGPT uses importance scores to decide what stays in main context. We store `importance` metadata and rank retrieval by it.
3. **Do-not-probe as a first-class memory type**: MemGPT doesn't discuss this, but the OS metaphor supports it naturally — some pages are "read-only" or "restricted access."

---

## Verdict

MemGPT is a *must-read* for anyone building LLM agents with memory. The OS metaphor is not just clever — it's the right abstraction. For production systems at scale, something like MemGPT (or its successor Letta) is probably the right long-term architecture.

For an MVP like ours, a simpler hand-rolled approach is justified: we need to ship, learn, and iterate. But the design doc should acknowledge that Phase 2 likely migrates toward MemGPT-like architecture, especially when the agent needs proactive recall (not just reactive Q&A).

**Rating: 9/10** — Changes how you think about LLM memory. Loses one point for complexity and for punting on consolidation.

---

## References

- MemGPT paper: <https://arxiv.org/abs/2310.08560>
- Letta (successor): <https://docs.letta.com/>
- Lost in the Middle (Liu et al., 2023): <https://arxiv.org/abs/2307.03172>
