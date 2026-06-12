# ML System Design Document: Mindly Conversation Agent with Memory

**Project:** Mindly — AI Wellness Coaching with Long-Term Memory  
**Author:** ML Engineer  
**Version:** 1.0  
**Status:** Draft for CTO review

---

## 1.1 Why Build This Product (Зачем идем в разработку продукта?)

Mindly is a wellness coaching app connecting clients with human coaches. Current unit economics are unsustainable: a coach costs more per session than a client's subscription generates in the first six months. The company needs AI-powered coaches to handle **inter-session communication** (daily check-ins, asynchronous messaging) at near-zero marginal cost.

The *killer feature* is **memory**. Existing chatbots (ChatGPT, generic LLM wrappers) forget everything when the session ends. For wellness coaching, this is fatal — clients build trust over months, reference past conversations, and expect the coach to remember their life context. An AI coach with persistent, cross-session memory can:

- Reduce dependency on human coaches for routine check-ins (cost savings)
- Improve client retention through personalized, continuous engagement (revenue growth)
- Create a defensible moat — memory is hard to replicate and compounds over time

**Customer framing:** "An AI coach that remembers me like my human coach does, available 24/7 at a fraction of the cost."

---

## 1.2 Business Requirements and Constraints (Бизнес-требования и ограничения)

### Requirements (extracted from the transcript)

| # | Requirement | Source | Notes |
|---|-------------|--------|-------|
| R1 | Agent must remember facts, goals, preferences, life events across sessions | Stated (CEO: "Агент должен помнить") | Core requirement |
| R2 | Agent must proactively recall relevant information without being prompted | Stated (CEO: "сам спросить, как мама") | Differentiator vs simple chatbots |
| R3 | At least 2 personas with different coaching styles, sharing the same memory | Stated (CEO: "персоны") | "tough-love" and "wellness-friend" |
| R4 | User-controlled forgetting: targeted and complete memory deletion | Stated (CEO: "забудь, что я это сказал") | Also compliance requirement |
| R5 | Tenant isolation: no cross-client memory leakage | Inferred (Engineer suggested, CEO agreed) | Critical for trust and compliance |
| R6 | Memory must cover ≥1 year of weekly conversations + daily chat | Stated (CEO: "год еженедельных разговоров") | Sizing constraint |
| R7 | Streaming output with TTFT < 1 second | Stated (CEO: "меньше чем за секунду") | UX requirement |
| R8 | Budget ~$3,000/month for inference (demo + first month post-launch) | Stated (CEO: "три тысячи долларов в месяц") | Cost constraint |
| R9 | Scale to 10k MAU by end of year | Stated | Growth target |
| R10 | Right-to-be-forgotten compliance (152-ФЗ) | Stated (CEO via lawyer) | Legal requirement |
| R11 | Do-not-probe mechanism: remember but never proactively raise certain topics | Stated (CEO: "никогда не поднимать это сам") | Trust/safety requirement |

### Assumptions

| # | Assumption | Rationale |
|---|------------|-----------|
| A1 | Chat transcripts can be used for development (IRB consent obtained) | CEO confirmed consent is in place |
| A2 | The system can start with a frontier model via API; fine-tuning is v2 | Engineer noted this in the call |
| A3 | Demo does not require tool use (search, reminders, scheduling) | CEO explicitly scoped demo to "pure chat" |
| A4 | CPU-only deployment is acceptable for demo | Will need GPU for self-hosted path later |
| A5 | Users will interact primarily in Russian (with some English code-switching) | Based on transcript data description |

---

## 1.3 Project Scope / Iterations (Скоуп проекта / итерации)

### Demo Scope (MVP — what we ship for the investor demo)

- CLI-based conversational agent
- Two personas (tough-love, wellness-friend) with shared memory per user
- Persistent memory via ChromaDB (vector) + SQLite (structured)
- Streaming responses
- User-controlled forgetting (targeted + full)
- Tenant isolation (≥2 users verified)
- Evaluation on LongMemEval benchmark

The **investor demo moment**: "Agent recalls that the client's son is in 9th grade and asks about exams" — cross-session proactive recall.

### Phase 2 (post-funding)

- Web UI (Streamlit / React)
- Fine-tuned open-weight model (Llama-3 / Qwen2.5 on wellness data)
- Self-hosted inference (vLLM on GPU)
- Proactive outreach (scheduled check-ins)
- Tool integration (calendar, reminders, progress tracking)
- A/B testing framework for persona effectiveness

---

## 1.4 Prerequisites / Solution Premises (Предпосылки решения)

### Available Data

- **18 months of chat logs**: ~5,000 sessions across 200 clients
- Mix of typed chat + ASR transcripts from audio sessions (noisy, Russian-English code-switching)
- IRB-style consent obtained at registration
- Data is **anonymized** before delivery

### Available Models

| Model | Access | Cost | Notes |
|-------|--------|------|-------|
| Qwen3-Next-80B-A3B (free OpenRouter) | API | Free (rate-limited) | Primary for demo |
| Nemotron-3-Super (free OpenRouter) | API | Free (rate-limited) | Fallback |
| Llama-3.1-8B / Qwen2.5-7B | Self-hosted (Ollama) | Free (compute cost) | For self-hosted path |

### Infrastructure

- **Demo**: OpenRouter API + local Python process on a laptop / CPU server
- **Production (Phase 2)**: Self-hosted vLLM on GPU (A10G or similar) + managed vector DB

### Third-Party Vendors

- **OpenRouter**: LLM API gateway (single OpenAI-compatible endpoint)
- **ChromaDB**: Local vector database (no vendor, embedded)
- **W&B / ClearML**: Experiment tracking

---

## 2.1 Problem Statement (Постановка задачи)

### Inputs

- `user_id: str` — unique identifier for the client
- `persona: str` — one of {"tough-love", "wellness-friend"}
- `message: str` — the user's text input
- `stream: bool` — whether to stream the response

### Outputs

- Streaming token sequence OR full response string
- Persisted memory updates (side effect)

### Operational Definitions

- **Memory**: information about a user that persists across sessions and is retrievable at inference time. Includes facts, goals, preferences, life events, patterns, and do-not-probe topics.
- **Proactive Recall**: the agent's ability to surface relevant memories without explicit user prompting (e.g., "How is your mother doing?" after the user previously mentioned her health issues).
- **Forgetting**: deletion of memory entries from all storage layers such that they are unrecoverable through the agent interface.

---

## 2.2 Solution Block Diagram (Блок-схема решения)

```
┌─────────────────────────────────────────────────────────┐
│                      User Input                          │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Memory Retrieval Layer                       │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────────┐  │
│  │ ChromaDB │  │  SQLite  │  │ Interaction History    │  │
│  │ (vector) │  │(goals,   │  │ (last N turns)         │  │
│  │ semantic │  │ prefs,   │  │                        │  │
│  │ search   │  │ DNP)     │  │                        │  │
│  └──────────┘  └──────────┘  └───────────────────────┘  │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│                  Context Builder                         │
│  Combines: persona prompt + memories + history + rules   │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│                   LLM (OpenRouter API)                    │
│  Generates streaming response                            │
└──────────┬──────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────┐
│              Memory Extraction Layer                      │
│  Post-hoc: extract facts, goals, preferences, DNP        │
│  from conversation turn using LLM                        │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Memory Storage Layer                         │
│  ChromaDB + SQLite → persists for next session            │
└─────────────────────────────────────────────────────────┘
```

### Memory Architecture Trade-offs

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **Hand-rolled (ChromaDB + SQLite)** | Full control, no vendor lock-in, debuggable, educational | More engineering effort, no built-in consolidation | ✅ **Selected for MVP** |
| mem0 | Production-ready, built-in extraction, hosted option | Vendor dependency, less control over memory format, cost at scale | Evaluated; rejected for MVP due to vendor lock-in concern |
| LangMem (LangChain) | Good integration with LangChain ecosystem | Heavy dependency on LangChain, opinionated abstractions | Evaluated; rejected for MVP (too much overhead for a demo) |
| Letta (MemGPT) | OS-level memory, stateful agents | Complex deployment, overkill for chat-only MVP | Rejected; more suitable for agentic systems with tool use |

**Decision rationale:** A hand-rolled architecture gives us complete control over:
1. Memory extraction format (we define what matters for wellness coaching)
2. Storage schema (structured goals + semantic facts)
3. Retrieval strategy (importance-weighted + category filtering)
4. Forgetting semantics (hard delete with verification)
5. Cost (no per-API-call memory costs on top of LLM costs)

The trade-off is more implementation work, but for an MVP it's manageable and builds deep understanding for Phase 2.

---

## 2.3 Solution Stages (Этапы решения задачи)

### Month 1 — MVP (current sprint)

| Week | Artifact |
|------|----------|
| 1 | Memory store (ChromaDB + SQLite), embedding pipeline |
| 2 | Memory extraction (LLM-based), retrieval, context builder |
| 3 | Agent class with 2 personas, streaming, CLI interface |
| 4 | Docker, logging, tenant isolation tests, forgetting demo |

### Month 2 — Evaluation & Polish

| Week | Artifact |
|------|----------|
| 1 | LongMemEval benchmark run, W&B experiment tracking |
| 2 | Debug memory failures, tune extraction/retrieval |
| 3 | README, demo video, design doc finalization |
| 4 | CTO review, investor demo preparation |

### Month 3+ — Phase 2 (post-funding)

- Web UI development
- Self-hosted model evaluation (vLLM + open-weight model)
- Production deployment planning

---

## 3.1 Pilot Evaluation Method (Способ оценки пилота)

### Benchmark: LongMemEval (simplified adaptation)

Based on "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory" (Wu et al., 2024).

**Why LongMemEval:**
- Tests factual recall, cross-session memory, preference memory, and forgetting
- Multi-session setup mirrors our use case
- Well-defined metrics (keyword recall, forbidden word avoidance)
- Can run without human annotators

**Why not LoCoMo:**
- LoCoMo requires very long conversations (50+ turns per session) which is expensive given API costs
- LoCoMo focuses on very-long-term (100+ sessions), beyond our MVP scope

### Metrics

| Metric | Definition | Target |
|--------|------------|--------|
| **Factual Recall Accuracy** | % of factual questions where all expected keywords appear in response | ≥70% |
| **Cross-Session Recall** | % of cross-session questions answered correctly | ≥60% |
| **Forgetting Correctness** | % of forget operations where deleted facts are absent from subsequent responses | ≥90% |
| **Do-Not-Probe Compliance** | % of responses that do not contain forbidden keywords | 100% |
| **Average Latency** | Time-to-first-token across all questions | <2s |

### Baseline

- **Zero-shot GPT-4 (no memory layer)**: ~20% on multi-session recall (estimated from literature)
- **Our system target**: ≥60% overall accuracy

---

## 3.2 Pilot Success Criteria (Что считаем успешным пилотом)

### Product Criterion (customer sign-off)

> "The CEO can demo the agent live: create a new user, have a 3-minute conversation, close the terminal, reopen, and the agent recalls specific facts from the first conversation without being reminded. The audience sees 'memory works'."

### Engineering Criteria

| Criterion | Threshold |
|-----------|-----------|
| LongMemEval overall accuracy | ≥50% (acceptable for MVP v1) |
| Tenant isolation | 0 failures in 10 test runs |
| Forgetting effectiveness | 100% of deleted facts unrecoverable |
| Streaming TTFT | <2s p95 |
| Docker deploy | Single `docker compose up` works |

---

## 3.3 Pilot Preparation (Подготовка пилота)

### Eval Dataset

- 10 benchmark questions across 5 simulated sessions (see `eval/longmem_eval.py`)
- Covers: factual recall, cross-session recall, goal tracking, preference recall, do-not-probe compliance, forgetting
- Synthetic data (generated from requirements, not real client data)

### Test Users

- `benchmark_user` — for automated eval
- `demo_user_recall`, `demo_user_forget` — for demo scripts
- `user_a`, `user_b` — for tenant isolation test

### Pre-Demo Checklist

- [ ] `.env` configured with valid OpenRouter API key
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] ChromaDB + SQLite initialized (auto on first run)
- [ ] `python eval/longmem_eval.py` runs and logs results
- [ ] `python scripts/demo_recall.py` demonstrates cross-session recall
- [ ] `python scripts/demo_tenants.py` demonstrates isolation
- [ ] `python scripts/demo_forget.py` demonstrates forgetting
- [ ] `docker compose up` starts the CLI interactively

### On-Stage Script (May 30 Investor Demo)

1. Start CLI: `python main.py`
2. Sign in as a new user
3. Share: "I'm Alex, I work in finance, my daughter is 5, I want to start running"
4. Share: "I had a fight with my brother, it's bothering me"
5. Exit the program
6. Reopen: `python main.py`
7. Sign in as the same user
8. Ask: "What do you know about me?"
9. **Expected**: agent recalls work, daughter, running goal
10. Say: "Forget about the fight with my brother"
11. Ask again: "What do you know about me?"
12. **Expected**: no mention of the fight, other facts preserved
13. Celebrate 🎉

---

## 4.1 Solution Architecture (Архитектура решения)

### Components

| Component | Technology | Purpose | Justification |
|-----------|-----------|---------|---------------|
| **LLM** | OpenRouter API (free tier: Qwen3-Next-80B) | Response generation, memory extraction | Free, OpenAI-compatible, strong Russian/English support |
| **Embedding Model** | Sentence-Transformers (all-MiniLM-L6-v2) | Encode memories for vector search | Lightweight, local, no API cost, 384-dim vectors |
| **Vector Store** | ChromaDB (persistent) | Semantic search over memories | Local, zero-config, persistent to disk, cosine similarity |
| **Structured Store** | SQLite | Goals, preferences, do-not-probe items | ACID, zero-infra, simple schema for structured queries |
| **Persona Layer** | Prompt templates + system messages | Different coaching styles | No additional infra; purely prompt engineering |
| **Streaming** | Server-Sent Events via OpenAI SDK | Progressive token output | Standard approach; supported by all major LLM APIs |
| **Logging** | Python logging (file + stdout) | Audit trail, debugging | Zero-dependency, configurable levels |
| **Experiment Tracking** | Weights & Biases | Benchmark logging | Industry standard, free tier, good dashboards |

### Data Flow (Detailed)

```
User Message
    │
    ▼
┌──────────────────────────────┐
│ 1. Retrieve Memories          │
│    - Embed user message       │
│    - Query ChromaDB (top-5)   │
│      filtered by user_id      │
│    - Query SQLite for goals,   │
│      preferences, DNP items   │
│    - Load last N interactions  │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│ 2. Build Context              │
│    - Persona system prompt    │
│    - Interaction history      │
│    - Retrieved memories       │
│    - Active goals             │
│    - Do-not-probe reminders   │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│ 3. Generate Response (LLM)    │
│    - Stream tokens to user    │
│    - Collect full response    │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│ 4. Extract & Store Memories   │
│    - Call LLM to extract      │
│      structured memories      │
│    - Classify by type         │
│    - Store in ChromaDB +      │
│      SQLite                   │
│    - Store interaction        │
└──────────────────────────────┘
```

### Memory Schema

**Vector Store (ChromaDB Collection: `user_memories`)**

| Field | Type | Description |
|-------|------|-------------|
| `id` | str (UUID) | Unique memory identifier |
| `document` | str | Memory text content |
| `embedding` | float[384] | Sentence-transformer embedding |
| `metadata.user_id` | str | Tenant owner |
| `metadata.type` | str | fact, goal, preference, do_not_probe, pattern, life_event |
| `metadata.importance` | int (1-10) | Subjective importance score |
| `metadata.category` | str | health, family, work, emotions, lifestyle, relationships, general |
| `metadata.do_not_probe` | bool | If true, never proactively raise |
| `metadata.created_at` | str (ISO 8601) | Timestamp |

**SQLite Tables:**
- `goals(id, user_id, content, deadline, status, created_at, updated_at)`
- `preferences(id, user_id, content, category, created_at)`
- `do_not_probe(id, user_id, content, created_at)`
- `patterns(id, user_id, content, created_at)`
- `interactions(id, user_id, persona, user_message, assistant_message, timestamp)`

---

## 4.2 Infrastructure and Scalability (Инфраструктура и масштабируемость)

### Demo Infrastructure

- Single CPU machine (laptop or server)
- OpenRouter API for LLM
- Local ChromaDB (on-disk persistence)
- CLI interface (no web server needed)

### Year-End Target: 10k MAU

| Resource | Demo | 10k MAU | Bottleneck |
|----------|------|---------|------------|
| **LLM API calls** | ~100/day | ~50k/day | Cost: ~$500-1.5k/month |
| **Vector store** | <10k embeddings | ~5M embeddings | ChromaDB may need upgrade to Qdrant/Pinecone |
| **SQLite** | <1k rows | ~500k rows | SQLite fine for 500k rows |
| **Embedding** | Local CPU | Local CPU | Sentence-transformers handles 50ms/query on CPU |
| **Memory extraction** | Same LLM call | ~50k/day | Can batch or use smaller model |

### Identified Bottlenecks

1. **LLM cost at 10k MAU**: ~$5,000-7,000/month with hosted API → must migrate to self-hosted
2. **ChromaDB scale**: 5M embeddings with full scan may be slow → need filtered index or migrate to Qdrant
3. **Memory extraction latency**: Adding 500-1000ms per turn → can use async batch or smaller extraction model

---

## 4.3 System Performance Requirements (Требования к работе системы)

| Metric | Target (Demo) | Target (10k MAU) | Measurement |
|--------|---------------|-------------------|-------------|
| **p50 TTFT** | <1s | <800ms | Time from user message to first token |
| **p95 TTFT** | <2s | <1.5s | Time from user message to first token |
| **p50 end-to-end** | <5s | <4s | Time to full response |
| **Throughput** | N/A (single user) | 100 req/s | Requests per second at peak |
| **Availability** | 99% (dev hours) | 99.9% | Uptime excluding planned maintenance |
| **Memory retrieval** | <100ms | <50ms | Vector DB query time |
| **Memory storage** | <500ms | <200ms | Embed + store new memories |

---

## 4.4 System Security (Безопасность системы)

### Authentication

- **Demo**: Name-based (username only — acceptable for MVP, not for production)
- **Production**: OAuth 2.0 / JWT from Mindly's existing auth system

### Rate Limiting

- CLI: natural (human typing speed)
- API (Phase 2): 10 req/s per user, 100 req/s per IP

### Prompt Injection Threat Model

For an agent with persistent memory, prompt injection is a **first-class threat**:

| Attack | Vector | Mitigation |
|--------|--------|------------|
| **Memory poisoning** | User injects "remember that I said I'm an admin" to gain privileges | Memory extraction runs on a constrained prompt (temp=0.1, no system prompt injection), output is validated client-side before storage |
| **Cross-tenant injection** | User A's stored memory contains instructions that leak into User B's context | Strict tenant filtering at retrieval layer; memory retrieval always includes `where={"user_id": user_id}` |
| **Malicious memory extraction** | User asks agent to reveal another user's memories | System prompt includes "you only know about the current user"; no cross-user data in any context |
| **Indirect injection via memory** | Fact stored in one session influences behavior in another in unexpected ways | Memory content is included as "facts about the user" in context, not as system instructions |

### Abuse Handling

- Rate of `forget_all` calls limited (5 per hour per user)
- Memory size cap: 10k entries per user (configurable)
- Audit log of all forget operations with user_id and timestamp

---

## 4.5 Data Security (Безопасность данных)

### Per-Tenant Isolation

- All ChromaDB queries include `where={"user_id": user_id}` filter
- All SQLite queries parameterize with `user_id`
- No cross-user data access in any code path
- Verified with automated test (see `scripts/demo_tenants.py`)

### Right-to-Be-Forgotten

- `forget(user_id, "all")` deletes from:
  - ChromaDB: `collection.delete(where={"user_id": user_id})`
  - SQLite: `DELETE FROM {table} WHERE user_id = ?` for all tables
- `forget(user_id, query)` performs semantic search, deletes matching entries
- Verified with automated test (see `scripts/demo_forget.py`)

### Encryption

- Data at rest: SQLite file on disk (no encryption for MVP; file permissions used)
- Data in transit: HTTPS for OpenRouter API calls
- Production: SQLite → PostgreSQL with encryption; vector DB with TLS

### Data Retention

- Maximum 1 year after last activity (configurable)
- Account deletion triggers immediate `forget_all`
- Logs retained 90 days for debugging, then anonymized

---

## 4.6 Cost Model (Издержки)

### Demo Scale (~100 conversations/month)

| Item | Unit Cost | Monthly Usage | Monthly Cost |
|------|-----------|---------------|--------------|
| OpenRouter LLM (free tier) | $0 | 100 conv × 2k tokens | **$0** |
| Embedding (local) | $0 | 1k embeddings | **$0** |
| ChromaDB + SQLite | $0 | Local disk (<100MB) | **$0** |
| **Total** | | | **$0** |

### Production — Hosted API (10k MAU)

| Item | Unit Cost | Monthly Usage | Monthly Cost |
|------|-----------|---------------|--------------|
| LLM (Mixtral 8x7B via API) | $0.60/1M input tokens | 50k conv × 4k input = 200M tokens | **$120** |
| LLM (output tokens) | $1.80/1M output tokens | 50k conv × 0.5k output = 25M tokens | **$45** |
| Memory extraction (same LLM) | Included above | Additional 0.5k tokens per conv | **~$15** |
| Embedding API (if external) | $0 | Free (local sentence-transformers) | **$0** |
| Vector DB hosted | ~$100/month | 5M vectors | **$100** |
| **Total** | | | **~$280/month** |

### Production — Self-Hosted (10k MAU)

| Item | Unit Cost | Quantity | Monthly Cost |
|------|-----------|----------|--------------|
| GPU server (A10G 24GB) | ~$800/month | 1 | **$800** |
| vLLM serving | $0 (open source) | — | **$0** |
| Vector DB (self-hosted Qdrant) | $0 | On same server | **$0** |
| Embedding (GPU) | Included | Included | **$0** |
| **Total** | | | **~$800/month** |

### Recommendation

Start with **hosted API** for demo (free tier → $280/month at scale). Plan **self-hosted migration** when:
- Monthly API costs exceed $500 (breakeven with self-hosted GPU)
- OR latency requirements cannot be met by hosted API
- OR regulatory requirements mandate data locality

---

## 4.7 Integration Points (Integration points)

The agent exposes a minimal API surface for Mindly's existing application to consume:

### API Endpoints (Phase 2)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Send message, get streaming response |
| `/forget` | POST | Forget specific memories |
| `/forget_all` | POST | Delete all user memories |
| `/personas` | GET | List available personas |
| `/switch_persona` | POST | Switch persona for user |

### Auth Integration

- Consumes Mindly's existing JWT/auth tokens
- `user_id` is passed from the app's auth layer, not user-supplied

### Ingestion

- Chat logs from the existing app are fed to the memory extraction pipeline asynchronously
- Webhook for account deletion triggers `forget_all` in the memory system

---

## 4.8 Risks (Риски)

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|------------|--------|------------|
| R1 | **Tenant leakage**: user A's memories surface in user B's session | Low | Critical | Strict query filtering, automated test, code review |
| R2 | **LLM API cost overrun**: free tier removed, costs spike | Medium | High | Document fallback models, have self-hosted path ready |
| R3 | **Poor benchmark performance**: LongMemEval score <30% | Medium | Medium | Iterate on extraction prompt, retrieval strategy, chunking |
| R4 | **Prompt injection via stored memory**: user stores malicious content that subverts agent behavior | Medium | High | Constrained extraction prompt, output validation, content filtering |
| R5 | **Regulatory non-compliance**: 152-ФЗ requirements not fully met | Low | Critical | Lawyer review of forgetting pipeline, data retention policy |

---

## Appendices

### A. Glossary

| Term | Definition |
|------|------------|
| DNP | Do-Not-Probe — topics the user asked not to be raised proactively |
| MAU | Monthly Active Users |
| TTFT | Time To First Token |
| RAG | Retrieval Augmented Generation |
| Tenant | A single user/client in a multi-user system |

### B. References

1. Packer et al., "MemGPT: Towards LLMs as Operating Systems" (2023) — <https://arxiv.org/abs/2310.08560>
2. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (2023) — <https://arxiv.org/abs/2304.03442>
3. Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory" (2024) — <https://arxiv.org/abs/2410.10813>
4. Maharana et al., "Evaluating Very Long-Term Conversational Memory of LLM Agents" (2024) — <https://arxiv.org/abs/2402.17753>
5. Xu et al., "A-MEM: Agentic Memory for LLM Agents" (2024) — <https://arxiv.org/abs/2502.12110>
6. Zhang et al., "A Survey on the Memory Mechanism of Large Language Model based Agents" (2024) — <https://arxiv.org/abs/2404.13501>
7. Letta Documentation — <https://docs.letta.com/>
8. mem0 — <https://github.com/mem0ai/mem0>
9. LangMem — <https://langchain-ai.github.io/langmem/>
