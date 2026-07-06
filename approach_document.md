# SHL Assessment Recommender — Approach Document

**Candidate:** Palle Akshaya  
**Role:** AI Research Intern  
**Deployed URL:** https://shl-agent-cnrw.onrender.com

---

## 1. Problem Decomposition

The core challenge is translating a vague hiring intent into a grounded shortlist through dialogue. I decomposed this into four sub-problems:

- **When to clarify vs. recommend:** The agent should never recommend on a vague first message, but should not ask questions indefinitely either. I set a soft limit of 2-3 clarifying turns before committing to a shortlist.
- **What to retrieve:** With 377 catalog items, sending everything to the LLM exceeds context limits and degrades precision. I needed a retrieval step to surface only relevant assessments.
- **How to validate output:** LLMs can hallucinate URLs or names. I needed a hard validation layer to ensure every recommendation maps to a real catalog entry.
- **How to stay in scope:** The agent must refuse off-topic requests, general hiring advice, and prompt injection attempts without breaking the conversation flow.

---

## 2. Retrieval Setup

I implemented keyword-based retrieval (`search_catalog`) rather than embedding-based vector search. This was a deliberate trade-off:

**Why keyword search:**
- The SHL catalog uses precise, structured product names (e.g. "Java 8 (New)", "OPQ32r") that match well with exact or partial keyword overlap.
- No embedding model or vector database dependency — simpler to deploy, no cold-start latency, and no additional API costs.
- Fast enough for 377 items with no noticeable latency impact.

**Scoring logic:**
- Name word match: +8 points (strongest signal — if the user says "Java", a test named "Java 8" is almost certainly relevant)
- Test type (keys) match: +2 points
- Description match: +1 point
- Job level match: +1 point

Top 15 scoring items are passed to the LLM as context. This means the LLM only sees relevant assessments, not the full 377-item catalog.

**Trade-off acknowledged:** Keyword search fails on semantic queries (e.g. "assess leadership potential" may not match "OPQ32r" directly). A future improvement would be embedding the catalog descriptions and using cosine similarity for semantic retrieval.

---

## 3. Prompt Design

The system prompt is dynamically constructed per request — it includes the retrieved catalog subset, not a fixed static catalog. This ensures the LLM's recommendations are grounded in what was actually retrieved.

Key prompt design decisions:

- **Explicit JSON schema enforcement:** The model is instructed to return only a JSON object with `reply`, `recommendations`, and `end_of_conversation`. No markdown fences, no preamble.
- **Hard scope rules:** The prompt explicitly lists off-topic categories to refuse (general hiring advice, legal questions, salary questions) and instructs the model to treat prompt injection attempts as off-topic requests.
- **Clarification limit:** The prompt instructs the model to commit to a shortlist after 2-3 turns, or immediately if the user says "just give me recommendations." This prevents infinite clarification loops and respects the 8-turn cap.
- **Refinement handling:** The prompt explicitly instructs the model to update the existing shortlist when constraints change, rather than restarting.
- **End of conversation:** The model is instructed to set `end_of_conversation: true` and repeat the final shortlist when the user expresses satisfaction.

Temperature was set to 0.2 to reduce hallucination and improve JSON consistency.

---

## 4. Output Validation

After parsing the model's JSON response, every recommended item is validated against two lookup dictionaries built at startup:

- `CATALOG_BY_URL`: maps each catalog URL to its item
- `CATALOG_BY_NAME`: maps each lowercase name to its item

If a model-returned name or URL does not match any real catalog entry, it is silently dropped. This guarantees the hard eval rule — "items from catalog only" — is never violated even if the LLM hallucinates.

---

## 5. Agent Behavior Coverage

| Behavior | Implementation |
|---|---|
| Clarify vague queries | Rule 3 in system prompt; never recommend on turn 1 for vague input |
| Recommend with context | After 2-3 turns or on explicit user request |
| Refine on constraint change | Rule 5 in system prompt; update shortlist, not restart |
| Compare assessments | Rule 6; answer only from retrieved catalog data |
| Stay in scope | Rules 1 & 2; refuse off-topic and prompt injection |
| end_of_conversation | Set to true on user satisfaction or final refusal |

---

## 6. What Didn't Work

- **Static catalog truncation:** Initially, the first 8000 characters of the catalog were passed as context. Since the catalog is alphabetically ordered, this caused .NET assessments to dominate all recommendations regardless of the query. Fixed by implementing keyword-based retrieval.
- **Inconsistent JSON output:** The model occasionally wrapped its response in markdown code fences or added text before the JSON object. Fixed by implementing `extract_json()` which strips fences and uses regex fallback to locate the JSON object.
- **Over-clarification:** Early prompts caused the agent to ask too many questions before recommending. Fixed by adding an explicit turn limit instruction and a "just give me recommendations" trigger.

---

## 7. Evaluation Approach

I tested against the 10 provided conversation traces (C1–C10) by manually replaying user turns against the deployed endpoint and checking:

- Schema compliance on every response
- Recommendations contain only real catalog URLs
- Agent clarifies before recommending on vague queries
- Agent correctly sets `end_of_conversation: true` on satisfaction

I also tested edge cases:
- Off-topic request ("What salary should I offer?") → agent refuses politely
- Prompt injection attempt → agent refuses and redirects
- User says "just give me your best recommendations" mid-conversation → agent commits immediately

---

## 8. Stack Justification

| Component | Choice | Reason |
|---|---|---|
| LLM | Groq (llama-3.1-8b-instant) | Free tier, low latency, fits 30s timeout |
| API Framework | FastAPI | Fast, async-ready, automatic schema validation |
| Retrieval | Keyword search (custom) | No dependencies, sufficient for structured catalog |
| Deployment | Render (free tier) | Simple GitHub integration, public HTTPS URL |
| AI Assistance | Claude (Anthropic) | Used for code review and prompt refinement |

---

## 9. Known Limitations & Future Improvements

- **Semantic retrieval:** Replace keyword search with sentence embeddings (e.g. `sentence-transformers`) + FAISS for better recall on semantic queries like "assess leadership potential."
- **Cold start latency:** Render free tier spins down after inactivity, causing up to 50 second delay on first request. Upgrade to paid tier or use a keep-alive ping for production.
- **Multi-language queries:** Current keyword search is English-only. Catalog has multilingual assessments; query language detection could improve recommendations.
