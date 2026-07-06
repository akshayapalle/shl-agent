# SHL Assessment Recommender Agent

A conversational AI agent that helps hiring managers find the right SHL assessments through natural dialogue. Built as part of the SHL AI Intern take-home assignment.

**Live API:** https://shl-agent-cnrw.onrender.com

## What it does

Takes a hiring manager from a vague intent ("I need to hire a Java developer") to a grounded shortlist of SHL assessments through conversation. The agent clarifies when needed, recommends only when it has enough context, refines results when constraints change, and compares assessments using catalog evidence only.

## API Endpoints

### GET /health
Returns service status.
```json
{"status": "ok"}
```

### POST /chat
Takes a stateless conversation history and returns the agent's next reply plus recommendations when ready.

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "I need to hire a Java developer"},
    {"role": "assistant", "content": "What seniority level are you targeting?"},
    {"role": "user", "content": "Mid-level, around 4 years experience"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are 5 assessments that fit a mid-level Java developer.",
  "recommendations": [
    {
      "name": "Java 8 (New)",
      "url": "https://www.shl.com/products/product-catalog/view/java-8-new/",
      "test_type": "Knowledge & Skills"
    }
  ],
  "end_of_conversation": false
}
```

## How it works

### 1. Keyword-based RAG Retrieval
Instead of sending all 377 catalog items to the LLM, the agent searches for relevant items using keyword scoring:
- Assessment name match: +8 points
- Test type match: +2 points  
- Description match: +1 point
- Job level match: +1 point

Top 15 matching items are passed as context to the LLM — this is the "Retrieval" in RAG.

### 2. Conversational Agent Logic
The agent follows strict rules via system prompt:
- Never recommends on the first vague message — always clarifies first
- Asks one clarifying question at a time
- Commits to a shortlist after 2-3 turns
- Updates recommendations when constraints change mid-conversation
- Refuses off-topic questions and prompt injection attempts

### 3. Output Validation
Every recommendation returned by the LLM is validated against two lookup dictionaries (`CATALOG_BY_URL` and `CATALOG_BY_NAME`) built from the real catalog at startup. If a name or URL doesn't exist in the catalog, it's silently dropped — preventing hallucinated recommendations.

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| LLM | llama-3.1-8b-instant (Groq) | Free tier, low latency |
| Framework | FastAPI | Fast, schema validation built-in |
| Retrieval | Keyword search (custom) | No dependencies, works well for structured catalog |
| Deployment | Render (free tier) | Simple GitHub integration, public HTTPS |

## Setup

```bash
git clone https://github.com/akshayapalle/shl-agent.git
cd shl-agent
pip install -r requirements.txt
```

Add your Groq API key to a `.env` file:
```
GROQ_API_KEY=your_key_here
```

Download and clean the catalog:
```bash
python fix_catalog.py
```

Run locally:
```bash
python -m uvicorn main:app --reload
```

## Note on cold start
This is deployed on Render's free tier. The first request after inactivity may take up to 50 seconds to respond as the service wakes up.
