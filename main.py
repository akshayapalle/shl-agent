from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

with open("catalog_clean.json", "r", encoding="utf-8") as f:
    catalog = json.load(f)

print(f"Loaded {len(catalog)} assessments from catalog")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: Optional[list[Recommendation]] = None
    end_of_conversation: bool = False

def search_catalog(query: str, top_k: int = 20) -> str:
    query_lower = query.lower()
    scored = []
    
    for item in catalog:
        score = 0
        name_lower = item['name'].lower()
        desc_lower = item.get('description', '').lower()
        keys_lower = ' '.join(item.get('keys', [])).lower()
        levels_lower = ' '.join(item.get('job_levels', [])).lower()
        
        for word in query_lower.split():
            if len(word) < 3:
                continue
            if word in name_lower:
                score += 3
            if word in desc_lower:
                score += 1
            if word in keys_lower:
                score += 2
            if word in levels_lower:
                score += 1
        
        if score > 0:
            scored.append((score, item))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    
    result = ""
    for score, item in scored[:top_k]:
        keys = ", ".join(item.get("keys", []))
        levels = ", ".join(item.get("job_levels", []))
        result += f"Name: {item['name']}\nURL: {item['link']}\nTest Type: {keys}\nJob Levels: {levels}\nDescription: {item.get('description', '')}\n\n"
    
    return result if result else "No matching assessments found."

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(request: ChatRequest):
    user_text = " ".join([m.content for m in request.messages if m.role == "user"])
    relevant_catalog = search_catalog(user_text)
    
    system_prompt = f"""You are an SHL assessment recommender agent. Help hiring managers find the right SHL assessments.

RULES:
1. Never recommend on the first vague message. Clarify first.
2. Ask ONE clarifying question at a time.
3. Once you have enough context, recommend 1-10 assessments from the catalog ONLY.
4. Every URL must come from the catalog below. Never invent URLs.
5. Only discuss SHL assessments. Refuse off-topic questions politely.
6. When user confirms they are satisfied, set end_of_conversation to true.
7. Always respond in this exact JSON format:
{{
  "reply": "your response here",
  "recommendations": null or [{{"name": "...", "url": "...", "test_type": "..."}}],
  "end_of_conversation": false
}}

RELEVANT CATALOG ITEMS:
{relevant_catalog}
"""
    
    messages = [{"role": "system", "content": system_prompt}]
    for msg in request.messages:
        messages.append({"role": msg.role, "content": msg.content})
    
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.3
    )
    
    raw = response.choices[0].message.content.strip()
    
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    
    try:
        data = json.loads(raw)
        recommendations = None
        if data.get("recommendations"):
            recommendations = [
                Recommendation(
                    name=r["name"],
                    url=r["url"],
                    test_type=r.get("test_type", "")
                )
                for r in data["recommendations"]
            ]
        return ChatResponse(
            reply=data.get("reply", ""),
            recommendations=recommendations,
            end_of_conversation=data.get("end_of_conversation", False)
        )
    except:
        return ChatResponse(
            reply=raw,
            recommendations=None,
            end_of_conversation=False
        )