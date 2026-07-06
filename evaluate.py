import requests
import json
import os
import re

BASE_URL = "https://shl-agent-cnrw.onrender.com"
TRACES_DIR = "GenAI_SampleConversations"

def load_trace(filepath):
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    
    user_turns = re.findall(r'\*\*User\*\*\s*\n> (.+?)(?=\n\*\*Agent\*\*)', content, re.DOTALL)
    user_turns = [u.strip().replace('\n> ', ' ') for u in user_turns]
    
    return user_turns, []

def test_health():
    r = requests.get(f"{BASE_URL}/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    print("✅ Health check passed")

def test_trace(trace_file):
    user_turns, _ = load_trace(trace_file)
    
    if not user_turns:
        print(f"⚠️  Could not parse {trace_file}")
        return None
    
    results = {
        "file": os.path.basename(trace_file),
        "turns": len(user_turns),
        "schema_ok": True,
        "clarifies_first": False,
        "got_recommendations": False,
        "all_urls_valid": True,
        "ended_conversation": False,
        "errors": []
    }
    
    # Load catalog for URL validation
    with open("catalog_clean.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    valid_urls = {item.get("link") for item in catalog if item.get("link")}
    
    # Build conversation progressively
    messages = []
    
    for i, user_msg in enumerate(user_turns):
        messages.append({"role": "user", "content": user_msg.strip()})
        
        try:
            r = requests.post(
                f"{BASE_URL}/chat",
                json={"messages": messages},
                timeout=35
            )
            
            if r.status_code != 200:
                results["errors"].append(f"Turn {i+1}: HTTP {r.status_code}")
                results["schema_ok"] = False
                break
            
            data = r.json()
            
            # Schema check
            if "reply" not in data or "recommendations" not in data or "end_of_conversation" not in data:
                results["schema_ok"] = False
                results["errors"].append(f"Turn {i+1}: Missing schema fields")
            
            # Check clarifies on first turn
            if i == 0 and (not data.get("recommendations") or len(data.get("recommendations", [])) == 0):
                results["clarifies_first"] = True
            
            # Check recommendations
            recs = data.get("recommendations", [])
            if recs and len(recs) > 0:
                results["got_recommendations"] = True
                # Validate URLs
                for rec in recs:
                    url = rec.get("url", "")
                    if url not in valid_urls:
                        results["all_urls_valid"] = False
                        results["errors"].append(f"Turn {i+1}: Invalid URL {url}")
            
            # Check end of conversation
            if data.get("end_of_conversation"):
                results["ended_conversation"] = True
            
            # Add assistant reply to history
            messages.append({"role": "assistant", "content": data.get("reply", "")})
            
        except Exception as e:
            results["errors"].append(f"Turn {i+1}: {str(e)}")
            break
    
    return results

def main():
    print("=" * 60)
    print("SHL Agent Evaluation")
    print("=" * 60)
    
    # Health check
    test_health()
    print()
    
    # Get all trace files
    trace_files = sorted([
        os.path.join(TRACES_DIR, f) 
        for f in os.listdir(TRACES_DIR) 
        if f.endswith(".md")
    ])
    
    print(f"Found {len(trace_files)} conversation traces\n")
    
    all_results = []
    
    for trace_file in trace_files:
        print(f"Testing {os.path.basename(trace_file)}...")
        result = test_trace(trace_file)
        if result:
            all_results.append(result)
            status = "✅" if result["schema_ok"] and result["got_recommendations"] else "❌"
            print(f"  {status} Schema: {'OK' if result['schema_ok'] else 'FAIL'} | "
                  f"Clarifies first: {'YES' if result['clarifies_first'] else 'NO'} | "
                  f"Got recs: {'YES' if result['got_recommendations'] else 'NO'} | "
                  f"Valid URLs: {'YES' if result['all_urls_valid'] else 'NO'}")
            if result["errors"]:
                for err in result["errors"]:
                    print(f"    ⚠️  {err}")
        print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total = len(all_results)
    schema_ok = sum(1 for r in all_results if r["schema_ok"])
    clarifies = sum(1 for r in all_results if r["clarifies_first"])
    got_recs = sum(1 for r in all_results if r["got_recommendations"])
    valid_urls = sum(1 for r in all_results if r["all_urls_valid"])
    ended = sum(1 for r in all_results if r["ended_conversation"])
    
    print(f"Total traces tested:     {total}")
    print(f"Schema compliance:       {schema_ok}/{total} ({100*schema_ok//total}%)")
    print(f"Clarifies on turn 1:     {clarifies}/{total} ({100*clarifies//total}%)")
    print(f"Got recommendations:     {got_recs}/{total} ({100*got_recs//total}%)")
    print(f"All URLs valid:          {valid_urls}/{total} ({100*valid_urls//total}%)")
    print(f"Ended conversation:      {ended}/{total} ({100*ended//total}%)")

if __name__ == "__main__":
    main()