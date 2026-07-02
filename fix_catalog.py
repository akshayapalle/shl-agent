import requests
import json

response = requests.get('https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json')
raw = response.content.decode('utf-8', errors='replace')

# Parse with strict=False to allow control characters
data = json.loads(raw, strict=False)

with open('catalog_clean.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False)

print(f'Success! Total items: {len(data)}')