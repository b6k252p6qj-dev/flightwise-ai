
import json
import urllib.request

url = "http://localhost:11434/api/generate"

data = {
    "model": "gemma4:e2b",
    "prompt": "You are an AI flight comparison assistant. Reply with: Flight agent is ready.",
    "stream": False
}

request = urllib.request.Request(
    url,
    data=json.dumps(data).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

with urllib.request.urlopen(request, timeout=120) as response:
    result = json.loads(response.read().decode("utf-8"))

print(result["response"])
 