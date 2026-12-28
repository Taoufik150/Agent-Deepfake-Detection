import json

from deepscan.agents.noise_agent import noise_agent

state = {
    "file_path": "data/raw/test.jpg"
}

result = noise_agent(state)

print(json.dumps(result, indent=4, ensure_ascii=False))
