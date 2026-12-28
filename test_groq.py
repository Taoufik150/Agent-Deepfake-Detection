import os
from dotenv import load_dotenv
from groq import Groq

# Charger les variables du fichier .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY introuvable dans le fichier .env")

# Initialiser le client Groq
client = Groq(api_key=api_key)

# Envoyer une première requête
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": "Tu es un assistant spécialisé en intelligence artificielle."
        },
        {
            "role": "user",
            "content": "Présente-toi en une phrase et explique ce qu'est un deepfake."
        }
    ],
    temperature=0.3,
    max_completion_tokens=300
)

print("\n========== TEST GROQ ==========")
print(response.choices[0].message.content)
print("\nModèle :", response.model)
print("Statut : SUCCESS")
