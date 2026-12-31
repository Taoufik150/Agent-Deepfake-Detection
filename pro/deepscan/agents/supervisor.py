import os
import json

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


def supervisor_agent(state: dict) -> dict:

    # 1. Récupérer les résultats des agents
    analysis_results = {
        "metadata": state.get("metadata_result"),
        "noise": state.get("noise_result"),
        "ela": state.get("ela_result"),
        "frequency": state.get("frequency_result"),
        "statistical": state.get("statistical_result"),
        "bitplanes": state.get("bitplanes_result"),
        "classifier": state.get("classifier_result"),
    }

    # 2. Identifier les analyses disponibles
    available_results = {
        name: result
        for name, result in analysis_results.items()
        if isinstance(result, dict)
        and result.get("status") in ("SUCCESS", "NOT_APPLICABLE")
    }

    missing_analyses = [
        name
        for name, result in analysis_results.items()
        if name not in available_results
    ]

    # 3. Vérifier la clé API
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return {
            "supervisor_result": {
                "status": "ERROR",
                "summary": "Clé API Groq introuvable.",
                "observations": [],
                "alerts": [],
                "missing_analyses": missing_analyses,
                "requires_human_review": True,
                "limitations": [
                    "Connexion Groq impossible."
                ],
            }
        }

    # 4. Préparer les données
    prompt_data = {
        # le détail des 8 plans est retiré pour alléger la requête
        "analysis_results": {
            n: {k: v for k, v in r.items() if k not in ("planes", "exif")}
            for n, r in available_results.items()
        },
        "missing_analyses": missing_analyses,
    }

    # 5. Instructions du Supervisor
    system_prompt = """
Tu es le Supervisor IA de DeepScan, un système
d'analyse forensique des images.

Tu reçois les résultats de plusieurs agents :
- Metadata
- Noise
- ELA
- Frequency
- Statistical (statistiques des pixels)
- Bitplanes (plans de bits)
- Classifier (probabilité donnée par un réseau de neurones)

TON RÔLE :
Interpréter les résultats disponibles et identifier
les informations qui nécessitent une attention particulière.

RÈGLES STRICTES :

1. Utilise exclusivement les informations fournies.
2. N'invente aucune anomalie, preuve ou mesure.
3. Ne considère jamais une valeur faible ou nulle
   comme une preuve d'authenticité.
4. Ne qualifie pas une valeur d'anormale sans seuil
   de référence explicitement fourni.
5. Ne déduis pas une manipulation à partir d'un seul indicateur.
6. Distingue les faits observés des hypothèses.
7. Signale les analyses manquantes ou en erreur.
8. Si les informations sont insuffisantes, recommande
   une vérification humaine.
9. Ne prends jamais la décision finale sur l'authenticité.

FORMAT JSON OBLIGATOIRE :

{
    "status": "SUCCESS",
    "summary": "Synthèse factuelle",
    "observations": [],
    "alerts": [],
    "missing_analyses": [],
    "requires_human_review": true,
    "limitations": []
}

Ne présente jamais une hypothèse comme un fait.
Retourne uniquement un JSON valide.
"""

    # 6. Appeler Groq
    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        prompt_data,
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=0.2,
            max_completion_tokens=4000,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content

        result = json.loads(content)

        # 7. Vérifier les champs retournés
        required_fields = [
            "summary",
            "observations",
            "alerts",
            "limitations",
        ]

        for field in required_fields:
            if field not in result:
                raise ValueError(
                    f"Champ manquant dans la réponse Groq : {field}"
                )

        # 8. Ajouter les informations locales
        result["status"] = "SUCCESS"
        result["missing_analyses"] = missing_analyses

        if missing_analyses:
            result["requires_human_review"] = True

        return {
            "supervisor_result": result
        }

    except Exception as error:

        return {
            "supervisor_result": {
                "status": "ERROR",
                "summary": "Erreur pendant l'analyse du Supervisor.",
                "observations": [],
                "alerts": [],
                "missing_analyses": missing_analyses,
                "requires_human_review": True,
                "limitations": [
                    str(error)
                ],
            }
        }
