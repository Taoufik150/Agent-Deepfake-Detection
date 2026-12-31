from langgraph.types import interrupt

CHOICES = ("PROBABLEMENT_FAKE", "PROBABLEMENT_REEL", "INDETERMINE")


def human_agent(state: dict) -> dict:
    """Met le graphe en pause jusqu'à la réponse d'un expert."""
    answer = interrupt({"fusion": state["fusion_result"],
                        "supervisor": state.get("supervisor_result")})
    verdict = answer.get("verdict")
    if verdict not in CHOICES:
        raise ValueError(f"Verdict invalide : {verdict}")
    return {"human_result": {"verdict": verdict, "comment": answer.get("comment", "")}}
