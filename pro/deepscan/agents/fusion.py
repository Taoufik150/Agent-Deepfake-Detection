"""Décision : seul le classifieur entraîné donne un score.
Les mesures forensiques restent des indices (aucun seuil validé)."""
LOW, HIGH = 0.2, 0.8


def fusion_agent(state: dict) -> dict:
    names = ["metadata", "noise", "ela", "frequency", "statistical", "bitplanes", "classifier"]
    failed = [n for n in names
              if (state.get(f"{n}_result") or {}).get("status") not in ("SUCCESS", "NOT_APPLICABLE")]
    clf = state.get("classifier_result") or {}
    score = clf.get("fake_probability") if clf.get("status") == "SUCCESS" else None
    reasons = []
    if failed:
        reasons.append("Analyses indisponibles : " + ", ".join(failed))
    if score is None:
        verdict = "INDETERMINE"
        reasons.append("Aucun score du classifieur")
    elif score >= HIGH:
        verdict = "PROBABLEMENT_FAKE"
    elif score <= LOW:
        verdict = "PROBABLEMENT_REEL"
    else:
        verdict = "INDETERMINE"
        reasons.append("Score du classifieur dans la zone d'incertitude")
    return {"fusion_result": {"verdict": verdict, "score": score, "failed": failed,
                              "reasons": reasons, "requires_human_review": bool(reasons)}}
