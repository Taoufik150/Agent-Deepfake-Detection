from deepscan.tools.ela import analyze_ela


def ela_agent(state: dict) -> dict:

    result = analyze_ela(state["file_path"])

    return {
        "ela_result": result
    }
