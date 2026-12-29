from deepscan.tools.statistical import analyze_statistics


def statistical_agent(state: dict) -> dict:

    result = analyze_statistics(state["file_path"])

    return {
        "statistical_result": result
    }
