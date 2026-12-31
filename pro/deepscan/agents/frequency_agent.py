from deepscan.tools.frequency import analyze_frequency


def frequency_agent(state: dict) -> dict:

    result = analyze_frequency(state["file_path"])

    return {
        "frequency_result": result
    }
