from deepscan.tools.bitplanes import analyze_bitplanes


def bitplanes_agent(state: dict) -> dict:

    result = analyze_bitplanes(state["file_path"])

    return {
        "bitplanes_result": result
    }
