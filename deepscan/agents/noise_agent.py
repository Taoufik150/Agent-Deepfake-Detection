from deepscan.tools.noise import analyze_noise


def noise_agent(state: dict) -> dict:

    result = analyze_noise(state["file_path"])

    return {
        "noise_result": result
    }
