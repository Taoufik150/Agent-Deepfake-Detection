from deepscan.tools.classifier import analyze_classifier


def classifier_agent(state: dict) -> dict:

    result = analyze_classifier(state["file_path"])

    return {
        "classifier_result": result
    }
