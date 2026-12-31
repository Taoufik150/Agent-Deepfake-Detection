from deepscan.tools.metadata import analyze_metadata


def metadata_agent(state: dict) -> dict:
    """
    Agent responsible for image metadata analysis.
    """

    result = analyze_metadata(state["file_path"])

    return {
        "metadata_result": result
    }
