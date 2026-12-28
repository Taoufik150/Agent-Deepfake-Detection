import json

from deepscan.orchestration.workflow import deep_scan_graph


def main():

    initial_state = {
        "file_path": "data/raw/test.jpg",
        "media_type": None,
        "status": None,
        "result": None,
        "metadata_result": None,
        "noise_result": None,
        "ela_result": None,
        "frequency_result": None,
        "supervisor_result": None
    }

    # Exécution du workflow LangGraph
    result = deep_scan_graph.invoke(initial_state)

    print("\n========== DEEPSCAN ==========")

    print("Image :", result["file_path"])
    print("Type :", result["media_type"])
    print("Statut :", result["status"])
    print("Résultat :", result["result"])

    # Résultat Metadata
    print("\n========== METADATA ANALYSIS ==========")

    print(json.dumps(
        result["metadata_result"],
        indent=4,
        ensure_ascii=False
    ))

    # Résultat Noise
    print("\n========== NOISE ANALYSIS ==========")

    print(json.dumps(
        result["noise_result"],
        indent=4,
        ensure_ascii=False
    ))

    print("\n=======================================")
    print("\n========== ELA ANALYSIS ==========")

    print(json.dumps(
        result["ela_result"],
        indent=4,
        ensure_ascii=False
    ))
    print("\n========== FREQUENCY ANALYSIS ==========")

    print(json.dumps(
        result["frequency_result"],
        indent=4,
        ensure_ascii=False
    ))
    print("\n========== SUPERVISOR (GROQ) ==========")

    print(
        json.dumps(
            result["supervisor_result"],
            indent=4,
            ensure_ascii=False
        )
    )

if __name__ == "__main__":
    main()
