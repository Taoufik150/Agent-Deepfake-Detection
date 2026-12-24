import json

from deepscan.orchestration.workflow import deep_scan_graph


def main():

    initial_state = {
        "file_path": "data/raw/test.jpg",
        "media_type": None,
        "status": None,
        "result": None,
        "metadata_result": None
    }

    result = deep_scan_graph.invoke(initial_state)

    print("\n========== DEEPSCAN ==========")

    print("Image :", result["file_path"])
    print("Type :", result["media_type"])
    print("Statut :", result["status"])
    print("Résultat :", result["result"])

    print("\n========== METADATA ANALYSIS ==========")

    print(
        json.dumps(
            result["metadata_result"],
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n=======================================")


if __name__ == "__main__":
    main()
