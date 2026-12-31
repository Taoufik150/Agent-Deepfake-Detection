"""Usage : python main.py [image]"""
import sys
import uuid

from langgraph.types import Command

from deepscan.agents.human import CHOICES
from deepscan.orchestration.workflow import deep_scan_graph


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/test.jpg"
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = deep_scan_graph.invoke({"file_path": path}, config)

    if state["status"] == "ERROR":
        sys.exit(state["result"])

    if "__interrupt__" in state:
        print("Validation humaine requise :", "; ".join(state["fusion_result"]["reasons"]))
        for i, choice in enumerate(CHOICES, 1):
            print(f"  {i}. {choice}")
        number = ""
        while number not in ("1", "2", "3"):
            number = input("Votre verdict (1-3) : ").strip()
        answer = {"verdict": CHOICES[int(number) - 1], "comment": input("Commentaire : ")}
        state = deep_scan_graph.invoke(Command(resume=answer), config)

    print("Verdict automatique :", state["fusion_result"]["verdict"])
    print("Rapport :", state["report_path"])


if __name__ == "__main__":
    main()
