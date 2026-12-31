import pytest
from langgraph.types import Command

from deepscan.agents.fusion import fusion_agent
from deepscan.data.prepare_images import nom_label
from deepscan.orchestration.workflow import deep_scan_graph

OK = {f"{n}_result": {"status": "SUCCESS"} for n in
      ["metadata", "noise", "ela", "frequency", "statistical", "bitplanes"]}


@pytest.mark.parametrize("score,verdict,human", [
    (0.95, "PROBABLEMENT_FAKE", False), (0.05, "PROBABLEMENT_REEL", False), (0.5, "INDETERMINE", True)])
def test_fusion(score, verdict, human):
    result = fusion_agent({**OK, "classifier_result": {"status": "SUCCESS", "fake_probability": score}})
    assert result["fusion_result"]["verdict"] == verdict
    assert result["fusion_result"]["requires_human_review"] is human


def test_labels():
    assert (nom_label("fake"), nom_label("REAL")) == ("fake", "real")
    with pytest.raises(ValueError):
        nom_label(0)


@pytest.mark.parametrize("path", ["absent.jpg", "README.md"])
def test_invalid_file_stops(path):
    state = deep_scan_graph.invoke({"file_path": path}, {"configurable": {"thread_id": path}})
    assert state["status"] == "ERROR" and "noise_result" not in state


def test_human_review(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("deepscan.tools.classifier.WEIGHTS_PATH", "absent.pt")
    config = {"configurable": {"thread_id": "human"}}
    state = deep_scan_graph.invoke({"file_path": "data/raw/test.jpg"}, config)
    assert "__interrupt__" in state
    state = deep_scan_graph.invoke(Command(resume={"verdict": "INDETERMINE"}), config)
    assert state["status"] == "DONE"
