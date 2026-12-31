from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END

from deepscan.core.state import MediaState
from deepscan.orchestration.nodes import reception_node
from deepscan.agents.metadata_agent import metadata_agent
from deepscan.agents.noise_agent import noise_agent
from deepscan.agents.ela_agent import ela_agent
from deepscan.agents.frequency_agent import frequency_agent
from deepscan.agents.statistical_agent import statistical_agent
from deepscan.agents.bitplanes_agent import bitplanes_agent
from deepscan.agents.classifier_agent import classifier_agent
from deepscan.agents.supervisor import supervisor_agent
from deepscan.agents.fusion import fusion_agent
from deepscan.agents.human import human_agent
from deepscan.reporting.report import reporter_agent

ANALYSES = {
    "metadata": metadata_agent, "noise": noise_agent, "ela": ela_agent,
    "frequency": frequency_agent, "statistical": statistical_agent,
    "bitplanes": bitplanes_agent, "classifier": classifier_agent,
}

builder = StateGraph(MediaState)
builder.add_node("reception", reception_node)
for name, agent in ANALYSES.items():
    builder.add_node(name, agent)
builder.add_node("fusion", fusion_agent)
builder.add_node("supervisor", supervisor_agent)
builder.add_node("human", human_agent)
builder.add_node("reporter", reporter_agent)

builder.add_edge(START, "reception")
# Fichier invalide : arrêt. Sinon : analyses en parallèle.
builder.add_conditional_edges(
    "reception", lambda s: END if s["status"] == "ERROR" else list(ANALYSES), [*ANALYSES, END])
builder.add_edge(list(ANALYSES), "fusion")
builder.add_edge("fusion", "supervisor")
builder.add_conditional_edges(
    "supervisor",
    lambda s: "human" if s["fusion_result"]["requires_human_review"] else "reporter",
    ["human", "reporter"])
builder.add_edge("human", "reporter")
builder.add_edge("reporter", END)

deep_scan_graph = builder.compile(checkpointer=InMemorySaver())
