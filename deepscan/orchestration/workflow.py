from langgraph.graph import StateGraph, START, END

from deepscan.core.state import MediaState

from deepscan.orchestration.nodes import (
    reception_node,
    classification_node,
    metadata_node,
    noise_node,
    ela_node,
    frequency_node,
    supervisor_node,
)

builder = StateGraph(MediaState)

# Déclaration des nœuds
builder.add_node("reception", reception_node)
builder.add_node("classification", classification_node)

builder.add_node("metadata", metadata_node)
builder.add_node("noise", noise_node)
builder.add_node("ela", ela_node)
builder.add_node("frequency", frequency_node)

builder.add_node("supervisor", supervisor_node)

# Début du workflow
builder.add_edge(START, "reception")
builder.add_edge("reception", "classification")

# Analyses parallèles
builder.add_edge("classification", "metadata")
builder.add_edge("classification", "noise")
builder.add_edge("classification", "ela")
builder.add_edge("classification", "frequency")

# Attendre les quatre analyses avant le Supervisor
builder.add_edge(
    ["metadata", "noise", "ela", "frequency"],
    "supervisor",
)

# Fin
builder.add_edge("supervisor", END)

deep_scan_graph = builder.compile()
