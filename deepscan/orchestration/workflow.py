from langgraph.graph import StateGraph, START, END

from deepscan.core.state import MediaState

from deepscan.orchestration.nodes import (
    reception_node,
    classification_node,
    metadata_node,
    noise_node,
    ela_node,
    frequency_node,
    statistical_node,
    bitplanes_node,
    classifier_node,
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
builder.add_node("statistical", statistical_node)
builder.add_node("bitplanes", bitplanes_node)
builder.add_node("classifier", classifier_node)

builder.add_node("supervisor", supervisor_node)

# Début du workflow
builder.add_edge(START, "reception")
builder.add_edge("reception", "classification")

# Analyses parallèles
builder.add_edge("classification", "metadata")
builder.add_edge("classification", "noise")
builder.add_edge("classification", "ela")
builder.add_edge("classification", "frequency")
builder.add_edge("classification", "statistical")
builder.add_edge("classification", "bitplanes")
builder.add_edge("classification", "classifier")

# Attendre toutes les analyses avant le Supervisor
builder.add_edge(
    ["metadata", "noise", "ela", "frequency", "statistical", "bitplanes", "classifier"],
    "supervisor",
)

# Fin
builder.add_edge("supervisor", END)

deep_scan_graph = builder.compile()
