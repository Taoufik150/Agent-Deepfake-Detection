from langgraph.graph import StateGraph, START, END

from deepscan.core.state import MediaState

from deepscan.orchestration.nodes import (
    reception_node,
    classification_node
)


# Création du graphe
builder = StateGraph(MediaState)


# Ajout des Nodes
builder.add_node("reception", reception_node)

builder.add_node("classification", classification_node)


# Connexions
builder.add_edge(START, "reception")

builder.add_edge("reception", "classification")

builder.add_edge("classification", END)


# Compilation
deep_scan_graph = builder.compile()
