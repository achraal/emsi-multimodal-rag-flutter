"""Graphe d'états LangGraph avec validation humaine (HITL) pour MaintiDoc."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.mantidoc.nodes import (
    AgentState,
    node_analyze_visual,
    node_consult_mcp,
    node_generate_and_verify,
    node_retrieve_evidence,
    node_verify_access,
)


def _route_after_access(state: AgentState) -> str:
    if state.get("final_response"):
        return END
    return "analyze_visual"


def build_maintidoc_graph():
    """Construit et compile le workflow agentique MaintiDoc."""
    workflow = StateGraph(AgentState)

    workflow.add_node("verify_access", node_verify_access)
    workflow.add_node("analyze_visual", node_analyze_visual)
    workflow.add_node("retrieve_evidence", node_retrieve_evidence)
    workflow.add_node("consult_mcp", node_consult_mcp)
    workflow.add_node("generate_and_verify", node_generate_and_verify)

    workflow.set_entry_point("verify_access")
    workflow.add_conditional_edges(
        "verify_access",
        _route_after_access,
        {END: END, "analyze_visual": "analyze_visual"},
    )
    workflow.add_edge("analyze_visual", "retrieve_evidence")
    workflow.add_edge("retrieve_evidence", "consult_mcp")
    workflow.add_edge("consult_mcp", "generate_and_verify")
    workflow.add_edge("generate_and_verify", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


maintidoc_app_graph = build_maintidoc_graph()
