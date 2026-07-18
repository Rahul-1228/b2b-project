"""
agents/graph.py

This module defines and constructs the main LangGraph workflow.

It builds a `StateGraph` that orchestrates the flow of execution between
different specialized agents based on the user's query. The graph starts
with a router that classifies the question, then directs the state to the
appropriate agent node. After an agent performs its task, the graph concludes.

This file exposes two main functions:
- build_graph(): Compiles and returns the LangGraph application.
- run_graph(initial_state): Executes the graph with a given initial state.
"""

import logging
from typing import Any, Dict, Literal

from langgraph.graph import END, StateGraph

from .analytics_agent import analytics_agent, general_knowledge_agent
from .lead_agent import lead_analysis_agent
from .recommendation_agent import recommendation_agent
from .report_agent import report_agent
from .router import route_question
from .state import AgentState
from .shap_agent import shap_agent

def decide_next_step(state: AgentState) -> Literal["general_agent", "__end__"]:
    """
    A conditional edge that decides the next step after an agent has run.

    If the agent's result is marked as a 'passthrough', it means the agent
    could not handle the request and decided to forward it. In this case,
    the graph routes the query to the generalist `general_agent` as a fallback.

    Otherwise, the agent's work is considered complete, and the graph ends.

    Args:
        state: The current state of the graph.

    Returns:
        A string indicating the next node to execute: either the fallback agent or the end of the graph.
    """
    if state["intermediate_result"].get("type") == "passthrough":
        logging.info("Agent could not handle the request. Re-routing to general_agent as a fallback.")
        return "general_agent"
    return "__end__"

def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    This function defines the structure of the agentic system:
    1.  Initializes a StateGraph with the defined AgentState.
    2.  Adds a node for each specialized agent.
    3.  Sets a conditional entry point that uses the `route_question` router
        to decide which agent node to execute first.
    4.  Defines that after any agent node runs, the graph should end.
    5.  Compiles the graph into a runnable application.

    Returns:
        A compiled LangGraph application.
    """
    workflow = StateGraph(AgentState)

    # Add nodes for each agent in the system
    logging.info("Adding agent nodes to the graph...")
    workflow.add_node("lead_agent", lead_analysis_agent)
    workflow.add_node("analytics_agent", analytics_agent)
    workflow.add_node("recommendation_agent", recommendation_agent)
    workflow.add_node("report_agent", report_agent)
    workflow.add_node("shap_agent", shap_agent)
    workflow.add_node("general_agent", general_knowledge_agent)

    # The entry point is a conditional router
    workflow.set_conditional_entry_point(
        route_question,
        {
            "lead_agent": "lead_agent",
            "analytics_agent": "analytics_agent",
            "recommendation_agent": "recommendation_agent",
            "report_agent": "report_agent",
            "shap_agent": "shap_agent",
            "general_agent": "general_agent",
        },
    )

    # The general and analytics agents are fallbacks or final nodes, so they always end the graph.
    workflow.add_edge("analytics_agent", END)
    workflow.add_edge("general_agent", END)

    # For all other specialist agents, add a conditional edge to decide what to do next.
    # They can either end the graph or re-route to the general_agent.
    workflow.add_conditional_edges(
        "lead_agent",
        decide_next_step,
        {"general_agent": "general_agent", "__end__": END},
    )
    workflow.add_conditional_edges("recommendation_agent", decide_next_step, {"general_agent": "general_agent", "__end__": END})
    workflow.add_conditional_edges("report_agent", decide_next_step, {"general_agent": "general_agent", "__end__": END})
    workflow.add_conditional_edges("shap_agent", decide_next_step, {"general_agent": "general_agent", "__end__": END})

    # Compile the graph into a runnable app
    app = workflow.compile()
    logging.info("LangGraph workflow compiled successfully.")
    return app


def run_graph(initial_state: dict) -> dict:
    """Executes the compiled graph with a given initial state."""
    app = build_graph()
    logging.info(f"--- Running graph with initial state: {initial_state['user_question']} ---")
    final_state = app.invoke(initial_state)
    logging.info("--- Graph execution finished ---")
    return final_state