from langgraph.graph import StateGraph, START, END
from app.models import SimulationState
from app.simulator import (
    build_product_prompt,
    independent_reviews,
    after_independent_reviews,
    discuss_reviews,
    create_report,
    round_after_discussion,
)

# Define the graph
builder = StateGraph(SimulationState)

# Define the nodes
builder.add_node("independent_reviews", independent_reviews)
builder.add_node("discuss_reviews", discuss_reviews)
builder.add_node("create_report", create_report)

# Define the edges
builder.add_edge(START, "independent_reviews")
# Skip discussion entirely when max_rounds is 0; otherwise continue the debate loop.
builder.add_conditional_edges(
    "independent_reviews",
    after_independent_reviews,
    {
        "discuss_reviews": "discuss_reviews",
        "create_report": "create_report",
    },
)
# Add conditional edges based on the round number
builder.add_conditional_edges(
    "discuss_reviews",
    round_after_discussion,
    {
        "discuss_reviews": "discuss_reviews",
        "create_report": "create_report",
    },
)
builder.add_edge("create_report", END)
