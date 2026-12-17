import json
from concurrent.futures import ThreadPoolExecutor

from ollama import chat

from app.agents import ask_agent
from app.config import AGENTS, MODEL_NAME, FAST_MODEL_NAME
from app.models import Product, SimulationState

# V2.0 simulation function
def build_product_prompt(product: Product) -> str:
    return (
        f"Product: {product.name}\n"
        f"Price: ₹{product.price}\n"
        f"Description: {product.description}\n\n"
        "Evaluate the product. Explain its pros, cons, "
        "missing information, and your verdict. "
        "Respond in plain text only, without markdown headings or bullets."
    )


# V3.0 simulation function
# Round 1 - Initial agent Independent feedback
def independent_reviews(state: SimulationState):
    reviews = {}
    prompts = {
        persona: (
            state["product_info"]
            + "\nEvaluate pros, cons, missing information, "
              "and your verdict. Do not invent facts."
              "Respond in plain text only, without markdown headings or bullets."
        )
        for persona in AGENTS
    }

    with ThreadPoolExecutor(max_workers=min(4, len(AGENTS))) as executor:
        future_map = {
            executor.submit(ask_agent, persona, prompt, FAST_MODEL_NAME): persona
            for persona, prompt in prompts.items()
        }
        print(f"future_map reviews: {future_map}")
        for future in future_map:
            persona = future_map[future]
            reviews[persona] = future.result()
    next_round = state["round_number"] + 1
    print(f"Independent reviews for round {next_round}: {reviews}")
    return {
        "initial_reviews": reviews,
        "current_reviews": reviews,
        "round_number": next_round,
    }


def after_independent_reviews(state: SimulationState):
    if state["max_rounds"] <= 0:
        return "create_report"
    return "discuss_reviews"


# V3.0 simulation function
# Round 2 - Peer feedback - Agent's reconsideration after seeing the others feedback
def discuss_reviews(state: SimulationState):
    print(f"Discussing reviews for round {state['round_number'] + 1}")
    revised_reviews = {}

    # Each agent sees the same previous-round opinions.
    previous_reviews = state["current_reviews"]
    prompts = {}

    for persona in AGENTS:
        other_opinions = "\n\n".join(
            f"{other_persona}:\n{opinion}"
            for other_persona, opinion in previous_reviews.items()
            if other_persona != persona
        )

        prompt = (
            f"{state['product_info']}\n\n"
            f"Your initial review:\n"
            f"{state['initial_reviews'][persona]}\n\n"
            f"Other agents' reviews:\n{other_opinions}\n\n"
            "Reconsider your evaluation. Explain what you learned, "
            "what you disagree with, and whether your verdict changes. "
            "Do not invent facts or agree automatically."
            "Write plain text only. No markdown headings or bullets."
        )
        prompts[persona] = prompt

    with ThreadPoolExecutor(max_workers=min(4, len(AGENTS))) as executor:
        future_map = {
            executor.submit(ask_agent, persona, prompt, MODEL_NAME): persona
            for persona, prompt in prompts.items()
        }
        for future in future_map:
            persona = future_map[future]
            revised_reviews[persona] = future.result()
    print(f"Revised reviews for round {state['round_number'] + 1}: {revised_reviews}")
    return {
        "previous_reviews": previous_reviews,
        "current_reviews": revised_reviews,
        "round_number": state["round_number"] + 1,
    }

# V3.0 simulation function
# Round 3 - YES more discussion or create final report
# TODO: LLM-based evaluator 
# or a structured agreement score to determine whether more discussion is useful.

def round_after_discussion(state: SimulationState):
    if state["round_number"] >= state["max_rounds"]:
        return "create_report"

    return "discuss_reviews"

# V3.0 simulation function
 # Final Round - consolidated synthesis view of the discussion.
def create_report(state: SimulationState):
    print(f"Creating final report with reviews: {state['current_reviews']}")
    discussion = "\n\n".join(
        f"{persona}:\n{review}"
        for persona, review in state["current_reviews"].items()
    )

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a neutral product analyst. "
                    "Summarize agent agreements, disagreements, "
                    "pros, cons, and missing evidence. "
                    "Distinguish simulated opinions from verified facts. "
                    "Return valid JSON only. "
                    "JSON keys: summary, agreement_points, disagreement_points, strengths, risks, missing_evidence, final_recommendation. "
                    "No markdown, no code fences, no extra text."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{state['product_info']}\n\n"
                    f"Final agent reviews:\n{discussion}"
                ),
            },
        ],
        format="json",
        options={
            "temperature": 0.2,
            "num_ctx": 4096,
            # "num_predict": 700,
        },
    )

    content = response.message.content
    content = isinstance(content, str) and json.loads(content) or content

    return { "final_report": content }


# V2.0 simulation function
def run_product_simulation(product: Product) -> dict:
    initial_reviews = {}

    # Round 1 - Initial agent Independent feedback
    for persona in AGENTS:
        initial_reviews[persona] = ask_agent(persona, build_product_prompt(product))

    peer_feedback = {}

    # Round 2 - Peer feedback - Agent's reconsideration after seeing the others feedback
    for persona in AGENTS:
        other_reviews = "\n\n".join(
            f"{other_persona}:\n{review}"
            for other_persona, review in initial_reviews.items()
            if other_persona != persona
        )

        prompt = (
            f"Product: {product.name}\n"
            f"Price: ₹{product.price}\n"
            f"Description: {product.description}\n\n"
            f"Your initial evaluation:\n"
            f"{initial_reviews[persona]}\n\n"
            f"Other agents' evaluations:\n{other_reviews}\n\n"
            "Reconsider your evaluation. Identify one useful point "
            "from another agent, one disagreement if applicable, "
            "and whether your verdict changes. Do not agree "
            "automatically. Do not invent product facts. "
            "Write plain text only. No markdown headings or bullets."
        )

        peer_feedback[persona] = ask_agent(persona, prompt)

    discussion = "\n\n".join(
        f"{persona}:\n{feedback}"
        for persona, feedback in peer_feedback.items()
    )

    # Final Round - synthesized view of the discussion.
    final_report = _generate_final_report(product, discussion)

    return {
        "product": product.model_dump(),
        "initial_reviews": initial_reviews,
        "discussion_round": peer_feedback,
        "final_report": final_report,
    }

# V2.0 simulation function
def _generate_final_report(product: Product, discussion: str) -> dict:
    from ollama import chat

    response = chat(
        model=MODEL_NAME,
        format="json",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a neutral product analyst. "
                    "Summarize agent agreements, disagreements, "
                    "pros, cons, and missing evidence. "
                    "Distinguish simulated opinions from verified facts. "
                    "Return valid JSON only. "
                    "JSON keys: summary, agreement_points, disagreement_points, strengths, risks, missing_evidence, final_recommendation. "
                    "No markdown, no code fences, no extra text."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Product: {product.name}\n"
                    f"Price: ₹{product.price}\n"
                    f"Description: {product.description}\n\n"
                    f"Agent discussion:\n{discussion}"
                ),
            },
        ],
    )

    content = response.message.content
    if isinstance(content, str):
        return json.loads(content)
    return content
