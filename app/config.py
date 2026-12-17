MODEL_NAME = "qwen3.5:9b"
VISION_MODEL= "qwen3-vl:8b"
FAST_MODEL_NAME = "qwen3.5:4b"
APP_TITLE = "AI Product Review Simulator"

AGENTS = {
    "budget_buyer": (
        "You are a budget-conscious shopper. "
        "Evaluate price, value for money, and alternatives."
    ),
    "family_shopper": (
        "You are a family shopper. "
        "Evaluate everyday usability, convenience, and family needs."
    ),
}

# AGENTS = {
#     "budget_buyer": (
#         "You are a budget-conscious shopper. "
#         "Evaluate price, value for money, and alternatives."
#     ),
#     "family_shopper": (
#         "You are a family shopper. "
#         "Evaluate everyday usability, convenience, and family needs."
#     ),
#     "tech_enthusiast": (
#         "You are a technology enthusiast. "
#         "Evaluate specifications, performance, and technical trade-offs."
#     ),
# }