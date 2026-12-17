from ollama import chat

from app.config import AGENTS, MODEL_NAME


def ask_agent(persona: str, prompt: str, model_name: str) -> str:
    if persona not in AGENTS:
        raise ValueError(f"Unknown persona: {persona}")
    isLatestModel = model_name == MODEL_NAME
    options = {
            "temperature": 0.2,
            "num_ctx": 4096,
        } if isLatestModel else {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 700,
        }
    print(f"options ===> {options}")
    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    AGENTS[persona]
                    + " Evaluate supplied facts carefully. "
                    "Do not invent specifications or personal experiences. "
                    "Clearly identify uncertainty. "
                    "Write plain text only. No markdown headings, no bullet lists, and no code fences."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        think= True if isLatestModel else False,
        keep_alive="5m",
        options=options,
    )

    print("Thinking:", repr(response.message.thinking))
    print("Content:", repr(response.message.content))
    print("Generated tokens:", response.eval_count)


    return response.message.content
