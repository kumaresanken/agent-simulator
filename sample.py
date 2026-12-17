import json

import ollama

PRODUCT = {
    "A100": {"status": "shipped", "eta_days": 2},
    "A200": {"status": "processing", "eta_days": 5},
}


def get_product_details(key: str) -> str:
    return json.dumps(PRODUCT.get(key, {"status": "not_found", "eta_days": None}))


def get_product_status(key: str) -> str:
    product = PRODUCT.get(key, {})
    return product.get("status", "not_found")


def call_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name == "get_product_details":
        return get_product_details(tool_input["key"])
    if tool_name == "get_product_status":
        return get_product_status(tool_input["key"])
    raise ValueError(f"Unknown tool: {tool_name}")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_product_details",
            "description": "Get product details by product key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The product key to look up.",
                    }
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_status",
            "description": "Get the current product status by product key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The product key to look up.",
                    }
                },
                "required": ["key"],
            },
        },
    },
]


messages = [
    {
        "role": "user",
        "content": "Please provide details for product A200 and its status.",
    }
]

response = ollama.chat(
    model="qwen3.5:4b",
    messages=messages,
    tools=TOOLS,
    stream=False,
)

print("First response:")
print(response.message)
print("Tool calls:", response.message.tool_calls)

if not response.message.tool_calls:
    print("No tool calls were made.")
    raise SystemExit

assistant_tool_call_message = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
        }
        for tc in response.message.tool_calls
    ],
}
messages.append(assistant_tool_call_message)

for tool_call in response.message.tool_calls:
    tool_name = tool_call.function.name
    tool_input = tool_call.function.arguments
    result = call_tool(tool_name, tool_input)
    print(f"Tool: {tool_name}")
    print(f"Result: {result}")

    messages.append(
        {
            "role": "tool",
            "name": tool_name,
            "content": json.dumps({"result": result}),
        }
    )

final_response = ollama.chat(
    model="qwen3.5:4b",
    messages=messages,
    tools=TOOLS,
    stream=False,
)

print("\nFinal response:")
print(final_response.message.content)

