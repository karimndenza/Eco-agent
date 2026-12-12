from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

import os

load_dotenv()


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    prices = {
        "laptop": 1299.99,
        "headphones": 149.95,
        "keyboard": 89.50,
    }
    return prices.get(product.lower(), 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price."""
    discounts = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discounts.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


def main() -> None:
    tools = [get_product_price, apply_discount]
    tools_dict = {tool_item.name: tool_item for tool_item in tools}
    llm = init_chat_model(os.getenv("MODEL", "ollama:gemma4"))
    llm_with_tools = llm.bind_tools(tools)
    messages = [
        SystemMessage(
            content="Use get_product_price for prices and apply_discount for discounts."
        ),
        HumanMessage(
            content="What is the price of a laptop after applying the gold discount?"
        ),
    ]

    for iteration in range(1, 11):
        print(f"\n--- Iteration {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:
            print(f"\nFinal answer: {ai_message.content}")
            return

        for tool_call in ai_message.tool_calls:
            selected_tool = tools_dict.get(tool_call["name"])
            observation = (
                selected_tool.invoke(tool_call.get("args", {}))
                if selected_tool
                else f"Unknown tool: {tool_call['name']}"
            )
            messages.append(
                ToolMessage(
                    content=str(observation),
                    tool_call_id=tool_call["id"],
                )
            )
