import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

load_dotenv()


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"  >> Executing get_product_price(product='{product}')")

    prices = {
        "laptop": 1299.99,
        "headphones": 149.95,
        "keyboard": 89.50,
    }
    return prices.get(product.lower(), 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.

    Available tiers: bronze, silver, gold.
    """
    print(
        f"  >> Executing apply_discount(price={price}, "
        f"discount_tier='{discount_tier}')"
    )
    discounts = {
        "bronze": 5,
        "silver": 12,
        "gold": 23,
    }
    discount = discounts.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


def main() -> None:
    max_iterations = 10
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = "What is the price of a laptop after applying the gold discount?"

    tools = [get_product_price, apply_discount]
    tools_dict = {tool_item.name: tool_item for tool_item in tools}

    model = os.getenv("MODEL", "ollama:gemma4")
    llm = init_chat_model(model)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(content="""You are a helpful shopping ssistant.
You have access to a product catalog tool and a discount tool.

Rules:
- Never guess or assume a product price.
- Always call get_product_price to retrieve the real price.
- Only call apply_discount after receiving the price from get_product_price.
- Pass the exact price returned by the tool and never calculate it yourself.
- If the user does not specify a discount tier, ask which tier they want.
- When you have the final result, answer without calling another tool.
"""
        ),
        HumanMessage(content=question),
    ]

    print("LangChain agent with tool calling")

    for iteration in range(1, max_iterations + 1):
        print(f"\n--- Iteration {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print(f"\nFinal answer: {ai_message.content}")
            return

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call["id"]

            selected_tool = tools_dict.get(tool_name)
            if selected_tool is None:
                observation = f"Unknown tool: {tool_name}"
            else:
                observation = selected_tool.invoke(tool_args)

            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call_id)
            )

    print(f"\nStopped after reaching the maximum of {max_iterations} iterations.")


if __name__ == "__main__":
    main()