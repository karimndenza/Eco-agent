from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "openai/gpt-oss-120b"
@tool
def get_product_price(product: str) -> float:
  """"Look up the price of a product in the catalog."""
  print(f" >> Executing get_product_price(product='{product}')")

  prices = {
    "laptop": 12000000,
    "monitor": 50000,
    "battery": 80000
  }
  return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
  """"Apply a discount tier to a price and return the final price.
      Available tiers: bronze, silver, gold.
  """
  discounts = {
    "bronze": 5,
    "silver": 12,
    "gold": 23
  }

  discount = discounts.get(discount_tier.lower(), 0)
  return round(price * (1 - discount/100), 2)


@traceable(name="langchain agent loop")
def run_agent(question: str) -> None:
  # initialize tools
  tools = [get_product_price, apply_discount]
  tools_dict = {tool.name: tool for tool in tools}


  # initialize and bind model with tools 
  llm = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="Groq"
  )
  llm_with_tools = llm.bind_tools(tools)
  

  # bind with prompt
  messages = [ 
    SystemMessage(content="""You are a helpful shopping assistant.
    You have access to a product catalog tool and a discount tool.

    Rules:
    - Never guess or assume any product price.
    - You must solve tasks in phases:

    Iteration 1:
    - Identify required information.
    - Call get_product_price if needed.

    Iteration 2:
    - Analyze the retrieved information.
    - Call apply_discount if needed.

    Iteration 3:
    - Produce the final answer.

    - Never combine multiple reasoning steps into one iteration.
    - If the user does not specify a discount tier, ask them which tier they
      want. Do not assume one.
    """),
        HumanMessage(content=question)
    ]

  # Implementing the agent loop
  for iteration in range(1, MAX_ITERATIONS + 1):

    print(f"\n--- Iteration {iteration} ---")

    print("Current Messages:")
    for msg in messages:
        print(type(msg).__name__, ":", msg.content)

    ai_message = llm_with_tools.invoke(messages)

    tool_calls = ai_message.tool_calls

    print("Tool Calls:", tool_calls)

    if not tool_calls:
        print("\nFinal Answer:")
        print(ai_message.content)
        return ai_message.content

    tool_call = tool_calls[0]

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    print(f"[Tool Selected] {tool_name}")
    print(f"[Arguments] {tool_args}")

    tool_fn = tools_dict[tool_name]

    observation = tool_fn.invoke(tool_args)

    print(f"[Tool Result] {observation}")

    messages.append(ai_message)

    messages.append(
        ToolMessage(
            content=str(observation),
            tool_call_id=tool_call["id"]
        )
    )

if __name__ == "__main__":
  print("LangChain agent with tool calling\n")
  result = run_agent("What is the price of  a laptop after applying the gold discount?")
