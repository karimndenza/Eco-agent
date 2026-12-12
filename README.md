# E-Commerce Pricing Agent: Agents Under the Hood (Chapter 3)

An AI agent for a hardware store. It looks up a product's price, applies a
tier-based discount, and answers the customer. The agent loop is written **by
hand** with LangChain primitives, so you can see exactly what `create_agent`
does for you.

This project follows Chapter 3 of *AI Agents and Harnesses Foundations*
(Packt, Eden Marco).

---

## What the agent does

A customer asks:

> What is the price of a laptop after applying the gold discount?

The agent has two tools:

| Tool | What it does |
|---|---|
| `get_product_price(product)` | Looks up the price in the catalog |
| `apply_discount(price, discount_tier)` | Applies a bronze, silver, or gold discount |

**Catalog**

| Product | Price |
|---|---|
| laptop | $1299.99 |
| headphones | $149.95 |
| keyboard | $89.50 |

**Discount tiers**

| Tier | Discount |
|---|---|
| bronze | 5% |
| silver | 12% |
| gold | 23% |

The discount math lives in a tool because language models are unreliable at
arithmetic. The model decides **what to do**, and the tools do the exact work.

## What you will learn

- The ReAct loop: Thought, Action, Observation, repeat
- The `@tool` decorator, `bind_tools`, and `init_chat_model`
- Message types: `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`
- The "scratchpad" (the growing message history)
- Defensive prompting to stop hallucinated prices
- A safety limit (`MAX_ITERATIONS`) against runaway loops
- Tracing a run in LangSmith
- Switching models by changing one string

## How it works

```mermaid
flowchart LR
    Q[User question] --> T[Thought: LLM decides]
    T -->|tool call| A[Action: run tool]
    A --> O[Observation: tool result]
    O --> T
    T -->|no tool call| F[Final answer]
```

For the laptop question the loop runs three times:

| Iteration | LLM decision | Result |
|---|---|---|
| 1 | Call `get_product_price("laptop")` | 1299.99 |
| 2 | Call `apply_discount(1299.99, "gold")` | 1000.99 |
| 3 | No tool call, write the answer | Final answer |

The LLM never runs anything itself. It only returns a *request* to call a
tool. Our code runs the tool and appends the result to the message history,
and the next LLM call sees everything that happened so far.

## Project structure

```
.
├── main.py   # Layer 1: this chapter
├── .env                # your secrets (never commit)
├── .env.example        # template without secrets
├── .gitignore
├── .python-version
├── pyproject.toml      # dependencies (managed by uv)
├── uv.lock             # exact pinned versions (managed by uv)
└── README.md
```

## Prerequisites

| Need | Why |
|---|---|
| Git | Branches and commits |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Virtual environment and packages |
| An editor (Cursor, VS Code, PyCharm) | Writing and debugging |
| One model provider (see Step 7) | The LLM must support **tool/function calling** |
| A free [LangSmith](https://smith.langchain.com) account | Viewing traces (recommended) |

## Environment setup (Windows PowerShell)

### Step 1: Install and check uv

```powershell
pip install uv
uv --version
```

### Step 2: Create your branch

Run this inside your cloned repository. Choose a branch name that does not
already exist on the remote. The book's finished version is
`project/agents-under-the-hood`.

```powershell
git checkout --orphan project/agents-under-the-hood-1
```

An orphan branch has no history. Files from the previous branch stay staged,
so unstage them if you want a clean first commit:

```powershell
git rm -r --cached .
```

### Step 3: Initialize the project

```powershell
uv init
```

Recent uv versions create `src/<project_name>/__init__.py` and no `main.py`.
Older versions create `main.py`, which this project does not need, so delete
it. **Do not delete `src`** unless you also remove the `[build-system]` and
`[project.scripts]` sections from `pyproject.toml`, or uv will fail to build.

For a cleaner start, use `uv init --bare` instead. It creates only
`pyproject.toml`.

### Step 4: Install dependencies

```powershell
uv add langchain langchain-ollama langchain-openai langchain-groq python-dotenv black isort
```

This creates the `.venv` folder, writes `pyproject.toml`, and generates
`uv.lock`. You never create those by hand.

| Package | Purpose |
|---|---|
| `langchain` | `init_chat_model`, `@tool`, core abstractions |
| `langchain-ollama` | Local models through Ollama |
| `langchain-openai` | OpenAI models |
| `langchain-groq` | Groq models (free tier) |
| `python-dotenv` | Loads `.env` |
| `black`, `isort` | Code formatting |

### Step 5: Add a .gitignore

```powershell
curl.exe -o .gitignore https://raw.githubusercontent.com/github/gitignore/main/Python.gitignore
```

Use `curl.exe`, because plain `curl` in PowerShell is an alias for a different
command. The template ignores `.venv` and `.env`.

### Step 6: Create the .env file

Create `.env.example` (safe to commit):

```
# Model in provider:model format
MODEL=groq:openai/gpt-oss-120b

# Provider keys (only the one you use)
GROQ_API_KEY=

# LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=ReAct-under-the-hood
```

Then copy it and fill in your real keys:

```powershell
Copy-Item .env.example .env
```

Rules for `.env`: no quotes, no spaces around `=`, and never commit it.

### Step 7: Choose a model

Any model that supports tool calling works. Switching is a one-line change to
`MODEL` in `.env`.

**Option A: Groq (free tier, hosted)**

1. Create a key at https://console.groq.com/keys
2. Put it in `.env` as `GROQ_API_KEY`
3. Set `MODEL=groq:openai/gpt-oss-120b`

Groq retires models from time to time. If you get a "model does not exist"
error, list the models your key can use:

```powershell
uv run python -c "from dotenv import load_dotenv; load_dotenv(); from groq import Groq; print([m.id for m in Groq().models.list().data])"
```

Free tiers have per-minute token limits. If you hit one, wait about a minute.

**Option B: Ollama (local, no API key, no limits)**

```powershell
ollama pull gemma4
ollama list
ollama serve
```

Set `MODEL=ollama:gemma4`. Pick any model that has the "tools" tag on
ollama.com/library. The book uses a 27B Qwen model of about 17 GB, which needs
a strong computer; a smaller model is easier to run but follows instructions
less reliably. If `ollama serve` says the address is already in use, Ollama is
already running in the background.

**Option C: OpenAI**

Put `GROQ_API_KEY` in `.env` and set `MODEL=groq:<model-name>`. The
account needs billing set up.

### Step 8: Verify the environment

```powershell
uv run python -c "import langchain, langchain_core; print(langchain.__version__)"
```

If it prints a version number, the virtual environment works.


### Why it is written this way

- **Docstrings and type hints matter.** `@tool` sends the function name,
  argument names, type hints, and docstring to the model. The model decides
  which tool to call and with what arguments from that description alone.
- **`tools_dict`** maps the tool name string the model returns to the real
  tool object.
- **`bind_tools`** attaches the tool descriptions to every model request.
- **`ToolMessage` with `tool_call_id`** ties each result to the request that
  asked for it. Every tool call needs its own `ToolMessage`.
- **The system prompt rules** (defensive prompting) stop weaker models from
  inventing prices or computing discounts themselves.
- **`MAX_ITERATIONS`** stops a loop that never reaches an answer.
- **`wait_for_all_tracers()`** uploads pending traces before Python exits.

## Run it

```powershell
uv run python main.py
```

Expected output (the wording of the final answer varies by model):

```
LangChain agent with tool calling

--- Iteration 1 ---
  >> Executing get_product_price(product='laptop')

--- Iteration 2 ---
  >> Executing apply_discount(price=1299.99, discount_tier='gold')

--- Iteration 3 ---

Final answer: The laptop costs $1,000.99 with the gold discount.
```

## Check the trace in LangSmith

1. Open https://smith.langchain.com and go to **Tracing**.
2. Open the project `Eco-agent`.
3. Click the trace named **LangChain Agent Loop**.
4. Expand the tree: each model call and tool call appears as a nested step.
5. Click a model step to see the exact messages sent, the tokens used, and
   the time taken.

The ids on the `AIMessage` tool call and its `ToolMessage` match, which is how
LangSmith links request and result.

## Experiments

1. **Remove the rules** from `SYSTEM_PROMPT` and watch a weaker model guess
   prices or do the math itself.
2. **Ask without a tier** ("What is the price of a laptop?") and check that
   the agent asks which tier you want.
3. **Ask for an unknown product** and see what the tools return.
4. **Switch models** by changing `MODEL` in `.env`. Compare the traces. A
   cheaper or smaller model may skip the tools entirely, so evaluate before
   switching in a real application.
5. **Set `MAX_ITERATIONS = 2`** and see the safety limit trigger.
6. **Run in the debugger** with a breakpoint on the `llm_with_tools.invoke`
   line and inspect `ai_message.tool_calls`.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `401 Incorrect API key` | The key in `.env` is wrong, or a Windows variable overrides it. Check with `echo $env:GROQ_API_KEY` |
| `404 model does not exist` | The model was retired. List current models (Step 7, Option A) |
| `413` or `429` rate limit | Per-minute token limit. Wait about a minute, or use a model with a higher limit |
| `Unable to infer model provider` | Use `provider:model`, such as `ollama:qwen3:8b` or `groq:openai/gpt-oss-120b` |
| Connection refused on Ollama | Start Ollama (`ollama serve`) and check `ollama list` |
| Model answers without calling tools | The model is too weak or lacks tool support. Use a larger model |
| `ModuleNotFoundError` | Run with `uv run python ...`, or run `uv sync` first |
| `Failed to build ... Expected a Python module at src/...` | You deleted the `src` folder. Restore it or edit `pyproject.toml` |
| `403` from LangSmith, or no traces | Re-copy `LANGSMITH_API_KEY`. EU accounts also need `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` |
| `can't create new thread at interpreter shutdown` | Harmless. `wait_for_all_tracers()` at the end of the script prevents it |

## Commit your work

```powershell
git status --short        # .env must NOT be listed
git add .gitignore .python-version pyproject.toml uv.lock 1_agent_loop_langchain_tool_calling.py README.md .env.example
git commit -m "Layer 1: ReAct agent loop with LangChain tool calling"
```

Never commit `.env`. It holds your API keys.

## What comes next

The same agent, rebuilt with less abstraction:

| Layer | File | Idea |
|---|---|---|
| 1 | `1_agent_loop_langchain_tool_calling.py` | LangChain primitives (this chapter) |
| 1 | `2_agent_loop_raw_function_calling.py` | No LangChain objects: raw Ollama SDK and hand-written JSON schemas (Chapter 4) |
| 2 | `3_raw_react_prompt.py` | No function calling at all: a ReAct prompt, regular expressions, and a scratchpad (Chapter 5) |

## Glossary

| Term | Meaning |
|---|---|
| Agent loop / ReAct | Repeat: LLM thinks, a tool acts, the result is observed |
| Tool call | The LLM's request to run a function with certain arguments |
| Observation | The result of running a tool |
| Scratchpad | The growing message history sent to the LLM each turn |
| Function calling | A model feature that returns tool requests in a structured format |
| Defensive prompting | System prompt rules that block known bad behavior |

## Credits

Based on Chapter 3 of *AI Agents and Harnesses Foundations* by Eden Marco
(Packt Publishing). Code adapted for a configurable model provider.