# helpdesk-mcp-agent

An authenticated FastMCP stdio server exposing policy search and helpdesk tools,
plus a LangGraph MCP client agent with dynamic tool discovery and token-budgeted
conversation compaction. All flows run offline and deterministically unless a
real `LLM_API_KEY` is configured.

## Architecture

```text
data/policy_docs/*.md
        |
        v
  PolicyKB (Chroma primary, deterministic keyword fallback)
        |
        v
FastMCP stdio server  ---- JSON-RPC over stdin/stdout ---->  ClientAgent
  search_kb (read)                                            |
  get_ticket (read, untrusted framing)                        | session.list_tools()
  create_ticket (approval-gated write)                        | session.call_tool()
  helpdesk://policy-summary (read-only resource)              v
                                                      LangGraph StateGraph
                                                      plan -> call_tool
                                                           -> respond -> remember
                                                              |          |
                                                     ChatGroq/mock   MemoryManager
                                                                    (tiktoken)
```

| Module | Responsibility |
| --- | --- |
| `config.py` | `Settings(BaseSettings)` loaded from `.env`; secrets are `SecretStr`. |
| `models.py` | Strict Pydantic v2 input schemas and KB result shape. |
| `security.py` | Fail-closed `hmac.compare_digest` token check and approval gate. |
| `store.py` | Seeded tickets `TKT-101`, `TKT-102`, injection fixture `TKT-999`, `TKT-1000+` writes. |
| `kb.py` | Local Markdown retrieval with deterministic BM25-style scoring. |
| `server.py` | `FastMCP("helpdesk-mcp")`: 3 tools + 1 resource, stderr-only diagnostics. |
| `memory.py` | `cl100k_base` token accounting, `keep_last_turns` pinning, durable-fact summary. |
| `client_agent.py` | Stdio MCP client, dynamic discovery, LangGraph graph, Groq/offline planner. |
| `demo.py` | End-to-end runner covering discovery, reads, gated write, injection, compaction. |

### Security controls

- Every tool requires a matching `MCP_AUTH_TOKEN`; missing, empty, or wrong tokens
  are rejected without revealing the expected value.
- `reset_password` is intentionally not exposed (least privilege).
- `create_ticket` creates nothing unless `approved=True` is passed explicitly.
- `get_ticket` frames its payload as `<tool_output untrusted="true"> ... </tool_output>`.
  The agent builds answers from an allowlist of ticket fields and keeps the
  injection fixture strictly inside that frame as data.
- The server never writes to stdout except MCP JSON-RPC; diagnostics go to stderr.

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync
copy .env.example .env
```

Edit `.env` and set a strong `MCP_AUTH_TOKEN`. The server and the client agent
read the same value, so they must match. `LLM_API_KEY` is optional: leave it
blank for the deterministic offline mock planner, or set a Groq key to plan with
`ChatGroq`.

### `.env.example` variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | empty | Groq API key; empty selects the offline mock planner. |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Groq-compatible endpoint. |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Model used for tool planning. |
| `LLM_TIMEOUT_SECONDS` | `10.0` | Model request timeout. |
| `LLM_MAX_RETRIES` | `2` | Model retry count. |
| `MCP_AUTH_TOKEN` | placeholder | Shared secret for all three tools (required). |
| `MAX_HISTORY_TOKENS` | `300` | Memory budget enforced after every turn. |
| `KEEP_LAST_TURNS` | `4` | Turns pinned verbatim during compaction. |
| `POLICY_DOCS_DIR` | `data/policy_docs` | Directory of local Markdown policies. |

Never commit `.env`. Keep secrets out of source control and logs.

## Run the stdio server

```powershell
uv run python -m helpdesk_mcp.server
```

The process speaks MCP JSON-RPC on stdout; use a client (below), not a shell, to
interact with it.

## MCP Inspector

Explore the three tools and the `helpdesk://policy-summary` resource with the
MCP Inspector:

```powershell
uv run mcp dev src/helpdesk_mcp/server.py
```

If the `mcp` CLI is unavailable, the equivalent inspector launcher is:

```powershell
npx @modelcontextprotocol/inspector uv run python -m helpdesk_mcp.server
```

## Verify

```powershell
uv run python -m ruff check .
uv run python -m pytest
uv run python -m helpdesk_mcp.demo
```

The demo connects a real stdio client, prints discovered tools, runs the read
and approval-gated write flows, shows that `TKT-999` injection stays inside the
untrusted frame, and reports token counts before/after compaction.
