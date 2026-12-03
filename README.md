# agent-system

A multi-agent personal assistant: a supervisor agent routes a request to specialist sub-agents, delegates, and assembles the result.
Orchestration and tool-calling written from scratch before reaching for a framework

**STATUS** in progress - Phase 3. A supervisor routes requests to specialist sub-agents by holding each one as a tool, so the existing loop does the routing, sequencing and aggregation. Agents have real file tools, long-term memory in SQLite, error recovery, and a 95-case test suite. Next: evals.

Run it: `python supervisor.py "your request"`, or `python agent.py "..."` for a single agent.
