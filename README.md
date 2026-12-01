# agent-system

A multi-agent personal assistant: a supervisor agent routes a request to specialist sub-agents, delegates, and assembles the result.
Orchestration and tool-calling written from scratch before reaching for a framework

**STATUS** in progress - Phase 2. The agent loop is a class that can be instantiated per specialist, with real file tools, error recovery, and long-term memory in SQLite shared between agents. Next: the supervisor.
