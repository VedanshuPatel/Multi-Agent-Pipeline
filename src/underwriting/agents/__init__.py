"""The four underwriting agents.

Each agent is a plain function in its own module: it receives exactly the data it needs plus an
injected ``llm``, makes one LLM call for its reasoning step, and returns a plain dict. The LLM
interprets; code holds the facts and the rules.
"""
