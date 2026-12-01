# Lab: Build a Multi-Agent Underwriting Pipeline

## Overview
This week you'll build a multi-agent system from scratch: an insurance underwriting pipeline where separate agents handle intake, enrichment, risk scoring, and a final recommendation. You'll apply everything from this week, state/memory management, observability and tracing, and integration patterns with deliberate failure handling. No starter files, datasets, or containers are provided.

If you want a deeper reference on multi-agent design patterns beyond what the lesson covered, Anthropic's engineering guide [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) covers exactly this material, when to use a fixed workflow versus a dynamic agent, and patterns like prompt chaining, routing, and parallelization, worth reading before you commit to an architecture. As always, ask Claude directly if you want help understanding a pattern or working through how it applies to your specific design.

## The Scenario
An applicant submits an insurance application. Your pipeline needs to: capture their basic information (intake), gather any additional relevant data (enrichment), calculate a risk score (risk scoring), and produce a final recommendation (approve, deny, or refer to a human underwriter).

If you're unsure how a tool or concept works beyond what the lesson covered, ask Claude (in a regular conversation, separate from your script) to explain it, or to help you research an unfamiliar library, technique, or error message before you implement it.

## Suggested Approach (Read This Before Starting)
Multi-agent systems fail most often because people try to build all the agents and their coordination at once. Build up in stages instead:

1. Build and test each agent as a standalone function first, completely separate from any orchestration. Write `intake_agent(raw_application)`, test it in isolation with a hardcoded input, and confirm it produces reasonable output before it ever needs to talk to another agent.
2. Decide your state-sharing pattern before writing orchestration code. Following this week's article, choose either a shared state store (a simple dictionary or a local file/database representing "the case record," which each agent reads from and writes to) or explicit message passing (each agent's output becomes the next agent's input directly, no shared store). Write this decision down before coding it, it should be a deliberate choice, not something that emerges by accident.
3. Connect two agents first, not all four. Get intake successfully handing off to enrichment, confirm the handoff works correctly and enrichment receives what it needs, before adding risk scoring and recommendation on top.
4. Add tracing from the start, not as an afterthought. Once you have two agents connected, add a simple logging structure (following this week's trace format) that records what each agent did, when, and how long it took. Confirm you can see a clear trace before adding more agents, it's much easier to build this habit early than to retrofit it once four agents are already interacting.
5. Add the remaining two agents one at a time, using the same pattern: connect, confirm the trace shows the handoff correctly, then move to the next.
6. Add failure handling last, once the full four-agent pipeline works correctly on a normal case. Then deliberately introduce a failure (simulate a timeout or bad response from one agent) and confirm your handling behaves as intended.

## What You'll Do

### Part 1: Design Your State and Memory Approach
Document your choice: shared state store or message passing, and why. Define what data each agent needs to read and what it produces.

### Part 2: Build Each Agent as a Standalone Function
Implement `intake_agent`, `enrichment_agent`, `risk_scoring_agent`, and `recommendation_agent` as individually testable functions, each using an LLM call for its reasoning step. Write a unit test for each agent using a hardcoded, known input, confirming it produces reasonable output before connecting anything.

### Part 3: Connect the Pipeline with Tracing
Wire the four agents together using your chosen state-sharing pattern. Add tracing that logs, for each agent: what it received, what it produced, duration, and token usage. Run at least 3 different mock applications through the full pipeline and capture their complete traces.

### Part 4: Cost and Latency Budgeting
Using your captured traces, calculate the actual cost and total latency per case. State whether this would be acceptable for a real-time use case versus an overnight batch use case, and explain your reasoning.

### Part 5: Simulate and Handle a Failure
Deliberately introduce a failure in one agent (e.g., make the risk scoring agent's underlying call raise a timeout exception on a specific test case). Implement handling for it, following the retry-then-escalate pattern from this week's integration article, and confirm your system behaves correctly: it should not crash, and it should either recover or clearly flag the case for human review rather than silently producing an incomplete or wrong recommendation.

### Part 6: Pipeline
Push all agent code, tests, and tracing through your CI pipeline.

## Deliverable
Submit a single PDF containing screenshots, in order, of:

1. Your state/memory design decision and rationale
2. Each agent's standalone unit test, and terminal output showing them passing
3. Your full pipeline code, including the state-sharing/message-passing mechanism
4. Your tracing implementation
5. Full traces for 3 different mock applications run through the complete pipeline
6. Your cost/latency calculation and written analysis (real-time vs. batch suitability)
7. Your simulated failure, the handling code, and terminal output showing the system responding correctly (retry, then escalate, not crash)
8. A passing pipeline run

## Rubric (100 points)

| Criteria | Points |
| :--- | :---: |
| State/memory approach is clearly designed and justified before implementation | 8 |
| All four agents implemented and individually unit tested | 15 |
| Pipeline correctly connects all four agents using the chosen state pattern | 15 |
| Tracing captures agent, input/output, duration, and token usage for each step | 15 |
| Traces are captured and legible for all 3 test applications | 8 |
| Cost/latency analysis is accurate and draws a specific, justified conclusion | 12 |
| Simulated failure is handled correctly (retry then escalate, no crash, no silent wrong answer) | 17 |
| Submitted and passing through the pipeline | 10 |
| **Total** | **100** |