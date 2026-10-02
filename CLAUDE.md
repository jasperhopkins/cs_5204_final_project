# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository state

- This repo is where the code goes. It was just initialized and has no commits or source files yet, so there are no build, lint, or test commands so far. Add them here once the language and tooling are chosen.
- `../CS5204_Project_Proposal_Final.pdf` (outside this repo) is the project proposal and the source of truth for scope. Read it with `pdftotext -layout ../CS5204_Project_Proposal_Final.pdf -`.

## Project: REGAL

REGAL (REgime-aware, Governance-Aware, Locality-aware scheduler) is a CS5204 (Operating Systems) team project. It takes the single-node CPU/GPU-aware scheduling ideas for agentic LLM workloads from Raj et al., arXiv:2511.00739 (CPU-aware micro-batching and mixed CPU/GPU admission control) and extends them to a small cluster of heterogeneous nodes.

Agent workloads, especially ReAct-style loops, keep switching between two regimes: CPU-bound or I/O-bound tool execution, and GPU-bound LLM inference. Tool execution can account for up to 88% of end-to-end latency.

### Planned components (from the proposal)

1. **Runtime regime classifier (Deliverable 1).** Labels each agent step as CPU-tool-bound, GPU-inference-bound, or I/O-bound. It must stay framework-agnostic: use generic signals such as call type, which device is active, and wait state, not hooks specific to one agent framework. It should sit in front of different harnesses (ReAct loops, host-orchestrated pipelines) without changes to them.
2. **Distributed CPU/GPU-aware admission and placement (Deliverable 2).** A cluster-level scheduler with request-type-aware queues for each node class, plus a cluster-wide concurrency policy. That policy keeps CPU oversubscription on one node from starving GPU utilization elsewhere.
3. **Locality and affinity-aware routing (Deliverable 3).** Follow-up inference calls go to nodes that already hold warm KV-cache or session state for that request. Tool calls go to nodes co-located with the data or resources the tool needs.
4. **Stretch goal: compliance-aware scheduling.** Declarative policies (data-residency labels, tool-access scope, trust-domain tags) first narrow the cluster to a feasible node set. The performance-aware placement from Deliverables 2–3 then runs only within that set. Compliance is a hard scheduling constraint here, not a separate interception layer added afterward.

### Design constraints

- Keep the control plane thin. Reuse existing serving infrastructure (e.g., vLLM-style inference servers) instead of building new inference or sandboxing primitives.
- The target is a modest, non-specialized cluster: a handful of mixed CPU-heavy and GPU-heavy nodes, not edge or resource-constrained hardware.

### Evaluation plan

- Workloads: tool-heavy, inference-heavy, and mixed agentic workloads under open-loop arrival.
- Metrics: P50/P90 latency and throughput, compared against locality-blind (load-only or round-robin) and centralized baselines. Deliverable 3 also measures how much redundant recompute is avoided.
- Stretch goal: policy-violation rate and scheduling/enforcement overhead under adversarial or misconfigured placement requests, compared against an unconstrained scheduler.

## Team

Syed Sadain Haider Shah, Michael Esser, Zachary Babka, Jasper Hopkins (Virginia Tech).
