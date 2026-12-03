# Software & Data Analysis Agents

This directory contains agentic workflows for software engineering, data analysis, machine learning, retrieval-augmented code generation, and automated experimentation.

## Key Projects

### [DataScienceAgentV2](./DataScienceAgentV2)

**The primary and actively developed data science agent.** DataScienceAgentV2 is a LangGraph-based, human-in-the-loop tabular ML agent with deterministic train/test splitting, hardened Docker execution, AST-based code verification, hybrid local/cloud model routing, telemetry, and empirical benchmark tooling.

Highlights include:
- leakage-free machine learning workflows
- interactive LangGraph orchestration
- hardened, non-networked Docker sandbox execution
- local and cloud LLM routing
- code validation and runtime feedback
- energy, latency, success-rate, and model-quality benchmarking
- reproducible experiments across 15 tabular datasets

See the **[DataScienceAgentV2 README](./DataScienceAgentV2/README.md)** for architecture, benchmark findings, research documentation, and setup instructions.

### [DataScienceAgent](./DataScienceAgent)

**The foundational DataScienceAgent project and predecessor to V2.** It provides an exploratory, notebook-oriented workflow for loading datasets, preparing features, training and evaluating models, and producing visualizations and analytical artifacts.

This version establishes the end-to-end data science structure used in the collection. For the hardened, reproducible, and actively maintained implementation, use **DataScienceAgentV2**.

## Scope

The work in this folder explores how AI agents can support:
- software development and Python code generation
- retrieval-augmented reasoning and validation
- exploratory data analysis
- machine learning experimentation and evaluation
- visualization and report generation
- feedback-driven code refinement
- secure execution of agent-generated code

## Included Work

- [`DataScienceAgentV2/`](./DataScienceAgentV2) — the primary, actively maintained agentic ML system and benchmark testbed
- [`DataScienceAgent/`](./DataScienceAgent) — the earlier structured data science and modeling workflow
- [`RAG_Code_Generation_with_Validation_Loop.ipynb`](./RAG_Code_Generation_with_Validation_Loop.ipynb) — retrieval-augmented code generation with an iterative validation loop
- [`python_code_generation.ipynb`](./python_code_generation.ipynb) — Python code-generation patterns and prompting experiments
- [`Local_Data_Analysis_and_ML_Agent.ipynb`](./Local_Data_Analysis_and_ML_Agent.ipynb.ipynb) — local-first data analysis and machine learning experimentation

## Project Evolution

The collection demonstrates a progression from exploratory notebooks and structured data science workflows toward a more robust agent framework:

1. **DataScienceAgent** provides the original end-to-end experimental foundation.
2. **DataScienceAgentV2** strengthens the workflow with deterministic splits, human approval gates, sandbox isolation, code verification, routing, and telemetry.
3. The broader examples explore RAG, Python generation, validation, and local ML analysis as reusable agent patterns.

## Broader Objectives

This collection aims to develop intelligent systems that can:
- reason over project and dataset context
- analyze local data and generate useful insights
- produce code, visualizations, and model outputs
- validate results through deterministic and iterative feedback
- balance quality, security, latency, cost, and energy use
- document and reproduce automated data science workflows
