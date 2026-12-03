# MultiModalAgents

This directory contains multimodal AI workflows and applications for visual understanding, video analysis, and exercise assessment. The projects explore how language models and vision-capable models can interpret visual inputs, reason over video, and produce useful analysis.

## Main projects

These are the two main projects in this folder:

- **[WorkoutAnalyzerAppV2](./WorkoutAnalyzerAppV2/)** — a workout-video analysis application focused on reviewing exercise technique and movement quality.
- **[Project Nexar](./ProjectNexar/)** — a hybrid edge–cloud, multi-agent dashcam triage system for collision and near-miss anticipation. See the [Project Nexar README](./ProjectNexar/README.md) for its architecture, research findings, benchmark results, and setup instructions.

## Included components

- `01_sequential_multimodal_narrative_generator.ipynb` — a sequential multimodal pipeline for generating narrative descriptions from visual inputs and task-specific prompts.
- `02_asynchronous_multimodal_portfolio_evaluator.ipynb` — an asynchronous workflow for evaluating multimodal outputs in a portfolio-style analytical setting.
- `03_Local_Edge_Gym_Form_Analyzer_Ollama.ipynb` — a local, edge-oriented gym form analysis workflow built around Ollama.
- `04_Batch_Video_Analysis_ThreadPool.py` — a parallel batch-processing script for analyzing videos by extracting and evaluating frames.
- `WorkoutAnalyzerApp/` and `WorkoutAnalyzerAppV2/` — earlier iterations of the workout analysis application.
- `ProjectNexar/` — the Project Nexar application, source code, evaluation tools, and technical report.

## Research and application focus

- Exercise recognition and classification
- Gym form assessment and movement-quality analysis
- Posture and range-of-motion review
- Multimodal reasoning over sequential visual frames
- Dashcam video triage for collision and near-miss anticipation
- Local and hybrid edge–cloud deployment of vision-language pipelines

## Typical video-analysis workflow

1. Load a video or set of videos.
2. Extract representative frames or keyframes.
3. Prepare the visual data for multimodal inference.
4. Use a vision-capable model to reason over the frames.
5. Generate structured assessments, recommendations, or summaries.

## Technical requirements

Requirements vary by project. The examples in this directory may use Python, OpenCV, LangChain, Ollama, Streamlit, and a vision-capable model. Refer to each project's README or setup instructions for its specific dependencies and configuration.

## Notes

The notebooks and scripts are practical research and prototyping tools for multimodal video analytics. The workout analyzer projects extend this work into a user-facing fitness application, while Project Nexar applies multimodal and multi-agent reasoning to dashcam video triage.
