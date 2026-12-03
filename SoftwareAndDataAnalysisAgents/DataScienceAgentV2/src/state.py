import os
from typing import Any, Dict, Literal, Optional, Tuple, TypedDict
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

ProviderType = Literal["local", "cloud", "hybrid"]
CriticMode = Literal["ast_only", "local", "cloud"]
TaskType = Literal["binary_classification", "multiclass_classification", "regression"]
SandboxBackend = Literal["subprocess", "docker"]


class DataScienceState(TypedDict, total=False):
    # --- Core Inputs ---
    dataset_path: str
    target_column: str

    # --- Experiment / Ablation Routing Config ---
    coder_provider: ProviderType        # "local", "cloud", or "hybrid"
    critic_provider: CriticMode         # "ast_only", "local", or "cloud"
    sandbox_backend: SandboxBackend     # "subprocess" or "docker"
    docker_image: str                   # default: "dsa-v2-sandbox:latest"
    hybrid_local_attempts: int          # Attempts kept local in hybrid mode before escalating (default: 1)
    cloud_model: str                    # e.g. "google/gemini-3.7-flash"
    local_coder_model: str              # default: "qwen2.5-coder:3b"
    local_critic_model: str             # default: "llama3.2:3b"

    # --- Phase 2A: EDA & Leakage-Free Splits ---
    task_type: Optional[TaskType]
    dataset_summary: Optional[str]
    missing_values_summary: Optional[str]
    class_balance_summary: Optional[str]
    requires_imputation: bool
    requires_encoding: bool
    train_path: Optional[str]
    test_path: Optional[str]

    # --- Human-in-the-Loop Decisions ---
    imputation_strategy: Optional[str]
    encoding_strategy: Optional[str]
    scaling_strategy: Optional[str]
    model_type: Optional[str]
    tuning_strategy: Optional[str]

    # --- Phase 2B/2C: Critic, Hybrid Escalation & Bounded Retry Loop ---
    current_stage: Literal["eda", "training"]
    generated_code: Optional[str]
    active_coder_provider: Optional[Literal["local", "cloud"]]
    escalated_to_cloud: bool
    critic_passed: bool
    critic_feedback: Optional[str]
    critic_source: Optional[Literal["ast", "llm", "none"]]
    critic_parse_status: Optional[str]
    execution_error: Optional[str]
    retry_count: int
    max_retries: int
    ast_catches: int
    llm_catches: int

    # --- Final Artifacts & Metrics ---
    hyperparameters: Optional[Dict[str, Any]]
    model_metrics: Optional[str]
    saved_model_path: Optional[str]
    exported_script_path: Optional[str]


def resolve_provider_and_model(
    role: Literal["coder", "critic"],
    state: DataScienceState,
) -> Tuple[Literal["local", "cloud"], str]:
    """Resolves the concrete ('local' or 'cloud') provider and model name for the current step."""
    if role == "coder":
        configured = state.get("coder_provider", "local")
        if configured == "hybrid":
            # Task-aware routing: escalate complex PyTorch/CUDA scripts directly to cloud
            if state.get("model_type") == "PyTorch Neural Network":
                resolved: Literal["local", "cloud"] = "cloud"
            else:
                local_budget = int(state.get("hybrid_local_attempts", 1))
                resolved = "cloud" if state.get("retry_count", 0) >= local_budget else "local"
        else:
            resolved = "cloud" if configured == "cloud" else "local"

        model_name = (
            state.get("cloud_model", "google/gemini-3.7-flash")
            if resolved == "cloud"
            else state.get("local_coder_model", "qwen2.5-coder:3b")
        )
        return resolved, model_name

    # Critic role
    critic_mode = state.get("critic_provider", "ast_only")
    if critic_mode == "cloud":
        return "cloud", state.get("cloud_model", "google/gemini-3.7-flash")
    return "local", state.get("local_critic_model", "llama3.2:3b")


def get_llm(role: Literal["coder", "critic"], state: DataScienceState):
    """Returns the configured local Ollama or cloud AICREDITS LLM."""
    provider, model_name = resolve_provider_and_model(role, state)

    if provider == "cloud":
        api_key = os.getenv("AICREDITS_API_KEY")
        base_url = os.getenv("AICREDITS_BASE_URL")
        if not api_key or not base_url:
            raise ValueError(
                "Missing AICREDITS_API_KEY or AICREDITS_BASE_URL in .env"
            )
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
        )

    return ChatOllama(
        model=model_name,
        temperature=0,
        num_ctx=4096,
        num_predict=1536,     # Hard cap (~75-85s max on GTX 1050 Ti; prevents infinite loops)
        repeat_penalty=1.1,   # Breaks greedy repetition loops at temperature=0
        keep_alive="15s",     # Releases VRAM promptly so PyTorch CUDA training has headroom
    )