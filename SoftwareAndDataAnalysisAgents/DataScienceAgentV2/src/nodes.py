"""
Core LangGraph nodes for DataScienceAgentV2.

Phase 2A: Deterministic EDA, task-type inference, and leakage-free train/test splitting.
Phase 2B/2C: HITL configuration gates, hybrid local->cloud codegen, telemetry, and Docker sandbox.
Phase 2D (v2.1): Dynamic, task-specialized, positive-only prompts + 5xx exponential-backoff retry.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage
from langgraph.types import interrupt
from sklearn.model_selection import train_test_split

from src.sandbox import PROJECT_ROOT, execute_python_script
from src.state import DataScienceState, TaskType, get_llm, resolve_provider_and_model
from src.telemetry import get_active_telemetry


# ---------------------------------------------------------------------------
# Helpers & Cloud 5xx Retry Wrapper
# ---------------------------------------------------------------------------

TRANSIENT_API_MARKERS = (
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "rate limit",
    "too many requests",
    "timed out",
    "connection reset",
    "500",
    "502",
    "503",
    "504",
    "429",
)


def _invoke_with_retry(runnable, payload, max_attempts: int = 4, base_delay: float = 4.0):
    """Retries transient cloud 5xx / timeout / rate-limit errors with exponential backoff."""
    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            err_lower = str(exc).lower()
            status_code = getattr(exc, "status_code", None)
            is_transient = (
                status_code in {429, 500, 502, 503, 504}
                or any(marker in err_lower for marker in TRANSIENT_API_MARKERS)
            )
            if not is_transient or attempt == max_attempts:
                raise
            wait_sec = base_delay * (2 ** (attempt - 1))
            print(
                f"[API RETRY {attempt}/{max_attempts - 1}] Transient LLM error: "
                f"{type(exc).__name__} ({exc}). Sleeping {wait_sec:.1f}s..."
            )
            time.sleep(wait_sec)


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def extract_code_block(llm_response: Any) -> str:
    text = _normalize_content(llm_response)
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.replace("Action: python_repl_ast", "").replace("Action Input:", "").strip()


def infer_task_type(target_series: pd.Series) -> TaskType:
    """Deterministically classifies target as binary, multiclass, or regression."""
    clean = target_series.dropna()
    nunique = int(clean.nunique())

    if (
        pd.api.types.is_object_dtype(clean)
        or pd.api.types.is_string_dtype(clean)
        or isinstance(clean.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(clean)
    ):
        return "binary_classification" if nunique <= 2 else "multiclass_classification"

    is_integer_like = pd.api.types.is_integer_dtype(clean) or bool(
        np.all(np.isclose(clean.to_numpy(dtype=float) % 1, 0))
    )
    if is_integer_like and nunique <= 15 and (nunique <= 10 or (nunique / max(len(clean), 1)) < 0.05):
        return "binary_classification" if nunique <= 2 else "multiclass_classification"

    return "regression"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# ---------------------------------------------------------------------------
# Phase 2A: Deterministic EDA & Leakage-Free Train/Test Split
# ---------------------------------------------------------------------------

def eda_and_split_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- 1. EDA & LEAKAGE-FREE SPLIT NODE ---")
    tel = get_active_telemetry()
    t0 = time.perf_counter()

    raw_path = _resolve_path(state["dataset_path"])
    target_col = state["target_column"]

    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_path}")

    df = pd.read_csv(raw_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not in columns: {list(df.columns)}")

    dropped_target_nans = int(df[target_col].isna().sum())
    if dropped_target_nans > 0:
        df = df.dropna(subset=[target_col]).reset_index(drop=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    task_type = infer_task_type(y)
    missing_counts = X.isna().sum()
    requires_imputation = bool(missing_counts.sum() > 0)

    cat_cols = X.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    requires_encoding = len(cat_cols) > 0

    stratify_y = None
    if task_type != "regression" and int(y.value_counts().min()) >= 2:
        stratify_y = y

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=stratify_y
    )

    splits_dir = PROJECT_ROOT / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem
    train_path = splits_dir / f"{stem}_train.csv"
    test_path = splits_dir / f"{stem}_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    plots_dir = PROJECT_ROOT / "plots" / stem
    plots_dir.mkdir(parents=True, exist_ok=True)
    for col in num_cols[:12]:
        fig, ax = plt.subplots(figsize=(6, 4))
        X[col].dropna().hist(bins=30, ax=ax, edgecolor="black")
        ax.set_title(f"Distribution: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(plots_dir / f"{_slugify(col)}_eda_distribution.png")
        plt.close(fig)

    if task_type == "regression":
        balance_summary = (
            f"Regression target '{target_col}': min={y.min():.4f}, "
            f"median={y.median():.4f}, mean={y.mean():.4f}, max={y.max():.4f}"
        )
    else:
        counts = y.value_counts().to_dict()
        ratios = (y.value_counts(normalize=True) * 100).round(2).to_dict()
        balance_summary = f"Class counts: {counts} | Class %: {ratios}"

    missing_summary = (
        missing_counts[missing_counts > 0].to_string()
        if requires_imputation
        else "No missing values in feature columns."
    )

    dataset_summary = (
        f"Dataset: {raw_path.name} | Rows: {len(df)} (train={len(train_df)}, test={len(test_df)})\n"
        f"Target: {target_col} | Inferred Task Type: {task_type}\n"
        f"Dropped missing-target rows: {dropped_target_nans}\n"
        f"Numerical features ({len(num_cols)}): {num_cols}\n"
        f"Categorical features ({len(cat_cols)}): {cat_cols}\n"
        f"{balance_summary}"
    )

    if tel is not None:
        tel.stage_seconds["eda_and_split"] = round(
            tel.stage_seconds.get("eda_and_split", 0.0) + (time.perf_counter() - t0), 3
        )

    print(dataset_summary)
    print(f"Saved splits -> {train_path.name}, {test_path.name}")

    return {
        "task_type": task_type,
        "dataset_summary": dataset_summary,
        "missing_values_summary": missing_summary,
        "class_balance_summary": balance_summary,
        "requires_imputation": requires_imputation,
        "requires_encoding": requires_encoding,
        "train_path": str(train_path),
        "test_path": str(test_path),
        "current_stage": "training",
        "retry_count": 0,
        "max_retries": state.get("max_retries", 3),
        "ast_catches": 0,
        "llm_catches": 0,
        "escalated_to_cloud": False,
        "active_coder_provider": None,
        "critic_passed": False,
        "critic_feedback": None,
        "critic_parse_status": None,
        "execution_error": None,
    }


# ---------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Decision Nodes
# ---------------------------------------------------------------------------

def ask_imputation_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- PAUSED: ASK IMPUTATION ---")
    if state.get("requires_imputation"):
        choice = interrupt(
            {
                "question": "Select Imputation Strategy:",
                "options": ["median", "mean", "most_frequent", "KNN", "Drop"],
            }
        )
        return {"imputation_strategy": choice}
    return {"imputation_strategy": "None"}


def ask_encoding_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- PAUSED: ASK ENCODING ---")
    if state.get("requires_encoding"):
        choice = interrupt(
            {
                "question": "Categorical features detected! Select Encoding Strategy:",
                "options": ["OneHotEncoding", "LabelEncoding"],
            }
        )
        return {"encoding_strategy": choice}
    return {"encoding_strategy": "None"}


def ask_scaling_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- PAUSED: ASK SCALING ---")
    choice = interrupt(
        {
            "question": "Select Scaling Strategy:",
            "options": ["StandardScaler", "MinMaxScaler", "None"],
        }
    )
    return {"scaling_strategy": choice}


def ask_model_type_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- PAUSED: ASK MODEL TYPE ---")
    choice = interrupt(
        {
            "question": "Select Model Architecture:",
            "options": [
                "Linear (Regression/Logistic)",
                "Random Forest",
                "Gradient Boosting",
                "Support Vector Machine (SVM)",
                "PyTorch Neural Network",
            ],
        }
    )
    return {"model_type": choice}


def ask_tuning_node(state: DataScienceState) -> Dict[str, Any]:
    print("--- PAUSED: ASK TUNING STRATEGY ---")
    model = state.get("model_type", "the model")
    choice = interrupt(
        {
            "question": f"Select Hyperparameter Tuning Strategy for {model}:",
            "options": ["GridSearchCV", "RandomizedSearchCV", "None"],
        }
    )
    return {"tuning_strategy": choice}


# ---------------------------------------------------------------------------
# Phase 2D (v2.1): Dynamic Positive-Only Prompt Builders
# ---------------------------------------------------------------------------

def _build_retry_block(state: DataScienceState) -> str:
    feedback = state.get("critic_feedback")
    error = state.get("execution_error")
    prev_code = state.get("generated_code")
    if not (feedback or error):
        return ""

    issue_text = feedback if feedback else f"RUNTIME EXECUTION ERROR:\n{error}"
    return (
        "\nPREVIOUS ATTEMPT FAILED. FIX EVERY ISSUE BELOW:\n"
        f"{issue_text}\n\n"
        "PREVIOUS CODE:\n"
        f"```python\n{prev_code}\n```\n"
    )


def _resolve_sklearn_spec(model_type: str, task_type: TaskType) -> Dict[str, str]:
    is_reg = task_type == "regression"
    scoring = "'neg_root_mean_squared_error'" if is_reg else "'f1_weighted'"

    if model_type == "Linear (Regression/Logistic)":
        if is_reg:
            return {
                "import_line": "from sklearn.linear_model import Ridge",
                "init_expr": "Ridge()",
                "param_grid": "{'model__alpha': [0.1, 1.0, 10.0]}",
                "scoring": scoring,
            }
        return {
            "import_line": "from sklearn.linear_model import LogisticRegression",
            "init_expr": "LogisticRegression(max_iter=1000, random_state=42)",
            "param_grid": "{'model__C': [0.1, 1.0, 10.0]}",
            "scoring": scoring,
        }

    if model_type == "Random Forest":
        cls_name = "RandomForestRegressor" if is_reg else "RandomForestClassifier"
        return {
            "import_line": f"from sklearn.ensemble import {cls_name}",
            "init_expr": f"{cls_name}(random_state=42)",
            "param_grid": "{'model__n_estimators': [50, 100, 150], 'model__max_depth': [None, 5, 10]}",
            "scoring": scoring,
        }

    if model_type == "Support Vector Machine (SVM)":
        if is_reg:
            return {
                "import_line": "from sklearn.svm import SVR",
                "init_expr": "SVR()",
                "param_grid": "{'model__C': [0.1, 1.0, 10.0], 'model__kernel': ['rbf', 'linear']}",
                "scoring": scoring,
            }
        return {
            "import_line": "from sklearn.svm import SVC",
            "init_expr": "SVC(probability=True, random_state=42)",
            "param_grid": "{'model__C': [0.1, 1.0, 10.0], 'model__kernel': ['rbf', 'linear']}",
            "scoring": scoring,
        }

    # Default: Gradient Boosting
    cls_name = "GradientBoostingRegressor" if is_reg else "GradientBoostingClassifier"
    return {
        "import_line": f"from sklearn.ensemble import {cls_name}",
        "init_expr": f"{cls_name}(random_state=42)",
        "param_grid": (
            "{'model__n_estimators': [50, 100, 150], "
            "'model__learning_rate': [0.05, 0.1, 0.2], "
            "'model__max_depth': [3, 4, 5]}"
        ),
        "scoring": scoring,
    }


def _build_preprocessing_instructions(state: DataScienceState) -> str:
    imp = state.get("imputation_strategy") or "None"
    enc = state.get("encoding_strategy") or "None"
    scl = state.get("scaling_strategy") or "None"
    req_imp = bool(state.get("requires_imputation", False))
    req_enc = bool(state.get("requires_encoding", False))

    lines: List[str] = []

    if imp == "Drop":
        lines.append(
            "- Drop rows with missing values in `train_df` and `test_df` separately before separating features and target."
        )

    num_steps: List[str] = []
    if req_imp and imp not in ("None", "Drop"):
        if imp == "KNN":
            num_steps.append("('imputer', KNNImputer())")
        else:
            num_steps.append(f"('imputer', SimpleImputer(strategy={imp!r}))")
    if scl == "StandardScaler":
        num_steps.append("('scaler', StandardScaler())")
    elif scl == "MinMaxScaler":
        num_steps.append("('scaler', MinMaxScaler())")

    if num_steps:
        num_pipe = f"Pipeline(steps=[{', '.join(num_steps)}])"
    else:
        num_pipe = "'passthrough'"

    lines.append(
        "Import `ColumnTransformer` from `sklearn.compose` and `Pipeline` from `sklearn.pipeline`."
    )
    lines.append(
        "- Select numeric columns via `num_cols = X_train.select_dtypes(include=['number']).columns.tolist()`."
    )
    lines.append(f"- Numeric transformer: `{num_pipe}`.")

    if req_enc and enc != "None":
        if enc == "OneHotEncoding":
            enc_expr = "OneHotEncoder(handle_unknown='ignore', sparse_output=False)"
        else:
            enc_expr = "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)"
        lines.append(
            "- Select categorical columns via `cat_cols = X_train.select_dtypes(exclude=['number']).columns.tolist()`."
        )
        lines.append(
            f"- Categorical transformer: `Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', {enc_expr})])`."
        )
        lines.append(
            "- Build `preprocessor = ColumnTransformer(transformers=[('num', num_transformer, num_cols), ('cat', cat_transformer, cat_cols)])`."
        )
    else:
        lines.append(
            "- All features are numeric. Build `preprocessor = ColumnTransformer(transformers=[('num', num_transformer, num_cols)])`."
        )

    return "\n".join(lines)


def _build_sklearn_eval_instructions(task_type: TaskType) -> str:
    if task_type == "binary_classification":
        return (
            "Import `accuracy_score, f1_score, roc_auc_score` from `sklearn.metrics`. "
            "Predict `y_pred = best_model.predict(X_test)` and `y_prob = best_model.predict_proba(X_test)[:, 1]`. "
            "Print `Test Accuracy: {acc:.4f}`, `Test F1: {f1:.4f}`, and `Test ROC-AUC: {auc:.4f}`."
        )
    if task_type == "multiclass_classification":
        return (
            "Import `accuracy_score, f1_score` from `sklearn.metrics`. "
            "Predict `y_pred = best_model.predict(X_test)`. "
            "Print `Test Accuracy: {acc:.4f}` and `Test Macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}`."
        )
    return (
        "Import `root_mean_squared_error, mean_absolute_error, r2_score` from `sklearn.metrics`. "
        "Predict `y_pred = best_model.predict(X_test)`. "
        "Compute `rmse = root_mean_squared_error(y_test, y_pred)`, `mae = mean_absolute_error(y_test, y_pred)`, "
        "and `r2 = r2_score(y_test, y_pred)`. Print `Test RMSE: {rmse:.4f}`, `Test MAE: {mae:.4f}`, and `Test R2: {r2:.4f}`."
    )


def _build_sklearn_tuning_instructions(tuning: str, spec: Dict[str, str]) -> str:
    if tuning == "RandomizedSearchCV":
        return (
            f"Use `RandomizedSearchCV(pipe, param_distributions={spec['param_grid']}, "
            f"n_iter=6, cv=5, scoring={spec['scoring']}, random_state=42, n_jobs=-1)`. "
            "Fit ONLY on `(X_train, y_train)`, print `Best Parameters:`, and set `best_model = search.best_estimator_`."
        )
    if tuning == "GridSearchCV":
        return (
            f"Use `GridSearchCV(pipe, param_grid={spec['param_grid']}, "
            f"cv=5, scoring={spec['scoring']}, n_jobs=-1)`. "
            "Fit ONLY on `(X_train, y_train)`, print `Best Parameters:`, and set `best_model = search.best_estimator_`."
        )
    return "Fit `pipe.fit(X_train, y_train)` directly and set `best_model = pipe`."


def _build_sklearn_prompt(state: DataScienceState, retry_block: str) -> str:
    task_type: TaskType = state.get("task_type", "binary_classification")  # type: ignore[assignment]
    model_type = state.get("model_type", "Gradient Boosting")
    tuning = state.get("tuning_strategy", "None") or "None"
    spec = _resolve_sklearn_spec(model_type, task_type)
    prep_block = _build_preprocessing_instructions(state)
    tuning_block = _build_sklearn_tuning_instructions(tuning, spec)
    eval_block = _build_sklearn_eval_instructions(task_type)

    target_step = (
        "If `y_train` is non-numeric, fit `LabelEncoder()` ONLY on `y_train` and apply `.transform(y_test)`."
        if task_type != "regression"
        else "Keep numeric regression targets `y_train` and `y_test` unchanged."
    )

    return f"""You are a senior ML engineer. Write a concise, self-contained, leakage-free scikit-learn script (~55-75 lines) implementing ONLY the exact configuration below.

PRE-DEFINED RUNTIME VARIABLES (already injected at the top of the file; use directly without reassigning):
- `train_path`, `test_path`, `target_column`, `output_model_path`

DATASET PROFILE:
{state.get("dataset_summary", "")}

EXACT PIPELINE STEPS:
1. Load `train_df = pd.read_csv(train_path)` and `test_df = pd.read_csv(test_path)`. Split into `X_train, y_train` and `X_test, y_test` using `target_column`.
2. {target_step}
3. Preprocessing:
{prep_block}
4. Model: `{spec['import_line']}` and instantiate `model = {spec['init_expr']}`. Assemble `pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])`.
5. Training (fit ONLY on training data): {tuning_block}
6. Evaluation on held-out `(X_test, y_test)`: {eval_block}
7. Save artifact: create the parent directory of `output_model_path` with `os.makedirs(os.path.dirname(output_model_path), exist_ok=True)`, save `best_model` with `joblib.dump(best_model, output_model_path)`, and print confirmation.

Use only standard Python + pandas/numpy/scikit-learn/joblib imports. Write only the active task and model code with no unused branches.
{retry_block}
Return ONLY valid Python code inside a single ```python ``` block."""


def _build_pytorch_prompt(state: DataScienceState, retry_block: str) -> str:
    task_type: TaskType = state.get("task_type", "binary_classification")  # type: ignore[assignment]
    tuning = state.get("tuning_strategy", "None") or "None"
    prep_block = _build_preprocessing_instructions(state)

    if task_type == "binary_classification":
        head_spec = (
            "1 output logit, `nn.BCEWithLogitsLoss()`, targets as `torch.float32` shaped `(-1, 1)`. "
            "Evaluate with `accuracy_score`, `f1_score`, and `roc_auc_score` using `torch.sigmoid(logits)`. "
            "Print `Test Accuracy`, `Test F1`, and `Test ROC-AUC`."
        )
        split_arg = "stratify=y_train_full"
    elif task_type == "multiclass_classification":
        head_spec = (
            "`n_classes` output logits, `nn.CrossEntropyLoss()`, targets as 1D `torch.long`. "
            "Evaluate with `accuracy_score` and `f1_score(..., average='macro')` using `logits.argmax(dim=1)`. "
            "Print `Test Accuracy` and `Test Macro F1`."
        )
        split_arg = "stratify=y_train_full"
    else:
        head_spec = (
            "1 output value, `nn.MSELoss()`, targets as `torch.float32` shaped `(-1, 1)`. "
            "Import `root_mean_squared_error, mean_absolute_error, r2_score` from `sklearn.metrics`. "
            "Print `Test RMSE`, `Test MAE`, and `Test R2`."
        )
        split_arg = "stratify=None"

    tuning_line = (
        "Grid-search `learning_rate` in `[0.01, 0.001]` and `hidden_dim` in `[32, 64]` using validation loss on `(X_val, y_val)`, print `Best Hyperparameters:`, and train the final model for 40 epochs."
        if tuning != "None"
        else "Train with `learning_rate=0.001` and `hidden_dim=64` for 40 epochs."
    )

    return f"""You are a senior PyTorch engineer. Write a concise, leakage-free PyTorch training script implementing ONLY the exact configuration below.

PRE-DEFINED RUNTIME VARIABLES (already injected at the top of the file; use directly without reassigning):
- `train_path`, `test_path`, `target_column`, `output_model_path`

DATASET PROFILE:
{state.get("dataset_summary", "")}

EXACT PIPELINE STEPS:
1. Load `train_df = pd.read_csv(train_path)` and `test_df = pd.read_csv(test_path)`. Split `X_train_full, y_train_full` and `X_test, y_test`.
2. Split `X_train_full, y_train_full` into `X_train, X_val, y_train, y_val` (80/20, `random_state=42`, `{split_arg}`).
3. Preprocessing:
{prep_block}
   Fit ONLY on `X_train` via `X_train_proc = preprocessor.fit_transform(X_train)` and apply `.transform()` to `X_val` and `X_test`. Convert processed arrays to dense `np.float32`.
4. Set `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`, define an `nn.Module` MLP, and configure: {head_spec}
5. Training: {tuning_line}
6. Evaluate on `(X_test, y_test)` under `model.eval()` and `with torch.no_grad():`.
7. Create parent directory of `output_model_path` and save `{{"state_dict": model.state_dict(), "input_dim": X_train_proc.shape[1], "task_type": {task_type!r}}}` via `torch.save(..., output_model_path)`.

Use only standard Python + numpy/pandas/scikit-learn/torch imports.
{retry_block}
Return ONLY valid Python code inside a single ```python ``` block."""


# ---------------------------------------------------------------------------
# Phase 2B/2C: Training Code Generation & Sandboxed Execution
# ---------------------------------------------------------------------------

def generate_training_code_node(state: DataScienceState) -> Dict[str, Any]:
    attempt = state.get("retry_count", 0) + 1
    model_type = state.get("model_type", "Random Forest")
    configured_mode = state.get("coder_provider", "local")
    resolved_provider, model_name = resolve_provider_and_model("coder", state)
    escalated_now = configured_mode == "hybrid" and resolved_provider == "cloud"
    is_pytorch = model_type == "PyTorch Neural Network"

    esc_tag = " [ESCALATED TO CLOUD]" if escalated_now else ""
    print(
        f"--- GENERATE TRAINING CODE (attempt={attempt}, model={model_type}, "
        f"mode={configured_mode}, active={resolved_provider}:{model_name}){esc_tag} ---"
    )

    coder_llm = get_llm("coder", state)
    retry_block = _build_retry_block(state)
    prompt_text = (
        _build_pytorch_prompt(state, retry_block)
        if is_pytorch
        else _build_sklearn_prompt(state, retry_block)
    )

    tel = get_active_telemetry()
    t0 = time.perf_counter()
    response = _invoke_with_retry(coder_llm, [HumanMessage(content=prompt_text)])
    latency = time.perf_counter() - t0

    if tel is not None:
        tel.stage_seconds["codegen"] = round(
            tel.stage_seconds.get("codegen", 0.0) + latency, 3
        )
        tel.record_llm_call(
            role="coder",
            provider=resolved_provider,
            model_name=model_name,
            ai_message=response,
            latency_sec=latency,
        )

    code = extract_code_block(response.content)
    return {
        "current_stage": "training",
        "generated_code": code,
        "active_coder_provider": resolved_provider,
        "escalated_to_cloud": state.get("escalated_to_cloud", False) or escalated_now,
        "critic_passed": False,
    }


def execute_training_node(state: DataScienceState) -> Dict[str, Any]:
    sandbox_backend = state.get("sandbox_backend", "subprocess")
    docker_image = state.get("docker_image", "dsa-v2-sandbox:latest")
    print(f"--- EXECUTE TRAINING NODE (SANDBOX={sandbox_backend.upper()}) ---")
    tel = get_active_telemetry()

    model_type = state.get("model_type", "Random Forest")
    is_pytorch = model_type == "PyTorch Neural Network"
    raw_stem = Path(state["dataset_path"]).stem
    model_slug = _slugify(model_type)
    ext = ".pt" if is_pytorch else ".pkl"

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output_model_path = models_dir / f"{raw_stem}_{model_slug}{ext}"
    export_script_path = models_dir / f"{raw_stem}_{model_slug}_train.py"

    injected_vars = {
        "train_path": state["train_path"],
        "test_path": state["test_path"],
        "target_column": state["target_column"],
        "task_type": state.get("task_type", "binary_classification"),
        "imputation_strategy": state.get("imputation_strategy", "None"),
        "encoding_strategy": state.get("encoding_strategy", "None"),
        "scaling_strategy": state.get("scaling_strategy", "None"),
        "tuning_strategy": state.get("tuning_strategy", "None"),
        "output_model_path": str(output_model_path),
    }

    t0 = time.perf_counter()
    result = execute_python_script(
        code=state["generated_code"],
        injected_vars=injected_vars,
        export_path=export_script_path,
        timeout=360,
        backend=sandbox_backend,
        docker_image=docker_image,
    )
    if tel is not None:
        tel.stage_seconds["execution"] = round(
            tel.stage_seconds.get("execution", 0.0) + (time.perf_counter() - t0), 3
        )

    if result["success"]:
        print("EXECUTION SUCCEEDED:\n" + result["stdout"])
        return {
            "execution_error": None,
            "critic_feedback": None,
            "model_metrics": result["stdout"],
            "saved_model_path": str(output_model_path),
            "exported_script_path": result["script_path"],
        }

    err_lines = result["stderr"].splitlines()
    compact_error = "\n".join(err_lines[-25:]) if err_lines else "Unknown execution failure."
    print("EXECUTION FAILED:\n" + compact_error)
    return {
        "execution_error": compact_error,
        "critic_feedback": None,
        "retry_count": state.get("retry_count", 0) + 1,
        "exported_script_path": result["script_path"],
    }