"""
Two-tier Code Critic for DataScienceAgentV2.

Tier 1 (Always On): Deterministic Python AST static analyzer (security, anti-leakage,
                    protected-var integrity, and common scikit-learn API traps).
Tier 2 (Optional):  Exhaustive single-pass semantic ML audit via local Ollama or cloud AICREDITS.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is importable whether run as `python src/critic.py` or `from src.critic import ...`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.telemetry import get_active_telemetry

# ---------------------------------------------------------------------------
# Tier 1 Configuration
# ---------------------------------------------------------------------------

FORBIDDEN_IMPORTS: Set[str] = {
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "requests",
    "http",
    "dotenv",
    "ctypes",
    "pty",
    "webbrowser",
}

FORBIDDEN_CALLS: Set[Tuple[str, str]] = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("os", "removedirs"),
}

FORBIDDEN_BUILTINS: Set[str] = {"eval", "exec", "compile", "__import__"}

SECRET_PATTERNS: Tuple[str, ...] = (
    ".env",
    "AICREDITS_API_KEY",
    "AICREDITS_BASE_URL",
    "OPENAI_API_KEY",
)

# Variables injected by the sandbox runner before execution; generated code must never overwrite them.
PROTECTED_INJECTED_VARS: Set[str] = {
    "tuning_strategy",
    "imputation_strategy",
    "encoding_strategy",
    "scaling_strategy",
    "train_path",
    "test_path",
    "target_column",
    "task_type",
    "output_model_path",
}

EVAL_METRIC_FUNCS: Set[str] = {
    "accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "classification_report",
    "confusion_matrix",
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
    "r2_score",
}

# Common scikit-learn import hallucinations in compact coding LLMs
WRONG_SKLEARN_IMPORTS: Dict[Tuple[str, str], str] = {
    ("sklearn.pipeline", "ColumnTransformer"): "sklearn.compose",
    ("sklearn.pipeline", "make_column_transformer"): "sklearn.compose",
}

_TEST_TOKEN_RE = re.compile(r"\b\w*test\w*\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Tier 1: Deterministic AST Critic
# ---------------------------------------------------------------------------

def _extract_assigned_names(target: ast.AST) -> List[str]:
    """Recursively extracts variable names from assignment targets (including tuple unpacking)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: List[str] = []
        for elt in target.elts:
            names.extend(_extract_assigned_names(elt))
        return names
    return []


def _collect_import_aliases(tree: ast.AST) -> Tuple[Set[str], Set[str], Set[str], Set[str], List[str]]:
    """Collects module/function aliases for saver detection and flags forbidden/broken imports."""
    joblib_mods: Set[str] = {"joblib"}
    torch_mods: Set[str] = {"torch"}
    pickle_mods: Set[str] = {"pickle"}
    direct_savers: Set[str] = set()
    issues: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                local_name = alias.asname or root
                if root in FORBIDDEN_IMPORTS:
                    issues.append(f"Security violation: forbidden import '{root}'.")
                if root == "joblib":
                    joblib_mods.add(local_name)
                elif root == "torch":
                    torch_mods.add(local_name)
                elif root == "pickle":
                    pickle_mods.add(local_name)

        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                issues.append(f"Security violation: forbidden import from '{root}'.")
            for alias in node.names:
                local_name = alias.asname or alias.name

                # Catch known sklearn module hallucinations (e.g., ColumnTransformer from sklearn.pipeline)
                correct_mod = WRONG_SKLEARN_IMPORTS.get((node.module, alias.name))
                if correct_mod:
                    issues.append(
                        f"API import violation: '{alias.name}' cannot be imported from '{node.module}'. "
                        f"Import it from '{correct_mod}' instead."
                    )

                if root in {"joblib", "pickle"} and alias.name == "dump":
                    direct_savers.add(local_name)
                elif root == "torch" and alias.name == "save":
                    direct_savers.add(local_name)

    return joblib_mods, torch_mods, pickle_mods, direct_savers, issues


def run_ast_critic(code: str, stage: str = "training") -> Tuple[bool, List[str]]:
    """Runs deterministic Tier 1 AST checks on generated Python code."""
    if not code or not code.strip():
        return False, ["Generated code is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    joblib_mods, torch_mods, pickle_mods, direct_savers, issues = _collect_import_aliases(tree)

    has_model_save = False
    has_test_identifier = False
    has_eval_call = False

    for node in ast.walk(tree):
        # 1. Track test variable references (actual identifiers, not comments/strings)
        if isinstance(node, ast.Name) and "test" in node.id.lower():
            has_test_identifier = True

        # 2. Block os.environ access
        if isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else ""
            if owner == "os" and node.attr == "environ":
                issues.append("Security violation: accessing 'os.environ' is forbidden.")

        # 3. Inspect function & method calls
        if isinstance(node, ast.Call):
            kw_names = {kw.arg for kw in node.keywords if kw.arg}

            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name in FORBIDDEN_BUILTINS:
                    issues.append(f"Security violation: forbidden call '{fn_name}()'.")
                if fn_name in direct_savers:
                    has_model_save = True
                if fn_name in EVAL_METRIC_FUNCS:
                    has_eval_call = True

                # Catch removed sklearn 1.6+ squared=False kwarg in mean_squared_error
                if fn_name == "mean_squared_error" and "squared" in kw_names:
                    issues.append(
                        "Deprecated API violation: 'mean_squared_error(..., squared=...)' was removed in "
                        "scikit-learn 1.6+. Import and use 'root_mean_squared_error(y_test, y_pred)' instead."
                    )

                # Catch invalid max_iter kwarg on GradientBoosting estimators
                if fn_name in {"GradientBoostingClassifier", "GradientBoostingRegressor"} and "max_iter" in kw_names:
                    issues.append(
                        f"API parameter violation: '{fn_name}' does not accept 'max_iter'. "
                        "Use 'n_estimators' instead."
                    )

            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""

                if (owner, attr) in FORBIDDEN_CALLS:
                    issues.append(f"Security violation: forbidden call '{owner}.{attr}()'.")

                if attr == "mean_squared_error" and "squared" in kw_names:
                    issues.append(
                        "Deprecated API violation: 'mean_squared_error(..., squared=...)' was removed in "
                        "scikit-learn 1.6+. Use 'root_mean_squared_error(y_test, y_pred)' instead."
                    )

                if attr in {"GradientBoostingClassifier", "GradientBoostingRegressor"} and "max_iter" in kw_names:
                    issues.append(
                        f"API parameter violation: '{attr}' does not accept 'max_iter'. "
                        "Use 'n_estimators' instead."
                    )

                if (
                    (owner in joblib_mods and attr == "dump")
                    or (owner in pickle_mods and attr == "dump")
                    or (owner in torch_mods and attr == "save")
                ):
                    has_model_save = True

                if attr in {"predict", "predict_proba", "score", "eval"}:
                    has_eval_call = True

                if stage == "training" and attr in {"fit", "fit_transform"}:
                    all_arg_nodes = list(node.args) + [kw.value for kw in node.keywords]
                    for arg_node in all_arg_nodes:
                        arg_src = ast.unparse(arg_node)

                        # Anti-leakage: never fit transformers or models on test data
                        if _TEST_TOKEN_RE.search(arg_src):
                            issues.append(
                                f"Data leakage violation: '{attr}()' called with test data ('{arg_src}'). "
                                "Fit ONLY on training data and call '.transform()' on test data."
                            )

                        # Never fit an imputer directly on the target column (EDA already drops NaN targets)
                        if "imput" in owner.lower() and (
                            "target_column" in arg_src or re.search(r"\by_train\b", arg_src)
                        ):
                            issues.append(
                                f"Methodology violation: do NOT apply imputer '{owner}.{attr}()' to the "
                                f"target column ('{arg_src}'). Missing targets are already dropped during EDA; "
                                "impute ONLY feature columns inside the preprocessing pipeline."
                            )

        # 4. Block references to secret files or API key names
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for pattern in SECRET_PATTERNS:
                if pattern in node.value:
                    issues.append(
                        f"Security violation: generated code references sensitive token '{pattern}'."
                    )

        # 5. Block reassigning injected HITL / path config variables
        elif stage == "training":
            assigned: List[str] = []
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    assigned.extend(_extract_assigned_names(tgt))
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                assigned.extend(_extract_assigned_names(node.target))

            for var_name in assigned:
                if var_name in PROTECTED_INJECTED_VARS:
                    issues.append(
                        f"Config override violation: do NOT reassign injected variable '{var_name}'. "
                        "Use its pre-injected value directly."
                    )

    # 6. Training-stage structural guarantees
    if stage == "training":
        if not (has_test_identifier and has_eval_call):
            issues.append(
                "Methodology violation: training script must evaluate the trained model on the held-out test set."
            )
        if not has_model_save:
            issues.append(
                "Artifact violation: training script must serialize the trained model with joblib.dump() or torch.save()."
            )

    deduped_issues = list(dict.fromkeys(issues))
    return len(deduped_issues) == 0, deduped_issues


# ---------------------------------------------------------------------------
# Tier 2: Exhaustive Single-Pass Semantic LLM Critic
# ---------------------------------------------------------------------------

def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
        return "\n".join(chunks)
    return str(content)


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = raw_text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"```(?:json)?\s*", "", cleaned)
        cleaned = cleaned.replace("```", "").strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def _parse_critic_json(raw_content: Any) -> Tuple[bool, str, str]:
    """
    Parses Tier 2 LLM critic verdict.
    Returns (passed, feedback, parse_status) where parse_status is:
      - 'parsed'
      - 'fallback_unparseable'
    """
    text = _normalize_content(raw_content)
    data = _extract_json_object(text)
    if not data or "passed" not in data:
        preview = text.replace("\n", " ")[:180]
        return (
            True,
            f"Unparseable JSON from Tier 2 critic (preview: {preview!r}); falling back to AST pass.",
            "fallback_unparseable",
        )

    passed = bool(data.get("passed", True))
    issues = data.get("issues", [])
    if isinstance(issues, list):
        feedback = "\n- ".join(str(item).strip() for item in issues if item) or "Approved."
    else:
        feedback = str(issues).strip() if issues else "Approved."
    return passed, feedback, "parsed"


def run_llm_critic(state: Dict[str, Any]) -> Tuple[bool, str, str]:
    """Runs Tier 2 semantic ML methodology audit using the configured local or cloud LLM."""
    critic_mode = state.get("critic_provider", "ast_only")
    if critic_mode == "ast_only":
        return True, "Tier 2 LLM critic disabled (ast_only).", "skipped"

    from langchain_core.prompts import ChatPromptTemplate
    from src.state import get_llm

    critic_llm = get_llm("critic", state)
    model_name = (
        state.get("cloud_model", "google/gemini-3.7-flash")
        if critic_mode == "cloud"
        else state.get("local_critic_model", "llama3.2:3b")
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a strict ML methodology and Python API reviewer auditing training code BEFORE execution. "
                    "Inspect the ENTIRE script thoroughly and report ALL blocking bugs in a single pass—never stop "
                    "after finding just the first bug. Return ONLY valid JSON with keys 'passed' (boolean) and "
                    "'issues' (list of concise, actionable fix strings)."
                ),
            ),
            (
                "human",
                (
                    "CONTEXT:\n"
                    "- Task Type: {task_type}\n"
                    "- Selected Model: {model_type}\n"
                    "- Tuning Strategy: {tuning_strategy}\n"
                    "- Imputation / Encoding / Scaling: {imputation} / {encoding} / {scaling}\n\n"
                    "AUDIT ALL 5 RULES EXHAUSTIVELY:\n"
                    "1. No train-test leakage (all preprocessing fitted strictly on train or inside Pipeline/ColumnTransformer) "
                    "and NEVER impute the target column.\n"
                    "2. Estimator, loss function, and metrics match Task Type ({task_type}):\n"
                    "   - binary_classification: Classifier, Accuracy/F1/ROC-AUC, BCEWithLogitsLoss or CrossEntropyLoss.\n"
                    "   - multiclass_classification: Classifier, Accuracy/Macro-F1, CrossEntropyLoss.\n"
                    "   - regression: Regressor, RMSE (using root_mean_squared_error)/MAE/R2, MSELoss.\n"
                    "3. Valid scikit-learn/PyTorch imports, class names, and keyword arguments (e.g., ColumnTransformer from "
                    "sklearn.compose, no invalid max_iter on GradientBoosting, scaling='None' must NOT apply a scaler).\n"
                    "4. If PyTorch: uses train/val split for tuning (never training loss), and model.eval() + torch.no_grad() on test.\n"
                    "5. No obvious shape, empty-column-list, or dtype crash.\n\n"
                    "CODE TO AUDIT:\n"
                    "```python\n{code}\n```\n\n"
                    'Respond ONLY with valid JSON: {{"passed": true, "issues": []}} '
                    'or {{"passed": false, "issues": ["fix 1", "fix 2", ...]}}.'
                ),
            ),
        ]
    )

    tel = get_active_telemetry()
    t0 = time.perf_counter()
    try:
        response = (prompt | critic_llm).invoke(
            {
                "task_type": state.get("task_type", "unknown"),
                "model_type": state.get("model_type", "unknown"),
                "tuning_strategy": state.get("tuning_strategy", "None"),
                "imputation": state.get("imputation_strategy", "None"),
                "encoding": state.get("encoding_strategy", "None"),
                "scaling": state.get("scaling_strategy", "None"),
                "code": state.get("generated_code", ""),
            }
        )
        latency = time.perf_counter() - t0
        if tel is not None:
            tel.record_llm_call(
                role="critic",
                provider=critic_mode,
                model_name=model_name,
                ai_message=response,
                latency_sec=latency,
            )
        return _parse_critic_json(response.content)
    except Exception as exc:
        return (
            True,
            f"Tier 2 LLM critic error ({type(exc).__name__}: {exc}); falling back to AST pass.",
            "error",
        )


# ---------------------------------------------------------------------------
# LangGraph Node
# ---------------------------------------------------------------------------

def code_critic_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """LangGraph node: runs Tier 1 AST critic, followed by optional Tier 2 LLM critic."""
    stage = state.get("current_stage", "training")
    code = state.get("generated_code", "")
    critic_mode = state.get("critic_provider", "ast_only")
    ast_catches = state.get("ast_catches", 0)
    llm_catches = state.get("llm_catches", 0)
    tel = get_active_telemetry()

    print(f"--- CODE CRITIC NODE (stage={stage}, mode={critic_mode}) ---")

    # Tier 1: Deterministic AST
    t_ast = time.perf_counter()
    ast_ok, ast_issues = run_ast_critic(code, stage=stage)
    if tel is not None:
        tel.stage_seconds["critic_ast"] = round(
            tel.stage_seconds.get("critic_ast", 0.0) + (time.perf_counter() - t_ast), 3
        )

    if not ast_ok:
        feedback = "AST CRITIC REJECTED CODE:\n- " + "\n- ".join(ast_issues)
        print(feedback)
        return {
            "critic_passed": False,
            "critic_feedback": feedback,
            "critic_source": "ast",
            "critic_parse_status": "skipped",
            "ast_catches": ast_catches + 1,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    # Tier 2: Semantic LLM Critic (training stage only, when enabled)
    parse_status = "skipped"
    if stage == "training" and critic_mode != "ast_only":
        t_llm = time.perf_counter()
        llm_ok, llm_feedback, parse_status = run_llm_critic(state)
        if tel is not None:
            tel.stage_seconds["critic_llm"] = round(
                tel.stage_seconds.get("critic_llm", 0.0) + (time.perf_counter() - t_llm), 3
            )

        if parse_status != "parsed":
            print(f"[CRITIC WARNING] ({parse_status}) {llm_feedback}")

        if not llm_ok:
            feedback = f"LLM CRITIC REJECTED CODE:\n- {llm_feedback}"
            print(feedback)
            return {
                "critic_passed": False,
                "critic_feedback": feedback,
                "critic_source": "llm",
                "critic_parse_status": parse_status,
                "llm_catches": llm_catches + 1,
                "retry_count": state.get("retry_count", 0) + 1,
            }

    print(f"CRITIC APPROVED (tier2_status={parse_status}).")
    return {
        "critic_passed": True,
        "critic_feedback": None,
        "critic_source": "none",
        "critic_parse_status": parse_status,
    }


# ---------------------------------------------------------------------------
# Self-Test (run directly with: python src/critic.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    leaky_code = """
import os
tuning_strategy = "GridSearchCV"
scaler.fit_transform(X_test)
key = os.environ.get("AICREDITS_API_KEY")
"""
    ok1, errs1 = run_ast_critic(leaky_code, stage="training")
    print("=== Test 1: Security / Leakage / Override Violations ===")
    print("PASSED:", ok1)
    for e in errs1:
        print(" -", e)

    qwen_run1_bugs = """
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline, ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import mean_squared_error

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)
imputer = KNNImputer()
train_df[[target_column]] = imputer.fit_transform(train_df[[target_column]])
model = GradientBoostingClassifier(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(mean_squared_error(y_test, y_pred, squared=False))
joblib.dump(model, output_model_path)
"""
    ok2, errs2 = run_ast_critic(qwen_run1_bugs, stage="training")
    print("\n=== Test 2: Run 1 / Test B API & Target-Imputation Traps ===")
    print("PASSED:", ok2)
    for e in errs2:
        print(" -", e)

    clean_code = """
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=[target_column])
y_train = train_df[target_column]
X_test = test_df.drop(columns=[target_column])
y_test = test_df[target_column]

pipe = Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingRegressor(n_estimators=100))])
pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)
print("RMSE:", root_mean_squared_error(y_test, preds))
joblib.dump(pipe, output_model_path)
"""
    ok3, errs3 = run_ast_critic(clean_code, stage="training")
    print("\n=== Test 3: Clean Leakage-Free Script ===")
    print("PASSED:", ok3)
    print("ISSUES:", errs3)

    assert not ok1, "Test 1 should fail!"
    assert not ok2 and len(errs2) == 4, f"Test 2 should catch all 4 traps, got: {errs2}"
    assert ok3, f"Test 3 should pass, got: {errs3}"
    print("\nAll upgraded AST critic self-tests passed.")