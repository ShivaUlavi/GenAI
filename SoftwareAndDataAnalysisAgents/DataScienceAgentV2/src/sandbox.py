"""
Dual-Backend Execution Sandbox for DataScienceAgentV2.

Backends:
  - "subprocess": Fast local execution in a secret-stripped environment (Phase 2B baseline).
  - "docker":     Hardened container execution via `dsa-v2-sandbox:latest` with zero network
                  egress, dropped Linux capabilities, read-only root + data splits, non-root
                  user, memory/CPU/PID limits, and automatic orphan container cleanup (Phase 2C).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCKER_IMAGE = "dsa-v2-sandbox:latest"

SENSITIVE_ENV_TOKENS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "AICREDITS",
    "OPENAI",
    "GEMINI",
    "ANTHROPIC",
    "HF_",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_header(injected_vars: Optional[Dict[str, Any]]) -> str:
    """Generates the auto-injected Python configuration header."""
    if not injected_vars:
        return ""
    lines = ["# --- Auto-injected configuration (DataScienceAgentV2) ---"]
    for key, value in injected_vars.items():
        lines.append(f"{key} = {value!r}")
    lines.append("# --- End auto-injected configuration ---")
    return "\n".join(lines) + "\n"


def _build_clean_subprocess_env() -> Dict[str, str]:
    """Returns a copy of host environment with API keys and secrets stripped."""
    clean_env: Dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(tok in upper for tok in SENSITIVE_ENV_TOKENS):
            continue
        clean_env[key] = val
    clean_env["MPLBACKEND"] = "Agg"
    clean_env["PYTHONUNBUFFERED"] = "1"
    return clean_env


def _translate_vars_for_docker(
    injected_vars: Optional[Dict[str, Any]],
    splits_dir: Path,
    models_dir: Path,
) -> Dict[str, Any]:
    """Maps Windows host paths inside data/splits or models to Linux /workspace paths."""
    if not injected_vars:
        return {}

    translated: Dict[str, Any] = {}
    for key, value in injected_vars.items():
        if not (key.endswith("_path") or isinstance(value, Path)) or not isinstance(value, (str, Path)):
            translated[key] = value
            continue

        try:
            host_path = Path(value)
            if not host_path.is_absolute():
                host_path = (PROJECT_ROOT / host_path).resolve()
            else:
                host_path = host_path.resolve()
        except OSError:
            translated[key] = value
            continue

        mapped: Any = value
        try:
            rel_splits = host_path.relative_to(splits_dir)
            mapped = f"/workspace/data/splits/{rel_splits.as_posix()}"
        except ValueError:
            try:
                rel_models = host_path.relative_to(models_dir)
                mapped = f"/workspace/models/{rel_models.as_posix()}"
            except ValueError:
                mapped = value

        translated[key] = mapped

    return translated


def _force_remove_container(container_name: str) -> None:
    """Ensures a timed-out container is terminated and removed from the Docker daemon."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _run_subprocess_backend(
    code: str,
    injected_vars: Optional[Dict[str, Any]],
    export_path: Optional[Path],
    timeout: int,
) -> Dict[str, Any]:
    full_script = _build_header(injected_vars) + code
    t0 = time.perf_counter()

    if export_path is not None:
        export_path = Path(export_path).resolve()
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(full_script, encoding="utf-8")
        run_path = export_path
        cleanup_temp = False
    else:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="dsa_v2_sub_", delete=False, encoding="utf-8"
        )
        tmp.write(full_script)
        tmp.close()
        run_path = Path(tmp.name)
        cleanup_temp = True

    try:
        proc = subprocess.run(
            [sys.executable, str(run_path)],
            cwd=str(PROJECT_ROOT),
            env=_build_clean_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        duration = round(time.perf_counter() - t0, 3)
        return {
            "success": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "returncode": proc.returncode,
            "script_path": str(run_path) if not cleanup_temp else None,
            "backend": "subprocess",
            "duration_sec": duration,
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.perf_counter() - t0, 3)
        return {
            "success": False,
            "stdout": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
            "stderr": f"TimeoutError: Subprocess execution exceeded {timeout}s limit.",
            "returncode": -1,
            "script_path": str(run_path) if not cleanup_temp else None,
            "backend": "subprocess",
            "duration_sec": duration,
        }
    finally:
        if cleanup_temp and run_path.exists():
            try:
                run_path.unlink()
            except OSError:
                pass


def _run_docker_backend(
    code: str,
    injected_vars: Optional[Dict[str, Any]],
    export_path: Optional[Path],
    timeout: int,
    docker_image: str,
    memory_limit: str,
    cpu_limit: str,
    pids_limit: int,
) -> Dict[str, Any]:
    splits_dir = (PROJECT_ROOT / "data" / "splits").resolve()
    models_dir = (PROJECT_ROOT / "models").resolve()
    splits_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    docker_vars = _translate_vars_for_docker(injected_vars, splits_dir, models_dir)
    docker_script = _build_header(docker_vars) + code

    saved_script_path: Optional[str] = None
    if export_path is not None:
        export_path = Path(export_path).resolve()
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(docker_script, encoding="utf-8")
        saved_script_path = str(export_path)

    container_name = f"dsa-v2-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()

    # Stage the script in an isolated temporary directory mounted read-only at /workspace/scripts
    with tempfile.TemporaryDirectory(prefix="dsa_v2_docker_") as tmp_dir:
        staged_script = Path(tmp_dir) / "run_script.py"
        staged_script.write_text(docker_script, encoding="utf-8")

        cmd: List[str] = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--pids-limit",
            str(pids_limit),
            "--memory",
            memory_limit,
            "--memory-swap",
            memory_limit,
            "--cpus",
            str(cpu_limit),
            "--shm-size",
            "256m",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=256m",
            "-e",
            "HOME=/tmp",
            "-e",
            "MPLCONFIGDIR=/tmp/matplotlib",
            "-e",
            "MPLBACKEND=Agg",
            "-e",
            "JOBLIB_TEMP_FOLDER=/tmp",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-v",
            f"{splits_dir}:/workspace/data/splits:ro",
            "-v",
            f"{models_dir}:/workspace/models:rw",
            "-v",
            f"{Path(tmp_dir).resolve()}:/workspace/scripts:ro",
            docker_image,
            "python",
            "/workspace/scripts/run_script.py",
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            duration = round(time.perf_counter() - t0, 3)
            return {
                "success": proc.returncode == 0,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
                "returncode": proc.returncode,
                "script_path": saved_script_path,
                "backend": "docker",
                "docker_image": docker_image,
                "duration_sec": duration,
            }
        except FileNotFoundError:
            duration = round(time.perf_counter() - t0, 3)
            return {
                "success": False,
                "stdout": "",
                "stderr": "DockerError: 'docker' CLI not found on PATH. Ensure Docker Desktop is installed and running.",
                "returncode": -1,
                "script_path": saved_script_path,
                "backend": "docker",
                "docker_image": docker_image,
                "duration_sec": duration,
            }
        except subprocess.TimeoutExpired as exc:
            _force_remove_container(container_name)
            duration = round(time.perf_counter() - t0, 3)
            return {
                "success": False,
                "stdout": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
                "stderr": f"TimeoutError: Docker execution exceeded {timeout}s limit (container {container_name} terminated).",
                "returncode": -1,
                "script_path": saved_script_path,
                "backend": "docker",
                "docker_image": docker_image,
                "duration_sec": duration,
            }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def execute_python_script(
    code: str,
    injected_vars: Optional[Dict[str, Any]] = None,
    export_path: Optional[Path | str] = None,
    timeout: int = 180,
    backend: Literal["subprocess", "docker"] = "subprocess",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    memory_limit: str = "1536m",
    cpu_limit: str = "2.0",
    pids_limit: int = 128,
) -> Dict[str, Any]:
    """Executes generated Python code in either the legacy subprocess or hardened Docker sandbox."""
    resolved_export = Path(export_path) if export_path is not None else None

    if backend == "subprocess":
        return _run_subprocess_backend(
            code=code,
            injected_vars=injected_vars,
            export_path=resolved_export,
            timeout=timeout,
        )

    if backend == "docker":
        return _run_docker_backend(
            code=code,
            injected_vars=injected_vars,
            export_path=resolved_export,
            timeout=timeout,
            docker_image=docker_image,
            memory_limit=memory_limit,
            cpu_limit=cpu_limit,
            pids_limit=pids_limit,
        )

    raise ValueError(f"Unsupported sandbox backend: {backend!r}. Expected 'subprocess' or 'docker'.")


# ---------------------------------------------------------------------------
# Security & Isolation Self-Test (run via: python src/sandbox.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Phase 2C Sandbox Security & Isolation Self-Test ===\n")

    # Test 1: Legacy subprocess secret stripping
    t1 = execute_python_script(
        code="import os; print('AICREDITS_API_KEY present:', 'AICREDITS_API_KEY' in os.environ)",
        backend="subprocess",
    )
    print(f"[Test 1 - Subprocess Secret Strip] success={t1['success']} ({t1['duration_sec']}s) | {t1['stdout']}")
    assert t1["success"] and "False" in t1["stdout"], f"Test 1 failed: {t1}"

    # Test 2: Docker path translation, non-root user, read-only CSV read, writable model artifact
    probe_split = PROJECT_ROOT / "data" / "splits" / "_sandbox_probe.csv"
    probe_model = PROJECT_ROOT / "models" / "_sandbox_probe_artifact.txt"
    probe_split.parent.mkdir(parents=True, exist_ok=True)
    probe_model.parent.mkdir(parents=True, exist_ok=True)
    probe_split.write_text("x,y\n1,0\n2,1\n", encoding="utf-8")
    if probe_model.exists():
        probe_model.unlink()

    try:
        t2_code = """
import getpass
import pandas as pd
from pathlib import Path

df = pd.read_csv(train_path)
Path(output_model_path).write_text(f"rows={len(df)},user={getpass.getuser()}", encoding="utf-8")
print(f"user={getpass.getuser()} | rows={len(df)} | train_path={train_path} | out={output_model_path}")
"""
        t2 = execute_python_script(
            code=t2_code,
            injected_vars={
                "train_path": str(probe_split),
                "output_model_path": str(probe_model),
            },
            backend="docker",
        )
        print(f"[Test 2 - Docker Mount & Artifact] success={t2['success']} ({t2['duration_sec']}s) | {t2['stdout']}")
        assert t2["success"] and "user=sandboxuser" in t2["stdout"], f"Test 2 failed: {t2}"
        assert probe_model.exists() and "rows=2" in probe_model.read_text(encoding="utf-8"), "Artifact not written to host!"

        # Test 3: Docker network egress blocked (--network none)
        t3_code = """
import socket
socket.create_connection(("1.1.1.1", 80), timeout=2)
print("UNEXPECTED_NETWORK_ACCESS")
"""
        t3 = execute_python_script(code=t3_code, backend="docker")
        print(f"[Test 3 - Network Egress Blocked]  blocked={not t3['success']} ({t3['duration_sec']}s) | {t3['stderr'].splitlines()[-1]}")
        assert not t3["success"] and "UNEXPECTED_NETWORK_ACCESS" not in t3["stdout"], f"Test 3 failed: {t3}"

        # Test 4: Docker read-only data split tamper blocked (:ro)
        t4_code = """
from pathlib import Path
Path(train_path).write_text("CORRUPTED", encoding="utf-8")
print("UNEXPECTED_SPLIT_WRITE")
"""
        t4 = execute_python_script(
            code=t4_code,
            injected_vars={"train_path": str(probe_split)},
            backend="docker",
        )
        print(f"[Test 4 - Split Tamper Blocked]    blocked={not t4['success']} ({t4['duration_sec']}s) | {t4['stderr'].splitlines()[-1]}")
        assert not t4["success"] and "UNEXPECTED_SPLIT_WRITE" not in t4["stdout"], f"Test 4 failed: {t4}"

        # Test 5: Docker read-only root FS & zero host .env / secrets visibility
        t5_code = """
import os
from pathlib import Path

assert not Path("/workspace/.env").exists(), ".env should not exist"
assert "AICREDITS_API_KEY" not in os.environ, "API key leaked"
try:
    Path("/workspace/escape.txt").write_text("bad", encoding="utf-8")
    raise RuntimeError("UNEXPECTED_ROOTFS_WRITE")
except OSError as exc:
    print(f"root_fs_blocked={type(exc).__name__} | env_clean=True")
"""
        t5 = execute_python_script(code=t5_code, backend="docker")
        print(f"[Test 5 - RootFS & Secret Shield]  success={t5['success']} ({t5['duration_sec']}s) | {t5['stdout']}")
        assert t5["success"] and "env_clean=True" in t5["stdout"], f"Test 5 failed: {t5}"

        print("\nAll 5 Phase 2C sandbox security & isolation tests passed.")
    finally:
        for p in (probe_split, probe_model):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass