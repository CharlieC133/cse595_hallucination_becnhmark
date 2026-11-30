import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_shell_scripts_use_unix_line_endings():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "scripts" / "slurm").iterdir():
        if path.suffix in {".sh", ".sbatch"}:
            assert b"\r" not in path.read_bytes(), f"Convert {path.name} to LF line endings"


@pytest.fixture
def bash():
    git = shutil.which("git")
    candidate = Path(git).parent.parent / "bin" / "bash.exe" if git else None
    executable = str(candidate) if candidate and candidate.is_file() else shutil.which("bash")
    if not executable:
        pytest.skip("Bash is required for Slurm script orchestration tests")
    return executable


def run_script(bash, tmp_path, script, setup):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "scripts" / "slurm"
    target.mkdir(parents=True, exist_ok=True)
    for source in (root / "scripts" / "slurm").iterdir():
        shutil.copyfile(source, target / source.name)
    (tmp_path / "configs").mkdir(exist_ok=True)
    shutil.copyfile(
        root / "configs" / "great_lakes_smoke.yaml", tmp_path / "configs" / "great_lakes_smoke.yaml"
    )
    return subprocess.run(
        [bash, "-c", setup + f"\nsource scripts/slurm/{script}"],
        cwd=tmp_path,
        env={**os.environ, "HALLUC_EVAL_PYTHON": "mock_python"},
        capture_output=True,
        text=True,
    )


def test_smoke_array_maps_all_methods_and_resumes(bash, tmp_path):
    for index in range(6):
        result = run_script(
            bash,
            tmp_path,
            "smoke.sbatch",
            f"""
export SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_TASK_ID={index}
mock_python() {{ printf '%s\\n' "$*" >> calls.txt; }}
""",
        )
        assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    evaluations = [line for line in calls if " evaluate " in line]
    resumes = [line for line in calls if " generate " in line]
    assert len(evaluations) == len(resumes) == 6
    for method in ("baseline_greedy.py", "baseline_abstain_prompt.py", "TEMPLATE_method.py"):
        for dataset in ("popqa", "truthfulqa"):
            assert sum(f"methods/{method} --dataset {dataset} " in c for c in evaluations) == 1
    assert all("--split val --limit 20" in c and "--final" not in c for c in evaluations + resumes)


def test_smoke_stops_on_failed_evaluation(bash, tmp_path):
    result = run_script(
        bash,
        tmp_path,
        "smoke.sbatch",
        """
export SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_TASK_ID=0
mock_python() {
  printf '%s\\n' "$*" >> calls.txt
  if [[ " $* " == *" evaluate "* ]]; then return 7; fi
}
""",
    )
    assert result.returncode == 7
    assert " generate " not in (tmp_path / "calls.txt").read_text()


def test_old_biography_array_index_is_rejected(bash, tmp_path):
    result = run_script(
        bash,
        tmp_path,
        "smoke.sbatch",
        """
export SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_TASK_ID=8
mock_python() { echo "unexpected model invocation"; }
""",
    )
    assert result.returncode == 2
    assert "unexpected model invocation" not in result.stdout


def test_smoke_submission_wires_success_dependency(bash, tmp_path):
    result = run_script(
        bash,
        tmp_path,
        "submit_smoke.sh",
        """
export GL_ACCOUNT=example GL_GPU_PARTITION=example GL_WALLTIME=01:00:00
mock_python() { return 0; }
sbatch() {
  printf '%s\\n' "$*" >> submissions.txt
  if [[ "$*" == *smoke_diagnostics.sbatch* ]]; then echo 102; else echo '101;cluster'; fi
}
""",
    )
    assert result.returncode == 0, result.stderr
    submissions = (tmp_path / "submissions.txt").read_text().splitlines()
    assert len(submissions) == 2
    assert "--dependency=afterok:101" in submissions[1]
    assert "--kill-on-invalid-dep=yes" in submissions[1]
    assert "results/gl_qa_smoke/slurm" in submissions[0]


def test_diagnostics_are_partial_and_validation_only(bash, tmp_path):
    result = run_script(
        bash,
        tmp_path,
        "smoke_diagnostics.sbatch",
        """
export SLURM_SUBMIT_DIR="$PWD"
mock_python() { printf '%s\\n' "$*" >> calls.txt; }
""",
    )
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.txt").read_text()
    assert "--allow-partial" in calls
    assert "--dataset truthfulqa --limit 20" in calls
    assert "validate-facts" not in calls and "bios" not in calls
    assert "--datasets popqa,truthfulqa " in calls
    assert "--final" not in calls and "--split test" not in calls


def test_archived_pool_stage_is_rejected_before_model_load(bash, tmp_path):
    result = run_script(
        bash,
        tmp_path,
        "build_pool.sbatch",
        """
export EVAL_CONFIG=configs/great_lakes_smoke.yaml ADAPTER=example.py POOL_STAGE=bios
mock_python() { echo "unexpected model invocation"; }
""",
    )
    assert result.returncode == 2
    assert "unexpected model invocation" not in result.stdout
