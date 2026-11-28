"""Pipeline Prefect : orchestration des étapes du projet ML (Churn)."""

import argparse
import subprocess  # nosec B404
from pathlib import Path

from prefect import flow, get_run_logger, task

VENV_DIR = Path("venv")
PYTHON_BIN = VENV_DIR / "bin" / "python"
MAIN_PY = Path("main.py")
MODEL_PATH = Path("classifier.joblib")
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/NadineEddouch/churn-mlops-prefect.git"


def _run(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


# ---------- Tasks : récupération du projet ----------
@task(name="fetch-project")
def fetch_project():
    """Récupère le projet depuis le dépôt Git distant."""
    if Path(".git").exists():
        _run(["git", "pull", "origin", "main"])
    else:
        _run(["git", "clone", REPO_URL, "."])


# ---------- Tasks : code ----------
@task(name="install-dependencies")
def install_dependencies():
    _run([str(PYTHON_BIN), "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format-code")
def format_code():
    _run([str(PYTHON_BIN), "-m", "black", *CODE_FILES])


@task(name="code-quality")
def check_quality():
    _run([str(PYTHON_BIN), "-m", "flake8", "--max-line-length", "88", *CODE_FILES])


@task(name="code-security")
def check_security():
    _run([str(PYTHON_BIN), "-m", "bandit", "-q", *CODE_FILES])


@task(name="unit-tests")
def run_tests():
    _run([str(PYTHON_BIN), "-m", "pytest", "test_model.py", "-q"])


# ---------- Tasks : data / modèle ----------
@task(name="prepare-data")
def prepare_data():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--step", "prepare"])


@task(name="train-model")
def train_model():
    # main.py --step train entraîne ET sauvegarde le modèle
    _run([str(PYTHON_BIN), str(MAIN_PY), "--step", "train"])


@task(name="save-model")
def save_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle absent : {MODEL_PATH}")
    get_run_logger().info("Modèle sauvegardé : %s", MODEL_PATH)


@task(name="load-model")
def load_model():
    code = "import joblib; joblib.load('classifier.joblib')"
    _run([str(PYTHON_BIN), "-c", code])


@task(name="evaluate-model")
def evaluate_model():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--step", "evaluate"])


# ---------- Flows ----------
@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def flow_train():
    prepare_data()
    train_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="all", log_prints=True)
def flow_all():
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
