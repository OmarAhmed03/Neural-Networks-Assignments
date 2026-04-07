import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Assignment_1" / "src"
OUTPUTS_DIR = REPO_ROOT / "Assignment_1" / "outputs"
ANNOTATE_SCRIPT = SRC_DIR / "annotate_candidates.py"
LOOP_SCRIPT = SRC_DIR / "active_learning_loop.py"


def find_latest_candidates_json(outputs_dir=OUTPUTS_DIR):
    files = list(outputs_dir.glob("active_learning_candidates_round_*.json"))
    if not files:
        return None

    def round_num(path):
        stem = path.stem
        try:
            return int(stem.rsplit("_", 1)[-1])
        except Exception:
            return -1

    files.sort(key=round_num)
    return files[-1]


def run_cmd(cmd, title):
    print(f"\n[{title}] {' '.join(str(part) for part in cmd)}")
    completed = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Step failed: {title} (exit code {completed.returncode})")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Annotate one candidate round and retrain weighted RBF OVO SVM in one command."
        )
    )
    parser.add_argument(
        "--candidates-json",
        type=str,
        default=None,
        help=(
            "Candidate JSON to annotate. If omitted, the latest active_learning_candidates_round_*.json "
            "is used."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["tk", "terminal"],
        default="tk",
        help="Annotation UI mode.",
    )
    parser.add_argument(
        "--n-boundary",
        type=int,
        default=30,
        help="Number of new boundary samples to produce for the next round.",
    )
    parser.add_argument(
        "--human-weight",
        type=float,
        default=100.0,
        help="Weight for all human-labeled samples.",
    )
    parser.add_argument(
        "--base-weight",
        type=float,
        default=1.0,
        help="Weight for pseudo-labeled samples.",
    )
    parser.add_argument("--c", type=float, default=10.0, help="SVC C value.")
    parser.add_argument("--gamma", type=str, default="scale", help="SVC gamma value.")
    parser.add_argument(
        "--skip-annotate",
        action="store_true",
        help="Skip the annotation UI and only run weighted retraining using --candidates-json.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.candidates_json:
        candidates_json = Path(args.candidates_json)
        if not candidates_json.is_absolute():
            candidates_json = REPO_ROOT / candidates_json
    else:
        candidates_json = find_latest_candidates_json()

    if candidates_json is None or not candidates_json.exists():
        raise FileNotFoundError(
            "No candidates JSON found. Run active_learning_loop.py first to generate one."
        )

    candidates_json = candidates_json.resolve()
    print(f"Using candidates file: {candidates_json}")

    python_cmd = [sys.executable]

    if not args.skip_annotate:
        annotate_cmd = python_cmd + [
            str(ANNOTATE_SCRIPT),
            "--candidates-json",
            str(candidates_json),
            "--mode",
            args.mode,
        ]
        run_cmd(annotate_cmd, "Annotate Candidates")

    retrain_cmd = python_cmd + [
        str(LOOP_SCRIPT),
        "--annotated-json",
        str(candidates_json),
        "--n-boundary",
        str(args.n_boundary),
        "--human-weight",
        str(args.human_weight),
        "--base-weight",
        str(args.base_weight),
        "--c",
        str(args.c),
        "--gamma",
        str(args.gamma),
    ]
    run_cmd(retrain_cmd, "Retrain Weighted Model")

    print("\nCompleted: annotation + weighted retraining + next candidates generation.")


if __name__ == "__main__":
    main()
