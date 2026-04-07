import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from check_accuracy import check_accuracy
except Exception:
    check_accuracy = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "Assignment_1" / "data" / "Indian_Digits_Train"
PSEUDO_LABELS_JSON = REPO_ROOT / "Assignment_1" / "outputs" / "cluster_labels.json"
HUMAN_LABELS_JSON = REPO_ROOT / "Assignment_1" / "outputs" / "human_labels.json"
ROUND_LOG_JSON = REPO_ROOT / "Assignment_1" / "outputs" / "active_learning_rounds.json"
MODEL_PATH = REPO_ROOT / "Assignment_1" / "models" / "svm_rbf_ovo_weighted.pkl"


def resolve_filename(path_str):
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def load_grayscale_images(file_paths, image_size=(28, 28)):
    images = []
    for file_path in file_paths:
        with Image.open(file_path).convert("L") as image:
            resized = image.resize(image_size)
            images.append(np.asarray(resized, dtype=np.float32) / 255.0)

    if len(images) == 0:
        return np.empty((0, image_size[0], image_size[1]), dtype=np.float32)

    return np.stack(images)


def extract_hog_features(images):
    hog_features = []
    for image in images:
        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        hog_features.append(features)

    if len(hog_features) == 0:
        return np.empty((0, 0), dtype=np.float32)

    return np.asarray(hog_features, dtype=np.float32)


def load_dataset_file_paths(data_path=DATASET_PATH):
    file_paths = sorted(str(path.resolve()) for path in Path(data_path).glob("*.bmp"))
    return np.array(file_paths)


def load_pseudo_label_map(json_path=PSEUDO_LABELS_JSON):
    with open(json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    assignments = payload.get("assignments", [])
    pseudo_map = {}
    for item in assignments:
        if "filename" not in item or "label" not in item:
            continue
        pseudo_map[resolve_filename(item["filename"])] = int(item["label"])

    return pseudo_map


def load_human_label_map(json_path=HUMAN_LABELS_JSON):
    if not json_path.exists():
        return {}

    with open(json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    annotations = payload.get("human_annotations", [])
    human_map = {}
    for item in annotations:
        if "filename" not in item or "label" not in item:
            continue
        human_map[resolve_filename(item["filename"])] = int(item["label"])

    return human_map


def save_human_label_map(human_map, json_path=HUMAN_LABELS_JSON):
    annotations = [
        {"filename": path, "label": int(label)}
        for path, label in sorted(human_map.items())
    ]
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "human_annotations": annotations,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def apply_annotated_candidates(annotated_json_path, human_map):
    with open(annotated_json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    candidates = payload.get("candidates", [])
    applied = 0
    for item in candidates:
        filename = item.get("filename")
        human_label = item.get("human_label")
        if filename is None or human_label is None:
            continue

        human_map[resolve_filename(filename)] = int(human_label)
        applied += 1

    return applied


def build_weighted_training_set(pseudo_map, human_map, base_weight=1.0, human_weight=100.0):
    merged_labels = dict(pseudo_map)
    merged_weights = {path: float(base_weight) for path in merged_labels}

    for path, label in human_map.items():
        merged_labels[path] = int(label)
        merged_weights[path] = float(human_weight)

    train_paths = np.array(list(merged_labels.keys()))
    train_labels = np.array([merged_labels[path] for path in train_paths], dtype=int)
    train_weights = np.array([merged_weights[path] for path in train_paths], dtype=float)

    return train_paths, train_labels, train_weights


def train_weighted_rbf_ovo_svm(features, labels, sample_weights, c_value=10.0, gamma="scale"):
    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=c_value,
                    gamma=gamma,
                    decision_function_shape="ovo",
                ),
            ),
        ]
    )
    classifier.fit(features, labels, svc__sample_weight=sample_weights)
    return classifier


def decision_scores_to_probs(decision_scores):
    if decision_scores.ndim == 1:
        decision_scores = decision_scores.reshape(-1, 1)

    shifted = decision_scores - np.max(decision_scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return probs


def compute_confidence_margin(probs):
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def propose_boundary_candidates(
    model,
    hog_features,
    file_paths,
    confidence,
    excluded_paths,
    n_boundary,
):
    predicted_labels = model.predict(hog_features)
    sorted_indices = np.argsort(confidence)

    chosen_indices = []
    for idx in sorted_indices:
        path = str(file_paths[idx])
        if path in excluded_paths:
            continue
        chosen_indices.append(int(idx))
        if len(chosen_indices) >= n_boundary:
            break

    candidates = []
    for rank, idx in enumerate(chosen_indices):
        candidates.append(
            {
                "rank": rank,
                "index": int(idx),
                "filename": str(file_paths[idx]),
                "pred_label": int(predicted_labels[idx]),
                "confidence": float(confidence[idx]),
                "human_label": None,
            }
        )

    return candidates


def save_candidates(candidates, round_id, n_boundary):
    out_path = (
        REPO_ROOT
        / "Assignment_1"
        / "outputs"
        / f"active_learning_candidates_round_{round_id}.json"
    )

    payload = {
        "round": round_id,
        "n_boundary": int(n_boundary),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidates": candidates,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return out_path


def append_round_log(entry, path=ROUND_LOG_JSON):
    existing = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            existing = json.load(file)

    existing.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Iterative active learning loop with weighted human labels for an "
            "RBF one-vs-one SVM."
        )
    )
    parser.add_argument(
        "--annotated-json",
        type=str,
        default=None,
        help=(
            "Optional candidate JSON file containing human_label values to merge "
            "before retraining."
        ),
    )
    parser.add_argument(
        "--n-boundary",
        type=int,
        default=30,
        help="Number of new low-confidence samples to propose (recommended 20-40).",
    )
    parser.add_argument(
        "--human-weight",
        type=float,
        default=100.0,
        help="Weight assigned to all human-labeled samples.",
    )
    parser.add_argument(
        "--base-weight",
        type=float,
        default=1.0,
        help="Weight assigned to pseudo-labeled samples.",
    )
    parser.add_argument("--c", type=float, default=10.0, help="SVC C value.")
    parser.add_argument("--gamma", type=str, default="scale", help="SVC gamma value.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.n_boundary < 1:
        raise ValueError("--n-boundary must be >= 1")

    pseudo_map = load_pseudo_label_map(PSEUDO_LABELS_JSON)
    human_map = load_human_label_map(HUMAN_LABELS_JSON)

    applied_annotations = 0
    if args.annotated_json is not None:
        applied_annotations = apply_annotated_candidates(args.annotated_json, human_map)
        save_human_label_map(human_map, HUMAN_LABELS_JSON)

    file_paths = load_dataset_file_paths(DATASET_PATH)
    images = load_grayscale_images(file_paths)
    hog_features = extract_hog_features(images)

    index_by_path = {str(path): i for i, path in enumerate(file_paths)}

    train_paths, train_labels, train_weights = build_weighted_training_set(
        pseudo_map,
        human_map,
        base_weight=args.base_weight,
        human_weight=args.human_weight,
    )

    missing_paths = [path for path in train_paths if path not in index_by_path]
    if len(missing_paths) > 0:
        raise ValueError(
            f"{len(missing_paths)} training paths are missing from dataset. "
            "Check path consistency in pseudo/human labels."
        )

    train_features = hog_features[[index_by_path[path] for path in train_paths]]

    model = train_weighted_rbf_ovo_svm(
        train_features,
        train_labels,
        train_weights,
        c_value=args.c,
        gamma=args.gamma,
    )

    weighted_train_pred = model.predict(train_features)
    weighted_train_acc = float((weighted_train_pred == train_labels).mean())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    full_pred = model.predict(hog_features)
    oracle_accuracy = None
    if check_accuracy is not None:
        try:
            oracle_accuracy, n_correct, n_total = check_accuracy(full_pred)
            print(f"Oracle accuracy: {oracle_accuracy:.4f} ({n_correct}/{n_total})")
        except Exception as error:
            print(f"Oracle accuracy check skipped due to runtime error: {error}")

    decision_scores = model.decision_function(hog_features)
    probs = decision_scores_to_probs(decision_scores)
    confidence = compute_confidence_margin(probs)

    candidates = propose_boundary_candidates(
        model=model,
        hog_features=hog_features,
        file_paths=file_paths,
        confidence=confidence,
        excluded_paths=set(human_map.keys()),
        n_boundary=args.n_boundary,
    )

    round_log = []
    if ROUND_LOG_JSON.exists():
        with open(ROUND_LOG_JSON, "r", encoding="utf-8") as file:
            round_log = json.load(file)
    round_id = len(round_log) + 1

    candidates_path = save_candidates(candidates, round_id=round_id, n_boundary=args.n_boundary)

    log_entry = {
        "round": round_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "applied_annotations": int(applied_annotations),
        "n_pseudo_labels": len(pseudo_map),
        "n_human_labels": len(human_map),
        "human_weight": float(args.human_weight),
        "base_weight": float(args.base_weight),
        "train_samples": int(len(train_paths)),
        "weighted_train_accuracy": weighted_train_acc,
        "oracle_accuracy": oracle_accuracy,
        "model_path": str(MODEL_PATH),
        "candidates_path": str(candidates_path),
    }
    append_round_log(log_entry, ROUND_LOG_JSON)

    print(f"Applied human annotations from file: {applied_annotations}")
    print(f"Pseudo-labeled samples: {len(pseudo_map)}")
    print(f"Human-labeled samples (high weight): {len(human_map)}")
    print(f"Total training samples: {len(train_paths)}")
    print(f"Weighted training accuracy: {weighted_train_acc:.4f}")
    print(f"Saved weighted model: {MODEL_PATH}")
    print(f"Saved next boundary candidates: {candidates_path}")
    print(f"Updated round log: {ROUND_LOG_JSON}")


if __name__ == "__main__":
    main()
