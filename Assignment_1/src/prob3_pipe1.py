"""
Pipeline 1: K-Means Bootstrapping with Active SVM Refinement
=============================================================
Assignment 1 - Part 3, Pipeline 1

How to run:
    python pipeline1.py

Expects:
    - Indian_Digits_Train/   folder with 1.bmp to 10000.bmp
    - check_accuracy.p       optional oracle file (place in same directory)

Annotation windows will pop up automatically during:
    - Step 2: cluster labelling  (shows 8 images, enter digit in textbox and press Enter)
    - Step 4: boundary labelling (shows 1 image at a time, enter digit in textbox and press Enter)
"""

import os
import sys
import pickle
import warnings
import time
import importlib.util
import tkinter as tk
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk
from scipy.fftpack import dct as scipy_dct
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.multiclass import OneVsOneClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
#  CONFIG  — change these as needed
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

DATA_DIR    = str(REPO_ROOT / "Assignment_1" / "data" / "Indian_Digits_Train")   # folder with 1.bmp … 10000.bmp
ORACLE_PATH = SCRIPT_DIR / "check_accuracy.py"    # keep oracle near this script
FEATURE     = "hog"                  # "raw" | "dct" | "pca" | "hog"
N_CLUSTERS  = 80                     # 40–80 per spec
N_BOUNDARY  = 40                     # 20–40 per spec
MAX_ITER    = 20                     # max active-learning iterations
TARGET_ACC  = 0.99
WEIGHT_HUMAN = 100                   # sample weight for human-labelled points
SVM_C = 100.0
SVM_GAMMA = "scale"
SAVE_PATH   = "pipeline1_progress.pkl"

# ──────────────────────────────────────────────────────────────
#  1. LOAD IMAGES
# ──────────────────────────────────────────────────────────────
def load_images(data_dir):
    print(f"\n[1/6] Loading images from '{data_dir}' ...")
    images = []
    for i in range(1, 10001):
        path = Path(data_dir) / f"{i}.bmp"
        img  = Image.open(path).convert("L").resize((28, 28))
        images.append(np.array(img, dtype=np.uint8).flatten())
    images = np.array(images)   # (10000, 784)
    print(f"      Loaded {len(images)} images  shape={images.shape}")
    return images

# ──────────────────────────────────────────────────────────────
#  2. FEATURE EXTRACTION
# ──────────────────────────────────────────────────────────────
def extract_features(images, method, pca_model=None):
    X = images.astype(np.float32) / 255.0

    if method == "raw":
        print(f"[feat] Raw pixels  (784-D)")
        return X, None

    elif method == "dct":
        print(f"[feat] DCT  (225-D)")
        feats = []
        for row in X:
            block = row.reshape(28, 28)
            d = scipy_dct(scipy_dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")
            feats.append(d[:15, :15].flatten())          # 225 coefficients
        return np.array(feats), None

    elif method == "pca":
        if pca_model is None:
            print(f"[feat] Fitting PCA (95 % variance) ...")
            pca_model = PCA(n_components=0.95, svd_solver="full")
            feats = pca_model.fit_transform(X)
            print(f"       Kept {pca_model.n_components_} components")
        else:
            feats = pca_model.transform(X)
        return feats, pca_model

    elif method == "hog":
        print(f"[feat] HOG features ...")
        feats = []
        for row in X:
            img = row.reshape(28, 28)
            h = hog(
			img,
			orientations=12,
			pixels_per_cell=(4, 4),
			cells_per_block=(2, 2),
			block_norm="L2-Hys",
			feature_vector=True,
		)
            feats.append(h)
        feats = np.array(feats)
        print(f"       HOG dim = {feats.shape[1]}")
        return feats, None

    else:
        raise ValueError(f"Unknown feature method: {method}")

# ──────────────────────────────────────────────────────────────
#  3. K-MEANS CLUSTERING
# ──────────────────────────────────────────────────────────────
def run_kmeans(features, n_clusters):
    print(f"\n[2/6] K-Means  k={n_clusters}  ...")
    t0 = time.time()
    km = KMeans(n_clusters=n_clusters, n_init=20, init="k-means++", random_state=42)
    cluster_ids = km.fit_predict(features)
    print(f"      Done in {time.time()-t0:.1f}s")
    return cluster_ids

# ──────────────────────────────────────────────────────────────
#  4. ANNOTATION HELPERS
# ──────────────────────────────────────────────────────────────
def choose_label_terminal(title_text, allow_skip=True):
    print(f"\n{title_text}")
    prompt = "Type label 0-9"
    if allow_skip:
        prompt += " or press Enter to skip"
    prompt += " -> "

    while True:
        raw = input(prompt).strip()
        if raw == "" and allow_skip:
            return None
        if raw.isdigit() and 0 <= int(raw) <= 9:
            return int(raw)
        print("  !! Enter a single digit 0-9." + (" Or Enter to skip." if allow_skip else ""))


_ANNOT_WINDOW_POS = None


def place_dialog_consistently(dialog):
    global _ANNOT_WINDOW_POS
    dialog.update_idletasks()

    if _ANNOT_WINDOW_POS is None:
        screen_w = dialog.winfo_screenwidth()
        screen_h = dialog.winfo_screenheight()
        width = dialog.winfo_width()
        height = dialog.winfo_height()
        x = max((screen_w - width) // 2, 0)
        y = max((screen_h - height) // 3, 0)
        _ANNOT_WINDOW_POS = (x, y)

    dialog.geometry(f"+{_ANNOT_WINDOW_POS[0]}+{_ANNOT_WINDOW_POS[1]}")


def choose_label_tk(sample_images, title_text, allow_skip=True):
    try:
        dialog = tk.Tk()
    except tk.TclError:
        print("  [UI] Tkinter window unavailable. Falling back to terminal input.")
        return choose_label_terminal(title_text, allow_skip=allow_skip)

    dialog.title("Digit Label")
    dialog.resizable(False, False)

    selected = {"value": None}
    status_var = tk.StringVar(value="Enter a label 0-9, then press Enter")

    def set_value(value):
        selected["value"] = value
        dialog.quit()
        dialog.destroy()

    def on_close():
        if allow_skip:
            set_value(None)

    dialog.protocol("WM_DELETE_WINDOW", on_close)

    tk.Label(
        dialog,
        text=title_text,
        font=("Arial", 11, "bold"),
        wraplength=520,
        justify="center",
    ).pack(padx=12, pady=(10, 6))

    samples_frame = tk.Frame(dialog)
    samples_frame.pack(padx=10, pady=6)

    image_refs = []
    columns = 4
    for i, img in enumerate(sample_images):
        arr = np.asarray(img, dtype=np.uint8).reshape(28, 28)
        preview = Image.fromarray(arr, mode="L").resize((84, 84), Image.NEAREST)
        photo = ImageTk.PhotoImage(preview)
        image_refs.append(photo)

        lbl = tk.Label(samples_frame, image=photo, bd=1, relief="solid")
        lbl.grid(row=i // columns, column=i % columns, padx=4, pady=4)

    dialog._image_refs = image_refs

    input_frame = tk.Frame(dialog)
    input_frame.pack(padx=10, pady=(4, 4))

    tk.Label(input_frame, text="Label (0-9):").pack(side="left")
    label_entry = tk.Entry(input_frame, width=8)
    label_entry.pack(side="left", padx=6)

    def submit_label(event=None):
        raw = label_entry.get().strip()
        if raw == "" and allow_skip:
            set_value(None)
            return
        if raw.isdigit() and 0 <= int(raw) <= 9:
            set_value(int(raw))
            return
        status_var.set("Invalid input. Please enter a single digit 0-9.")

    tk.Button(input_frame, text="Submit", command=submit_label).pack(side="left", padx=4)
    label_entry.bind("<Return>", submit_label)

    tk.Label(dialog, textvariable=status_var, fg="gray").pack(pady=(0, 6))

    if allow_skip:
        tk.Button(
            dialog,
            text="Skip (mixed cluster)",
            command=lambda: set_value(None),
        ).pack(pady=(0, 10))
        dialog.bind("<Escape>", lambda event: set_value(None))

    place_dialog_consistently(dialog)
    dialog.lift()
    dialog.attributes("-topmost", True)
    dialog.after(250, lambda: dialog.attributes("-topmost", False))
    dialog.focus_force()
    label_entry.focus_set()
    dialog.mainloop()

    if selected["value"] is None and not allow_skip:
        print("  [UI] Label required for this image. Falling back to terminal input.")
        return choose_label_terminal(title_text, allow_skip=False)

    return selected["value"]


def annotate_cluster(cluster_idx, sample_images, cluster_id):
    """Show a simple Tkinter window with 8 images and digit buttons."""
    return choose_label_tk(
        sample_images=sample_images,
        title_text=(
            f"Cluster {cluster_idx + 1}: choose label 0-9, "
            f"or skip if cluster is mixed"
        ),
        allow_skip=True,
    )


def annotate_single(img_idx, image, iteration, rank):
    """Show one boundary image in Tkinter and require a digit 0-9."""
    return choose_label_tk(
        sample_images=[image],
        title_text=(
            f"Iteration {iteration} | Boundary #{rank} (idx={img_idx})\n"
            "Choose the correct digit label 0-9"
        ),
        allow_skip=False,
    )


def parse_gamma_value(raw, current_value):
    text = raw.strip()
    if text == "":
        return current_value
    if text in {"scale", "auto"}:
        return text

    value = float(text)
    if value <= 0:
        raise ValueError("Gamma must be > 0, or one of: scale, auto")
    return value


def prompt_iteration_tuning(iteration, tuning):
    print("\n  [tuning] Current settings for next iteration:")
    print(f"           n_boundary={tuning['n_boundary']}, human_weight={tuning['human_weight']}, "
          f"C={tuning['c']}, gamma={tuning['gamma']}")

    action = input("  [tuning] Enter=keep, t=tune, q=stop now -> ").strip().lower()
    if action == "q":
        return tuning, True
    if action != "t":
        return tuning, False

    updated = dict(tuning)

    while True:
        try:
            raw = input(f"    n_boundary [{updated['n_boundary']}] -> ").strip()
            if raw:
                value = int(raw)
                if value < 1:
                    raise ValueError("n_boundary must be >= 1")
                updated["n_boundary"] = value
            break
        except ValueError as error:
            print(f"    !! {error}")

    while True:
        try:
            raw = input(f"    human_weight [{updated['human_weight']}] -> ").strip()
            if raw:
                value = float(raw)
                if value <= 0:
                    raise ValueError("human_weight must be > 0")
                updated["human_weight"] = value
            break
        except ValueError as error:
            print(f"    !! {error}")

    while True:
        try:
            raw = input(f"    SVM C [{updated['c']}] -> ").strip()
            if raw:
                value = float(raw)
                if value <= 0:
                    raise ValueError("C must be > 0")
                updated["c"] = value
            break
        except ValueError as error:
            print(f"    !! {error}")

    while True:
        try:
            raw = input(f"    SVM gamma [{updated['gamma']}] (scale/auto/float) -> ").strip()
            updated["gamma"] = parse_gamma_value(raw, updated["gamma"])
            break
        except ValueError as error:
            print(f"    !! {error}")

    print("  [tuning] Updated settings will be used in the next retraining step.")
    return updated, False

# ──────────────────────────────────────────────────────────────
#  5. CLUSTER BOOTSTRAPPING  (Step 2 of pipeline)
# ──────────────────────────────────────────────────────────────
def bootstrap_labels(images, features, cluster_ids, n_clusters):
    """
    For each cluster show 8 sample images, ask human for a label.
    Returns:
        labels      : (10000,) array, -1 = unlabelled (mixed cluster)
        weights     : (10000,) array, 1 for cluster-propagated
        manual_time : seconds spent on manual annotation
    """
    print(f"\n[3/6] Cluster annotation  ({n_clusters} clusters) ...")
    print("      A Tkinter window will open for each cluster.")
    print("      Click a digit button (0-9), or Skip for mixed clusters.\n")

    labels  = np.full(10000, -1, dtype=int)
    weights = np.ones(10000, dtype=float)
    skipped = 0
    t_start = time.time()

    for c in range(n_clusters):
        idxs = np.where(cluster_ids == c)[0]
        sample_idxs = np.random.choice(idxs, size=min(8, len(idxs)), replace=False)
        sample_imgs = images[sample_idxs]

        label = annotate_cluster(c, sample_imgs, cluster_id=c)

        if label is None:
            skipped += 1
            print(f"  → Skipped (mixed cluster)")
        else:
            labels[idxs] = label
            print(f"  → Labelled as {label}  ({len(idxs)} images)")

    manual_time = time.time() - t_start
    labelled_mask = labels != -1
    print(f"\n      Labelled: {labelled_mask.sum()} / 10000 images")
    print(f"      Skipped clusters: {skipped}")
    print(f"      Manual time: {manual_time:.0f}s  "
          f"({manual_time/60:.1f} min)")

    return labels, weights, manual_time

# ──────────────────────────────────────────────────────────────
#  6. SVM TRAINING
# ──────────────────────────────────────────────────────────────
def train_svm(features, labels, weights, labelled_mask, c_value=SVM_C, gamma_value=SVM_GAMMA):
    print(f"\n[4/6] Training SVM on {labelled_mask.sum()} labelled images ...")
    print(f"      Hyperparams: C={c_value}, gamma={gamma_value}")
    t0 = time.time()

    X = features[labelled_mask]
    y = labels[labelled_mask]
    w = weights[labelled_mask]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # One-vs-One multi-class SVM with RBF kernel (as per spec)
    svm = SVC(kernel="rbf", C=c_value, gamma=gamma_value,
              decision_function_shape="ovo", probability=False)
    svm.fit(X_scaled, y, sample_weight=w)

    print(f"      SVM trained in {time.time()-t0:.1f}s")
    return svm, scaler


def predict_with_margin(svm, scaler, features):
    """Returns predicted labels and margin (confidence) for every image."""
    X_scaled = scaler.transform(features)
    pred_labels  = svm.predict(X_scaled)
    scores       = svm.decision_function(X_scaled)  # (N, n_classifiers)
    # margin = top score − second-best score
    sorted_scores = np.sort(scores, axis=1)
    margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    return pred_labels, margin

# ──────────────────────────────────────────────────────────────
#  7. ORACLE  (optional)
# ──────────────────────────────────────────────────────────────
def check_accuracy_oracle(pred_labels):
    """Call check_accuracy.py if available, else return None."""
    if not ORACLE_PATH.exists():
        return None

    try:
        spec = importlib.util.spec_from_file_location("check_accuracy_module", str(ORACLE_PATH))
        if spec is None or spec.loader is None:
            print(f"      [oracle] Could not load oracle spec from {ORACLE_PATH}")
            return None

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if not hasattr(module, "check_accuracy"):
            print(f"      [oracle] 'check_accuracy' function not found in {ORACLE_PATH}")
            return None

        check_accuracy = module.check_accuracy
        print(f"\n  Calling oracle '{ORACLE_PATH}' to evaluate accuracy ...")
        acc, n_correct, n_total = check_accuracy(np.array(pred_labels, dtype=int))
        print(f"      [oracle] {n_correct}/{n_total} correct")
        return float(acc)
    except Exception as e:
        print(f"      [oracle] Could not call check_accuracy: {e}")
        return None

# ──────────────────────────────────────────────────────────────
#  8. ACTIVE REFINEMENT  (Steps 4-6 of pipeline)
# ──────────────────────────────────────────────────────────────
def active_refinement_loop(images, features, labels, weights, svm, scaler, tuning):
    """
    Iteratively:
      1. Find N_BOUNDARY most uncertain images
      2. Show each to human for manual annotation
      3. Retrain SVM with updated labels + high weights
      4. Evaluate accuracy
    """
    print(f"\n[5/6] Active refinement loop  "
          f"(max {MAX_ITER} iters, target={TARGET_ACC*100:.0f}%)\n")

    total_manual_boundary = 0
    total_manual_time     = 0.0
    iteration_log         = []

    # Track which images are already human-labelled
    human_labelled = set(np.where(weights > 1)[0].tolist())

    for iteration in range(1, MAX_ITER + 1):
        print(f"  ── Iteration {iteration} ──────────────────────")

        # Predict on all 10 000 images
        pred_labels, margin = predict_with_margin(svm, scaler, features)

        # Evaluate
        acc = check_accuracy_oracle(pred_labels)
        if acc is not None:
            print(f"  Oracle accuracy: {acc*100:.2f}%")
            if acc >= TARGET_ACC:
                print(f"  ✓ Target reached! Stopping.")
                iteration_log.append({
                    "iter": iteration, "accuracy": acc,
                    "n_boundary": 0, "manual_time": 0
                })
                return pred_labels, labels, weights, iteration_log, total_manual_boundary, total_manual_time
        else:
            print(f"  (No oracle available — continuing until {MAX_ITER} iterations)")

        # Find most uncertain images (lowest margin)
        # Exclude already human-labelled
        candidate_mask = np.ones(10000, dtype=bool)
        for idx in human_labelled:
            candidate_mask[idx] = False

        candidate_idxs = np.where(candidate_mask)[0]
        candidate_margins = margin[candidate_idxs]
        sorted_order = np.argsort(candidate_margins)   # ascending = least confident
        boundary_idxs = candidate_idxs[sorted_order[:tuning["n_boundary"]]]

        print(f"  Presenting {len(boundary_idxs)} boundary images for annotation ...")
        print(f"  A Tkinter window will open for each. Click the correct digit.\n")

        t_start = time.time()
        for rank, img_idx in enumerate(boundary_idxs, 1):
            label = annotate_single(img_idx, images[img_idx], iteration, rank)
            labels[img_idx]  = label
            weights[img_idx] = tuning["human_weight"]
            human_labelled.add(int(img_idx))
            print(f"    → Image {img_idx}: labelled as {label}")

        if human_labelled:
            weights[list(human_labelled)] = tuning["human_weight"]

        iter_manual_time = time.time() - t_start
        total_manual_time     += iter_manual_time
        total_manual_boundary += len(boundary_idxs)

        print(f"\n  Retraining SVM ...")
        labelled_mask = labels != -1
        svm, scaler   = train_svm(
            features,
            labels,
            weights,
            labelled_mask,
            c_value=tuning["c"],
            gamma_value=tuning["gamma"],
        )

        iteration_log.append({
            "iter": iteration,
            "accuracy": acc,
            "n_boundary": len(boundary_idxs),
            "manual_time": iter_manual_time,
            "human_weight": tuning["human_weight"],
            "svm_c": tuning["c"],
            "svm_gamma": tuning["gamma"],
        })

        tuning, should_stop = prompt_iteration_tuning(iteration, tuning)
        if should_stop:
            print("  [tuning] Stopping early by user request.")
            break

        # Check improvement (if no oracle, just run all iterations)
        if len(iteration_log) >= 4 and acc is not None:
            acc_last4 = [iteration_log[-i]["accuracy"] for i in range(1, 5)]
            if all(a is not None for a in acc_last4):
                if max(acc_last4) - min(acc_last4) < 0.0002:
                    print(f"  Δacc < 0.02% across 4 iters — converged. Stopping.")
                    break

    # Final prediction
    pred_labels, _ = predict_with_margin(svm, scaler, features)
    final_acc = check_accuracy_oracle(pred_labels)
    if final_acc is not None:
        print(f"\n  Final oracle accuracy: {final_acc*100:.2f}%")

    return pred_labels, labels, weights, iteration_log, total_manual_boundary, total_manual_time

# ──────────────────────────────────────────────────────────────
#  9. REPORTING
# ──────────────────────────────────────────────────────────────
def print_report(feature_method, n_clusters, iteration_log,
                 cluster_manual_time, total_manual_boundary,
                 boundary_manual_time, pred_labels):
    print("\n" + "═"*60)
    print("  PIPELINE 1 — FINAL REPORT")
    print("═"*60)
    print(f"  Feature representation : {feature_method.upper()}")
    print(f"  Number of clusters     : {n_clusters}")
    print(f"  Boundary images/iter   : {N_BOUNDARY}")
    print(f"  Iterations performed   : {len(iteration_log)}")
    print()
    print(f"  ── Manual Time Breakdown ──")
    cluster_imgs_viewed = n_clusters * 8
    cluster_time_sec    = n_clusters * 20      # 20s per cluster (spec)
    print(f"  Cluster annotation     : {n_clusters} clusters × 20s = {cluster_time_sec}s  "
          f"({cluster_time_sec/60:.1f} min)")
    boundary_time_sec   = total_manual_boundary * 10   # 10s per image (spec)
    print(f"  Boundary annotation    : {total_manual_boundary} images × 10s = {boundary_time_sec}s  "
          f"({boundary_time_sec/60:.1f} min)")
    total_time_sec = cluster_time_sec + boundary_time_sec
    print(f"  ─────────────────────────────────────────────")
    print(f"  TOTAL manual time      : {total_time_sec}s  ({total_time_sec/3600:.2f} hrs)")
    print(f"  Baseline (fully manual): 100 000s  (27.8 hrs)")
    savings = (1 - total_time_sec / 100000) * 100
    print(f"  Time saved             : {savings:.1f}%")
    print()

    if iteration_log:
        print(f"  ── Iteration Log ──────────────────────────")
        print(f"  {'Iter':>4}  {'Accuracy':>10}  {'Boundary':>8}  {'Time(s)':>8}")
        for log in iteration_log:
            acc_str = f"{log['accuracy']*100:.2f}%" if log['accuracy'] is not None else "N/A"
            print(f"  {log['iter']:>4}  {acc_str:>10}  {log['n_boundary']:>8}  {log['manual_time']:>8.1f}")

    final_acc = check_accuracy_oracle(pred_labels)
    if final_acc is not None:
        print(f"\n  Final labelling accuracy: {final_acc*100:.2f}%")
    print("═"*60 + "\n")


def save_labels(pred_labels):
    out = np.array(pred_labels, dtype=int)
    np.savetxt("final_labels.csv", out, fmt="%d")
    np.save("final_labels.npy", out)
    print("[6/6] Labels saved → final_labels.csv  and  final_labels.npy")

# ──────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────
def main():
    print("╔══════════════════════════════════════════════╗")
    print("║  Pipeline 1: K-Means + Active SVM Refinement ║")
    print("╚══════════════════════════════════════════════╝\n")
    print(f"  Config:")
    print(f"    Data dir   : {DATA_DIR}")
    print(f"    Feature    : {FEATURE}")
    print(f"    Clusters   : {N_CLUSTERS}")
    print(f"    Boundary   : {N_BOUNDARY} images/iter")
    print(f"    Max iters  : {MAX_ITER}")
    print(f"    Target acc : {TARGET_ACC*100:.0f}%\n")
    print(f"    SVM C      : {SVM_C}")
    print(f"    SVM gamma  : {SVM_GAMMA}\n")

    # Step 1 — Load
    images = load_images(DATA_DIR)

    # Step 2 — Features
    print(f"\n[2/6] Extracting features ({FEATURE}) ...")
    features, pca_model = extract_features(images, FEATURE)

    # Step 3 — K-Means
    print(f"\n[3/6] K-Means clustering  k={N_CLUSTERS} ...")
    t0 = time.time()
    km = KMeans(n_clusters=N_CLUSTERS,  random_state=42)
    cluster_ids = km.fit_predict(features)
    print(f"      Done in {time.time()-t0:.1f}s")

    # Step 4 — Bootstrap labels via human annotation
    labels, weights, cluster_manual_time = bootstrap_labels(
        images, features, cluster_ids, N_CLUSTERS
    )

    # Handle unlabelled images (skipped clusters) — assign nearest cluster label
    unlabelled = np.where(labels == -1)[0]
    if len(unlabelled) > 0:
        print(f"\n      Assigning {len(unlabelled)} unlabelled images "
              f"to nearest labelled cluster centroid ...")
        labelled_idxs = np.where(labels != -1)[0]
        for idx in unlabelled:
            # find nearest labelled neighbour by feature distance
            dists = np.linalg.norm(features[labelled_idxs] - features[idx], axis=1)
            nearest = labelled_idxs[np.argmin(dists)]
            labels[idx] = labels[nearest]

    # Step 5 — Initial SVM
    labelled_mask = labels != -1
    tuning = {
        "n_boundary": N_BOUNDARY,
        "human_weight": WEIGHT_HUMAN,
        "c": SVM_C,
        "gamma": SVM_GAMMA,
    }
    svm, scaler   = train_svm(
        features,
        labels,
        weights,
        labelled_mask,
        c_value=tuning["c"],
        gamma_value=tuning["gamma"],
    )

    # Step 6 — Active refinement loop
    pred_labels, labels, weights, iteration_log, \
        total_manual_boundary, boundary_manual_time = active_refinement_loop(
            images, features, labels, weights, svm, scaler, tuning
        )

    # Report
    print_report(FEATURE, N_CLUSTERS, iteration_log,
                 cluster_manual_time, total_manual_boundary,
                 boundary_manual_time, pred_labels)

    # Save
    save_labels(pred_labels)

    # Save progress
    with open(SAVE_PATH, "wb") as f:
        pickle.dump({
            "labels": labels, "weights": weights,
            "pred_labels": pred_labels,
            "iteration_log": iteration_log,
            "pca_model": pca_model
        }, f)
    print(f"  Progress saved → {SAVE_PATH}")


if __name__ == "__main__":
    main()