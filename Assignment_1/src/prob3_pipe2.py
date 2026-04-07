"""
Pipeline 2: Manual Seed Labelling with Augmentation and Self-Training
======================================================================
Assignment 1 - Part 3, Pipeline 2

Modifications in this version:
    1) Supports raw pixels or HOG feature extraction.
  2) Uses Tkinter windows for labeling with a textbox + Enter submit.
  3) Saves/reuses human labels in JSON so images are not relabeled next run.

Run:
    python prob3_pipe2.py

Optional oracle:
    Put check_accuracy.py in the same folder as this script.
"""

import json
import pickle
import warnings
import time
import importlib.util
import tkinter as tk
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk
from scipy.ndimage import shift as nd_shift
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from skimage.util import random_noise

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

DATA_DIR = REPO_ROOT / "Assignment_1" / "data" / "Indian_Digits_Train"
ORACLE_PATH = SCRIPT_DIR / "check_accuracy.py"
LABEL_CACHE_PATH = REPO_ROOT / "Assignment_1" / "outputs" / "pipeline2_human_labels.json"

FEATURE = "hog"  # "raw" | "hog"
N_SEED = 300
N_BOUNDARY = 20
N_PSEUDO_CLS = 10
MAX_ITER = 20
TARGET_ACC = 0.99
WEIGHT_SEED = 100
WEIGHT_AUG = 1
WEIGHT_PSEUDO = 0.2
SVM_C = 10.0
SVM_GAMMA = "scale"
SAVE_PATH = "pipeline2_progress.pkl"

_ANNOT_WINDOW_POS = None


def load_images(data_dir):
    print(f"\n[1/6] Loading images from '{data_dir}' ...")
    images = []
    for i in range(1, 10001):
        img = Image.open(Path(data_dir) / f"{i}.bmp").convert("L").resize((28, 28))
        images.append(np.array(img, dtype=np.uint8).flatten())
    images = np.array(images)
    print(f"      Loaded {len(images)} images  shape={images.shape}")
    return images


def extract_features(images, method=FEATURE):
    X = images.astype(np.float32) / 255.0

    if method == "raw":
        print("[2/6] Using normalized raw pixels ...")
        return X

    if method == "hog":
        print("[2/6] Extracting HOG features ...")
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
        feats = np.array(feats, dtype=np.float32)
        print(f"      HOG dim = {feats.shape[1]}")
        return feats

    raise ValueError(f"Unknown feature method: {method}")


def augment_image(img_flat):
    img = img_flat.reshape(28, 28).astype(np.float32) / 255.0
    copies = []

    for angle in [5, -5]:
        rotated = np.array(
            Image.fromarray((img * 255).astype(np.uint8)).rotate(
                angle, resample=Image.BILINEAR
            )
        ) / 255.0
        copies.append((rotated.flatten() * 255).astype(np.uint8))

    noisy = random_noise(img, mode="gaussian", var=0.005)
    copies.append(np.clip(noisy * 255, 0, 255).astype(np.uint8).flatten())

    for s in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
        shifted = nd_shift(img, shift=s, mode="constant", cval=0.0)
        copies.append((shifted.flatten() * 255).astype(np.uint8))

    return copies  # 6 copies


def build_augmented_set(seed_images, seed_labels):
    print(f"[3/6] Augmenting {len(seed_images)} seed images ...")
    aug_imgs, aug_lbls = [], []
    for img, lbl in zip(seed_images, seed_labels):
        for aug in augment_image(img):
            aug_imgs.append(aug)
            aug_lbls.append(lbl)
    aug_imgs = np.array(aug_imgs)
    aug_lbls = np.array(aug_lbls)
    print(f"      Augmented set: {len(aug_imgs)} images (6x per original)")
    return aug_imgs, aug_lbls


def train_svm(X, y, w, C=SVM_C, gamma=SVM_GAMMA):
    print(f"      Training SVM  n={len(y)}  C={C}  gamma={gamma} ...", end=" ", flush=True)
    t0 = time.time()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    svm = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        decision_function_shape="ovo",
        probability=False,
    )
    svm.fit(Xs, y, sample_weight=w)
    print(f"{time.time() - t0:.1f}s")
    return svm, scaler


def predict_all(svm, scaler, features):
    Xs = scaler.transform(features)
    preds = svm.predict(Xs)
    scores = svm.decision_function(Xs)
    sorted_s = np.sort(scores, axis=1)
    margin = sorted_s[:, -1] - sorted_s[:, -2]
    return preds, margin


def oracle(pred_labels):
    if not ORACLE_PATH.exists():
        print(f"      [oracle] Not found: {ORACLE_PATH}")
        return None

    try:
        spec = importlib.util.spec_from_file_location("check_accuracy_module", str(ORACLE_PATH))
        if spec is None or spec.loader is None:
            print(f"      [oracle] Could not load module from: {ORACLE_PATH}")
            return None

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "check_accuracy"):
            print("      [oracle] check_accuracy() not found in oracle module")
            return None

        check_accuracy = module.check_accuracy
        arr = np.array(pred_labels, dtype=int)
        arr = np.where(arr < 0, 0, arr)
        if len(arr) != 10000:
            raise ValueError(f"Expected 10000 predictions, got {len(arr)}")

        acc, n_correct, n_total = check_accuracy(arr)
        print(f"      [oracle] {n_correct}/{n_total}  ->  {acc * 100:.2f}%")
        return float(acc)
    except Exception as error:
        print(f"      [oracle] Error: {error}")
        return None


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


def choose_label_terminal(img_idx):
    while True:
        raw = input(f"  Image {img_idx}: digit (0-9) -> ").strip()
        if raw.isdigit() and int(raw) <= 9:
            return int(raw)
        print("  !! Single digit 0-9.")


def choose_label_tk(img_idx, img_flat, title):
    try:
        dialog = tk.Tk()
    except tk.TclError:
        print("  [UI] Tkinter unavailable. Falling back to terminal input.")
        return choose_label_terminal(img_idx)

    dialog.title("Digit Annotation")
    dialog.resizable(False, False)

    selected = {"value": None}
    status_var = tk.StringVar(value="Enter digit 0-9, then press Enter")

    def submit_label(event=None):
        raw = entry.get().strip()
        if raw.isdigit() and 0 <= int(raw) <= 9:
            selected["value"] = int(raw)
            dialog.quit()
            dialog.destroy()
        else:
            status_var.set("Invalid label. Enter one digit in range 0-9.")

    def on_close():
        # Boundary/seed labels are required in this pipeline.
        pass

    dialog.protocol("WM_DELETE_WINDOW", on_close)

    tk.Label(
        dialog,
        text=title,
        font=("Arial", 10, "bold"),
        wraplength=520,
        justify="center",
    ).pack(padx=12, pady=(10, 6))

    arr = np.asarray(img_flat, dtype=np.uint8).reshape(28, 28)
    preview = Image.fromarray(arr, mode="L").resize((224, 224), Image.NEAREST)
    photo = ImageTk.PhotoImage(preview)

    image_label = tk.Label(dialog, image=photo, bd=1, relief="solid")
    image_label.image = photo
    image_label.pack(padx=10, pady=6)

    input_frame = tk.Frame(dialog)
    input_frame.pack(padx=10, pady=(6, 4))

    tk.Label(input_frame, text="Label (0-9):").pack(side="left")
    entry = tk.Entry(input_frame, width=8)
    entry.pack(side="left", padx=6)
    tk.Button(input_frame, text="Submit", command=submit_label).pack(side="left")

    entry.bind("<Return>", submit_label)
    tk.Label(dialog, textvariable=status_var, fg="gray").pack(pady=(0, 8))

    place_dialog_consistently(dialog)
    dialog.lift()
    dialog.attributes("-topmost", True)
    dialog.after(250, lambda: dialog.attributes("-topmost", False))
    dialog.focus_force()
    entry.focus_set()
    dialog.mainloop()

    if selected["value"] is None:
        print("  [UI] No submitted label. Falling back to terminal input.")
        return choose_label_terminal(img_idx)

    return selected["value"]


def load_label_cache(path=LABEL_CACHE_PATH):
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        items = payload.get("labels", [])
        db = {}
        for item in items:
            idx = item.get("index")
            label = item.get("label")
            if idx is None or label is None:
                continue
            db[int(idx)] = int(label)
        return db
    except Exception as error:
        print(f"[cache] Could not read {path}: {error}")
        return {}


def save_label_cache(label_db, path=LABEL_CACHE_PATH):
    rows = []
    for idx in sorted(label_db.keys()):
        rows.append(
            {
                "index": int(idx),
                "filename": str((Path(DATA_DIR) / f"{idx + 1}.bmp").resolve()),
                "label": int(label_db[idx]),
            }
        )

    payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "labels": rows,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def get_or_annotate_label(idx, image_flat, title, label_db):
    if int(idx) in label_db:
        return int(label_db[int(idx)]), False

    label = choose_label_tk(int(idx), image_flat, title)
    label_db[int(idx)] = int(label)
    return int(label), True


def collect_seed(images, label_db):
    print(f"\n[4/6] Seed sampling: {N_SEED} images (reuse cache first) ...")

    n_images = len(images)
    all_indices = np.arange(n_images, dtype=int)
    cached_indices = np.array(
        sorted(i for i in label_db.keys() if 0 <= int(i) < n_images),
        dtype=int,
    )

    if len(cached_indices) >= N_SEED:
        seed_idxs = np.random.choice(cached_indices, N_SEED, replace=False)
        expected_new = 0
    else:
        need_more = N_SEED - len(cached_indices)
        unlabeled_indices = np.array([i for i in all_indices if i not in label_db], dtype=int)
        new_seed_idxs = np.random.choice(unlabeled_indices, need_more, replace=False)
        seed_idxs = np.concatenate([cached_indices, new_seed_idxs])
        expected_new = int(need_more)

    np.random.shuffle(seed_idxs)

    print(
        f"      Cached available: {len(cached_indices)}  |  "
        f"Expected NEW prompts this run: {expected_new}"
    )
    print(
        f"      Spec time (new only): {expected_new}x10s = {expected_new * 10}s "
        f"({expected_new * 10 / 60:.0f} min)"
    )
    if expected_new == 0:
        print("      No new seed labeling required.\n")
    else:
        print("      Tkinter window opens only for NEW unlabeled seed images.\n")

    seed_labels = np.zeros(N_SEED, dtype=int)
    t0 = time.time()
    newly_annotated = 0
    reused = 0

    for i, idx in enumerate(seed_idxs):
        title = f"Seed {i + 1}/{N_SEED}  (idx={idx})\nEnter correct digit and press Enter"
        lbl, is_new = get_or_annotate_label(idx, images[idx], title, label_db)
        seed_labels[i] = lbl

        if is_new:
            newly_annotated += 1
            print(f"    -> Image {idx}: new label {lbl}")
        else:
            reused += 1
            print(f"    -> Image {idx}: reused cached label {lbl}")

    save_label_cache(label_db)

    elapsed = time.time() - t0
    print(f"\n      Done. Actual time: {elapsed:.0f}s")
    print(f"      Newly annotated: {newly_annotated} | Reused from cache: {reused}")
    print(f"      Cache saved: {LABEL_CACHE_PATH}")
    return seed_idxs.astype(int), seed_labels.astype(int), elapsed


def build_training_arrays(
    features,
    seed_idxs,
    seed_labels,
    aug_features,
    aug_labels,
    boundary_idxs=None,
    boundary_labels=None,
    pseudo_idxs=None,
    pseudo_labels=None,
):
    Xs, ys, ws = [], [], []

    Xs.append(features[seed_idxs])
    ys.append(seed_labels)
    ws.append(np.full(len(seed_idxs), WEIGHT_SEED, dtype=float))

    Xs.append(aug_features)
    ys.append(aug_labels)
    ws.append(np.full(len(aug_labels), WEIGHT_AUG, dtype=float))

    if boundary_idxs is not None and len(boundary_idxs) > 0:
        Xs.append(features[boundary_idxs])
        ys.append(boundary_labels)
        ws.append(np.full(len(boundary_idxs), WEIGHT_SEED, dtype=float))

    if pseudo_idxs is not None and len(pseudo_idxs) > 0:
        Xs.append(features[pseudo_idxs])
        ys.append(pseudo_labels)
        ws.append(np.full(len(pseudo_idxs), WEIGHT_PSEUDO, dtype=float))

    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def active_self_training_loop(images, features, aug_features, aug_labels, seed_idxs, seed_labels, svm, scaler, label_db):
    print(
        f"\n[5/6] Active refinement + self-training "
        f"(max {MAX_ITER} iters | boundary={N_BOUNDARY} | pseudo={N_PSEUDO_CLS}/class)\n"
    )

    in_train = set(seed_idxs.tolist())
    boundary_idxs_all = np.array([], dtype=int)
    boundary_labels_all = np.array([], dtype=int)
    pseudo_idxs_all = np.array([], dtype=int)
    pseudo_labels_all = np.array([], dtype=int)

    iteration_log = []
    total_boundary = 0
    total_pseudo = 0
    total_pseudo_rej = 0
    total_time = 0.0
    prev_acc = None
    flat_count = 0

    for it in range(1, MAX_ITER + 1):
        print(f"  -- Iteration {it} " + "-" * 42)
        preds, margin = predict_all(svm, scaler, features)
        acc = oracle(preds)

        if acc is not None and acc >= TARGET_ACC:
            print(f"  Target {TARGET_ACC * 100:.0f}% reached!")
            iteration_log.append({"iter": it, "acc": acc, "boundary": 0, "pseudo": 0, "rejected": 0, "time": 0})
            return (
                preds,
                boundary_idxs_all,
                boundary_labels_all,
                pseudo_idxs_all,
                pseudo_labels_all,
                iteration_log,
                total_boundary,
                total_pseudo,
                total_pseudo_rej,
                total_time,
            )

        candidates = np.array([i for i in range(10000) if i not in in_train])
        boundary_idxs = candidates[np.argsort(margin[candidates])[:N_BOUNDARY]]

        print(f"  Step 4: Labeling {len(boundary_idxs)} boundary images ...")
        t0 = time.time()
        b_labels = []
        new_this_iter = 0

        for rank, idx in enumerate(boundary_idxs, 1):
            title = (
                f"Iter {it} | Boundary #{rank}/{len(boundary_idxs)}  idx={idx}\n"
                f"SVM predicts: {preds[idx]}  | Enter correct digit and press Enter"
            )
            lbl, is_new = get_or_annotate_label(idx, images[idx], title, label_db)
            if is_new:
                new_this_iter += 1
            b_labels.append(lbl)
            in_train.add(int(idx))
            print(f"    -> Image {idx}: label {lbl}" + (" (new)" if is_new else " (cached)"))

        save_label_cache(label_db)

        b_labels = np.array(b_labels)
        boundary_idxs_all = np.concatenate([boundary_idxs_all, boundary_idxs])
        boundary_labels_all = np.concatenate([boundary_labels_all, b_labels])
        total_boundary += len(boundary_idxs)

        threshold_75 = np.percentile(margin, 75)
        print(f"\n  Step 5: Self-training  (75th pct threshold={threshold_75:.4f})")
        new_pseudo_idxs, new_pseudo_labels = [], []
        iter_rejected = 0

        for cls in range(10):
            cls_mask = (preds == cls) & np.array([i not in in_train for i in range(10000)])
            cls_idxs = np.where(cls_mask)[0]
            cls_margins = margin[cls_idxs]
            above = cls_idxs[cls_margins > threshold_75]
            iter_rejected += len(cls_idxs) - len(above)
            if len(above) == 0:
                continue

            top = above[np.argsort(-margin[above])[:N_PSEUDO_CLS]]
            new_pseudo_idxs.extend(top.tolist())
            new_pseudo_labels.extend([cls] * len(top))
            for idx in top:
                in_train.add(int(idx))

        new_pseudo_idxs = np.array(new_pseudo_idxs, dtype=int)
        new_pseudo_labels = np.array(new_pseudo_labels, dtype=int)
        pseudo_idxs_all = np.concatenate([pseudo_idxs_all, new_pseudo_idxs])
        pseudo_labels_all = np.concatenate([pseudo_labels_all, new_pseudo_labels])
        total_pseudo += len(new_pseudo_idxs)
        total_pseudo_rej += iter_rejected

        iter_time = time.time() - t0
        total_time += iter_time
        print(
            f"       Added {len(new_pseudo_idxs)} pseudo  |  {iter_rejected} rejected  "
            f"|  {len(in_train)} in training set"
        )
        print(f"       Boundary labels this iter: new={new_this_iter}, cached={len(boundary_idxs)-new_this_iter}")

        print("\n  Retraining SVM ...")
        X_tr, y_tr, w_tr = build_training_arrays(
            features,
            seed_idxs,
            seed_labels,
            aug_features,
            aug_labels,
            boundary_idxs_all,
            boundary_labels_all,
            pseudo_idxs_all,
            pseudo_labels_all,
        )
        svm, scaler = train_svm(X_tr, y_tr, w_tr)

        iteration_log.append(
            {
                "iter": it,
                "acc": acc,
                "boundary": len(boundary_idxs),
                "pseudo": len(new_pseudo_idxs),
                "rejected": iter_rejected,
                "time": iter_time,
            }
        )

        if acc is not None and prev_acc is not None:
            if abs(acc - prev_acc) < 0.0002:
                flat_count += 1
                if flat_count >= 3:
                    print("  Converged (3 flat iters). Stopping.")
                    break
            else:
                flat_count = 0
        prev_acc = acc

    preds, _ = predict_all(svm, scaler, features)
    final_acc = oracle(preds)
    if final_acc:
        print(f"\n  Final oracle accuracy: {final_acc * 100:.2f}%")

    return (
        preds,
        boundary_idxs_all,
        boundary_labels_all,
        pseudo_idxs_all,
        pseudo_labels_all,
        iteration_log,
        total_boundary,
        total_pseudo,
        total_pseudo_rej,
        total_time,
    )


def report(iteration_log, total_boundary, total_pseudo, total_pseudo_rej, pred_labels):
    print("\n" + "=" * 64)
    print("  PIPELINE 2 - FINAL REPORT")
    print("=" * 64)
    if FEATURE == "hog":
        print("  Input features    : HOG")
    else:
        print("  Input features    : Normalized raw pixels")
    print(f"  Seed size         : {N_SEED}")
    print("  Augmentation      : 6x per seed image")
    print(f"  SVM C / gamma     : {SVM_C} / {SVM_GAMMA}")
    print(f"  Iterations        : {len(iteration_log)}")

    seed_time = N_SEED * 10
    bound_time = total_boundary * 10
    total_manual = seed_time + bound_time
    print("\n  -- Manual Time --")
    print(f"  Seed      : {N_SEED} x 10s = {seed_time}s  ({seed_time / 60:.1f} min)")
    print(f"  Boundary  : {total_boundary} x 10s = {bound_time}s  ({bound_time / 60:.1f} min)")
    print(f"  TOTAL     : {total_manual}s  ({total_manual / 3600:.2f} hrs)")
    print("  Baseline  : 100 000s  (27.8 hrs)")
    print(f"  Saved     : {(1 - total_manual / 100000) * 100:.1f}%")

    print("\n  -- Self-Training --")
    print(f"  Pseudo-labels added   : {total_pseudo}")
    print(f"  Pseudo-labels rejected: {total_pseudo_rej}")

    print("\n  -- Iteration Log --")
    print(f"  {'Iter':>4}  {'Accuracy':>10}  {'Boundary':>9}  {'Pseudo':>7}  {'Rejected':>9}  {'Time(s)':>8}")
    for lg in iteration_log:
        acc_s = f"{lg['acc'] * 100:.2f}%" if lg["acc"] is not None else "N/A"
        print(
            f"  {lg['iter']:>4}  {acc_s:>10}  {lg['boundary']:>9}  "
            f"{lg['pseudo']:>7}  {lg['rejected']:>9}  {lg['time']:>8.1f}"
        )

    final_acc = oracle(pred_labels)
    if final_acc:
        print(f"\n  Final accuracy: {final_acc * 100:.2f}%")
    print("=" * 64 + "\n")


def main():
    print("Pipeline 2: Seed + Augmentation + Self-Training SVM\n")
    print(f"  Data: {DATA_DIR}")
    print(f"  Features: {FEATURE}")
    print(f"  Seed: {N_SEED}")
    print(f"  Boundary: {N_BOUNDARY}/iter  Pseudo: {N_PSEUDO_CLS}/class/iter")
    print(f"  C={SVM_C}  gamma={SVM_GAMMA}  MaxIter={MAX_ITER}")
    print(f"  Label cache: {LABEL_CACHE_PATH}\n")

    label_db = load_label_cache(LABEL_CACHE_PATH)
    print(f"[cache] Loaded {len(label_db)} cached human labels")

    images = load_images(DATA_DIR)
    features = extract_features(images, method=FEATURE)

    seed_idxs, seed_labels, _ = collect_seed(images, label_db)

    seed_images_raw = images[seed_idxs]
    aug_images_raw, aug_labels = build_augmented_set(seed_images_raw, seed_labels)
    aug_features = extract_features(aug_images_raw, method=FEATURE)

    print("\n[4/6] Training initial SVM ...")
    X_tr, y_tr, w_tr = build_training_arrays(features, seed_idxs, seed_labels, aug_features, aug_labels)
    svm, scaler = train_svm(X_tr, y_tr, w_tr)

    (
        preds,
        boundary_idxs,
        boundary_labels,
        pseudo_idxs,
        pseudo_labels,
        iteration_log,
        total_boundary,
        total_pseudo,
        total_pseudo_rej,
        _,
    ) = active_self_training_loop(
        images,
        features,
        aug_features,
        aug_labels,
        seed_idxs,
        seed_labels,
        svm,
        scaler,
        label_db,
    )

    report(iteration_log, total_boundary, total_pseudo, total_pseudo_rej, preds)

    np.savetxt("final_labels_p2.csv", preds.astype(int), fmt="%d")
    np.save("final_labels_p2.npy", preds.astype(int))
    print("[6/6] Saved -> final_labels_p2.csv  final_labels_p2.npy")

    with open(SAVE_PATH, "wb") as file:
        pickle.dump(
            {
                "pred_labels": preds,
                "seed_idxs": seed_idxs,
                "seed_labels": seed_labels,
                "iteration_log": iteration_log,
                "label_cache_path": str(LABEL_CACHE_PATH),
            },
            file,
        )
    print(f"      State saved -> {SAVE_PATH}")


if __name__ == "__main__":
    main()
