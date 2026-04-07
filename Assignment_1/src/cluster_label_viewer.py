import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageTk
from skimage.feature import hog
from sklearn.cluster import KMeans
from sklearn.datasets import load_files
from sklearn.utils import Bunch


DATASET_PATH = "Assignment_1/data/Indian_Digits_Train"
OUTPUT_JSON = "Assignment_1/outputs/cluster_labels.json"
N_CLUSTERS = 40
SAMPLES_PER_CLUSTER = 12
IMAGE_SIZE = (28, 28)
PREVIEW_SCALE = 3


def load_indian_digits_train(data_path=DATASET_PATH):
    dataset = load_files(data_path, load_content=False)

    # load_files expects class subfolders; fallback for flat directories.
    if len(dataset.filenames) == 0:
        image_files = sorted(str(p) for p in Path(data_path).glob("*.bmp"))
        return Bunch(
            data=None,
            filenames=np.array(image_files),
            target=np.zeros(len(image_files), dtype=int),
            target_names=np.array(["Indian_Digits_Train"]),
        )

    return dataset


def load_grayscale_images(file_paths, image_size=IMAGE_SIZE):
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


def run_kmeans(features, n_clusters=N_CLUSTERS, random_state=42):
    if features.shape[0] == 0:
        return None, np.array([], dtype=int)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(features)
    return model, labels


def cluster_sample_indices(cluster_labels, n_clusters=N_CLUSTERS, max_samples=SAMPLES_PER_CLUSTER):
    by_cluster = []
    for cluster_id in range(n_clusters):
        indices = np.where(cluster_labels == cluster_id)[0]
        by_cluster.append(indices[:max_samples])
    return by_cluster


class ClusterLabelApp:
    def __init__(
        self,
        root,
        file_paths,
        images,
        cluster_labels,
        cluster_samples,
        output_json=OUTPUT_JSON,
        n_clusters=N_CLUSTERS,
    ):
        self.root = root
        self.file_paths = file_paths
        self.images = images
        self.cluster_labels = cluster_labels
        self.cluster_samples = cluster_samples
        self.output_json = Path(output_json)
        self.n_clusters = n_clusters

        self.current_cluster = 0
        self.cluster_to_label = self._load_existing_labels()
        self.photo_refs = []

        self._build_ui()
        self._render_cluster()

    def _build_ui(self):
        self.root.title("KMeans Cluster Manual Labeler")
        self.root.geometry("900x700")

        self.header_var = tk.StringVar()
        header = tk.Label(self.root, textvariable=self.header_var, font=("Arial", 14, "bold"))
        header.pack(pady=8)

        self.grid_frame = tk.Frame(self.root)
        self.grid_frame.pack(fill="both", expand=True, padx=10, pady=10)

        controls = tk.Frame(self.root)
        controls.pack(fill="x", padx=10, pady=8)

        tk.Label(controls, text="Label number for this cluster:").pack(side="left")
        self.label_entry = tk.Entry(controls, width=20)
        self.label_entry.pack(side="left", padx=8)

        self.status_var = tk.StringVar()
        tk.Label(controls, textvariable=self.status_var, fg="gray").pack(side="left", padx=8)

        nav = tk.Frame(self.root)
        nav.pack(fill="x", padx=10, pady=8)

        tk.Button(nav, text="Previous", command=self.prev_cluster).pack(side="left")
        tk.Button(nav, text="Save Label", command=self.save_current_label).pack(side="left", padx=6)
        tk.Button(nav, text="Next", command=self.next_cluster).pack(side="left")
        tk.Button(nav, text="Save JSON", command=self.save_json).pack(side="right")

    def _render_cluster(self):
        for widget in self.grid_frame.winfo_children():
            widget.destroy()

        cluster_id = self.current_cluster
        indices = self.cluster_samples[cluster_id]
        saved = self.cluster_to_label.get(str(cluster_id), "")

        self.header_var.set(
            f"Cluster {cluster_id + 1}/{self.n_clusters} | Samples: {len(indices)}"
        )
        self.status_var.set(
            f"Saved labels: {len(self.cluster_to_label)}/{self.n_clusters}"
        )

        self.label_entry.delete(0, tk.END)
        self.label_entry.insert(0, saved)

        self.photo_refs = []
        cols = 4
        for i, idx in enumerate(indices):
            img = (self.images[idx] * 255.0).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(img, mode="L").resize(
                (IMAGE_SIZE[0] * PREVIEW_SCALE, IMAGE_SIZE[1] * PREVIEW_SCALE),
                Image.NEAREST,
            )
            photo = ImageTk.PhotoImage(pil)
            self.photo_refs.append(photo)

            cell = tk.Frame(self.grid_frame, bd=1, relief="solid")
            cell.grid(row=i // cols, column=i % cols, padx=6, pady=6)

            tk.Label(cell, image=photo).pack()
            tk.Label(cell, text=f"idx={idx}").pack()

    def _save_label_to_memory(self):
        value = self.label_entry.get().strip()
        key = str(self.current_cluster)

        if value:
            try:
                int(value)
            except ValueError:
                messagebox.showerror("Invalid Label", "Label must be a number (e.g. 0-9).")
                return False
            self.cluster_to_label[key] = value
        elif key in self.cluster_to_label:
            del self.cluster_to_label[key]

        return True

    def _load_existing_labels(self):
        if not self.output_json.exists():
            return {}

        try:
            with self.output_json.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if "labeled_clusters" in data and isinstance(data["labeled_clusters"], dict):
                    return {str(k): str(v) for k, v in data["labeled_clusters"].items()}
                if "cluster_labels" in data and isinstance(data["cluster_labels"], dict):
                    return {str(k): str(v) for k, v in data["cluster_labels"].items()}
        except Exception:
            return {}

        return {}

    def save_current_label(self):
        if not self._save_label_to_memory():
            return
        self.status_var.set(
            f"Saved labels: {len(self.cluster_to_label)}/{self.n_clusters}"
        )

    def next_cluster(self):
        if not self._save_label_to_memory():
            return
        if self.current_cluster < self.n_clusters - 1:
            self.current_cluster += 1
            self._render_cluster()

    def prev_cluster(self):
        if not self._save_label_to_memory():
            return
        if self.current_cluster > 0:
            self.current_cluster -= 1
            self._render_cluster()

    def save_json(self):
        if not self._save_label_to_memory():
            return

        cluster_label_numbers = {}
        for cluster_id_str, label_value in self.cluster_to_label.items():
            cluster_label_numbers[int(cluster_id_str)] = int(label_value)

        assignments = []
        for cluster_id, sample_indices in enumerate(self.cluster_samples):
            if cluster_id not in cluster_label_numbers:
                continue
            for idx in sample_indices:
                assignments.append(
                    {
                        "filename": str(self.file_paths[idx]),
                        "label": cluster_label_numbers[cluster_id],
                    }
                )

        self.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_path": DATASET_PATH,
            "n_clusters": self.n_clusters,
            "labeled_clusters": {str(k): v for k, v in sorted(cluster_label_numbers.items())},
            "assignments": assignments,
        }
        with self.output_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        total_samples = sum(len(indices) for indices in self.cluster_samples)
        unlabeled_count = total_samples - len(assignments)
        messagebox.showinfo(
            "Saved",
            (
                f"Saved {len(assignments)} filename/label pairs from displayed samples to {self.output_json}. "
                f"Unlabeled displayed samples skipped: {unlabeled_count}"
            ),
        )


def main():
    dataset = load_indian_digits_train()
    file_paths = np.array(dataset.filenames)
    images = load_grayscale_images(file_paths)
    hog_features = extract_hog_features(images)
    _, cluster_labels = run_kmeans(hog_features, n_clusters=N_CLUSTERS)

    if len(cluster_labels) == 0:
        raise RuntimeError("No data found. Check dataset path and file contents.")

    cluster_samples = cluster_sample_indices(cluster_labels, n_clusters=N_CLUSTERS)

    root = tk.Tk()
    app = ClusterLabelApp(
        root,
        file_paths=file_paths,
        images=images,
        cluster_labels=cluster_labels,
        cluster_samples=cluster_samples,
        output_json=OUTPUT_JSON,
        n_clusters=N_CLUSTERS,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
