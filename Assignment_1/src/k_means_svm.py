import json
import pickle
import numpy
from pathlib import Path
from PIL import Image
from skimage.feature import hog
from sklearn.cluster import KMeans
from sklearn.datasets import load_files
from sklearn.metrics import accuracy_score
from sklearn.multiclass import OneVsOneClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils import Bunch


DATASET_PATH = "Assignment_1/data/Indian_Digits_Train"
LABELS_JSON_PATH = "Assignment_1/outputs/cluster_labels.json"
SVM_MODEL_PATH = "Assignment_1/models/svm_rbf_ovo.pkl"


def load_indian_digits_train(data_path=DATASET_PATH):
	dataset = load_files(data_path, load_content=False)

	# load_files expects class subfolders; fallback for flat directories of images.
	if len(dataset.filenames) == 0:
		image_files = sorted(str(p) for p in Path(data_path).glob("*.bmp"))
		return Bunch(
			data=None,
			filenames=numpy.array(image_files),
			target=numpy.zeros(len(image_files), dtype=int),
			target_names=numpy.array(["Indian_Digits_Train"]),
		)

	return dataset


def load_grayscale_images(file_paths, image_size=(28, 28)):
	images = []
	for file_path in file_paths:
		with Image.open(file_path).convert("L") as image:
			resized = image.resize(image_size)
			images.append(numpy.asarray(resized, dtype=numpy.float32) / 255.0)

	if len(images) == 0:
		return numpy.empty((0, image_size[0], image_size[1]), dtype=numpy.float32)

	return numpy.stack(images)


def flatten_images(images):
	return images.reshape(images.shape[0], -1)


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
		return numpy.empty((0, 0), dtype=numpy.float32)

	return numpy.asarray(hog_features, dtype=numpy.float32)


def run_kmeans(features, n_clusters=40, random_state=42):
	if features.shape[0] == 0:
		return None, numpy.array([], dtype=int)

	model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
	labels = model.fit_predict(features)
	return model, labels


def load_cluster_labeled_samples(json_path=LABELS_JSON_PATH):
	with open(json_path, "r", encoding="utf-8") as file:
		payload = json.load(file)

	assignments = payload.get("assignments", [])
	file_paths = []
	labels = []
	for item in assignments:
		if "filename" not in item or "label" not in item:
			continue
		file_paths.append(item["filename"])
		labels.append(int(item["label"]))

	return numpy.array(file_paths), numpy.array(labels, dtype=int)


def train_rbf_ovo_svm(features, labels, c_value=10.0, gamma="scale"):
	classifier = Pipeline(
		[
			("scaler", StandardScaler()),
			(
				"ovo_svm",
				OneVsOneClassifier(
					SVC(kernel="rbf", C=c_value, gamma=gamma),
				),
			),
		]
	)
	classifier.fit(features, labels)
	return classifier


dataset = load_indian_digits_train()
file_paths = numpy.array(dataset.filenames)
images = load_grayscale_images(file_paths)
flattened_images = flatten_images(images)
hog_features = extract_hog_features(images)
kmeans_model, cluster_labels = run_kmeans(hog_features, n_clusters=40)
svm_file_paths, svm_labels = load_cluster_labeled_samples(LABELS_JSON_PATH)

if len(svm_file_paths) > 0:
	svm_images = load_grayscale_images(svm_file_paths)
	svm_features = extract_hog_features(svm_images)
	svm_model = train_rbf_ovo_svm(svm_features, svm_labels)
	svm_predictions = svm_model.predict(svm_features)
	svm_training_accuracy = accuracy_score(svm_labels, svm_predictions)

	Path(SVM_MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
	with open(SVM_MODEL_PATH, "wb") as file:
		pickle.dump(svm_model, file)

print(f"Loaded {len(file_paths)} files")
print(f"Image tensor shape: {images.shape}")
print(f"Flattened shape: {flattened_images.shape}")
print(f"HOG feature shape: {hog_features.shape}")

if kmeans_model is not None:
	cluster_counts = numpy.bincount(cluster_labels, minlength=10)
	print(f"KMeans inertia: {kmeans_model.inertia_:.4f}")
	print(f"Cluster labels shape: {cluster_labels.shape}")
	print(f"Cluster counts: {cluster_counts}")

if len(svm_file_paths) > 0:
	print(f"SVM training samples: {len(svm_file_paths)}")
	print(f"SVM training labels shape: {svm_labels.shape}")
	print(f"SVM training accuracy: {svm_training_accuracy:.4f}")
	print(f"Saved SVM model to: {SVM_MODEL_PATH}")


