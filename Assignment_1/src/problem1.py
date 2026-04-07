import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
	ss_res = float(np.sum((y_true - y_pred) ** 2))
	ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
	return 1.0 - (ss_res / ss_tot)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
	residual = y_true - y_pred
	mse = float(np.mean(residual**2))
	mae = float(np.mean(np.abs(residual)))
	rmse = float(np.sqrt(mse))
	return {
		"r2": r2_score(y_true, y_pred),
		"mse": mse,
		"rmse": rmse,
		"mae": mae,
	}


def fit_poly_1d(x: np.ndarray, y: np.ndarray, degree: int) -> dict:
	coeffs = np.polyfit(x, y, degree)
	y_pred = np.polyval(coeffs, x)
	metrics = regression_metrics(y, y_pred)
	return {
		"name": {1: "Linear", 2: "Quadratic", 3: "Cubic"}[degree],
		"degree": degree,
		"params": degree + 1,
		"coeffs": coeffs,
		"y_pred": y_pred,
		"r2": metrics["r2"],
		"mse": metrics["mse"],
		"rmse": metrics["rmse"],
		"mae": metrics["mae"],
	}


def poly_predict_1d(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
	return np.polyval(coeffs, x)


def format_poly_equation(coeffs: np.ndarray, variable: str = "x") -> str:
	degree = len(coeffs) - 1
	terms = []
	for i, c in enumerate(coeffs):
		power = degree - i
		magnitude = abs(c)
		if power == 0:
			term = f"{magnitude:.4f}"
		elif power == 1:
			term = f"{magnitude:.4f}{variable}"
		else:
			term = f"{magnitude:.4f}{variable}^{power}"

		if not terms:
			terms.append(f"-{term}" if c < 0 else term)
		else:
			sign = "-" if c < 0 else "+"
			terms.append(f" {sign} {term}")
	return "y = " + "".join(terms)


def choose_parsimonious_model(models: list[dict], min_gain: float = 0.02) -> dict:
	best_r2 = max(model["r2"] for model in models)
	models_sorted = sorted(models, key=lambda m: m["params"])

	for model in models_sorted:
		if (best_r2 - model["r2"]) <= min_gain:
			return model

	return max(models, key=lambda m: m["r2"])


def fit_linear_2d(temp: np.ndarray, insul: np.ndarray, oil: np.ndarray) -> dict:
	x = np.column_stack([np.ones_like(temp), temp, insul])
	coeffs, *_ = np.linalg.lstsq(x, oil, rcond=None)
	y_pred = x @ coeffs
	metrics = regression_metrics(oil, y_pred)
	return {
		"name": "Linear",
		"params": 3,
		"coeffs": coeffs,
		"y_pred": y_pred,
		"r2": metrics["r2"],
		"mse": metrics["mse"],
		"rmse": metrics["rmse"],
		"mae": metrics["mae"],
	}


def fit_quadratic_2d(temp: np.ndarray, insul: np.ndarray, oil: np.ndarray) -> dict:
	x = np.column_stack(
		[
			np.ones_like(temp),
			temp,
			insul,
			temp**2,
			temp * insul,
			insul**2,
		]
	)
	coeffs, *_ = np.linalg.lstsq(x, oil, rcond=None)
	y_pred = x @ coeffs
	metrics = regression_metrics(oil, y_pred)
	return {
		"name": "Quadratic",
		"params": 6,
		"coeffs": coeffs,
		"y_pred": y_pred,
		"r2": metrics["r2"],
		"mse": metrics["mse"],
		"rmse": metrics["rmse"],
		"mae": metrics["mae"],
	}


def predict_linear_2d(coeffs: np.ndarray, temp: float, insul: float) -> float:
	x = np.array([1.0, temp, insul])
	return float(x @ coeffs)


def predict_quadratic_2d(coeffs: np.ndarray, temp: float, insul: float) -> float:
	x = np.array([1.0, temp, insul, temp**2, temp * insul, insul**2])
	return float(x @ coeffs)


def format_linear_2d(coeffs: np.ndarray) -> str:
	b0, b1, b2 = coeffs
	return f"Oil = {b0:.4f} + ({b1:.4f})Temp + ({b2:.4f})Ins"


def format_quadratic_2d(coeffs: np.ndarray) -> str:
	b0, b1, b2, b3, b4, b5 = coeffs
	return (
		"Oil = "
		f"{b0:.4f} + ({b1:.4f})Temp + ({b2:.4f})Ins "
		f"+ ({b3:.4f})Temp^2 + ({b4:.4f})Temp*Ins + ({b5:.4f})Ins^2"
	)


def print_q1_report(title: str, models: list[dict], chosen: dict) -> None:
	print(title)
	for model in models:
		equation = format_poly_equation(model["coeffs"], variable="x")
		print(
			f"  {model['name']}: R^2={model['r2']:.6f}, MSE={model['mse']:.2f}, "
			f"RMSE={model['rmse']:.2f}, MAE={model['mae']:.2f}, params={model['params']}\n"
			f"    {equation}"
		)
	print(
		f"  Selected model: {chosen['name']}"
		f" (R^2={chosen['r2']:.6f}, params={chosen['params']})"
	)
	print()


def print_q2_report(title: str, models: list[dict], chosen: dict) -> None:
	print(title)
	for model in models:
		if model["name"] == "Linear":
			equation = format_linear_2d(model["coeffs"])
		else:
			equation = format_quadratic_2d(model["coeffs"])

		print(
			f"  {model['name']}: R^2={model['r2']:.6f}, MSE={model['mse']:.2f}, "
			f"RMSE={model['rmse']:.2f}, MAE={model['mae']:.2f}, params={model['params']}\n"
			f"    {equation}"
		)
	print(
		f"  Selected model: {chosen['name']}"
		f" (R^2={chosen['r2']:.6f}, params={chosen['params']})"
	)
	print()


def make_q1_best_plots(
	output_dir: Path,
	x_raw: np.ndarray,
	y_raw: np.ndarray,
	raw_model: dict,
	x_clean: np.ndarray,
	y_clean: np.ndarray,
	clean_model: dict,
	removed_x: np.ndarray,
	removed_y: np.ndarray,
) -> None:
	x_dense = np.linspace(0.0, 9.0, 400)

	plt.figure(figsize=(9, 5))
	plt.scatter(x_raw, y_raw, color="#0A7F8F", label="Observed data")
	plt.plot(
		x_dense,
		poly_predict_1d(raw_model["coeffs"], x_dense),
		color="#D1495B",
		linewidth=2,
		label=f"{raw_model['name']} best fit",
	)
	plt.title("Q1 Raw Data: Scatterplot and Best-Fit Curve")
	plt.xlabel("x (years since 1987)")
	plt.ylabel("Insured persons (y)")
	plt.grid(alpha=0.25)
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "q1_best_fit_raw.png", dpi=160)
	plt.close()

	plt.figure(figsize=(9, 5))
	plt.scatter(x_clean, y_clean, color="#0A7F8F", label="Cleaned data")
	plt.scatter(
		removed_x,
		removed_y,
		color="#F79256",
		marker="x",
		s=90,
		label="Removed outlier",
	)
	plt.plot(
		x_dense,
		poly_predict_1d(clean_model["coeffs"], x_dense),
		color="#4D9078",
		linewidth=2,
		label=f"{clean_model['name']} best fit (cleaned)",
	)
	plt.title("Q1 Cleaned Data: Scatterplot and Best-Fit Curve")
	plt.xlabel("x (years since 1987)")
	plt.ylabel("Insured persons (y)")
	plt.grid(alpha=0.25)
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "q1_best_fit_cleaned.png", dpi=160)
	plt.close()


def make_q1_all_model_plots(
	output_dir: Path,
	x_raw: np.ndarray,
	y_raw: np.ndarray,
	raw_models: list[dict],
	x_clean: np.ndarray,
	y_clean: np.ndarray,
	clean_models: list[dict],
	removed_x: np.ndarray,
	removed_y: np.ndarray,
) -> None:
	x_dense = np.linspace(0.0, 9.0, 400)

	plt.figure(figsize=(9, 5))
	plt.scatter(x_raw, y_raw, color="#0A7F8F", label="Observed data")
	colors = {"Linear": "#D1495B", "Quadratic": "#4D9078", "Cubic": "#577590"}
	for model in raw_models:
		plt.plot(
			x_dense,
			poly_predict_1d(model["coeffs"], x_dense),
			linewidth=2,
			color=colors[model["name"]],
			label=f"{model['name']} (R^2={model['r2']:.3f})",
		)
	plt.title("Q1 Raw Data: All Fitted Models")
	plt.xlabel("x (years since 1987)")
	plt.ylabel("Insured persons (y)")
	plt.grid(alpha=0.25)
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "q1_all_models_raw.png", dpi=160)
	plt.close()

	plt.figure(figsize=(9, 5))
	plt.scatter(x_clean, y_clean, color="#0A7F8F", label="Cleaned data")
	plt.scatter(
		removed_x,
		removed_y,
		color="#F79256",
		marker="x",
		s=90,
		label="Removed outlier",
	)
	for model in clean_models:
		plt.plot(
			x_dense,
			poly_predict_1d(model["coeffs"], x_dense),
			linewidth=2,
			color=colors[model["name"]],
			label=f"{model['name']} (R^2={model['r2']:.3f})",
		)
	plt.title("Q1 Cleaned Data: All Fitted Models")
	plt.xlabel("x (years since 1987)")
	plt.ylabel("Insured persons (y)")
	plt.grid(alpha=0.25)
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "q1_all_models_cleaned.png", dpi=160)
	plt.close()


def predict_model_2d_on_grid(model: dict, temp_grid: np.ndarray, ins_grid: np.ndarray) -> np.ndarray:
	t, i = np.meshgrid(temp_grid, ins_grid)
	b = model["coeffs"]
	if model["name"] == "Linear":
		z = b[0] + b[1] * t + b[2] * i
	else:
		z = b[0] + b[1] * t + b[2] * i + b[3] * t**2 + b[4] * t * i + b[5] * i**2
	return t, i, z


def make_q2_surface_plot(
	output_path: Path,
	temp: np.ndarray,
	ins: np.ndarray,
	oil: np.ndarray,
	model: dict,
	title: str,
) -> None:
	temp_grid = np.linspace(float(np.min(temp)) - 2.0, float(np.max(temp)) + 2.0, 60)
	ins_grid = np.linspace(float(np.min(ins)) - 1.0, float(np.max(ins)) + 1.0, 60)
	t, i, z = predict_model_2d_on_grid(model, temp_grid, ins_grid)

	fig = plt.figure(figsize=(9, 6))
	ax = fig.add_subplot(111, projection="3d")
	ax.scatter(temp, ins, oil, color="#D1495B", s=45, label="Observed")
	ax.plot_surface(t, i, z, cmap="viridis", alpha=0.6, edgecolor="none")
	ax.set_xlabel("Temp (F)")
	ax.set_ylabel("Insulation (in)")
	ax.set_zlabel("Oil")
	ax.set_title(title)
	ax.legend(loc="upper right")
	plt.tight_layout()
	plt.savefig(output_path, dpi=160)
	plt.close()


def model_equation(model: dict, q_id: str) -> str:
	if q_id == "q1":
		return format_poly_equation(model["coeffs"], variable="x")
	if model["name"] == "Linear":
		return format_linear_2d(model["coeffs"])
	return format_quadratic_2d(model["coeffs"])


def save_metrics_json(output_dir: Path, payload: dict) -> Path:
	path = output_dir / "problem1_metrics.json"
	with path.open("w", encoding="utf-8") as f:
		json.dump(payload, f, indent=2)
	return path


def save_q1_predictions_csv(
	output_dir: Path,
	file_name: str,
	years: np.ndarray,
	x: np.ndarray,
	y: np.ndarray,
	models: list[dict],
) -> Path:
	path = output_dir / file_name
	field_names = ["year", "x", "y_actual"]
	for model in models:
		name = model["name"].lower()
		field_names.append(f"y_pred_{name}")
		field_names.append(f"residual_{name}")

	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=field_names)
		writer.writeheader()
		for idx in range(len(y)):
			row = {
				"year": int(years[idx]),
				"x": float(x[idx]),
				"y_actual": float(y[idx]),
			}
			for model in models:
				name = model["name"].lower()
				y_pred = float(model["y_pred"][idx])
				row[f"y_pred_{name}"] = y_pred
				row[f"residual_{name}"] = float(y[idx] - y_pred)
			writer.writerow(row)
	return path


def save_q2_predictions_csv(
	output_dir: Path,
	file_name: str,
	temp: np.ndarray,
	ins: np.ndarray,
	oil: np.ndarray,
	models: list[dict],
) -> Path:
	path = output_dir / file_name
	field_names = ["temp_f", "insulation_in", "oil_actual"]
	for model in models:
		name = model["name"].lower()
		field_names.append(f"oil_pred_{name}")
		field_names.append(f"residual_{name}")

	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=field_names)
		writer.writeheader()
		for idx in range(len(oil)):
			row = {
				"temp_f": float(temp[idx]),
				"insulation_in": float(ins[idx]),
				"oil_actual": float(oil[idx]),
			}
			for model in models:
				name = model["name"].lower()
				oil_pred = float(model["y_pred"][idx])
				row[f"oil_pred_{name}"] = oil_pred
				row[f"residual_{name}"] = float(oil[idx] - oil_pred)
			writer.writerow(row)
	return path


def main() -> None:
	base_dir = Path(__file__).resolve().parents[1]
	output_dir = base_dir / "outputs"
	output_dir.mkdir(parents=True, exist_ok=True)

	print("=" * 78)
	print("Question 1: Insured Persons (1987-1996)")
	print("=" * 78)

	years = np.arange(1987, 1997)
	x = years - 1987
	y = np.array([12400, 10900, 10000, 1050, 9500, 8900, 8000, 7800, 7600, 7200])

	q1_raw_models = [fit_poly_1d(x, y, 1), fit_poly_1d(x, y, 2), fit_poly_1d(x, y, 3)]
	q1_raw_best = choose_parsimonious_model(q1_raw_models, min_gain=0.02)
	print_q1_report("(a) Raw-data model comparison", q1_raw_models, q1_raw_best)

	# Outlier chosen from domain review: year 1990 has y=1050, far below trend and likely noisy/error.
	outlier_idx_q1 = 3
	mask_q1 = np.ones_like(x, dtype=bool)
	mask_q1[outlier_idx_q1] = False

	x_clean = x[mask_q1]
	y_clean = y[mask_q1]
	removed_x = x[~mask_q1]
	removed_y = y[~mask_q1]

	q1_clean_models = [
		fit_poly_1d(x_clean, y_clean, 1),
		fit_poly_1d(x_clean, y_clean, 2),
		fit_poly_1d(x_clean, y_clean, 3),
	]
	q1_clean_best = choose_parsimonious_model(q1_clean_models, min_gain=0.02)
	print_q1_report("(b) Cleaned-data model comparison", q1_clean_models, q1_clean_best)

	make_q1_best_plots(
		output_dir,
		x,
		y,
		q1_raw_best,
		x_clean,
		y_clean,
		q1_clean_best,
		removed_x,
		removed_y,
	)
	make_q1_all_model_plots(
		output_dir,
		x,
		y,
		q1_raw_models,
		x_clean,
		y_clean,
		q1_clean_models,
		removed_x,
		removed_y,
	)
	print("(c) Saved scatterplot + best-fit curves:")
	print(f"  - {output_dir / 'q1_best_fit_raw.png'}")
	print(f"  - {output_dir / 'q1_best_fit_cleaned.png'}")
	print(f"  - {output_dir / 'q1_all_models_raw.png'}")
	print(f"  - {output_dir / 'q1_all_models_cleaned.png'}")
	print()

	x_1997 = np.array([10.0])
	y_1997_pred = float(poly_predict_1d(q1_clean_best["coeffs"], x_1997)[0])
	print(
		"(d) Prediction using best cleaned model for year 1997 (x=10):\n"
		f"  Predicted insured persons = {y_1997_pred:.2f}"
	)
	print()

	print("=" * 78)
	print("Question 2: Heating Oil vs Temperature and Insulation")
	print("=" * 78)

	oil = np.array([270, 362, 162, 45, 91, 233, 372, 305, 234, 122, 25, 210, 450, 325, 52])
	temp = np.array([40, 27, 40, 73, 65, 65, 10, 9, 24, 65, 66, 41, 22, 40, 60])
	ins = np.array([4, 4, 10, 6, 7, 40, 6, 10, 10, 4, 10, 6, 4, 4, 10])

	q2_raw_models = [fit_linear_2d(temp, ins, oil), fit_quadratic_2d(temp, ins, oil)]
	q2_raw_best = choose_parsimonious_model(q2_raw_models, min_gain=0.02)
	print_q2_report("(a) Raw-data model comparison", q2_raw_models, q2_raw_best)

	# Outlier by range review: insulation=40 is far outside the remaining values (4 to 10).
	outlier_idx_q2 = 5
	mask_q2 = np.ones_like(oil, dtype=bool)
	mask_q2[outlier_idx_q2] = False

	oil_clean = oil[mask_q2]
	temp_clean = temp[mask_q2]
	ins_clean = ins[mask_q2]

	q2_clean_models = [
		fit_linear_2d(temp_clean, ins_clean, oil_clean),
		fit_quadratic_2d(temp_clean, ins_clean, oil_clean),
	]
	q2_clean_best = choose_parsimonious_model(q2_clean_models, min_gain=0.02)
	print_q2_report("(b) Cleaned-data model comparison", q2_clean_models, q2_clean_best)

	make_q2_surface_plot(
		output_dir / "q2_raw_linear_surface.png",
		temp,
		ins,
		oil,
		q2_raw_models[0],
		"Q2 Raw Data: Linear Regression Surface",
	)
	make_q2_surface_plot(
		output_dir / "q2_raw_quadratic_surface.png",
		temp,
		ins,
		oil,
		q2_raw_models[1],
		"Q2 Raw Data: Quadratic Regression Surface",
	)
	make_q2_surface_plot(
		output_dir / "q2_cleaned_linear_surface.png",
		temp_clean,
		ins_clean,
		oil_clean,
		q2_clean_models[0],
		"Q2 Cleaned Data: Linear Regression Surface",
	)
	make_q2_surface_plot(
		output_dir / "q2_cleaned_quadratic_surface.png",
		temp_clean,
		ins_clean,
		oil_clean,
		q2_clean_models[1],
		"Q2 Cleaned Data: Quadratic Regression Surface",
	)
	print("Saved Q2 model-surface plots:")
	print(f"  - {output_dir / 'q2_raw_linear_surface.png'}")
	print(f"  - {output_dir / 'q2_raw_quadratic_surface.png'}")
	print(f"  - {output_dir / 'q2_cleaned_linear_surface.png'}")
	print(f"  - {output_dir / 'q2_cleaned_quadratic_surface.png'}")
	print()

	t_query, ins_query = 15.0, 5.0
	if q2_clean_best["name"] == "Linear":
		oil_pred = predict_linear_2d(q2_clean_best["coeffs"], t_query, ins_query)
	else:
		oil_pred = predict_quadratic_2d(q2_clean_best["coeffs"], t_query, ins_query)

	print(
		"(c) Prediction using best cleaned model for Temp=15 F and Insulation=5 in:\n"
		f"  Predicted oil needed = {oil_pred:.2f}"
	)

	years_clean = years[mask_q1]
	q1_raw_table_path = save_q1_predictions_csv(
		output_dir,
		"q1_raw_predictions.csv",
		years,
		x,
		y,
		q1_raw_models,
	)
	q1_clean_table_path = save_q1_predictions_csv(
		output_dir,
		"q1_cleaned_predictions.csv",
		years_clean,
		x_clean,
		y_clean,
		q1_clean_models,
	)
	q2_raw_table_path = save_q2_predictions_csv(
		output_dir,
		"q2_raw_predictions.csv",
		temp,
		ins,
		oil,
		q2_raw_models,
	)
	q2_clean_table_path = save_q2_predictions_csv(
		output_dir,
		"q2_cleaned_predictions.csv",
		temp_clean,
		ins_clean,
		oil_clean,
		q2_clean_models,
	)

	metrics_payload = {
		"q1": {
			"raw": {
				"models": [
					{
						"name": m["name"],
						"params": m["params"],
						"r2": m["r2"],
						"mse": m["mse"],
						"rmse": m["rmse"],
						"mae": m["mae"],
						"coeffs": [float(c) for c in m["coeffs"]],
						"equation": model_equation(m, "q1"),
					}
					for m in q1_raw_models
				],
				"selected": q1_raw_best["name"],
			},
			"cleaned": {
				"removed_outlier": {
					"year": int(years[outlier_idx_q1]),
					"x": float(x[outlier_idx_q1]),
					"y": float(y[outlier_idx_q1]),
				},
				"models": [
					{
						"name": m["name"],
						"params": m["params"],
						"r2": m["r2"],
						"mse": m["mse"],
						"rmse": m["rmse"],
						"mae": m["mae"],
						"coeffs": [float(c) for c in m["coeffs"]],
						"equation": model_equation(m, "q1"),
					}
					for m in q1_clean_models
				],
				"selected": q1_clean_best["name"],
				"prediction_1997": y_1997_pred,
			},
		},
		"q2": {
			"raw": {
				"models": [
					{
						"name": m["name"],
						"params": m["params"],
						"r2": m["r2"],
						"mse": m["mse"],
						"rmse": m["rmse"],
						"mae": m["mae"],
						"coeffs": [float(c) for c in m["coeffs"]],
						"equation": model_equation(m, "q2"),
					}
					for m in q2_raw_models
				],
				"selected": q2_raw_best["name"],
			},
			"cleaned": {
				"removed_outlier": {
					"oil": float(oil[outlier_idx_q2]),
					"temp_f": float(temp[outlier_idx_q2]),
					"insulation_in": float(ins[outlier_idx_q2]),
				},
				"models": [
					{
						"name": m["name"],
						"params": m["params"],
						"r2": m["r2"],
						"mse": m["mse"],
						"rmse": m["rmse"],
						"mae": m["mae"],
						"coeffs": [float(c) for c in m["coeffs"]],
						"equation": model_equation(m, "q2"),
					}
					for m in q2_clean_models
				],
				"selected": q2_clean_best["name"],
				"prediction_temp15_ins5": oil_pred,
			},
		},
	}

	metrics_path = save_metrics_json(output_dir, metrics_payload)
	print()
	print("Saved metrics and per-point prediction tables:")
	print(f"  - {metrics_path}")
	print(f"  - {q1_raw_table_path}")
	print(f"  - {q1_clean_table_path}")
	print(f"  - {q2_raw_table_path}")
	print(f"  - {q2_clean_table_path}")


if __name__ == "__main__":
	main()
