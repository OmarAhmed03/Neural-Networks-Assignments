import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_str):
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def load_candidates_json(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    if "candidates" not in payload or not isinstance(payload["candidates"], list):
        raise ValueError("Invalid candidates file: missing 'candidates' list")

    return payload


def save_candidates_json(json_path, payload):
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def normalize_label_input(raw, current_label):
    value = raw.strip().lower()

    if value == "":
        return current_label, False
    if value in {"s", "skip", "none", "n"}:
        return None, False
    if value in {"q", "quit", "exit"}:
        return current_label, True

    try:
        parsed = int(value)
    except ValueError:
        raise ValueError("Label must be an integer 0-9, blank, 's' to skip, or 'q' to quit")

    if parsed < 0 or parsed > 9:
        raise ValueError("Label must be in range 0-9")

    return parsed, False


def annotate_in_terminal(payload, json_path):
    candidates = payload["candidates"]

    # Optional preview with matplotlib if available.
    try:
        import matplotlib.pyplot as plt

        can_preview = True
    except Exception:
        can_preview = False

    print(f"Loaded {len(candidates)} candidates from {json_path}")
    print("Commands: 0-9 label, Enter keep current, s skip/unlabel, q save and quit")

    for i, candidate in enumerate(candidates):
        file_path = resolve_path(candidate["filename"])
        pred = candidate.get("pred_label")
        conf = candidate.get("confidence")
        current = candidate.get("human_label")

        print("-" * 80)
        print(f"[{i + 1}/{len(candidates)}] file={file_path}")
        print(f"pred={pred} confidence={conf:.6f} current_human_label={current}")

        fig = None
        if can_preview:
            image = Image.open(file_path).convert("L")
            fig, ax = plt.subplots(figsize=(2.8, 2.8))
            ax.imshow(image, cmap="gray")
            ax.set_title(f"#{i} pred={pred} conf={conf:.4f}")
            ax.axis("off")
            plt.show(block=False)
            plt.pause(0.001)

        while True:
            raw = input("Label> ")
            try:
                label, should_quit = normalize_label_input(raw, current)
            except ValueError as error:
                print(error)
                continue

            candidate["human_label"] = label
            if fig is not None:
                plt.close(fig)

            if should_quit:
                save_candidates_json(json_path, payload)
                print(f"Saved and exited: {json_path}")
                return
            break

    save_candidates_json(json_path, payload)
    print(f"Completed annotation and saved: {json_path}")


def annotate_in_tk(payload, json_path):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk

    candidates = payload["candidates"]

    class App:
        def __init__(self, root):
            self.root = root
            self.index = 0
            self.photo = None

            self.root.title("Boundary Candidate Annotator")
            self.root.geometry("750x560")

            self.header_var = tk.StringVar()
            self.meta_var = tk.StringVar()

            tk.Label(root, textvariable=self.header_var, font=("Arial", 13, "bold")).pack(pady=6)
            tk.Label(root, textvariable=self.meta_var, fg="gray").pack(pady=3)

            self.image_label = tk.Label(root)
            self.image_label.pack(pady=10)

            form = tk.Frame(root)
            form.pack(pady=8)

            tk.Label(form, text="Human label (0-9, blank = skip):").pack(side="left")
            self.entry = tk.Entry(form, width=8)
            self.entry.pack(side="left", padx=8)

            controls = tk.Frame(root)
            controls.pack(fill="x", padx=12, pady=10)

            tk.Button(controls, text="Previous", command=self.prev_item).pack(side="left")
            tk.Button(controls, text="Save Label", command=self.save_current).pack(side="left", padx=6)
            tk.Button(controls, text="Next", command=self.next_item).pack(side="left")
            tk.Button(controls, text="Save and Exit", command=self.save_and_exit).pack(side="right")

            self.render()

        def get_current(self):
            return candidates[self.index]

        def parse_entry_label(self):
            raw = self.entry.get().strip()
            if raw == "":
                return None
            try:
                label = int(raw)
            except ValueError:
                raise ValueError("Label must be an integer 0-9 or blank")

            if label < 0 or label > 9:
                raise ValueError("Label must be in range 0-9")

            return label

        def save_current(self):
            try:
                label = self.parse_entry_label()
            except ValueError as error:
                messagebox.showerror("Invalid Label", str(error))
                return False

            self.get_current()["human_label"] = label
            return True

        def render(self):
            item = self.get_current()
            file_path = resolve_path(item["filename"])

            self.header_var.set(f"Candidate {self.index + 1}/{len(candidates)}")
            self.meta_var.set(
                f"pred={item.get('pred_label')}  conf={item.get('confidence'):.6f}  file={file_path.name}"
            )

            image = Image.open(file_path).convert("L").resize((224, 224), Image.NEAREST)
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo)

            self.entry.delete(0, tk.END)
            current_label = item.get("human_label")
            if current_label is not None:
                self.entry.insert(0, str(current_label))

        def next_item(self):
            if not self.save_current():
                return
            if self.index < len(candidates) - 1:
                self.index += 1
                self.render()

        def prev_item(self):
            if not self.save_current():
                return
            if self.index > 0:
                self.index -= 1
                self.render()

        def save_and_exit(self):
            if not self.save_current():
                return
            save_candidates_json(json_path, payload)
            messagebox.showinfo("Saved", f"Annotations saved to {json_path}")
            self.root.destroy()

    root = tk.Tk()
    app = App(root)
    root.mainloop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate active-learning boundary candidates (terminal or tkinter)."
    )
    parser.add_argument(
        "--candidates-json",
        required=True,
        help="Path to candidate JSON file (e.g., outputs/active_learning_candidates_round_2.json)",
    )
    parser.add_argument(
        "--mode",
        choices=["tk", "terminal"],
        default="tk",
        help="Annotation mode: tkinter window (tk) or terminal prompts.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    json_path = resolve_path(args.candidates_json)
    payload = load_candidates_json(json_path)

    if args.mode == "terminal":
        annotate_in_terminal(payload, json_path)
    else:
        annotate_in_tk(payload, json_path)


if __name__ == "__main__":
    main()
