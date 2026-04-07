from google import genai
from google.genai import types
from pathlib import Path
import os
import io
import json
import random
import time
import base64
import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR.parent / ".env"
DATA_DIR = SCRIPT_DIR.parent / "data" / "Indian_Digits_Train"
LABELS_PATH = SCRIPT_DIR.parent / "outputs" / "pipeline2_human_labels.json"
OUTPUT_PATH = SCRIPT_DIR.parent / "outputs" / "prob3_pipe3_results.json"

PROMPT = """
You are an expert classifier for handwritten Arabic-Indic digits.

Classify the provided 28×28 grayscale image (upscaled for clarity) into exactly one of the following 10 classes:
0, 1, 2, 3, 4, 5, 6, 7, 8, 9

The input image contains a handwritten Arabic-Indic digit (٠, ١, ٢, ٣, ٤, ٥, ٦, ٧, ٨, ٩).

You will first be shown a few labeled examples (image + label). Use these examples as the primary reference for how each digit is written.

Do not rely on assumed or canonical shape descriptions. Handwriting styles may vary significantly.

Focus on visual similarity between the target image and the provided examples.

Return ONLY the predicted Western digit (e.g., "5").
Do not include any explanation or additional text.
"""

N_EVAL_SAMPLES = 500
UPSCALE_SIZE = (224, 224)
RANDOM_SEED = 42
FEW_SHOT_PER_CLASS = 1
IMAGE_TOKEN_COST = 258
PROMPT_TOKEN_PADDING = 160
THROTTLE_SAFETY_FACTOR = 1.10
RETRY_MAX_ATTEMPTS = 5
RETRY_BACKOFF_BASE_SEC = 2.0
RETRY_BACKOFF_MAX_SEC = 30.0
LOG_EVERY = 10

GEMINI_MODELS = []

MISTRAL_MODELS = []

QWEN_MODELS = [
    "qwen3.6-plus",
]

# Keep default on the cheaper model for a small budget.
VERCEL_MODELS = [
    "openai/gpt-5.4-nano",
    "xai/grok-4-fast-non-reasoning",
]

# Optional expensive model (enable manually if needed).
VERCEL_OPTIONAL_MODELS = [
    "anthropic/claude-haiku-4.5",
]

QWEN_BASE_URL_CANDIDATES = [
    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
]

VERCEL_BASE_URL = "https://ai-gateway.vercel.sh/v1"

VERCEL_PRICING_PER_M_TOKENS = {
    "anthropic/claude-haiku-4.5": {"input": 1.00, "output": 5.00},
    "openai/gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "xai/grok-4-fast-non-reasoning": {"input": 0.20, "output": 0.50},
}

VERCEL_BUDGET_USD = 5.0
RUN_MODELS_IN_PARALLEL = True
MAX_MODEL_WORKERS = 2

MODEL_RATE_LIMITS = {
    "gemini-3.1-flash-lite-preview": {"rpm": 15, "tpm": 250_000},
    "gemini-3.1-flash-live-preview": {"rpm": None, "tpm": 65_000},
    # Account limit: 1 request/second. Model TPM from limits page.
    "mistral-large-2512": {"rpm": 60, "tpm": 50_000},
    # Optional fallback if you switch models later.
    "mistral-small-2506": {"rpm": 60, "tpm": 50_000},
    # Conservative default (adjust if your Alibaba limits differ).
    "qwen3.6-plus": {"rpm": 60, "tpm": 50_000},
    # Gateway-level conservative default.
    "openai/gpt-5.4-nano": {"rpm": 60, "tpm": 120_000},
    "anthropic/claude-haiku-4.5": {"rpm": 60, "tpm": 120_000},
    "xai/grok-4-fast-non-reasoning": {"rpm": 60, "tpm": 120_000},
}

MODEL_MAX_IMAGES = {
    # Mistral Vision hard cap: total images (few-shot + target) <= 8.
    "mistral-large-2512": 8,
    "mistral-small-2506": 8,
}


def _load_mistral_class():
    candidates = [
        ("mistralai", "Mistral"),
        ("mistralai.client", "Mistral"),
    ]

    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
        except Exception:
            continue

    return None


def _load_openai_class():
    candidates = [
        ("openai", "OpenAI"),
    ]

    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
        except Exception:
            continue

    return None


def _upscaled_jpeg_bytes(image_path):
    image_path = Path(image_path)
    image = Image.open(image_path).convert("L").resize(UPSCALE_SIZE, Image.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _image_part_from_path(image_path):
    image_bytes = _upscaled_jpeg_bytes(image_path)

    return types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")


def _image_data_url_from_path(image_path):
    image_bytes = _upscaled_jpeg_bytes(image_path)
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _load_api_key(key_name, env_path=ENV_PATH):
    key = os.getenv(key_name)
    if key:
        return key.strip().strip('"').strip("'")

    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip().removeprefix("export ").strip()
            if name == key_name:
                key = value.strip().strip('"').strip("'")
                if key:
                    os.environ[key_name] = key
                    return key

    raise RuntimeError(
        f"{key_name} not found. Set env var or add it to {env_path}."
    )


def _load_qwen_api_key(env_path=ENV_PATH):
    # Preferred per user request.
    try:
        return _load_api_key("ALIBABA_API_KEY", env_path)
    except Exception:
        # Optional compatibility fallback.
        return _load_api_key("DASHSCOPE_API_KEY", env_path)


def _load_vercel_api_key(env_path=ENV_PATH):
    # Vercel AI Gateway accepts AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN.
    try:
        return _load_api_key("AI_GATEWAY_API_KEY", env_path)
    except Exception:
        return _load_api_key("VERCEL_OIDC_TOKEN", env_path)


def gemini_classifier(client, model_name, target_image_path, example_images):
    """
    example_images: list of tuples (image_path, digit_label)
    """
    contents = [PROMPT, "Few-shot labeled examples:"]

    for idx, (example_path, label) in enumerate(example_images, start=1):
        contents.append(f"Example {idx} image:")
        contents.append(_image_part_from_path(example_path))
        contents.append(f"Example {idx} label: {int(label)}")

    contents.append("Target image:")
    contents.append(_image_part_from_path(target_image_path))
    contents.append("Return only one digit (0-9).")

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
    )
    return response.text if hasattr(response, "text") else ""


def _extract_mistral_text(response):
    try:
        message_content = response.choices[0].message.content
    except Exception:
        return ""

    if isinstance(message_content, str):
        return message_content

    if isinstance(message_content, list):
        texts = []
        for item in message_content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    texts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    texts.append(str(text))
        return "\n".join(texts)

    return str(message_content)


def mistral_classifier(client, model_name, target_image_path, example_images):
    content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": "Few-shot labeled examples:"},
    ]

    for idx, (example_path, label) in enumerate(example_images, start=1):
        content.append({"type": "text", "text": f"Example {idx} image:"})
        content.append(
            {
                "type": "image_url",
                "image_url": _image_data_url_from_path(example_path),
            }
        )
        content.append({"type": "text", "text": f"Example {idx} label: {int(label)}"})

    content.append({"type": "text", "text": "Target image:"})
    content.append(
        {
            "type": "image_url",
            "image_url": _image_data_url_from_path(target_image_path),
        }
    )
    content.append({"type": "text", "text": "Return only one digit (0-9)."})

    response = client.chat.complete(
        model=model_name,
        messages=[{"role": "user", "content": content}],
    )
    return _extract_mistral_text(response)


def _extract_openai_text(response):
    try:
        message_content = response.choices[0].message.content
    except Exception:
        return ""

    if isinstance(message_content, str):
        return message_content

    if isinstance(message_content, list):
        texts = []
        for item in message_content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    texts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    texts.append(str(text))
        return "\n".join(texts)

    return str(message_content)


def _is_auth_error(error):
    text = str(error).lower()
    auth_signals = [
        "401",
        "incorrect api key",
        "apikey-error",
        "invalid api key",
        "unauthorized",
    ]
    return any(token in text for token in auth_signals)


def qwen_classifier(clients_with_endpoints, model_name, target_image_path, example_images):
    content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": "Few-shot labeled examples:"},
    ]

    for idx, (example_path, label) in enumerate(example_images, start=1):
        content.append({"type": "text", "text": f"Example {idx} image:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url_from_path(example_path)},
            }
        )
        content.append({"type": "text", "text": f"Example {idx} label: {int(label)}"})

    content.append({"type": "text", "text": "Target image:"})
    content.append(
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url_from_path(target_image_path)},
        }
    )
    content.append({"type": "text", "text": "Return only one digit (0-9)."})

    last_error = None
    for endpoint, client in clients_with_endpoints:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": content}],
            )
            return _extract_openai_text(response)
        except Exception as error:
            last_error = f"{error} | endpoint={endpoint}"
            # Try the next endpoint in case key-region and endpoint-region mismatch.
            continue

    raise RuntimeError(f"Qwen request failed on all endpoints: {last_error}")


def vercel_classifier(client, model_name, target_image_path, example_images):
    content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": "Few-shot labeled examples:"},
    ]

    for idx, (example_path, label) in enumerate(example_images, start=1):
        content.append({"type": "text", "text": f"Example {idx} image:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url_from_path(example_path),
                    "detail": "auto",
                },
            }
        )
        content.append({"type": "text", "text": f"Example {idx} label: {int(label)}"})

    content.append({"type": "text", "text": "Target image:"})
    content.append(
        {
            "type": "image_url",
            "image_url": {
                "url": _image_data_url_from_path(target_image_path),
                "detail": "auto",
            },
        }
    )
    content.append({"type": "text", "text": "Return only one digit (0-9)."})

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}],
        stream=False,
    )
    return _extract_openai_text(response)


def parse_digit(text):
    text = (text or "").strip()
    if len(text) == 1 and text.isdigit():
        return int(text)

    # Fallback: extract the first digit if the model adds extra text.
    for ch in text:
        if ch.isdigit():
            return int(ch)
    return None


def _estimate_request_tokens(num_examples):
    num_images = num_examples + 1  # few-shot images + target image
    return (num_images * IMAGE_TOKEN_COST) + PROMPT_TOKEN_PADDING


def _compute_min_interval_seconds(model_name, estimated_tokens):
    limits = MODEL_RATE_LIMITS.get(model_name, {})
    rpm = limits.get("rpm")
    tpm = limits.get("tpm")

    rpm_interval = (60.0 / rpm) if rpm else 0.0
    tpm_interval = ((estimated_tokens * 60.0) / tpm) if tpm else 0.0
    return max(rpm_interval, tpm_interval) * THROTTLE_SAFETY_FACTOR


def _throttle_before_request(model_name, estimated_tokens, model_state):
    min_interval = _compute_min_interval_seconds(model_name, estimated_tokens)
    last_call_ts = model_state.get("last_call_ts", 0.0)
    elapsed = time.time() - last_call_ts
    wait_sec = min_interval - elapsed
    if wait_sec > 0:
        time.sleep(wait_sec)
    model_state["last_call_ts"] = time.time()


def _is_retryable_error(error):
    text = str(error).lower()
    retry_signals = [
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "too many requests",
        "unavailable",
        "deadline exceeded",
        "timeout",
        "internal",
        "temporarily",
        "try again",
    ]
    return any(token in text for token in retry_signals)


def _call_with_retry(infer_fn, model_name, target_image_path, example_images, model_state):
    retries_used = 0

    for attempt in range(RETRY_MAX_ATTEMPTS + 1):
        estimated_tokens = _estimate_request_tokens(len(example_images))
        _throttle_before_request(model_name, estimated_tokens, model_state)

        try:
            raw_text = infer_fn(model_name, target_image_path, example_images)
            return raw_text, retries_used
        except Exception as error:
            is_retryable = _is_retryable_error(error)
            if (not is_retryable) or (attempt >= RETRY_MAX_ATTEMPTS):
                raise

            retries_used += 1
            backoff = min(RETRY_BACKOFF_MAX_SEC, RETRY_BACKOFF_BASE_SEC * (2 ** attempt))
            backoff += random.uniform(0.0, 0.5)
            print(
                f"    retrying {model_name} in {backoff:.1f}s "
                f"(attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS})"
            )
            time.sleep(backoff)

    raise RuntimeError("Unexpected retry flow reached")


def _load_labeled_records(path=LABELS_PATH):
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for item in payload.get("labels", []):
        idx = item.get("index")
        label = item.get("label")
        if idx is None or label is None:
            continue

        file_path = Path(item.get("filename", "")).expanduser()
        if not file_path.exists():
            file_path = DATA_DIR / f"{int(idx) + 1}.bmp"
        if not file_path.exists():
            continue

        records.append(
            {
                "index": int(idx),
                "label": int(label),
                "file": file_path,
            }
        )
    return records


def _choose_subset(records, n_samples=N_EVAL_SAMPLES, seed=RANDOM_SEED):
    if len(records) < n_samples:
        raise ValueError(f"Need at least {n_samples} labeled records, found {len(records)}")
    rng = random.Random(seed)
    return rng.sample(records, n_samples)


def _build_few_shot_pool(records, per_class=FEW_SHOT_PER_CLASS):
    by_class = {d: [] for d in range(10)}
    for r in records:
        if 0 <= r["label"] <= 9:
            by_class[r["label"]].append(r)

    pool = []
    for digit in range(10):
        choices = by_class[digit][:per_class]
        for c in choices:
            pool.append((c["file"], c["label"], c["index"]))
    return pool


def _examples_for_target(few_shot_pool, target_index):
    pairs = []
    for path, label, idx in few_shot_pool:
        if idx == target_index:
            continue
        pairs.append((path, label))
    return pairs


def _cap_examples_for_model(model_name, target_index, example_images):
    max_images = MODEL_MAX_IMAGES.get(model_name)
    if not max_images:
        return example_images, False

    max_examples = max(0, max_images - 1)  # one slot is reserved for target image
    if len(example_images) <= max_examples:
        return example_images, False

    rng_seed = RANDOM_SEED + int(target_index) + sum(ord(ch) for ch in model_name)
    rng = random.Random(rng_seed)
    return rng.sample(example_images, max_examples), True


def _is_fatal_request_error(error_text):
    text = (error_text or "").lower()
    fatal_signals = [
        "maximum allowed",
        "invalid_request_invalid_args",
        "incorrect api key",
        "apikey-error",
        "error code: 401",
        "status 401",
        "unknown model",
        "not found",
        "invalid api key",
        "unauthorized",
        "forbidden",
    ]
    return any(token in text for token in fatal_signals)


def _estimate_vercel_cost_usd(model_name, planned_samples, few_shot_pool_size):
    rates = VERCEL_PRICING_PER_M_TOKENS.get(model_name)
    if not rates:
        return None

    max_images = MODEL_MAX_IMAGES.get(model_name)
    max_examples = few_shot_pool_size
    if max_images:
        max_examples = min(max_examples, max(0, max_images - 1))

    est_input_tokens = planned_samples * _estimate_request_tokens(max_examples)
    # Digit-only target output: small response, keep conservative small allowance.
    est_output_tokens = planned_samples * 12

    input_cost = (est_input_tokens / 1_000_000.0) * rates["input"]
    output_cost = (est_output_tokens / 1_000_000.0) * rates["output"]
    return {
        "input_tokens": est_input_tokens,
        "output_tokens": est_output_tokens,
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": input_cost + output_cost,
    }


def _infer_one(
    model_name,
    target_image_path,
    example_images,
    gemini_client,
    mistral_client,
    qwen_clients,
    vercel_client,
):
    if model_name.startswith("gemini-"):
        if gemini_client is None:
            raise RuntimeError("Gemini client is not initialized.")
        return gemini_classifier(gemini_client, model_name, target_image_path, example_images)

    if model_name.startswith("mistral") or model_name.startswith("ministral"):
        if mistral_client is None:
            raise RuntimeError("Mistral client is not initialized.")
        return mistral_classifier(mistral_client, model_name, target_image_path, example_images)

    if model_name.startswith("qwen"):
        if not qwen_clients:
            raise RuntimeError("Qwen client is not initialized.")
        return qwen_classifier(qwen_clients, model_name, target_image_path, example_images)

    if model_name in VERCEL_MODELS or model_name in VERCEL_OPTIONAL_MODELS:
        if vercel_client is None:
            raise RuntimeError("Vercel client is not initialized.")
        return vercel_classifier(vercel_client, model_name, target_image_path, example_images)

    raise ValueError(f"Unknown model family for model: {model_name}")


def evaluate_model(
    model_name,
    eval_records,
    few_shot_pool,
    gemini_client,
    mistral_client,
    qwen_clients,
    vercel_client,
):
    predictions = []
    correct = 0
    valid = 0
    retry_total = 0
    failed_requests = 0
    model_state = {"last_call_ts": 0.0}
    aborted = False
    aborted_reason = None
    first_error = None
    cap_notice_printed = False

    for i, record in enumerate(eval_records, start=1):
        true_label = record["label"]
        target_path = record["file"]
        target_index = record["index"]

        example_images = _examples_for_target(few_shot_pool, target_index)
        example_images, was_capped = _cap_examples_for_model(
            model_name,
            target_index,
            example_images,
        )
        if was_capped and not cap_notice_printed:
            max_imgs = MODEL_MAX_IMAGES.get(model_name)
            print(
                f"  [{model_name}] capping few-shot examples to {max_imgs - 1} "
                f"(max images/request = {max_imgs})"
            )
            cap_notice_printed = True

        raw = ""
        pred = None
        error_text = None
        retries_used = 0
        try:
            raw, retries_used = _call_with_retry(
                lambda model, target, examples: _infer_one(
                    model,
                    target,
                    examples,
                    gemini_client,
                    mistral_client,
                    qwen_clients,
                    vercel_client,
                ),
                model_name,
                target_path,
                example_images,
                model_state,
            )
            retry_total += retries_used
            pred = parse_digit(raw)
        except Exception as error:
            error_text = str(error)
            failed_requests += 1
            if first_error is None:
                first_error = error_text

            if failed_requests <= 3 or failed_requests % LOG_EVERY == 0:
                print(
                    f"  [{model_name}] ERROR sample={i} idx={target_index}: "
                    f"{error_text[:220]}"
                )

            if _is_fatal_request_error(error_text):
                aborted = True
                aborted_reason = error_text
                print(f"  [{model_name}] FATAL error -> aborting this model early.")

        if pred is not None:
            valid += 1
            if pred == true_label:
                correct += 1

        predictions.append(
            {
                "sample": i,
                "index": target_index,
                "filename": str(target_path),
                "true_label": true_label,
                "pred_label": pred,
                "raw_response": raw,
                "correct": pred == true_label if pred is not None else False,
                "retries_used": retries_used,
                "error": error_text,
            }
        )

        if aborted:
            break

        if i % LOG_EVERY == 0:
            print(
                f"  [{model_name}] progress {i}/{len(eval_records)} "
                f"| valid={valid} failed={failed_requests} retries={retry_total}"
            )

    total = len(predictions)
    planned_total = len(eval_records)
    accuracy = correct / total if total else 0.0
    valid_accuracy = correct / valid if valid else 0.0

    summary = {
        "model": model_name,
        "planned_total": planned_total,
        "total": total,
        "valid_predictions": valid,
        "correct": correct,
        "accuracy": accuracy,
        "accuracy_valid_only": valid_accuracy,
        "invalid_or_failed": total - valid,
        "retry_total": retry_total,
        "avg_retries_per_request": (retry_total / total) if total else 0.0,
        "failed_requests": failed_requests,
        "aborted": aborted,
        "aborted_reason": aborted_reason,
        "first_error": first_error,
    }

    return summary, predictions


def main():
    print("Loading labeled records...")
    all_records = _load_labeled_records(LABELS_PATH)
    eval_records = _choose_subset(all_records, N_EVAL_SAMPLES, RANDOM_SEED)
    few_shot_pool = _build_few_shot_pool(all_records, FEW_SHOT_PER_CLASS)

    if not few_shot_pool:
        raise RuntimeError("No few-shot examples available from label file.")

    print(f"Total labeled records: {len(all_records)}")
    print(f"Evaluation subset: {len(eval_records)}")
    print(f"Few-shot pool size: {len(few_shot_pool)}")

    eval_models = GEMINI_MODELS + MISTRAL_MODELS + QWEN_MODELS + VERCEL_MODELS
    print(f"Models to evaluate: {eval_models}")

    gemini_client = None
    mistral_client = None
    qwen_clients = []
    vercel_client = None

    # Budget visibility for Vercel models.
    if VERCEL_MODELS:
        for vm in VERCEL_MODELS:
            estimate = _estimate_vercel_cost_usd(vm, len(eval_records), len(few_shot_pool))
            if estimate is None:
                continue
            print(
                f"[budget] {vm}: est input={estimate['input_tokens']} tokens, "
                f"output={estimate['output_tokens']} tokens, "
                f"cost~${estimate['total_cost_usd']:.4f} (budget=${VERCEL_BUDGET_USD:.2f})"
            )

    if GEMINI_MODELS:
        gemini_client = genai.Client(api_key=_load_api_key("GEMINI_API_KEY"))

    if MISTRAL_MODELS:
        MistralClass = _load_mistral_class()
        if MistralClass is None:
            raise RuntimeError(
                "mistralai package is not available. Install it with: pip install mistralai"
            )
        mistral_client = MistralClass(api_key=_load_api_key("MISTRAL_API_KEY"))

    if QWEN_MODELS:
        OpenAIClass = _load_openai_class()
        if OpenAIClass is None:
            raise RuntimeError(
                "openai package is not available. Install it with: pip install openai"
            )
        qwen_key = _load_qwen_api_key()
        for base_url in QWEN_BASE_URL_CANDIDATES:
            qwen_clients.append(
                (
                    base_url,
                    OpenAIClass(
                        api_key=qwen_key,
                        base_url=base_url,
                    ),
                )
            )

    if VERCEL_MODELS:
        OpenAIClass = _load_openai_class()
        if OpenAIClass is None:
            raise RuntimeError(
                "openai package is not available. Install it with: pip install openai"
            )
        vercel_client = OpenAIClass(
            api_key=_load_vercel_api_key(),
            base_url=VERCEL_BASE_URL,
        )

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "data_dir": str(DATA_DIR),
            "labels_path": str(LABELS_PATH),
            "n_eval_samples": N_EVAL_SAMPLES,
            "upscale_size": list(UPSCALE_SIZE),
            "few_shot_per_class": FEW_SHOT_PER_CLASS,
            "models": eval_models,
            "gemini_models": GEMINI_MODELS,
            "mistral_models": MISTRAL_MODELS,
            "qwen_models": QWEN_MODELS,
            "vercel_models": VERCEL_MODELS,
            "vercel_optional_models": VERCEL_OPTIONAL_MODELS,
            "qwen_base_urls": QWEN_BASE_URL_CANDIDATES,
            "vercel_base_url": VERCEL_BASE_URL,
            "vercel_pricing_per_m_tokens": VERCEL_PRICING_PER_M_TOKENS,
            "vercel_budget_usd": VERCEL_BUDGET_USD,
            "run_models_in_parallel": RUN_MODELS_IN_PARALLEL,
            "max_model_workers": MAX_MODEL_WORKERS,
            "random_seed": RANDOM_SEED,
            "model_rate_limits": MODEL_RATE_LIMITS,
            "image_token_cost": IMAGE_TOKEN_COST,
            "prompt_token_padding": PROMPT_TOKEN_PADDING,
            "throttle_safety_factor": THROTTLE_SAFETY_FACTOR,
            "retry_max_attempts": RETRY_MAX_ATTEMPTS,
            "retry_backoff_base_sec": RETRY_BACKOFF_BASE_SEC,
            "retry_backoff_max_sec": RETRY_BACKOFF_MAX_SEC,
            "log_every": LOG_EVERY,
            "model_max_images": MODEL_MAX_IMAGES,
        },
        "results": [],
    }

    if RUN_MODELS_IN_PARALLEL and len(eval_models) > 1:
        workers = min(MAX_MODEL_WORKERS, len(eval_models))
        print(f"Running model evaluations in parallel with workers={workers}")

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    evaluate_model,
                    model,
                    eval_records,
                    few_shot_pool,
                    gemini_client,
                    mistral_client,
                    qwen_clients,
                    vercel_client,
                ): model
                for model in eval_models
            }

            for future in as_completed(futures):
                model = futures[future]
                try:
                    summary, preds = future.result()
                except Exception as error:
                    summary = {
                        "model": model,
                        "planned_total": len(eval_records),
                        "total": 0,
                        "valid_predictions": 0,
                        "correct": 0,
                        "accuracy": 0.0,
                        "accuracy_valid_only": 0.0,
                        "invalid_or_failed": 0,
                        "retry_total": 0,
                        "avg_retries_per_request": 0.0,
                        "failed_requests": 0,
                        "aborted": True,
                        "aborted_reason": str(error),
                        "first_error": str(error),
                    }
                    preds = []

                print(
                    f"\nCompleted model: {model} | "
                    f"accuracy={summary['accuracy'] * 100:.2f}% "
                    f"(correct={summary['correct']}/{summary['total']}, "
                    f"valid={summary['valid_predictions']})"
                )
                output["results"].append({"summary": summary, "predictions": preds})

                OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
                    json.dump(output, file, indent=2)
                print(f"  interim results saved: {OUTPUT_PATH}")
    else:
        for model in eval_models:
            print(f"\nEvaluating model: {model}")
            summary, preds = evaluate_model(
                model,
                eval_records,
                few_shot_pool,
                gemini_client,
                mistral_client,
                qwen_clients,
                vercel_client,
            )
            print(
                f"  accuracy={summary['accuracy'] * 100:.2f}% "
                f"(correct={summary['correct']}/{summary['total']}, "
                f"valid={summary['valid_predictions']})"
            )
            output["results"].append({"summary": summary, "predictions": preds})

            # Save incremental progress so long runs keep usable outputs.
            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
                json.dump(output, file, indent=2)
            print(f"  interim results saved: {OUTPUT_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nSaved JSON results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()