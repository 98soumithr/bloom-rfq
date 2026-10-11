from __future__ import annotations

import json
import multiprocessing as mp
import platform
import re
import time
from pathlib import Path
from typing import Any

from .base import ModelField, ModelPageResult, NullBackend


PROMPT = """You are reading ONE page from a lighting-fixture RFQ.
Known fixture code: {known_fixture}

Return only valid JSON. Copy visible text exactly. Do not infer missing values.
Fixture quantity means the number of complete fixtures being purchased, never lamp,
bulb, socket, arm, module, or component quantity.

Schema:
{{
  "page_role": "spec|schedule|drawing|rendering|manufacturer_datasheet|other",
  "fixture_code": "string or null",
  "fields": {{
    "fixture_type": {{"text": null, "bbox": null, "confidence": 0.0}},
    "spec_number": {{"text": null, "bbox": null, "confidence": 0.0}},
    "description": {{"text": null, "bbox": null, "confidence": 0.0}},
    "material": {{"text": null, "bbox": null, "confidence": 0.0}},
    "finish": {{"text": null, "bbox": null, "confidence": 0.0}},
    "lamping": {{"text": null, "bbox": null, "confidence": 0.0}},
    "dimensions_spec": {{"text": null, "bbox": null, "confidence": 0.0}},
    "dimensions_drawing": {{"text": null, "bbox": null, "confidence": 0.0}},
    "shade": {{"text": null, "bbox": null, "confidence": 0.0}},
    "switch_type": {{"text": null, "bbox": null, "confidence": 0.0}},
    "cord_color": {{"text": null, "bbox": null, "confidence": 0.0}},
    "mounting": {{"text": null, "bbox": null, "confidence": 0.0}},
    "quantity": {{"text": null, "bbox": null, "confidence": 0.0}},
    "notes": {{"text": null, "bbox": null, "confidence": 0.0}},
    "product_image": {{"text": null, "bbox": null, "confidence": 0.0}}
  }}
}}

bbox coordinates are normalized 0..1000 [left, top, right, bottom].
Use dimensions_drawing only when this page is a true measured drawing and the
measurement has a visible unit (such as inches, feet, mm, or cm). A schedule,
design-intent rendering, page number, quantity, or "Refer to Drawings" is not a
drawing dimension; return null in those cases.
Use material for substrate; use finish for applied surface/color treatment.
When the page has MATERIAL 1, MATERIAL 2, BASE MATERIAL, BODY MATERIAL, or
WD-1 MATERIAL, copy every label and value into material (for example,
"MATERIAL 1: Metal; MATERIAL 2: Acrylic Diffuser"). Do not replace materials
with their MATERIAL 1 FINISH or MATERIAL 2 FINISH values.
"""


def _json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("model output contained no JSON object")
    return json.loads(match.group(0))


def _convert(obj: dict[str, Any]) -> ModelPageResult:
    fields: dict[str, ModelField] = {}
    for key, payload in (obj.get("fields") or {}).items():
        if not isinstance(payload, dict):
            continue
        bbox = payload.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            bbox_value = tuple(float(x) for x in bbox)
        else:
            bbox_value = None
        fields[key] = ModelField(
            text=str(payload["text"]).strip() if payload.get("text") else None,
            bbox=bbox_value,
            confidence=max(0.0, min(1.0, float(payload.get("confidence") or 0.0))),
        )
    return ModelPageResult(
        page_role=str(obj.get("page_role") or "unknown"),
        fixture_code=str(obj.get("fixture_code")).strip() if obj.get("fixture_code") else None,
        fields=fields,
        raw=obj,
    )


class MlxQwenBackend:
    name = "qwen_mlx"

    def __init__(self, model_id: str, *, max_tokens: int = 900):
        from mlx_vlm import load

        self.model_id = model_id
        self.max_tokens = max_tokens
        self.model, self.processor = load(model_id)

    def analyze(self, image_path: str, *, known_fixture: str | None = None) -> ModelPageResult:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        prompt = PROMPT.format(known_fixture=known_fixture or "UNKNOWN")
        formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=1)
        result = generate(
            self.model,
            self.processor,
            formatted,
            image=[str(image_path)],
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return _convert(_json_object(str(getattr(result, "text", result))))


def _mlx_worker(connection: Any, model_id: str, max_tokens: int) -> None:
    """Run Metal inference outside the CLI process.

    A Metal command-buffer OOM terminates the process at the native layer and
    cannot be caught with a Python try/except. Keeping MLX in a spawned worker
    lets the main extraction survive and fail closed into the review workflow.
    """
    try:
        backend = MlxQwenBackend(model_id, max_tokens=max_tokens)
        connection.send(("ready", None))
    except BaseException as exc:  # pragma: no cover - hardware/runtime dependent
        try:
            connection.send(("load_error", f"{type(exc).__name__}: {exc}"))
        finally:
            connection.close()
        return
    try:
        while True:
            message = connection.recv()
            if message[0] == "close":
                return
            _, image_path, known_fixture = message
            try:
                connection.send(("result", backend.analyze(image_path, known_fixture=known_fixture)))
            except BaseException as exc:  # pragma: no cover - model/runtime dependent
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


class IsolatedMlxQwenBackend:
    name = "qwen_mlx"

    def __init__(self, model_id: str, *, max_tokens: int = 900, load_timeout: float = 1800.0, page_timeout: float = 600.0):
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        self._process = context.Process(
            target=_mlx_worker,
            args=(child, model_id, max_tokens),
            name="bloom-rfq-mlx",
            daemon=True,
        )
        self._page_timeout = page_timeout
        self._failed_reason: str | None = None
        self._process.start()
        child.close()
        status, payload = self._receive(load_timeout, "loading the MLX model")
        if status != "ready":
            self.close()
            raise RuntimeError(str(payload or "MLX worker failed to start"))

    def _receive(self, timeout: float, operation: str) -> tuple[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._connection.poll(0.25):
                try:
                    return self._connection.recv()
                except EOFError as exc:
                    break
            if not self._process.is_alive():
                break
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
            reason = f"MLX worker timed out while {operation}"
        else:
            reason = f"MLX worker exited while {operation} (exit code {self._process.exitcode})"
        self._failed_reason = reason
        raise RuntimeError(reason)

    def analyze(self, image_path: str, *, known_fixture: str | None = None) -> ModelPageResult:
        if self._failed_reason:
            raise RuntimeError(self._failed_reason)
        try:
            self._connection.send(("analyze", image_path, known_fixture))
        except (BrokenPipeError, EOFError, OSError) as exc:
            self._failed_reason = f"MLX worker unavailable: {exc}"
            raise RuntimeError(self._failed_reason) from exc
        status, payload = self._receive(self._page_timeout, f"analyzing fixture {known_fixture or 'UNKNOWN'}")
        if status == "result":
            return payload
        raise RuntimeError(str(payload or "MLX inference failed"))

    def close(self) -> None:
        if getattr(self, "_process", None) is None:
            return
        if self._process.is_alive():
            try:
                self._connection.send(("close",))
            except (BrokenPipeError, EOFError, OSError):
                pass
            self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
        self._connection.close()


class TransformersQwenBackend:
    name = "qwen_transformers"

    def __init__(self, model_id: str, *, max_tokens: int = 900):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
        )

    def analyze(self, image_path: str, *, known_fixture: str | None = None) -> ModelPageResult:
        from qwen_vl_utils import process_vision_info

        prompt = PROMPT.format(known_fixture=known_fixture or "UNKNOWN")
        messages = [{"role": "user", "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(self.model.device)
        generated = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
        output = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return _convert(_json_object(output))


def load_backend(
    mode: str,
    *,
    mlx_model: str,
    transformers_model: str,
    max_tokens: int = 900,
):
    if mode == "off" or mode == "rules":
        return NullBackend()
    errors: list[str] = []
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if mode in {"auto", "mlx"} and apple_silicon:
        try:
            return IsolatedMlxQwenBackend(mlx_model, max_tokens=max_tokens)
        except Exception as exc:  # pragma: no cover
            errors.append(f"MLX: {exc}")
            if mode == "mlx":
                raise RuntimeError(errors[-1]) from exc
            # Never try the larger Transformers model implicitly on the same
            # memory-constrained Mac after MLX has already failed.
            backend = NullBackend()
            backend.load_warnings = errors  # type: ignore[attr-defined]
            return backend
    if mode in {"auto", "transformers"}:
        try:
            return TransformersQwenBackend(transformers_model, max_tokens=max_tokens)
        except Exception as exc:  # pragma: no cover
            errors.append(f"Transformers: {exc}")
            if mode == "transformers":
                raise RuntimeError(errors[-1]) from exc
    backend = NullBackend()
    backend.load_warnings = errors  # type: ignore[attr-defined]
    return backend
