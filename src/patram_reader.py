"""Patram 1.5 integration layer: Live (4-bit/8-bit/BF16), Cached JSONL, and Mock readers."""

from __future__ import annotations

import io
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from src.ingest import compute_sha256
from src.schemas import PatramResponse

QuantMode = Literal["4bit", "8bit", "none"]
CropBox = tuple[int, int, int, int] | None


def downscale_image_bytes(png_bytes: bytes, max_side_px: int = 1280) -> tuple[bytes, Image.Image]:
    """Downscale full-page image so max(width, height) <= max_side_px for Pass 1."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side_px:
            scale = max_side_px / float(max(w, h))
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue(), rgb


def make_cache_key(
    image_sha256: str,
    prompt_version: str,
    crop_box: CropBox = None,
    quant_mode: QuantMode = "4bit",
    max_side_px: int = 1280,
) -> str:
    """Deterministic cache key for immutable JSONL lookup."""
    crop_str = ",".join(map(str, crop_box)) if crop_box else "full"
    return f"{image_sha256}|{prompt_version}|{crop_str}|{quant_mode}|{max_side_px}"


def _extract_json_block(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class BaseDocumentReader(ABC):
    """Abstract interface for Patram 1.5 document inference."""

    @abstractmethod
    def read(
        self,
        png_bytes: bytes,
        prompt_version: str,
        prompt_text: str,
        crop_box: CropBox = None,
        max_side_px: int = 1280,
        max_new_tokens: int = 512,
    ) -> PatramResponse:
        """Run extraction on a full page or native-DPI crop."""


class MockPatramReader(BaseDocumentReader):
    """Deterministic mock reader for CPU unit tests."""

    def __init__(self, responses: dict[str, dict[str, Any]] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def read(
        self,
        png_bytes: bytes,
        prompt_version: str,
        prompt_text: str,
        crop_box: CropBox = None,
        max_side_px: int = 1280,
        max_new_tokens: int = 512,
    ) -> PatramResponse:
        sha = compute_sha256(png_bytes)
        self.calls.append(
            {
                "image_sha256": sha,
                "prompt_version": prompt_version,
                "crop_box": crop_box,
                "max_side_px": max_side_px,
            }
        )
        payload = self.responses.get(
            prompt_version,
            {
                "invoice_number": "INV-MOCK-001",
                "subtotal": 1000.0,
                "tax_amount": 180.0,
                "total_amount": 1180.0,
                "abstained": False,
            },
        )
        abstained = bool(payload.get("abstained", False))
        return PatramResponse(
            raw_text=json.dumps(payload),
            parsed_json=payload,
            abstained=abstained,
            abstention_reason=payload.get("abstention_reason"),
            field_logprobs={"total_amount": -0.05},
            latency_ms=1.0,
            model_id="mock/Patram1.5-7B",
            prompt_version=prompt_version,
            image_sha256=sha,
        )


class CachedPatramReader(BaseDocumentReader):
    """Immutable JSONL cache reader keyed by (image_sha256, prompt_version, crop_box, quant_mode, max_side_px)."""

    def __init__(
        self,
        cache_path: str | Path,
        quant_mode: QuantMode = "4bit",
        fallback_reader: BaseDocumentReader | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.quant_mode = quant_mode
        self.fallback_reader = fallback_reader
        self._index: dict[str, PatramResponse] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = rec["cache_key"]
                self._index[key] = PatramResponse.model_validate(rec["response"])

    def _append_cache(self, key: str, resp: PatramResponse) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"cache_key": key, "response": resp.model_dump(mode="json")}) + "\n")
            f.flush()
        self._index[key] = resp

    def read(
        self,
        png_bytes: bytes,
        prompt_version: str,
        prompt_text: str,
        crop_box: CropBox = None,
        max_side_px: int = 1280,
        max_new_tokens: int = 512,
    ) -> PatramResponse:
        sha = compute_sha256(png_bytes)
        key = make_cache_key(sha, prompt_version, crop_box, self.quant_mode, max_side_px)
        if key in self._index:
            return self._index[key]
        if self.fallback_reader is None:
            raise KeyError(f"Cache miss for key={key} and no fallback_reader configured")
        resp = self.fallback_reader.read(
            png_bytes=png_bytes,
            prompt_version=prompt_version,
            prompt_text=prompt_text,
            crop_box=crop_box,
            max_side_px=max_side_px,
            max_new_tokens=max_new_tokens,
        )
        self._append_cache(key, resp)
        return resp


class LivePatramReader(BaseDocumentReader):
    """Live HuggingFace Patram 1.5-7B reader with 4-bit NF4 / 8-bit / BF16 support."""

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        quant_mode: QuantMode = "4bit",
        skip_modules: list[str] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.model_id = model_id
        self.quant_mode = quant_mode
        self.skip_modules = skip_modules or []

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if quant_mode == "4bit":
            bnb_kwargs: dict[str, Any] = {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": torch.float16,
            }
            if self.skip_modules:
                bnb_kwargs["llm_int8_skip_modules"] = self.skip_modules
            load_kwargs["quantization_config"] = BitsAndBytesConfig(**bnb_kwargs)
        elif quant_mode == "8bit":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        self.model.eval()

    def inspect_model_interface(self) -> dict[str, Any]:
        """Return module names, VRAM footprint, and chat template info."""
        import torch

        vram_mb = torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        top_modules = [name for name, _ in self.model.named_children()]
        return {
            "model_id": self.model_id,
            "quant_mode": self.quant_mode,
            "vram_allocated_mb": round(vram_mb, 2),
            "top_modules": top_modules,
            "has_chat_template": hasattr(self.processor, "chat_template") and self.processor.chat_template is not None,
        }

    def read(
        self,
        png_bytes: bytes,
        prompt_version: str,
        prompt_text: str,
        crop_box: CropBox = None,
        max_side_px: int = 1280,
        max_new_tokens: int = 512,
    ) -> PatramResponse:
        import torch

        t0 = time.perf_counter()
        sha = compute_sha256(png_bytes)

        # Dual-resolution: downscale full pages; keep native 300 DPI for tight crops
        if crop_box is None:
            _, pil_img = downscale_image_bytes(png_bytes, max_side_px=max_side_px)
        else:
            pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        text_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=text_prompt, images=pil_img, return_tensors="pt").to(self.model.device)

        mean_logprob = 0.0
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
            gen_ids = outputs.sequences[:, inputs["input_ids"].shape[1] :]
            raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

            if outputs.scores:
                transition_scores = self.model.compute_transition_scores(
                    outputs.sequences, outputs.scores, normalize_logits=True
                )
                mean_logprob = float(transition_scores[0].detach().cpu().mean().item())
                del transition_scores

            del outputs, inputs, gen_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        parsed = _extract_json_block(raw_text)
        abstained = bool(parsed.get("abstained", False)) if parsed else False
        abstention_reason = parsed.get("abstention_reason") if parsed else None

        return PatramResponse(
            raw_text=raw_text,
            parsed_json=parsed,
            abstained=abstained,
            abstention_reason=abstention_reason,
            field_logprobs={"mean_token_logprob": mean_logprob},
            latency_ms=latency_ms,
            model_id=self.model_id,
            prompt_version=prompt_version,
            image_sha256=sha,
        )
