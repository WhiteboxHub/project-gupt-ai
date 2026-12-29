"""Provider boundary: the graph never imports a specific LLM SDK."""
import json
from typing import Protocol, TypeVar
from pydantic import BaseModel, ValidationError


class ModelNotConfigured(RuntimeError):
    pass


class ModelResponseError(RuntimeError):
    pass


class ModelProvider(Protocol):
    def complete(self, *, purpose: str, system: str, user: str) -> str: ...


class VisionModelProvider(ModelProvider, Protocol):
    def analyze_image(self, *, purpose: str, system: str, user: str,
                      image_data_url: str) -> str: ...


class UnconfiguredModel:
    def complete(self, *, purpose: str, system: str, user: str) -> str:
        raise ModelNotConfigured("No LLM is configured. Set GUPT_LLM_BASE_URL and GUPT_LLM_MODEL.")

    def analyze_image(self, *, purpose: str, system: str, user: str,
                      image_data_url: str) -> str:
        raise ModelNotConfigured("Screenshot analysis requires a configured vision-capable model.")


T = TypeVar("T", bound=BaseModel)


def structured(provider: ModelProvider, *, purpose: str, system: str, payload: dict, schema: type[T]) -> T:
    instruction = system + "\nReturn exactly one JSON object matching this schema, with no markdown fences:\n" + json.dumps(schema.model_json_schema())
    raw = provider.complete(purpose=purpose, system=instruction, user=json.dumps(payload, ensure_ascii=False))
    if len(raw) > 100000:
        raise ModelResponseError("Model response is too large.")
    try:
        return schema.model_validate_json(raw)
    except ValidationError as exc:
        raise ModelResponseError("Model returned invalid structured output.") from exc
