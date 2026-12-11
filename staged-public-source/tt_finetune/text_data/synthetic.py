"""Optional text generation orchestration with user-owned provider callbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from typing import Callable

from .core import DataError, identity, optional
from .sources import TextDataset, load_dataset


@dataclass(frozen=True)
class SyntheticConfig:
    task: str = "qa"
    seed: int = 3407
    retries: int = 2
    retry_backoff: float = 1.0
    requests_per_minute: float = 60
    batch_size: int = 1
    max_records: int = 1000
    provider_identity: str = "custom-callback-v1"
    failure_policy: str = "error"
    schema: dict | None = None

    def __post_init__(self):
        if self.task not in {"qa", "instruction", "reformat", "schema"}:
            raise DataError("Unknown synthetic task")
        if type(self.retries) is not int or self.retries < 0:
            raise DataError("Synthetic retries must be a non-negative integer")
        for name in ("retry_backoff", "requests_per_minute"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise DataError(f"Synthetic {name} must be a finite number")
        if (
            self.retry_backoff < 0
            or self.requests_per_minute <= 0
            or min(self.batch_size, self.max_records) < 1
        ):
            raise DataError("Invalid generation resource/retry limits")
        if self.failure_policy not in {"error", "record"}:
            raise DataError("Invalid generation failure policy")
        if self.task == "schema" and self.schema is None:
            raise DataError("Schema task requires a JSON schema")


class HTTPTextProvider:
    """Optional generic JSON-over-HTTP adapter; no implicit service or API key.

    request_builder receives the generation batch. response_parser must return
    one generated object/text per request. Secrets are kept out of identities.
    """

    def __init__(
        self, endpoint, *, request_builder, response_parser, headers=None, timeout=60
    ):
        if not endpoint.startswith("https://"):
            raise DataError("External generation endpoint must use HTTPS")
        self.endpoint, self.headers = endpoint, headers or {}
        self.request_builder, self.response_parser = request_builder, response_parser
        self.timeout = timeout

    def __call__(self, requests):
        from urllib.request import Request, urlopen

        request = Request(
            self.endpoint,
            json.dumps(self.request_builder(requests)).encode(),
            {"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            body = response.read(16 * 1024**2 + 1)
            if len(body) > 16 * 1024**2:
                raise DataError("Provider response exceeds 16 MiB")
        return self.response_parser(json.loads(body))


def generate_synthetic(dataset, generator: Callable, config=None, *, validator=None):
    """Lazily invoke a *batch callback*. Normal preparation never calls this.

    Provider determinism is not promised: requests carry reproducible seeds,
    but returned data must be exported before exact training resume.
    """
    config = config or SyntheticConfig()
    source = load_dataset(dataset).take(config.max_records)
    if config.schema is not None:
        jsonschema = optional("jsonschema", "synthetic")
        jsonschema.Draft202012Validator.check_schema(config.schema)

    def generate():
        import itertools

        stream = iter(source)
        next_request, count = 0.0, 0
        while rows := list(itertools.islice(stream, config.batch_size)):
            requests = []
            for index, row in enumerate(rows):
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise DataError("Synthetic source requires nonempty text")
                requests.append(
                    {
                        "task": config.task,
                        "source_text": text,
                        "seed": config.seed + count + index,
                        "schema": config.schema,
                    }
                )
            failure = None
            for attempt in range(config.retries + 1):
                delay = next_request - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                next_request = time.monotonic() + 60 / config.requests_per_minute
                try:
                    output = generator(requests)
                    if not isinstance(output, (list, tuple)) or len(output) != len(
                        rows
                    ):
                        raise DataError(
                            "Generation callback must return exactly one result per request"
                        )
                    parsed = []
                    for result_index, item in enumerate(output):
                        original_item = item
                        if isinstance(item, str):
                            try:
                                item = json.loads(item)
                            except ValueError:
                                if config.task != "schema":
                                    raise DataError(
                                        "Generation text must contain valid JSON"
                                    )
                        if not isinstance(item, dict) and config.task != "schema":
                            raise DataError("Generated record must be a JSON object")
                        if config.schema is not None:
                            try:
                                jsonschema.validate(item, config.schema)
                            except jsonschema.ValidationError:
                                if not isinstance(original_item, str):
                                    raise
                                jsonschema.validate(original_item, config.schema)
                                item = original_item
                        if config.task in {"qa", "instruction"}:
                            prompt = item.get("question", item.get("instruction"))
                            answer = item.get(
                                "answer", item.get("response", item.get("output"))
                            )
                            if (
                                not isinstance(prompt, str)
                                or not prompt.strip()
                                or not isinstance(answer, str)
                                or not answer.strip()
                            ):
                                raise DataError(
                                    "Generated instruction/QA requires nonempty prompt and answer"
                                )
                            item = {
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": answer},
                                ],
                                "_generated_original": item,
                            }
                        elif config.task == "reformat":
                            from .schema import normalize_record

                            record = normalize_record(item)
                            if not record.messages:
                                raise DataError(
                                    "Reformat task requires an SFT conversation or instruction record"
                                )
                            item = record.to_dict()
                        elif config.task == "schema":
                            # General JSON schemas can describe arrays/scalars,
                            # not only objects. Produce a usable SFT pair while
                            # preserving both typed output and its source input.
                            item = {
                                "prompt": rows[result_index]["text"],
                                "completion": json.dumps(item, ensure_ascii=False),
                                "_generated_original": item,
                            }
                        if validator is not None and not validator(item):
                            raise DataError("Generated output failed custom validation")
                        parsed.append(item)
                    failure = None
                    break
                except Exception as error:
                    failure = error
                    if attempt < config.retries:
                        time.sleep(config.retry_backoff * 2**attempt)
            if failure is not None:
                if config.failure_policy == "error":
                    raise DataError(
                        f"Generation failed after {config.retries + 1} attempts: {type(failure).__name__}"
                    ) from failure
                for row in rows:
                    yield {
                        "_generation_error": type(failure).__name__,
                        "_provenance": row.get("_provenance", {}),
                    }
            else:
                for row, item, request in zip(rows, parsed, requests):
                    yield {
                        **item,
                        "_provenance": {
                            "source": row.get("_provenance", {}),
                            "source_text_sha256": identity(request["source_text"]),
                            "generation": asdict(config),
                            "seed": request["seed"],
                            "provider_determinism": "provider-dependent; cache result for exact resume",
                        },
                    }
            count += len(rows)

    # Generation is deliberately non-replayable; consumers must materialize an
    # explicit bounded artifact, not regenerate on resume.
    return TextDataset(
        generate,
        {"synthetic": asdict(config), "source": source.fingerprint},
        replayable=False,
    ).deduplicate(
        normalize=lambda row: {k: v for k, v in row.items() if not k.startswith("_")},
        fingerprint="synthetic-content-v1",
    )
