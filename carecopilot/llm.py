"""Thin LLM client layer. Providers are imported lazily so the project runs
(and the tests pass) with no API keys and no network.

Pick a provider with CARECOPILOT_LLM=anthropic|bedrock.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("model reply had no JSON object")
    return json.loads(m.group(0))


class AnthropicClient:
    def __init__(self, model: str | None = None):
        import anthropic  # lazy

        self._c = anthropic.Anthropic()
        self.model = model or os.getenv("CARECOPILOT_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str) -> str:
        r = self._c.messages.create(
            model=self.model, max_tokens=2000, temperature=0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class BedrockClient:
    """AWS Bedrock (Converse API). Use a HIPAA-eligible region/account with a BAA."""

    def __init__(self, model_id: str | None = None, region: str | None = None):
        import boto3  # lazy

        self._c = boto3.client("bedrock-runtime", region_name=region or os.getenv("AWS_REGION", "us-west-2"))
        self.model_id = model_id or os.environ["CARECOPILOT_BEDROCK_MODEL_ID"]

    def complete(self, system: str, user: str) -> str:
        r = self._c.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"temperature": 0, "maxTokens": 2000},
        )
        return "".join(p.get("text", "") for p in r["output"]["message"]["content"])


def get_client() -> LLMClient | None:
    provider = os.getenv("CARECOPILOT_LLM", "").lower()
    if provider == "anthropic":
        return AnthropicClient()
    if provider == "bedrock":
        return BedrockClient()
    return None
