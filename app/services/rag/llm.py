"""
LLM integration layer.

Provides a single `LLMClient` interface backed by a configurable provider
(OpenAI, Anthropic, Groq, HuggingFace, or a deterministic "mock" provider for
local development / testing without API keys). Every provider is instructed
via the same strict, grounding-only prompt template.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.services.rag.retriever import RetrievedChunk
from app.utils.config import Settings, get_settings
from app.utils.logger import get_logger

logger = get_logger("llm")

SYSTEM_INSTRUCTION = (
    "You are an enterprise knowledge assistant. Answer ONLY using the provided "
    "context extracted from the company's uploaded documents. "
    "If the context is insufficient to answer the question, explicitly say so. "
    "Never fabricate information that is not present in the context. "
    "Be concise, accurate, and cite which part of the context supports your answer "
    "when relevant."
)


@dataclass
class LLMResponse:
    """The result of an LLM generation call."""

    answer: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens_estimate: int
    completion_tokens_estimate: int


def build_prompt(question: str, context_chunks: list[RetrievedChunk]) -> str:
    """Build the grounded RAG prompt sent to the LLM."""
    context_blocks = []
    for i, chunk in enumerate(context_chunks, start=1):
        context_blocks.append(
            f"[Context {i} | Document: {chunk.document_name} | Page: {chunk.page_number} | "
            f"Similarity: {chunk.similarity_score:.2f}]\n{chunk.text}"
        )
    context_text = "\n\n".join(context_blocks)

    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"--- CONTEXT START ---\n{context_text}\n--- CONTEXT END ---\n\n"
        f"Question: {question}\n\n"
        f"Answer ONLY using the provided context. If the context is insufficient, say so explicitly."
    )


class BaseLLMProvider(ABC):
    """Abstract base class every concrete LLM provider must implement."""

    name: str = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a completion for `prompt`. Must raise on hard failures."""
        raise NotImplementedError


class OpenAIProvider(BaseLLMProvider):
    name = "openai"

    def generate(self, prompt: str) -> str:
        from openai import OpenAI  # local import: optional dependency

        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        client = OpenAI(api_key=self.settings.openai_api_key, timeout=self.settings.llm_timeout_seconds)
        response = client.chat.completions.create(
            model=self.settings.llm_model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        return response.choices[0].message.content or ""


class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"

    def generate(self, prompt: str) -> str:
        import anthropic  # local import: optional dependency

        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        response = client.messages.create(
            model=self.settings.llm_model_name,
            max_tokens=self.settings.llm_max_tokens,
            temperature=self.settings.llm_temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return "\n".join(text_blocks)


class GroqProvider(BaseLLMProvider):
    name = "groq"

    def generate(self, prompt: str) -> str:
        from groq import Groq  # local import: optional dependency

        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        client = Groq(api_key=self.settings.groq_api_key)
        response = client.chat.completions.create(
            model=self.settings.llm_model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        return response.choices[0].message.content or ""


class HuggingFaceProvider(BaseLLMProvider):
    name = "huggingface"

    def generate(self, prompt: str) -> str:
        from huggingface_hub import InferenceClient  # local import: optional dependency

        if not self.settings.huggingface_api_key:
            raise RuntimeError("HUGGINGFACE_API_KEY is not configured.")
        client = InferenceClient(model=self.settings.llm_model_name, token=self.settings.huggingface_api_key)
        return client.text_generation(
            prompt,
            max_new_tokens=self.settings.llm_max_tokens,
            temperature=max(self.settings.llm_temperature, 0.01),
        )


class MockProvider(BaseLLMProvider):
    """
    Deterministic, offline provider used for local development, CI, and
    demos where no external API key is configured. It performs simple
    extractive summarization of the provided context so the pipeline is
    fully runnable end-to-end without any network access.
    """

    name = "mock"

    def generate(self, prompt: str) -> str:
        # Extract the context section for a lightweight extractive response.
        try:
            context_section = prompt.split("--- CONTEXT START ---")[1].split("--- CONTEXT END ---")[0]
            question = prompt.split("Question:")[1].split("\n\n")[0].strip()
        except IndexError:
            return "I don't have enough evidence in the uploaded documents to answer this confidently."

        snippets = [block.strip() for block in context_section.strip().split("\n\n") if block.strip()]
        if not snippets:
            return "I don't have enough evidence in the uploaded documents to answer this confidently."

        best_snippet = snippets[0]
        # Strip the "[Context N | ...]" header line if present.
        lines = best_snippet.splitlines()
        body = "\n".join(lines[1:]) if lines and lines[0].startswith("[Context") else best_snippet
        excerpt = body.strip()[:600]

        return (
            f"Based on the uploaded documents, here is the most relevant information regarding "
            f"'{question}':\n\n{excerpt}\n\n"
            f"(This is a mock-provider extractive answer. Configure a real LLM_PROVIDER for "
            f"natural-language generation.)"
        )


_PROVIDER_REGISTRY: dict[str, type[BaseLLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "groq": GroqProvider,
    "huggingface": HuggingFaceProvider,
    "mock": MockProvider,
}


class LLMClient:
    """Facade that selects and invokes the configured LLM provider."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        provider_cls = _PROVIDER_REGISTRY.get(self.settings.llm_provider, MockProvider)
        self.provider: BaseLLMProvider = provider_cls(self.settings)
        logger.info(f"LLM provider initialized: {self.provider.name} (model={self.settings.llm_model_name})")

    def generate_answer(self, question: str, context_chunks: list[RetrievedChunk]) -> LLMResponse:
        prompt = build_prompt(question, context_chunks)
        start = time.perf_counter()

        try:
            answer = self.provider.generate(prompt)
        except Exception as exc:
            logger.error(f"LLM provider '{self.provider.name}' failed: {exc}")
            answer = (
                "The language model provider is currently unavailable, so a grounded answer "
                "could not be generated. Please try again later."
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"LLM generation via '{self.provider.name}' took {elapsed_ms:.2f}ms")

        # Rough token estimates (whitespace word count) purely for metrics;
        # not a substitute for a real tokenizer.
        prompt_tokens_estimate = len(prompt.split())
        completion_tokens_estimate = len(answer.split())

        return LLMResponse(
            answer=answer,
            provider=self.provider.name,
            model=self.settings.llm_model_name,
            latency_ms=elapsed_ms,
            prompt_tokens_estimate=prompt_tokens_estimate,
            completion_tokens_estimate=completion_tokens_estimate,
        )
