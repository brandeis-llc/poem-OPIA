"""Shared LLM provider abstraction.

Provides a uniform interface for text generation across
HuggingFace (local GPU) and LiteLLM (API) backends.
Both single-prompt and multi-turn message interfaces are
supported.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import warnings

import jinja2
import torch
from transformers import pipeline


class LLMProvider(ABC):
    """Abstract base class for language model providers."""

    @abstractmethod
    def generate(self, prompt: str, **override_params) -> str:
        """Generate a text completion for a single prompt.

        Args:
            prompt: The input text prompt.
            **override_params: Parameters to override defaults.

        Returns:
            The generated text as a string.
        """

    def generate_batch(
        self, prompts: List[str], **override_params,
    ) -> List[str]:
        """Batch generation (sequential fallback).

        Subclasses can override for concurrent execution.
        """
        return [
            self.generate(prompt, **override_params)
            for prompt in prompts
        ]

    # ── multi-turn message interface ──

    def generate_messages(
        self,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        **override_params,
    ) -> str:
        """Generate from a full message list.

        Default implementation flattens messages into a single
        prompt and delegates to :meth:`generate`.

        Args:
            messages: list of ``{"role": ..., "content": ...}``
            system: optional system prompt string
            **override_params: forwarded to the underlying API

        Returns:
            Generated text as a string.
        """
        parts = []
        if system:
            parts.append(f"[system]\n{system}")
        for m in messages:
            parts.append(f"[{m['role']}]\n{m['content']}")
        return self.generate('\n\n'.join(parts), **override_params)

    def generate_messages_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        system: Optional[str] = None,
        **override_params,
    ) -> List[str]:
        """Batch message generation (sequential fallback).

        Subclasses can override for concurrent execution.
        """
        return [
            self.generate_messages(msgs, system, **override_params)
            for msgs in messages_list
        ]


# ── HuggingFace (local GPU) ─────────────────────────────


class HuggingFaceProvider(LLMProvider):
    """Provider for local Hugging Face models."""

    def __init__(
        self, model_id: str,
        generation_params: dict = None, **kwargs,
    ):
        print(f"Loading model {model_id}")
        warnings.filterwarnings(
            "ignore",
            message=".*sequentially on GPU.*",
            category=UserWarning,
        )

        self.generation_params = generation_params or {
            "max_new_tokens": 1000,
            "temperature": 0.1,
            "top_p": 0.9,
            "do_sample": True,
        }

        model_kwargs = {
            "dtype": torch.bfloat16,
            "device_map": "cuda:0",
            "trust_remote_code": True,
        }
        safe_kwargs = ["load_in_8bit", "load_in_4bit"]
        for key, value in kwargs.items():
            if key in safe_kwargs:
                model_kwargs[key] = value

        try:
            self.pipeline = pipeline(
                "text-generation",
                model=model_id,
                **model_kwargs,
            )
            print(f"Successfully loaded {model_id}")
            if torch.cuda.is_available():
                mem = torch.cuda.memory_allocated() / 1e9
                print(f"Memory allocated: ~{mem:.1f}GB")
        except Exception as e:
            print(f"Failed to load {model_id}: {e}")
            raise

    def _prepare_params(self, override_params):
        """Merge defaults with overrides and sanitise."""
        params = {**self.generation_params, **override_params}

        # Map API-style param to HF equivalent
        if "max_tokens" in params:
            params.setdefault(
                "max_new_tokens", params.pop("max_tokens"),
            )

        # Drop API-only / unsupported keys
        filtered = {
            k: v for k, v in params.items()
            if v is not None and k not in ("reasoning_effort",)
        }

        is_sampling = filtered.get("do_sample", False)
        sampling_keys = [
            "temperature", "top_p", "top_k",
            "typical_p", "epsilon_cutoff", "eta_cutoff",
        ]

        if not is_sampling:
            for k in sampling_keys:
                filtered.pop(k, None)
        else:
            temp = filtered.get("temperature", 1.0)
            if temp <= 0.0:
                filtered["do_sample"] = False
                for k in sampling_keys:
                    filtered.pop(k, None)

        tok = self.pipeline.tokenizer
        if "eos_token_id" not in filtered:
            if getattr(tok, "eos_token_id", None) is not None:
                filtered["eos_token_id"] = tok.eos_token_id
        if filtered.get("pad_token_id") is None:
            if getattr(tok, "eos_token_id", None) is not None:
                filtered["pad_token_id"] = tok.eos_token_id

        return filtered

    def generate(self, prompt: str, **override_params) -> str:
        filtered = self._prepare_params(override_params)
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            outputs = self.pipeline(prompt, **filtered)
            text = outputs[0]["generated_text"][len(prompt):]
            return text.strip()

        except RuntimeError as e:
            msg = str(e)
            if any(s in msg.lower() for s in (
                "cuda", "device-side assert", "probability tensor",
            )):
                print(f"CUDA/probability error: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    torch.cuda.synchronize()
                return '[]'
            print(f"Runtime error: {e}")
            return '[]'
        except TimeoutError:
            print("Generation timeout")
            return '[]'
        except Exception as e:
            print(f"Unexpected generation error: {e}")
            return '[]'

    # ── multi-turn via chat template ──

    def _apply_chat_template(self, msgs, system=None):
        """Apply tokenizer chat template with fallbacks.

        Handles models that reject system role (Gemma) or
        enable_thinking (non-Qwen).  Probes once on init
        would be cleaner, but the retry approach keeps the
        code simple for the small number of models we use.
        """
        tmpl_kwargs = {
            'tokenize': False,
            'add_generation_prompt': True,
            'enable_thinking': False,
        }

        for attempt in range(3):
            try:
                return (
                    self.pipeline.tokenizer
                    .apply_chat_template(
                        msgs, **tmpl_kwargs,
                    )
                )
            except (
                jinja2.exceptions.TemplateError,
                TypeError,
            ) as e:
                err = str(e).lower()
                changed = False
                if 'system' in err:
                    msgs = [
                        m for m in msgs
                        if m['role'] != 'system'
                    ]
                    if system and msgs \
                            and msgs[0]['role'] == 'user':
                        msgs[0] = {
                            'role': 'user',
                            'content': (
                                system + '\n\n'
                                + msgs[0]['content']
                            ),
                        }
                    changed = True
                if 'enable_thinking' in err:
                    tmpl_kwargs.pop(
                        'enable_thinking', None,
                    )
                    changed = True
                if not changed:
                    raise
        raise RuntimeError(
            "Chat template failed after retries"
        )

    def generate_messages(
        self, messages, system=None, **override_params,
    ) -> str:
        msgs = list(messages)
        if system:
            msgs.insert(
                0, {"role": "system", "content": system},
            )
        prompt = self._apply_chat_template(msgs, system)
        return self.generate(prompt, **override_params)


# ── LiteLLM (API) ───────────────────────────────────────


class LiteLLMProvider(LLMProvider):
    """Provider for API-based LLMs via LiteLLM.

    Supports OpenAI, Anthropic, Google, Ollama, and 100+
    other providers through litellm's unified interface.
    """

    def __init__(
        self, model_id: str,
        generation_params: dict = None,
        max_workers: int = 10,
    ):
        try:
            import litellm
            from litellm import batch_completion, completion
            self.completion = completion
            self.batch_completion = batch_completion
            litellm.drop_params = True
        except ImportError:
            raise ImportError(
                "LiteLLM is required for API-based providers. "
                "Install it with: pip install litellm"
            )

        self.model_id = model_id
        self.generation_params = generation_params or {
            "temperature": 0.1,
            "max_tokens": 1000,
        }
        self.max_workers = max_workers

        print(
            f"Initializing LiteLLM provider for model: "
            f"{model_id}"
        )
        print(f"Batch processing: max_workers={max_workers}")

    # OpenAI reasoning model prefixes — only accept
    # temperature=1 and use max_completion_tokens.
    _REASONING_PREFIXES = (
        'o1', 'o3', 'o4', 'gpt-5',
    )

    def _is_openai_model(self) -> bool:
        """Detect OpenAI models by provider prefix or slug."""
        if self.model_id.startswith('openai/'):
            return True
        slug = self.model_id.split('/')[-1]
        return any(
            slug.startswith(p)
            for p in ('gpt-', 'o1', 'o3', 'o4')
        )

    def _is_reasoning_model(self) -> bool:
        """Detect OpenAI reasoning models by model ID."""
        slug = self.model_id.split('/')[-1]
        return any(
            slug.startswith(p) for p in self._REASONING_PREFIXES
        )

    def _filter_params(self, params: dict) -> dict:
        api_incompatible = {
            "do_sample", "eos_token_id", "pad_token_id",
            "top_k",
        }
        filtered = {
            k: v for k, v in params.items()
            if k not in api_incompatible and v is not None
        }
        if "max_new_tokens" in filtered:
            filtered["max_tokens"] = filtered.pop(
                "max_new_tokens"
            )

        if self._is_reasoning_model():
            # Reasoning models only accept temperature=1.
            filtered.pop("temperature", None)
            filtered.pop("top_p", None)

        # OpenAI rejects having both max_tokens and
        # max_completion_tokens. Use only the one the
        # provider expects.
        if self._is_openai_model():
            mt = filtered.pop("max_tokens", None)
            if mt is not None:
                filtered.setdefault(
                    "max_completion_tokens", mt,
                )
        return filtered

    def generate(self, prompt: str, **override_params) -> str:
        params = {**self.generation_params, **override_params}
        filtered = self._filter_params(params)

        try:
            response = self.completion(
                model=self.model_id,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                **filtered,
            )
            text = response.choices[0].message.content
            if hasattr(response, 'usage'):
                u = response.usage
                print(
                    f"Tokens — in: {u.prompt_tokens}, "
                    f"out: {u.completion_tokens}"
                )
            return text.strip()

        except Exception as e:
            print(f"API error: {e}")
            return '[]'

    def generate_batch(
        self, prompts: List[str], **override_params,
    ) -> List[str]:
        if not prompts:
            return []

        params = {**self.generation_params, **override_params}
        filtered = self._filter_params(params)

        try:
            messages_list = [
                [{"role": "user", "content": p}]
                for p in prompts
            ]
            responses = self.batch_completion(
                model=self.model_id,
                messages=messages_list,
                max_workers=self.max_workers,
                **filtered,
            )

            results = []
            for resp in responses:
                try:
                    results.append(
                        resp.choices[0].message.content.strip()
                    )
                except (AttributeError, IndexError) as e:
                    print(f"Skipping failed batch item: {e}")
                    results.append('[]')
            return results

        except Exception as e:
            print(
                f"Batch error: {e}, falling back to sequential"
            )
            return [
                self.generate(p, **override_params)
                for p in prompts
            ]

    # ── multi-turn message interface ──

    def generate_messages(
        self, messages, system=None, **override_params,
    ) -> str:
        params = {**self.generation_params, **override_params}
        filtered = self._filter_params(params)

        full_messages = list(messages)
        if system:
            full_messages.insert(
                0, {"role": "system", "content": system},
            )

        try:
            response = self.completion(
                model=self.model_id,
                messages=full_messages,
                **filtered,
            )
            content = response.choices[0].message.content
            if content is None:
                print(
                    f"Warning: None content from "
                    f"{self.model_id} — response: "
                    f"{response.choices[0].message}"
                )
                content = ''
            if hasattr(response, 'usage'):
                u = response.usage
                print(
                    f"Tokens — in: {u.prompt_tokens}, "
                    f"out: {u.completion_tokens}"
                )
            return content.strip()

        except Exception as e:
            print(f"API error (messages): {e}")
            return ''

    def generate_messages_batch(
        self, messages_list, system=None, **override_params,
    ) -> List[str]:
        if not messages_list:
            return []

        params = {**self.generation_params, **override_params}
        filtered = self._filter_params(params)

        batch = []
        for msgs in messages_list:
            full = list(msgs)
            if system:
                full.insert(
                    0, {"role": "system", "content": system},
                )
            batch.append(full)

        try:
            responses = self.batch_completion(
                model=self.model_id,
                messages=batch,
                max_workers=self.max_workers,
                **filtered,
            )
            results = []
            for resp in responses:
                if isinstance(resp, Exception):
                    print(f"Batch item failed: {resp}")
                    results.append('')
                    continue
                try:
                    content = resp.choices[0].message.content
                    results.append((content or '').strip())
                except (AttributeError, IndexError) as e:
                    print(f"Skipping failed batch item: {e}")
                    results.append('')
            return results

        except Exception as e:
            print(
                f"Batch error: {e}, falling back to sequential"
            )
            return [
                self.generate_messages(
                    m, system, **override_params,
                )
                for m in messages_list
            ]
