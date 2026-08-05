"""Batched completion runner for Harmony-format conversations."""

from collections.abc import Callable, Hashable
from typing import Protocol, runtime_checkable

from llama_index.core import Settings
from pydantic import BaseModel, Field

import utils
from harmony_batch import CompletionLike, HarmonyConversationBatch

CONTEXT_WINDOW = 131_072        # prompt + generation
MAX_PROMPT_TOKENS = 65_536      # input cap per request
MAX_OUTPUT_TOKENS = 32_768      # generation cap per request
PREFILL_TOKEN_BUDGET = 262_144  # summed input tokens per batched call
MAX_RETRIES = 2                 # self-correction rounds after the first attempt
LLM_TEMPERATURE = 1.0
LLM_TIMEOUT = 3600.0            # seconds, per request
RETRY_TEMPLATE = 'error/correcting.json'

Key = Hashable
ExtraBody = dict[str, object]
ProgressFn = Callable[[int, int], None]


@runtime_checkable
class BatchLLM(Protocol):
    async def acomplete(
        self,
        prompt: list[list[int]],
        max_tokens: int,
        extra_body: ExtraBody,
    ) -> CompletionLike: ...


class BatchResult(BaseModel):
    """Key-indexed outcome. Nothing here is positional.

    outputs     usable text per key, including substituted fallbacks
    retries     strict path only: self-correction prompt per failed key
    unresolved  keys whose text in `outputs` is a substituted fallback
    dropped     keys whose prompt exceeded the size limit and was never sent
    """

    outputs: dict[Key, str] = Field(default_factory=dict)
    retries: dict[Key, str] = Field(default_factory=dict)
    unresolved: list[Key] = Field(default_factory=list)
    dropped: list[Key] = Field(default_factory=list)


class LLMBatchRunner:
    def __init__(self) -> None:
        self.llm: BatchLLM = Settings.batched_llm
        self.max_retries = utils.setting('max_retries', MAX_RETRIES)
        self.prefill_token_budget = utils.setting('prefill_token_budget', PREFILL_TOKEN_BUDGET)
        self.max_prompt_tokens = utils.setting('max_prompt_tokens', MAX_PROMPT_TOKENS)
        self.context_window = utils.setting('context_window', CONTEXT_WINDOW)
        self.max_output_tokens = utils.setting('max_output_tokens', MAX_OUTPUT_TOKENS)
        self.retry_template_path = utils.prompt_path(RETRY_TEMPLATE)

    async def run(
        self,
        batch: HarmonyConversationBatch,
        keys: list[Key] | None = None,
        *,
        output_schema: type[BaseModel] | None = None,
        extra_body: ExtraBody | None = None,
        max_tokens: int | None = None,
        fallback_text: str | None = None,
        prefix: str = '',
        suffix: str = '',
        on_progress: ProgressFn | None = None,
    ) -> BatchResult:
        """One pass over the batch.

        `fallback_text=None` is the strict path: unparseable choices land in
        `retries` carrying a self-correction prompt. Otherwise they collapse into
        `outputs` as the fallback and their keys are listed in `unresolved`.

        Prompts at or above `max_prompt_tokens` are dropped and never sent.
        """
        result = BatchResult()

        prompts, ordered_keys = batch.to_prompts(keys)
        if not prompts:
            return result

        limit = self.max_prompt_tokens
        pairs = list(zip(prompts, ordered_keys, strict=True))
        result.dropped = [key for prompt, key in pairs if len(prompt) >= limit]
        pairs = [(prompt, key) for prompt, key in pairs if len(prompt) < limit]
        if not pairs:
            return result

        prompts = [prompt for prompt, _ in pairs]
        ordered_keys = [key for _, key in pairs]

        # longest prompt overall is the worst case for every chunk
        output_tokens = (
            max_tokens
            if max_tokens is not None
            else utils.calculate_output_tokens(
                prompts, self.context_window, self.max_output_tokens
            )
        )

        offset = 0
        for chunk in utils.iter_token_chunks(
            prompts, self.prefill_token_budget, self.max_prompt_tokens
        ):
            chunk_keys = ordered_keys[offset:offset + len(chunk)]
            offset += len(chunk)

            completion = await self.llm.acomplete(
                prompt=chunk, max_tokens=output_tokens, extra_body=extra_body or {}
            )
            choices = HarmonyConversationBatch.completion_to_results(
                completion,
                output_schema=output_schema,
                fallback_text=fallback_text,
                prefix=prefix,
                suffix=suffix,
            )
            if len(choices) != len(chunk_keys):
                raise RuntimeError(
                    f'{len(choices)} completions returned for {len(chunk_keys)} prompts; '
                    'refusing to continue with misaligned keys'
                )

            for key, choice in zip(chunk_keys, choices, strict=True):
                if choice.ok:
                    result.outputs[key] = choice.text
                elif fallback_text is None:
                    result.retries[key] = choice.text
                else:
                    result.outputs[key] = choice.text
                    result.unresolved.append(key)

            if on_progress is not None:
                on_progress(offset, len(prompts))

        return result

    async def run_with_retries(
        self,
        batch: HarmonyConversationBatch,
        keys: list[Key] | None = None,
        *,
        output_schema: type[BaseModel] | None = None,
        extra_body: ExtraBody | None = None,
        max_tokens: int | None = None,
        fallback_text: str = '',
        prefix: str = '\n',
        suffix: str = '\n\n',
        on_progress: ProgressFn | None = None,
    ) -> BatchResult:
        """Re-run failing keys with a self-correction turn appended.

        Failing conversations are rewound to their state on entry each round, so
        error turns do not accumulate. The returned `retries` is always empty:
        the final attempt runs with `fallback_text`, so anything still failing is
        reported through `unresolved`.
        """
        start = batch.checkpoint()
        total = BatchResult()
        pending = list(batch.conversation_map) if keys is None else list(keys)

        for attempt in range(self.max_retries + 1):
            is_final = attempt == self.max_retries
            result = await self.run(
                batch,
                pending,
                output_schema=output_schema,
                extra_body=extra_body,
                max_tokens=max_tokens,
                fallback_text=fallback_text if is_final else None,
                prefix=prefix,
                suffix=suffix,
                on_progress=on_progress,
            )
            total.outputs.update(result.outputs)
            total.dropped.extend(result.dropped)
            total.unresolved.extend(result.unresolved)

            pending = list(result.retries)  # always empty on the final attempt
            if not pending:
                break

            batch.rewind_to(start, keys=pending)
            batch.append_texts(
                [result.retries[key] for key in pending], keys=pending, roles='assistant'
            )
            batch.append_template_file(self.retry_template_path, keys=pending)

        return total