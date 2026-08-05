"""Shared helpers for Harmony batch construction and batched completion.

Runtime configuration lives in `llama_index.core.Settings`, populated once by
`__main__`. Every key is optional: `setting()` falls back to the upper-case
constant owned by the script that consumes the value.

    Settings key            consumer                default
    ----------------------  ----------------------  ----------------------------
    batched_llm             LLMBatchRunner          (required)
    planner_llm             LiteratureRetriever,    (required to plan anything)
                            SQLStore
    prompt_dir              utils.prompt_path       utils.PROMPT_DIR
    reasoning_mode          both builders           utils.REASONING_MODE
    max_retries             LLMBatchRunner          llm_batch.MAX_RETRIES
    prefill_token_budget    LLMBatchRunner          llm_batch.PREFILL_TOKEN_BUDGET
    max_prompt_tokens       LLMBatchRunner          llm_batch.MAX_PROMPT_TOKENS
    context_window          LLMBatchRunner          llm_batch.CONTEXT_WINDOW
    max_output_tokens       LLMBatchRunner          llm_batch.MAX_OUTPUT_TOKENS
    max_fulltext_tokens     FulltextBuilder         fulltext_builder.MAX_FULLTEXT_TOKENS
    max_fill_rounds         DatasetBuilder          dataset_builder.MAX_FILL_ROUNDS
    verdict_max_tokens      DatasetBuilder          dataset_builder.VERDICT_MAX_TOKENS
    db_path                 SQLStore                sql_store.DB_PATH
                            every workflow          unset: no store, nothing reused
    max_rows                SQLStore                sql_store.MAX_ROWS
    sql_retries             SQLStore                sql_store.SQL_RETRIES
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

from llama_index.core import Settings
from pydantic import BaseModel

PROMPT_DIR = Path('prompts')  # root holding every prompt template
REASONING_MODE = 'low'        # harmony header value

T = TypeVar('T')


def setting(name: str, default: T) -> T:
    """Read one runtime knob; an unset or null `Settings` key keeps `default`."""
    value = getattr(Settings, name, None)
    return default if value is None else value


def prompt_path(relative: str) -> Path:
    """Resolve a template path such as 'error/correcting.json' under the prompt root."""
    return Path(setting('prompt_dir', PROMPT_DIR)) / relative


def iter_token_chunks(
    token_lists: Sequence[list[int]],
    prefill_token_budget: int,
    max_prompt_tokens: int,
) -> Iterator[list[list[int]]]:
    """Yield consecutive groups whose summed input tokens stay within budget."""
    chunk: list[list[int]] = []
    accum = 0
    for tokens in token_lists:
        size = len(tokens)
        if size > max_prompt_tokens:
            raise ValueError(f'Single prompt of {size} tokens exceeds limit {max_prompt_tokens}')
        if chunk and accum + size > prefill_token_budget:
            yield chunk
            chunk, accum = [], 0
        chunk.append(tokens)
        accum += size
    if chunk:
        yield chunk


def calculate_output_tokens(
    prompts: Sequence[Sequence[int]],
    context_window: int,
    max_output_tokens: int,
) -> int:
    """Generation allowance keeping `longest prompt + output` inside the window."""
    if not prompts:
        raise ValueError('`prompts` is empty')
    longest = max(len(p) for p in prompts)
    available = context_window - longest
    if available <= 0:
        raise ValueError(
            f'Longest prompt ({longest} tokens) leaves no room for generation '
            f'in a {context_window}-token context window'
        )
    return min(max_output_tokens, available)


def sorted_together(
    *iterables: Iterable[Any],
    key: Callable[[tuple], Any] | None = None,
    reverse: bool = False,
) -> tuple[list, ...]:
    """Sort multiple same-length iterables in lockstep by `key(row_tuple)`."""
    rows = sorted(zip(*iterables, strict=True), key=key, reverse=reverse)
    if not rows:
        return tuple([] for _ in iterables)
    return tuple(map(list, zip(*rows)))


def unshared_deepcopy(obj: Any) -> Any:
    """Deep-copy containers without memoization so shared references become independent."""
    if isinstance(obj, list):
        return [unshared_deepcopy(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(unshared_deepcopy(item) for item in obj)
    if isinstance(obj, dict):
        return {unshared_deepcopy(k): unshared_deepcopy(v) for k, v in obj.items()}
    return obj


def get_schema_delimiters(schema_model: type[BaseModel]) -> tuple[str, str]:
    is_array = schema_model.model_json_schema().get('type') == 'array'
    return ('[', ']') if is_array else ('{', '}')