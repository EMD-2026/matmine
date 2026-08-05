"""Keyed Harmony-format conversation batches for gpt-oss models."""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple, Protocol, Self

from pydantic import BaseModel
from openai_harmony import (
    Conversation, HarmonyEncoding, HarmonyEncodingName, Message, Role,
    load_harmony_encoding,
)

from utils import get_schema_delimiters, sorted_together, unshared_deepcopy

# Works only for openai/gpt-oss-20b & openai/gpt-oss-120b (Harmony format)
ChatRole = Literal['system', 'developer', 'user', 'assistant', 'tool']
ChatMessage = dict[str, str]
ChatMessages = list[ChatMessage]

logger = logging.getLogger(__name__)

RETRY_MARKER = '# Error encountered during response'

RETRY_ON_TRUNCATION = (
    f'\n{RETRY_MARKER}\n'
    'Generation stopped prematurely due to length limits.\n\n'
    '# Additional instruction\n- Try reasoning step-by-step but keep it brief.\n\n'
)
RETRY_ON_CHANNEL_VIOLATION = (
    f'\n{RETRY_MARKER}\n'
    'Format non-compliance detected.\n\n'
    '# Additional instruction\n- Follow the rule of valid channels: analysis, final.\n\n'
)
RETRY_ON_INVALID_JSON = (
    f'\n{RETRY_MARKER}\n'
    'Invalid JSON syntax detected.\n\n'
    '# Additional instruction\n- Ensure the output is a valid JSON object.\n\n'
    'Here is the incomplete response.\n\n{partial}\n\n'
)


class CompletionChoice(Protocol):
    text: str
    finish_reason: str


class RawCompletion(Protocol):
    choices: Sequence[CompletionChoice]


class CompletionLike(Protocol):
    raw: RawCompletion


class ChoiceResult(NamedTuple):
    """Parsed choice. When `ok` is False, `text` is a retry prompt or the fallback."""

    text: str
    ok: bool


class ChoiceParseFailure(Exception):
    """A completion choice could not be parsed; carries a retry prompt for the model."""

    def __init__(self, retry_prompt: str) -> None:
        super().__init__(retry_prompt)
        self.retry_prompt = retry_prompt


@cache
def _harmony_encoding() -> HarmonyEncoding:
    # lazy: avoids vocab download at import time
    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


class HarmonyConversationBatch:
    """Keyed batch of Harmony-format conversations for gpt-oss models.

    Builds conversations from templates, renders them into completion prompts,
    and feeds parsed (or self-correcting retry) completions back into each
    conversation for iterative generate-validate loops.
    """

    _VALID_ROLES: ClassVar[frozenset[str]] = frozenset(
        ('system', 'developer', 'user', 'assistant', 'tool')
    )
    # as they appear after decoding with special tokens stripped
    _FINAL_PREFIX: ClassVar[str] = 'final'
    _FINAL_MARKER: ClassVar[str] = 'assistantfinal'

    def __init__(
        self,
        conversations: list[ChatMessages],
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> None:
        self._validate_conversations(conversations)
        conversations = unshared_deepcopy(conversations)
        if template_vars:
            self._render_templates(conversations, template_vars)

        keys = list(range(len(conversations))) if keys is None else unshared_deepcopy(keys)
        self._validate_keys(keys, expected_len=len(conversations))
        self.conversation_map: dict[Any, ChatMessages] = dict(
            zip(keys, conversations, strict=True)
        )

    @classmethod
    def encoding(cls) -> HarmonyEncoding:
        return _harmony_encoding()

    @classmethod
    def count_tokens(cls, text: str) -> int:
        return len(cls.encoding().encode(text, disallowed_special=()))

    @classmethod
    def from_template_file(
        cls,
        json_path: str | Path,
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> Self:
        """Replicate one template conversation across the batch implied by list vars."""
        messages = cls._load_template(json_path)
        batch_size = max(cls._list_lengths(template_vars), default=1)
        return cls([messages] * batch_size, keys, **template_vars)

    @staticmethod
    def _load_template(json_path: str | Path) -> ChatMessages:
        with open(json_path, encoding='utf-8') as f:
            return json.load(f)['messages']

    @classmethod
    def _validate_conversations(cls, conversations: list[ChatMessages]) -> None:
        if not isinstance(conversations, list):
            raise TypeError('`conversations` must be a list of message lists')
        for messages in conversations:
            for message in messages:
                if message.get('role') not in cls._VALID_ROLES:
                    raise ValueError(f'Invalid role: {message.get("role")!r}')
                if not isinstance(message.get('content'), str):
                    raise TypeError('Message `content` must be a string')

    @staticmethod
    def _validate_keys(keys: list, expected_len: int) -> None:
        if len(keys) != len(set(keys)):
            raise ValueError('`keys` contains duplicate keys')
        if len(keys) != expected_len:
            raise ValueError(f'{len(keys)} keys given for {expected_len} conversations')

    @staticmethod
    def _list_lengths(template_vars: dict[str, str | list[str]]) -> set[int]:
        return {len(v) for v in template_vars.values() if isinstance(v, list)}

    @classmethod
    def _render_templates(
        cls,
        conversations: list[ChatMessages],
        template_vars: dict[str, str | list[str]],
    ) -> None:
        # in-place; list vars indexed per conversation, scalars shared
        lengths = cls._list_lengths(template_vars)
        if len(lengths) > 1:
            raise ValueError('List values in `template_vars` have unequal lengths')
        if lengths and lengths != {len(conversations)}:
            raise ValueError('List values in `template_vars` must match `conversations` length')

        for i, messages in enumerate(conversations):
            variables = {
                k: v[i] if isinstance(v, list) else v for k, v in template_vars.items()
            }
            for message in messages:
                message['content'] = message['content'].format(**variables)

    def _resolve_keys(self, keys: list | None) -> list:
        return list(self.conversation_map.keys()) if keys is None else keys

    @staticmethod
    def _broadcast(value: Any, size: int) -> list:
        return value if isinstance(value, list) else [value] * size

    def checkpoint(self) -> dict[Any, int]:
        """Record the current message count per key, for use with `rewind_to`."""
        return {key: len(messages) for key, messages in self.conversation_map.items()}

    def rewind_to(self, checkpoint: Mapping[Any, int], keys: list | None = None) -> None:
        """Drop messages appended since `checkpoint`.

        Only valid when messages were appended, not edited in place -- i.e. when
        every `append_texts` call since the checkpoint passed an explicit role.
        """
        for key in self._resolve_keys(keys):
            count = checkpoint[key]
            messages = self.conversation_map[key]
            if len(messages) < count:
                raise ValueError(
                    f'Conversation {key!r} has {len(messages)} messages, '
                    f'fewer than its checkpoint of {count}'
                )
            del messages[count:]

    def append_texts(
        self,
        texts: str | list[str],
        keys: list | None = None,
        roles: ChatRole | list[ChatRole] | None = None,
    ) -> None:
        """With roles: append new messages. Without: extend each last assistant message."""
        keys = self._resolve_keys(keys)
        texts = self._broadcast(texts, len(keys))
        if len(texts) != len(keys):
            raise ValueError(f'`texts` length ({len(texts)}) != `keys` length ({len(keys)})')

        if roles is None:
            for key, text in zip(keys, texts, strict=True):
                last_message = self.conversation_map[key][-1]
                if last_message['role'] != 'assistant':
                    raise ValueError(f'Last message for key {key!r} is not an assistant message')
                last_message['content'] += text
            return

        roles = self._broadcast(roles, len(texts))
        if len(roles) != len(texts):
            raise ValueError(f'`roles` length ({len(roles)}) != `texts` length ({len(texts)})')
        self.append_conversations(
            [[{'role': role, 'content': text}] for role, text in zip(roles, texts)], keys
        )

    def append_template_file(
        self,
        json_path: str | Path,
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> None:
        self.append_messages(self._load_template(json_path), keys, **template_vars)

    def append_message(
        self,
        message: ChatMessage,
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> None:
        self.append_messages([message], keys, **template_vars)

    def append_messages(
        self,
        messages: ChatMessages,
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> None:
        keys = self._resolve_keys(keys)
        self.append_conversations([messages] * len(keys), keys, **template_vars)

    def append_conversations(
        self,
        conversations: list[ChatMessages],
        keys: list | None = None,
        **template_vars: str | list[str],
    ) -> None:
        keys = self._resolve_keys(keys)
        self._validate_keys(keys, expected_len=len(conversations))
        self._validate_conversations(conversations)

        conversations = unshared_deepcopy(conversations)
        if template_vars:
            self._render_templates(conversations, template_vars)

        for key, messages in zip(keys, conversations, strict=True):
            self.conversation_map[key].extend(messages)

    def to_prompts(
        self,
        keys: list | None = None,
        as_text: bool = False,
        sort_by_length: bool = True,
    ) -> tuple[list[str] | list[list[int]], list]:
        if not self.conversation_map:
            return [], []

        keys = self._resolve_keys(keys)
        encoding = self.encoding()
        prompts = []
        for key in keys:
            conversation = Conversation.from_messages([
                Message.from_role_and_content(Role[msg['role'].upper()], msg['content'])
                for msg in self.conversation_map[key]
            ])
            tokens = encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
            prompts.append(encoding.decode(tokens) if as_text else tokens)

        if sort_by_length:
            return sorted_together(prompts, keys, key=lambda pair: len(pair[0]))
        return prompts, keys

    @classmethod
    def _extract_final_channel(cls, text: str) -> str | None:
        if cls._FINAL_MARKER in text:
            return text.rsplit(cls._FINAL_MARKER, 1)[-1]
        if text.startswith(cls._FINAL_PREFIX):
            return text.removeprefix(cls._FINAL_PREFIX)
        return None

    @staticmethod
    def _make_extractor(output_schema: type[BaseModel] | None) -> Callable[[str], str]:
        if output_schema is None:
            return lambda text: text
        opener, closer = get_schema_delimiters(output_schema)

        def extract(text: str) -> str:
            payload = text[text.find(opener): text.rfind(closer) + 1]
            return output_schema.model_validate_json(payload).model_dump_json()
        return extract

    @classmethod
    def _parse_choice(
        cls,
        choice: CompletionChoice,
        extract: Callable[[str], str],
        *,
        require_channel: bool,
    ) -> str:
        """Parse one choice, raising `ChoiceParseFailure` with a retry prompt.

        `require_channel=False` tolerates a missing channel marker and parses the
        raw text instead.
        """
        if choice.finish_reason != 'stop':
            raise ChoiceParseFailure(RETRY_ON_TRUNCATION)

        final_text = cls._extract_final_channel(choice.text)
        if final_text is None:
            if require_channel:
                raise ChoiceParseFailure(RETRY_ON_CHANNEL_VIOLATION)
            final_text = choice.text

        try:
            return extract(final_text)
        except Exception as exc:
            compact = ' '.join(final_text.split())
            raise ChoiceParseFailure(RETRY_ON_INVALID_JSON.format(partial=compact)) from exc

    @classmethod
    def completion_to_results(
        cls,
        completion: CompletionLike,
        output_schema: type[BaseModel] | None = None,
        fallback_text: str | None = None,
        prefix: str = '',
        suffix: str = '',
    ) -> list[ChoiceResult]:
        """Parse each choice into a `ChoiceResult`.

        `fallback_text=None` is the strict path: a failure yields an unwrapped
        self-correction prompt. Otherwise a failure yields the wrapped fallback,
        and a missing channel marker is tolerated.
        """
        extract = cls._make_extractor(output_schema)
        strict = fallback_text is None
        results: list[ChoiceResult] = []
        for choice in completion.raw.choices:
            try:
                parsed = cls._parse_choice(choice, extract, require_channel=strict)
            except ChoiceParseFailure as failure:
                if strict:
                    results.append(ChoiceResult(failure.retry_prompt, ok=False))
                else:
                    logger.warning('Unparseable choice, using fallback:\n%s', choice.text)
                    results.append(ChoiceResult(prefix + fallback_text + suffix, ok=False))
            else:
                results.append(ChoiceResult(prefix + parsed + suffix, ok=True))
        return results

    @classmethod
    def completion_to_texts(
        cls,
        completion: CompletionLike,
        output_schema: type[BaseModel] | None = None,
        fallback_text: str | None = None,
        prefix: str = '',
        suffix: str = '',
    ) -> list[str]:
        """Text-only view of `completion_to_results`."""
        return [
            result.text
            for result in cls.completion_to_results(
                completion, output_schema, fallback_text, prefix, suffix
            )
        ]

    def append_completion(
        self,
        completion: CompletionLike,
        keys: list | None = None,
        roles: ChatRole | list[ChatRole] | None = None,
        output_schema: type[BaseModel] | None = None,
        fallback_text: str | None = None,
        prefix: str = '',
        suffix: str = '',
    ) -> None:
        texts = self.completion_to_texts(
            completion, output_schema, fallback_text, prefix, suffix
        )
        self.append_texts(texts, keys, roles)

    def __copy__(self) -> Self:
        copied = self.__class__.__new__(self.__class__)
        copied.__dict__.update(self.__dict__)
        return copied

    def __deepcopy__(self, memo: dict) -> Self:
        copied = self.__copy__()
        memo[id(self)] = copied
        copied.conversation_map = unshared_deepcopy(self.conversation_map)
        return copied


if __name__ == '__main__':
    from types import SimpleNamespace as NS
    from pydantic import create_model

    Answer = create_model('Answer', city=(str, ...), country=(str, ...))

    template = [
        {'role': 'system', 'content': 'Reply ONLY as JSON: {{"city": "...", "country": "..."}}'},
        {'role': 'user', 'content': 'What is the capital of {country}?'},
    ]
    countries = ['France', 'Japan']
    batch = HarmonyConversationBatch([template] * len(countries), country=countries)

    def show(heading: str) -> None:
        print(f'\n{"=" * 60}\n {heading}\n{"=" * 60}')
        for key in sorted(batch.conversation_map):
            print(f' | KEY {key} ({countries[key]}) |')
            for m in batch.conversation_map[key]:
                preview = ' '.join(m['content'].split())
                preview = f'{preview[:70]}...' if len(preview) > 70 else preview
                print(f'   - {m["role"].upper():<9}: {preview}')
            print(' ' + '-' * 59)

    show('INITIAL RENDERED CONVERSATIONS')

    # scripted completions: France parses in round 1, Japan only in round 2
    SCRIPT = {
        1: {0: NS(finish_reason='stop', text='final{"city": "Paris", "country": "France"}'),
            1: NS(finish_reason='stop', text='final{"city": "Tokyo"')},
        2: {1: NS(finish_reason='stop', text='final{"city": "Tokyo", "country": "Japan"}')},
    }

    answers: dict[int, str] = {}
    pending = list(batch.conversation_map)
    start = batch.checkpoint()

    for round_no in (1, 2):
        completion = NS(raw=NS(choices=[SCRIPT[round_no][k] for k in pending]))
        results = batch.completion_to_results(completion, output_schema=Answer)

        print(f'\n{"=" * 60}\n ROUND {round_no} EXECUTION\n{"=" * 60}')
        for key, result in zip(pending, results, strict=True):
            status = 'PARSED' if result.ok else 'RETRY'
            preview = ' '.join(result.text.split())
            preview = f'{preview[:65]} ...' if len(preview) > 65 else preview
            print(f' * Key {key} [{status}]: {preview}')

        done = [(k, r.text) for k, r in zip(pending, results) if r.ok]
        retry = [(k, r.text) for k, r in zip(pending, results) if not r.ok]
        answers.update(done)

        if done:
            batch.append_texts(
                [t for _, t in done], keys=[k for k, _ in done], roles='assistant'
            )
        if retry:
            retry_keys = [k for k, _ in retry]
            batch.rewind_to(start, keys=retry_keys)
            batch.append_texts([t for _, t in retry], keys=retry_keys, roles='assistant')
            batch.append_texts(
                'Please correct the error and return a valid JSON object.',
                keys=retry_keys, roles='user',
            )

        show(f'ACCUMULATED CONVERSATIONS (AFTER ROUND {round_no})')
        pending = [k for k, _ in retry]

    print(f'\n{"=" * 60}\n FINAL ANSWERS\n{"=" * 60}')
    for key in sorted(batch.conversation_map):
        print(f' {countries[key]:<8}: {answers.get(key, "-")}')