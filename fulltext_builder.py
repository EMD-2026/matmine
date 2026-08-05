"""XML sources -> clean plain-text fulltext, keyed by DOI.

Sources are either the list of raw XML strings written to the retrieval Context, or
local `.xml` files. Every DOI is read from `prism:doi`; anything whose DOI cannot
be established is dropped before any LLM work.

When `Settings.db_path` is set, a DOI whose fulltext is already stored skips the
rewrite entirely and is served from the store, so mining a second property from a
corpus costs no rewrite calls at all.

__main__ builds one batch and prints every stage: the sources, the effective
config, the pre-LLM blocks per document, the rewrite progress, the per-document
block accounting with sizes before and after, the skips grouped by reason, one
document block by block, and a consistency check over the returned mappings.
"""

import asyncio
import logging
from collections import Counter
from collections.abc import Iterator
from enum import Enum
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, Field, ValidationInfo, computed_field, field_validator
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import utils
from harmony_batch import HarmonyConversationBatch
from llm_batch import LLMBatchRunner
from parsers import ElsevierXMLParser
from schemas import RewrittenText
from sql_store import open_database

logger = logging.getLogger('fulltext_builder')

REWRITE_TEMPLATE = 'rewriting/rewriting.json'

MAX_FULLTEXT_TOKENS = 65_536  # ceiling on the joined fulltext, not on a single block

NULL_REWRITE = '{"rewritten_text": null}'  # last-resort payload for a block


class _Source(NamedTuple):
    origin: str          # human-readable label, used in skip reports
    content: str | None  # raw xml, when it came from the context store
    path: Path | None    # local file, when it came from disk


class SkipReason(str, Enum):
    PARSE_FAILED = 'parse_failed'
    RAWTEXT_ONLY = 'rawtext_only'
    NO_DOI = 'no_doi'
    DUPLICATE_DOI = 'duplicate_doi'
    NO_TEXT = 'no_text'
    EMPTY_BLOCKS = 'empty_blocks'
    OVERSIZED = 'oversized'


class DocumentReport(BaseModel):
    """One record per source. `reason is None` means the document was built."""

    origin: str
    doi: str | None = None
    reason: SkipReason | None = None
    detail: str | None = None   # exception text, token count, ...
    reused: bool = False        # fulltext came from the store, no llm call
    blocks_in: int = 0          # blocks handed to the llm
    blocks_kept: int = 0        # blocks that reached the fulltext
    blocks_unresolved: int = 0  # no usable llm payload
    blocks_nulled: int = 0      # llm reported the block as empty


class BuildReport(BaseModel):
    """Per-document records; every aggregate below is derived from them."""

    records: list[DocumentReport] = Field(default_factory=list)

    @computed_field
    @property
    def parsed(self) -> int:
        return sum(r.blocks_in > 0 for r in self.records)

    @computed_field
    @property
    def built(self) -> int:
        return sum(r.reason is None for r in self.records)

    @computed_field
    @property
    def reused(self) -> int:
        return sum(r.reused for r in self.records)

    @computed_field
    @property
    def skipped_by_reason(self) -> dict[str, int]:
        return dict(Counter(r.reason.value for r in self.records if r.reason))


def _live_records(report: BuildReport) -> dict[str, DocumentReport]:
    return {r.doi: r for r in report.records if r.doi and r.reason is None}


class ParsedDocument(BaseModel):
    doi: str            # identity for every downstream key
    blocks: list[str]   # index 0 is the title, the rest is body


class FulltextBuilderStartEvent(StartEvent):
    xml_content: list[str] = Field(default_factory=list)  # raw xml from the context store
    recursive: bool = False  # must precede xml_paths: its validator reads this from info.data
    xml_paths: list[Path] = Field(default_factory=list)  # file, dir, or list of either
    rewrite: bool = True   # False skips the llm pass entirely
    reuse: bool = True     # take the fulltext from the store when it holds one
    strict: bool = False   # True re-raises parse errors instead of skipping

    @field_validator('xml_content', mode='before')
    @classmethod
    def _normalize_content(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value]
        assert isinstance(value, list), f'xml_content must be str or list[str], got {type(value)}'
        return value

    @field_validator('xml_paths', mode='before')
    @classmethod
    def _normalize_paths(cls, value: object, info: ValidationInfo) -> list[Path]:
        if isinstance(value, (str, Path)):
            value = [value]
        assert isinstance(value, list), f'xml_paths must be a list of strings or Path objects, got {type(value)}'
        recursive = bool(info.data.get('recursive'))
        paths: list[Path] = []
        for item in value:
            path = Path(item).expanduser()
            if not path.is_dir():
                paths.append(path)
            elif recursive:
                paths.extend(sorted(path.rglob('*.xml')))
            else:
                paths.extend(sorted(path.glob('*.xml')))
        return list(dict.fromkeys(paths))  # overlapping dirs can yield the same file twice


class RewriteRequestEvent(Event):
    documents: list[ParsedDocument]                 # blocks awaiting the llm pass
    reused_by_doi: dict[str, str]                   # fulltext taken from the store
    metadata_by_doi: dict[str, dict[str, str]]      # title still raw at this point
    report: BuildReport


class AssembleEvent(Event):
    blocks_by_doi: dict[str, list[str]]             # ordered, ready to join
    reused_by_doi: dict[str, str]
    metadata_by_doi: dict[str, dict[str, str]]
    report: BuildReport


class RewriteProgressEvent(Event):
    done: int   # blocks completed in the current pass
    total: int  # blocks sent in the current pass


class FulltextBuilderStopEvent(StopEvent):
    metadata_by_doi: dict[str, dict[str, str]]  # only for dois that made it
    fulltext_by_doi: dict[str, str]
    report: BuildReport


class FulltextBuilder(Workflow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.runner = LLMBatchRunner()
        self.db = open_database()
        self.rewrite_template_path = utils.prompt_path(REWRITE_TEMPLATE)
        self.reasoning_mode = utils.setting('reasoning_mode', utils.REASONING_MODE)
        self.max_fulltext_tokens = utils.setting('max_fulltext_tokens', MAX_FULLTEXT_TOKENS)

    @staticmethod
    def _iter_sources(ev: FulltextBuilderStartEvent) -> Iterator[_Source]:
        for index, content in enumerate(ev.xml_content):
            yield _Source(f'xml[{index}]', content, None)  # doi read from prism:doi
        for path in ev.xml_paths:
            yield _Source(str(path), None, path)  # doi read from prism:doi

    @staticmethod
    def _parse(source: _Source) -> ElsevierXMLParser:
        if source.content is not None:
            return ElsevierXMLParser.from_string(source.content)
        return ElsevierXMLParser.from_file(str(source.path))

    @step
    async def parse_sources(
        self, ctx: Context, ev: FulltextBuilderStartEvent
    ) -> RewriteRequestEvent | AssembleEvent:
        report = BuildReport()
        records = report.records
        documents: list[ParsedDocument] = []
        metadata_by_doi: dict[str, dict[str, str]] = {}

        for source in self._iter_sources(ev):
            origin = source.origin
            try:
                parser = self._parse(source)
            except Exception as exc:
                if ev.strict:
                    raise
                records.append(
                    DocumentReport(
                        origin=origin, reason=SkipReason.PARSE_FAILED, detail=str(exc)
                    )
                )
                continue

            # rawtext carries interleaved artefacts; only well-structured markup is used
            if parser.rawtext:
                records.append(
                    DocumentReport(origin=origin, reason=SkipReason.RAWTEXT_ONLY)
                )
                continue

            doi = parser.doi  # already stripped and lowercased
            if not doi:
                records.append(DocumentReport(origin=origin, reason=SkipReason.NO_DOI))
                continue
            if doi in metadata_by_doi:
                records.append(
                    DocumentReport(
                        origin=origin, doi=doi, reason=SkipReason.DUPLICATE_DOI
                    )
                )
                continue

            blocks = parser.extract_text(merge=False)
            if not blocks:
                records.append(
                    DocumentReport(origin=origin, doi=doi, reason=SkipReason.NO_TEXT)
                )
                continue

            records.append(
                DocumentReport(origin=origin, doi=doi, blocks_in=len(blocks))
            )
            documents.append(ParsedDocument(doi=doi, blocks=blocks))
            metadata_by_doi[doi] = {
                'doi': doi,
                'publisher': parser.publisher,
                'cover_date': parser.cover_date,
                'title': parser.title,
            }

        reused_by_doi: dict[str, str] = {}
        if ev.reuse and self.db is not None and documents:
            stored = await asyncio.to_thread(self.db.fulltexts, [d.doi for d in documents])
            if stored:
                stored_metadata = await asyncio.to_thread(self.db.metadata, list(stored))
                records_by_doi = {r.doi: r for r in records if r.doi and r.reason is None}
                for doi, fulltext in stored.items():
                    reused_by_doi[doi] = fulltext
                    record = records_by_doi[doi]
                    record.reused = True
                    record.blocks_in = 0
                    title = (stored_metadata.get(doi) or {}).get('title')
                    if title:
                        metadata_by_doi[doi]['title'] = title
                documents = [doc for doc in documents if doc.doi not in stored]
                logger.info('reusing %d stored fulltext(s)', len(stored))

        if ev.rewrite and documents:
            return RewriteRequestEvent(
                documents=documents,
                reused_by_doi=reused_by_doi,
                metadata_by_doi=metadata_by_doi,
                report=report,
            )
        return AssembleEvent(
            blocks_by_doi={doc.doi: doc.blocks for doc in documents},
            reused_by_doi=reused_by_doi,
            metadata_by_doi=metadata_by_doi,
            report=report,
        )

    @step
    async def rewrite_blocks(self, ctx: Context, ev: RewriteRequestEvent) -> AssembleEvent:
        keys: list[tuple[str, int]] = []
        texts: list[str] = []
        for document in ev.documents:
            for index, block in enumerate(document.blocks):
                keys.append((document.doi, index))
                texts.append(block)

        batch = HarmonyConversationBatch.from_template_file(
            self.rewrite_template_path,
            keys,
            REASONING_MODE=self.reasoning_mode,
            TEXT=texts,
        )

        def on_progress(done: int, total: int) -> None:
            ctx.write_event_to_stream(RewriteProgressEvent(done=done, total=total))

        result = await self.runner.run_with_retries(
            batch,
            keys,
            output_schema=RewrittenText,
            extra_body={'guided_json': RewrittenText.model_json_schema()},
            fallback_text=NULL_REWRITE,
            on_progress=on_progress,
        )

        records = _live_records(ev.report) # Get non-skipped reports keyed by DOI
        metadata_by_doi = dict(ev.metadata_by_doi)
        blocks_by_doi: dict[str, list[str]] = {doc.doi: [] for doc in ev.documents}

        # counted first so a fallback payload in `outputs` is not counted twice below
        failed = {*result.unresolved, *result.dropped}
        for doi, _ in failed:
            records[doi].blocks_unresolved += 1

        # sorting the tuple keys restores per-document block order
        for (doi, index), raw in sorted(result.outputs.items()):
            if (doi, index) in failed:
                continue
            record = records[doi]

            try:
                text = RewrittenText.model_validate_json(raw).rewritten_text
            except Exception:
                record.blocks_unresolved += 1
                continue

            if text is not None and text.strip().casefold() == 'null':
                text = None  # tolerate the legacy string sentinel
            if text is None or not text.strip():
                record.blocks_nulled += 1
                continue

            text = text.strip()
            if index == 0:
                metadata_by_doi[doi]['title'] = text
            blocks_by_doi[doi].append(text)

        return AssembleEvent(
            blocks_by_doi=blocks_by_doi,
            reused_by_doi=ev.reused_by_doi,
            metadata_by_doi=metadata_by_doi,
            report=ev.report,
        )

    @step
    async def assemble_fulltexts(
        self, ctx: Context, ev: AssembleEvent
    ) -> FulltextBuilderStopEvent:
        records = _live_records(ev.report)
        fulltext_by_doi: dict[str, str] = {}
        metadata_by_doi: dict[str, dict[str, str]] = {}

        for doi, fulltext in ev.reused_by_doi.items():
            fulltext_by_doi[doi] = fulltext  # screened when it was stored
            metadata_by_doi[doi] = ev.metadata_by_doi[doi]

        for doi, blocks in ev.blocks_by_doi.items():
            record = records[doi]
            record.blocks_kept = len(blocks)

            if not blocks:
                record.reason = SkipReason.EMPTY_BLOCKS
                continue

            fulltext = '\n\n'.join(blocks)
            tokens = HarmonyConversationBatch.count_tokens(fulltext)
            if tokens > self.max_fulltext_tokens:
                record.reason = SkipReason.OVERSIZED
                record.detail = f'{tokens} tokens > {self.max_fulltext_tokens}'
                continue

            fulltext_by_doi[doi] = fulltext
            metadata_by_doi[doi] = ev.metadata_by_doi[doi]

        return FulltextBuilderStopEvent(
            metadata_by_doi=metadata_by_doi,
            fulltext_by_doi=fulltext_by_doi,
            report=ev.report,
        )


if __name__ == '__main__':
    import argparse
    import asyncio
    import json
    import logging
    import os
    import re
    import textwrap
    import time

    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike

    from llm_batch import CONTEXT_WINDOW, LLM_TEMPERATURE, LLM_TIMEOUT

    WIDTH = 96

    cli = argparse.ArgumentParser(
        description='Build plain-text fulltexts from Elsevier XML and show every stage: '
                    'sources, effective config, pre-LLM blocks, rewrite progress, '
                    'per-document report, skips and a consistency check.'
    )
    cli.add_argument('xml', nargs='+', help='.xml files or directories containing them')
    cli.add_argument('-r', '--recursive', action='store_true',
                     help='search directories recursively for .xml files')
    cli.add_argument('--out', help='write fulltext/<doi>.txt, blocks_raw.json, metadata.json, report.json here')
    cli.add_argument(
        '--prompt-dir', default=str(utils.PROMPT_DIR),
        help='root holding rewriting/rewriting.json and error/correcting.json',
    )
    cli.add_argument('--reasoning-mode', default=utils.REASONING_MODE,
                     help='harmony reasoning header')
    cli.add_argument('--no-rewrite', action='store_true', help='skip the llm pass entirely')
    cli.add_argument('--db', default='',
                     help='sqlite store; fulltext it already holds is reused, not rebuilt')
    cli.add_argument('--no-reuse', action='store_true',
                     help='rebuild fulltext even when the store holds it')
    cli.add_argument('--strict', action='store_true', help='re-raise parse errors instead of skipping')
    cli.add_argument('--timeout', type=float, default=None, help='workflow timeout in seconds (default: none)')
    cli.add_argument('--doi', help='document to inspect block by block (default: first built)')
    cli.add_argument('--max-blocks', type=int, default=3, help='blocks shown in full for that document')
    cli.add_argument('--preview-chars', type=int, default=600, help='fulltext characters previewed')
    cli.add_argument('-v', '--verbose', action='store_true', help='DEBUG logging and verbose workflow steps')
    args = cli.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )

    def configure_settings() -> None:
        """The one tuning point. Unset keys keep the module defaults."""
        Settings.prompt_dir = Path(args.prompt_dir).expanduser()
        Settings.reasoning_mode = args.reasoning_mode
        Settings.context_window = CONTEXT_WINDOW
        if args.db:
            Settings.db_path = Path(args.db).expanduser()
        Settings.batched_llm = OpenAILike(
            model=os.environ.get('LLM_MODEL'),  # openai/gpt-oss-120b
            api_base=os.environ.get('LLM_API_BASE'),  # http://localhost:1990/v1
            api_key=os.environ.get('LLM_API_KEY', 'EMPTY'),
            context_window=Settings.context_window,
            is_chat_model=False,  # harmony prompts are pre-tokenized, never re-wrapped
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT,
        )

    def _slug(doi: str) -> str:
        return re.sub(r'[^0-9a-z]+', '_', doi.lower()).strip('_') or 'document'

    def _rule(title: str) -> None:
        print(f'\n{"=" * WIDTH}\n{title}\n{"=" * WIDTH}')

    def _clip(text: str | None, width: int) -> str:
        text = ' '.join((text or '').split())
        return text if len(text) <= width else text[: width - 1] + '\u2026'

    def _size(n: int) -> str:
        return f'{n / 1024:,.1f} KB' if n >= 1024 else f'{n} B'

    def _tokens(text: str) -> int | None:
        try:
            return HarmonyConversationBatch.count_tokens(text)
        except Exception:
            return None

    def _num(value: int | None) -> str:
        return f'{value:,}' if value is not None else '-'

    def _pct(part: int, whole: int) -> str:
        return f'{100 * part / whole:.1f}%' if whole else 'n/a'

    def _wrap(text: str | None, indent: str = '  ') -> str:
        """Whole text, nothing clipped: blank lines kept, long lines folded to WIDTH."""
        lines: list[str] = []
        for paragraph in (text or '').splitlines():
            if not paragraph.strip():
                lines.append('')
                continue
            lines += textwrap.wrap(paragraph.strip(), width=WIDTH - len(indent))
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(f'{indent}{line}'.rstrip() for line in lines) or f'{indent}-'

    def _label(label: str, text: str | None, indent: int = 6) -> str:
        """`label: value` on one logical line, continuations aligned under the value."""
        head = f'{" " * indent}{label}: '
        return textwrap.fill(' '.join((text or '').split()) or '-', width=WIDTH,
                             initial_indent=head, subsequent_indent=' ' * len(head))

    class Probe(NamedTuple):
        """Pre-LLM state of one source, kept for the before/after comparison."""

        origin: str
        doi: str | None
        title: str | None
        cover_date: str | None
        blocks: list[str]
        status: str

    def show_run(builder: FulltextBuilder, start: FulltextBuilderStartEvent) -> None:
        _rule('RUN  (effective configuration)')
        runner = builder.runner

        def kv(label: str, value: object) -> None:
            print(f'  {label:<20}: {value}')

        kv('rewrite', f'{start.rewrite}    strict: {start.strict}    timeout: {args.timeout}')
        kv('store', f'{builder.db.path}    reuse: {start.reuse}'
                    if builder.db is not None else 'none')
        kv('recursive', f'{start.recursive}    xml sources: '
                        f'{len(start.xml_content) + len(start.xml_paths)}')
        kv('model', getattr(runner.llm, 'model', '?'))
        kv('api_base', getattr(runner.llm, 'api_base', '?'))
        kv('reasoning_mode', builder.reasoning_mode)
        for name in ('prefill_token_budget', 'max_prompt_tokens', 'context_window',
                     'max_output_tokens', 'max_retries'):
            kv(name, f'{getattr(runner, name):,}')
        kv('max_fulltext_tokens', f'{builder.max_fulltext_tokens:,}')
        for label, path in (('rewrite template', builder.rewrite_template_path),
                            ('retry template', runner.retry_template_path)):
            kv(label, f'{path}' + ('' if path and Path(path).is_file() else '   MISSING'))

    def show_sources(start: FulltextBuilderStartEvent) -> None:
        _rule('SOURCES  (xml handed to the parser)')
        print(f'  {"#":>3}  {"origin":<70} {"size":>12}')
        total = 0
        for index, content in enumerate(start.xml_content):
            nbytes = len(content.encode())
            total += nbytes
            print(f'  {index + 1:>3}  {f"xml[{index}]":<70} {_size(nbytes):>12}')
        offset = len(start.xml_content)
        for index, path in enumerate(start.xml_paths):
            nbytes = path.stat().st_size if path.is_file() else -1
            total += max(nbytes, 0)
            size = _size(nbytes) if nbytes >= 0 else 'MISSING'
            print(f'  {offset + index + 1:>3}  {_clip(str(path), 70):<70} {size:>12}')
        print(f'\n  {offset + len(start.xml_paths)} source(s), {_size(total)} of xml')

    def probe_sources(start: FulltextBuilderStartEvent) -> dict[str, Probe]:
        """Parse once outside the workflow to expose the blocks before any llm call."""
        _rule('PARSE PROBE  (pre-LLM: what the rewrite batch will receive)')
        print(f'  {"#":>3}  {"doi":<26} {"date":<10} {"blocks":>6} {"chars":>9} '
              f'{"tokens":>8}  status')
        probes: dict[str, Probe] = {}
        blocks_total = chars_total = tokens_total = 0
        for index, source in enumerate(FulltextBuilder._iter_sources(start), 1):
            try:
                parser = FulltextBuilder._parse(source)
                doi = parser.doi
                blocks = [] if parser.rawtext else parser.extract_text(merge=False)
                probe = Probe(source.origin, doi, parser.title, parser.cover_date,
                              blocks, 'ok')
            except Exception as exc:
                probe = Probe(source.origin, None, None, None, [],
                              f'{SkipReason.PARSE_FAILED.value}: {_clip(str(exc), 40)}')
            else:
                if parser.rawtext:
                    probe = probe._replace(status=SkipReason.RAWTEXT_ONLY.value)
                elif not doi:
                    probe = probe._replace(status=SkipReason.NO_DOI.value)
                elif doi in probes:
                    probe = probe._replace(status=SkipReason.DUPLICATE_DOI.value)
                elif not blocks:
                    probe = probe._replace(status=SkipReason.NO_TEXT.value)

            chars = sum(len(block) for block in probe.blocks)
            tokens = _tokens('\n\n'.join(probe.blocks)) if probe.blocks else 0
            print(f'  {index:>3}  {_clip(probe.doi, 26):<26} '
                  f'{(probe.cover_date or "")[:10]:<10} {len(probe.blocks):>6} '
                  f'{chars:>9,} {_num(tokens):>8}  {probe.status}')
            if probe.status == 'ok' and probe.doi:
                probes[probe.doi] = probe
                blocks_total += len(probe.blocks)
                chars_total += chars
                tokens_total += tokens or 0

        print(f'\n  {len(probes)} document(s) to rewrite: {blocks_total} blocks, '
              f'{chars_total:,} chars, ~{tokens_total:,} tokens of block text')
        return probes

    async def run_workflow(
        builder: FulltextBuilder, start: FulltextBuilderStartEvent
    ) -> FulltextBuilderStopEvent:
        _rule('REWRITE PASS' if start.rewrite else 'REWRITE PASS  (disabled)')
        if not start.rewrite:
            print('  --no-rewrite: blocks are assembled as parsed')
        started = time.perf_counter()
        last = ''
        handler = builder.run(start_event=start)
        async for event in handler.stream_events():
            if isinstance(event, RewriteProgressEvent):
                elapsed = time.perf_counter() - started
                rate = event.done / elapsed if elapsed > 0 else 0.0
                eta = (event.total - event.done) / rate if rate else 0.0
                last = (f'  blocks {event.done:>6}/{event.total:<6} '
                        f'{_pct(event.done, event.total):>6}  {rate:5.1f} blk/s  '
                        f'eta {eta:6.0f}s')
                print(f'\r{last}', end='', flush=True)
        stop = await handler
        assert isinstance(stop, FulltextBuilderStopEvent)
        if last:
            print()
        print(f'  done in {time.perf_counter() - started:.1f}s')
        return stop

    def show_documents(stop: FulltextBuilderStopEvent, probes: dict[str, Probe]) -> None:
        _rule('DOCUMENTS BUILT  (block accounting and size before -> after)')
        print(f'  {"doi":<26} {"kept":>9} {"unres":>6} {"null":>5} '
              f'{"chars in":>10} {"chars out":>10} {"delta":>7} {"tokens":>8}')
        live = _live_records(stop.report)
        for doi, fulltext in stop.fulltext_by_doi.items():
            record = live[doi]
            if record.reused:
                print(f'  {_clip(doi, 26):<26} {"reused":>9} {"":>6} {"":>5} '
                      f'{"":>10} {len(fulltext):>10,} {"":>7} {_num(_tokens(fulltext)):>8}')
                continue
            before = sum(len(block) for block in probes[doi].blocks) if doi in probes else 0
            after = len(fulltext)
            delta = f'{100 * (after - before) / before:+.0f}%' if before else 'n/a'
            print(f'  {_clip(doi, 26):<26} '
                  f'{f"{record.blocks_kept}/{record.blocks_in}":>9} '
                  f'{record.blocks_unresolved:>6} {record.blocks_nulled:>5} '
                  f'{before:>10,} {after:>10,} {delta:>7} '
                  f'{_num(_tokens(fulltext)):>8}')
        if not stop.fulltext_by_doi:
            print('  none')

    def show_titles(stop: FulltextBuilderStopEvent, probes: dict[str, Probe]) -> None:
        _rule('TITLES  (block 0: raw parse -> rewritten)')
        live = _live_records(stop.report)
        for doi in stop.fulltext_by_doi:
            if live[doi].reused:
                continue
            print(f'\n  {doi}')
            print(_label('before', probes[doi].title if doi in probes else None))
            print(_label('after ', stop.metadata_by_doi[doi].get('title')))

    def show_skips(report: BuildReport) -> None:
        _rule('SKIPPED  (grouped by reason)')
        grouped: dict[str, list[DocumentReport]] = {}
        for record in report.records:
            if record.reason is not None:
                grouped.setdefault(record.reason.value, []).append(record)
        if not grouped:
            print('  none')
            return
        for reason, records in sorted(grouped.items()):
            print(f'\n  [{reason}] {len(records)}')
            for record in records:
                detail = f'  ({_clip(record.detail, 40)})' if record.detail else ''
                print(f'      {_clip(record.origin, 44):<44} '
                      f'{_clip(record.doi, 26):<26}{detail}'.rstrip())

    def show_focus(stop: FulltextBuilderStopEvent, probes: dict[str, Probe], doi: str) -> None:
        blocks = probes[doi].blocks if doi in probes else []
        if blocks and args.max_blocks > 0:
            _rule(f'BLOCKS BEFORE REWRITE  ({doi})')
            for index, block in enumerate(blocks[: args.max_blocks]):
                print(f'\n  [{index}]  {len(block):,} chars, '
                      f'{_num(_tokens(block))} tokens')
                print(_wrap(block, '      '))
            if len(blocks) > args.max_blocks:
                print(f'\n  ... {len(blocks) - args.max_blocks} more block(s)')

        _rule(f'FULLTEXT AFTER REWRITE  ({doi})')
        fulltext = stop.fulltext_by_doi[doi]
        print(_wrap(fulltext[: args.preview_chars]))
        if len(fulltext) > args.preview_chars:
            print(f'  ... {len(fulltext) - args.preview_chars:,} more chars')

    def show_checks(
        builder: FulltextBuilder,
        start: FulltextBuilderStartEvent,
        stop: FulltextBuilderStopEvent,
    ) -> None:
        _rule('CONSISTENCY  (what a downstream consumer relies on)')
        report, live = stop.report, _live_records(stop.report)
        sources = len(start.xml_content) + len(start.xml_paths)
        skipped = sum(report.skipped_by_reason.values())
        nbytes = sum(len(text.encode()) for text in stop.fulltext_by_doi.values())
        print(f'  sources    {sources:>5}')
        print(f'  parsed     {report.parsed:>5}')
        print(f'  built      {report.built:>5}   {report.reused} reused from the store')
        print(f'  fulltexts  {len(stop.fulltext_by_doi):>5}   {_size(nbytes)}')
        print(f'  metadata   {len(stop.metadata_by_doi):>5}')
        print(f'  skipped    {skipped:>5}   {report.skipped_by_reason}\n')

        problems: list[str] = []
        if len(report.records) != sources:
            problems.append(f'record count {len(report.records)} != {sources} sources')
        problems += [f'no metadata: {doi}' for doi in stop.fulltext_by_doi
                     if doi not in stop.metadata_by_doi]
        problems += [f'no fulltext for built record: {doi}' for doi in live
                     if doi not in stop.fulltext_by_doi]
        problems += [f'empty title: {doi}' for doi, meta in stop.metadata_by_doi.items()
                     if not (meta.get('title') or '').strip()]
        live = {doi: record for doi, record in live.items() if not record.reused}
        problems += [
            f'block accounting off: {doi} '
            f'({record.blocks_kept}+{record.blocks_nulled}+{record.blocks_unresolved} '
            f'!= {record.blocks_in})'
            for doi, record in live.items()
            if record.blocks_kept + record.blocks_nulled + record.blocks_unresolved
            != record.blocks_in
        ]
        problems += [f'unresolved blocks: {doi} ({record.blocks_unresolved})'
                     for doi, record in live.items() if record.blocks_unresolved]
        problems += [f'over token cap: {doi}' for doi, text in stop.fulltext_by_doi.items()
                     if (tokens := _tokens(text)) and tokens > builder.max_fulltext_tokens]
        for line in problems[:10] or ['consistent']:
            print(f'  {line}')
        if len(problems) > 10:
            print(f'  ... and {len(problems) - 10} more')

    def write_outputs(
        stop: FulltextBuilderStopEvent, probes: dict[str, Probe], out: Path
    ) -> None:
        _rule('OUTPUT')
        fulltext_dir = out / 'fulltext'
        fulltext_dir.mkdir(parents=True, exist_ok=True)
        for doi, fulltext in stop.fulltext_by_doi.items():
            (fulltext_dir / f'{_slug(doi)}.txt').write_text(fulltext, encoding='utf-8')
        files = {
            'blocks_raw.json': json.dumps({doi: probe.blocks for doi, probe in probes.items()},
                                          ensure_ascii=False, indent=2),
            'metadata.json': json.dumps(stop.metadata_by_doi, ensure_ascii=False, indent=2),
            'report.json': stop.report.model_dump_json(indent=2),
        }
        for name, payload in files.items():
            (out / name).write_text(payload, encoding='utf-8')
        print(f'  {len(stop.fulltext_by_doi)} fulltext(s) -> {fulltext_dir.resolve()}/')
        for name in files:
            print(f'  {name:<16} -> {(out / name).resolve()}')

    async def persist(stop: FulltextBuilderStopEvent) -> None:
        from sql_store import SQLStore, SQLStoreStartEvent

        _rule('STORE')
        store = SQLStore(timeout=args.timeout)
        result = await store.run(start_event=SQLStoreStartEvent(
            action='write',
            stage='fulltext',
            metadata_by_doi=stop.metadata_by_doi,
            fulltext_by_doi=stop.fulltext_by_doi,
            rewritten=not args.no_rewrite,
            report=stop.report.model_dump(mode='json'),
        ))
        written = result.write
        print(f'  {store.db_path}')
        print(f'  +{written.documents} document(s), +{written.fulltexts} fulltext(s)')
        print(f'  totals: {written.totals}')

    async def main() -> int:
        configure_settings()

        builder = FulltextBuilder(timeout=args.timeout, verbose=args.verbose)
        start = FulltextBuilderStartEvent(
            xml_paths=args.xml,
            recursive=args.recursive,
            rewrite=not args.no_rewrite,
            reuse=not args.no_reuse,
            strict=args.strict,
        )

        show_run(builder, start)
        show_sources(start)
        probes = probe_sources(start)

        stop = await run_workflow(builder, start)

        show_documents(stop, probes)
        if start.rewrite and stop.fulltext_by_doi:
            show_titles(stop, probes)
        show_skips(stop.report)

        focus = (args.doi or '').strip().lower() or next(iter(stop.fulltext_by_doi), None)
        if focus in stop.fulltext_by_doi:
            show_focus(stop, probes, focus)
        elif args.doi:
            print(f'\n  {args.doi}: not among the built documents')

        show_checks(builder, start, stop)

        if args.db and stop.fulltext_by_doi:
            await persist(stop)

        if args.out is not None:
            write_outputs(stop, probes, Path(args.out).expanduser())

        return 0 if stop.fulltext_by_doi else 1

    raise SystemExit(asyncio.run(main()))