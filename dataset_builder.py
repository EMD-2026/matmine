"""Fulltext -> verified material property dataset, keyed by DOI.

One extraction pass over every document, then up to `max_fill_rounds` follow-up
passes that re-ask only the documents still yielding new rows, then one Yes/No
pass per extracted row. When `Settings.db_path` is set, the store's coverage
ledger is consulted first: a document is only asked for the properties it has
never been asked for, rows mined earlier are merged back in, and
`asked_by_property` reports what this run actually requested so the ledger can be
updated exactly. Rows the verifier rejected, and rows it could not be
asked about, are dropped unless `keep_unverifiable` is set.

Rows are flat and deduplicated from the first pass on; the nested dataset is
rebuilt once, at the end, from the rows that survived.

__main__ runs FulltextBuilder over the given xml and extracts from what it built,
printing every stage: the sources, the effective config, the fulltexts built,
per-document extraction and verification accounting, the rows dropped grouped by
cause, one document row by row, and a consistency check over the returned datasets.
"""

import asyncio
import json
import logging
from collections import Counter
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, computed_field, field_validator
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import pandas as pd
import utils
from harmony_batch import HarmonyConversationBatch
from llm_batch import BatchResult, LLMBatchRunner, ProgressFn
from schemas import MaterialDatasetBase, create_material_dataset
from sql_store import open_database

logger = logging.getLogger('dataset_builder')

EXTRACT_TEMPLATE = 'property/1_initial_extracting.json'
FILL_TEMPLATE = 'property/2_extracting_missings.json'
VERIFY_TEMPLATE = 'property/3_validating_property.json'

MAX_FILL_ROUNDS = 2         # follow-up passes per document
VERDICT_MAX_TOKENS = 32768  # generation cap for one yes/no answer

EMPTY_DATASET = '[]'  # last-resort payload for one document
NEGATIVE_VERDICT = 'No'  # last-resort payload for one row

RowKey = tuple[str, int]  # (doi, row index within that doi)


class Stage(str, Enum):
    EXTRACT = 'extract'  # one pass over every document
    FILL = 'fill'        # follow-up pass, only for documents still yielding rows
    VERIFY = 'verify'    # one yes/no pass per extracted row


class SkipReason(str, Enum):
    COVERED = 'covered'              # every requested property already in the ledger
    OVERSIZED = 'oversized'          # prompt over the size limit, never sent
    NO_PAYLOAD = 'no_payload'        # no parseable answer survived the retries
    NO_PROPERTIES = 'no_properties'  # parsed fine, reported nothing
    ALL_DROPPED = 'all_dropped'      # extracted rows, none survived verification


class PropertyRow(BaseModel):
    """One flattened (material, property) pair: the unit the verifier judges."""

    material_name: str                                          # as written in the paper
    discriminator: dict[str, str] = Field(default_factory=dict)  # conditions the value holds under
    property_name: str                                          # one of the requested names
    value: float
    unit: str

    @property
    def discriminator_json(self) -> str:
        # stable text form: groups rows back into materials, and part of `identity`
        return json.dumps(self.discriminator, sort_keys=True)

    @property
    def identity(self) -> tuple[str, ...]:
        # dedup across passes: a fill round may re-report a row already held
        return (self.material_name, self.discriminator_json,
                self.property_name, repr(self.value), self.unit)


class DocumentReport(BaseModel):
    """One record per doi. `reason is None` means a dataset was built.

    rows_kept + rows_dropped == rows_extracted. rows_unverifiable is a
    diagnostic subset of one of the two, depending on `keep_unverifiable`.
    """

    doi: str                          # key shared with every other stage
    reason: SkipReason | None = None  # set once, why no dataset was built
    detail: str | None = None         # free text for that reason
    asked: list[str] = Field(default_factory=list)  # properties this run requested
    rows_stored: int = 0              # rows merged in from the store, not re-extracted
    rows_extracted: int = 0           # unique rows over all passes
    rows_filled: int = 0              # of those, first seen in a fill round
    rows_kept: int = 0                # rows in the returned dataset
    rows_dropped: int = 0             # rejected, or unverifiable and not kept
    rows_unverifiable: int = 0        # no usable verdict came back
    fill_rounds: int = 0              # follow-up passes this document received
    invalid_payloads: int = 0         # unparseable answers, one count per pass


class BuildReport(BaseModel):
    """Per-document records; every aggregate below is derived from them."""

    records: list[DocumentReport] = Field(default_factory=list)

    @computed_field
    @property
    def extracted(self) -> int:
        return sum(r.rows_extracted > 0 for r in self.records)

    @computed_field
    @property
    def built(self) -> int:
        return sum(r.reason is None for r in self.records)

    @computed_field
    @property
    def rows_kept(self) -> int:
        return sum(r.rows_kept for r in self.records)

    @computed_field
    @property
    def rows_dropped(self) -> int:
        return sum(r.rows_dropped for r in self.records)

    @computed_field
    @property
    def skipped_by_reason(self) -> dict[str, int]:
        return dict(Counter(r.reason.value for r in self.records if r.reason))


def _records(report: BuildReport) -> dict[str, DocumentReport]:
    return {r.doi: r for r in report.records}


def _live_records(report: BuildReport) -> dict[str, DocumentReport]:
    return {r.doi: r for r in report.records if r.reason is None}


def _prose_names(names: list[str]) -> str:
    clean = [' '.join(name.replace('_', ' ').split()) for name in names]
    if not clean:
        raise ValueError('property_names must not be empty')
    if len(clean) <= 2:
        return ' or '.join(clean)
    return f'{", ".join(clean[:-1])}, or {clean[-1]}'

def _stored_rows(frame: pd.DataFrame) -> dict[str, list[PropertyRow]]:
    rows: dict[str, list[PropertyRow]] = {}
    for record in frame.itertuples():
        try:
            discriminator = json.loads(record.discriminator or '{}')
        except (TypeError, ValueError):
            discriminator = {}
        rows.setdefault(str(record.doi), []).append(PropertyRow(
            material_name=str(record.material_name),
            discriminator={str(k): str(v) for k, v in discriminator.items()},
            property_name=str(record.property_name),
            value=float(record.value),
            unit='' if record.unit is None else str(record.unit),
        ))
    return rows


def _to_dataset(
    dataset_type: type[MaterialDatasetBase], rows: list[PropertyRow]
) -> MaterialDatasetBase:
    grouped: dict[tuple[str, str], list[PropertyRow]] = {}
    for row in rows:
        grouped.setdefault((row.material_name, row.discriminator_json), []).append(row)
    return dataset_type.model_validate([
        {
            'material_name': group[0].material_name,
            'discriminator': group[0].discriminator,
            'properties': [
                {'property_name': r.property_name, 'value': r.value, 'unit': r.unit}
                for r in group
            ],
        }
        for group in grouped.values()
    ])


class DatasetBuilderStartEvent(StartEvent):
    property_names: list[str] = Field(...)
    fulltext_by_doi: dict[str, str] = Field(...)
    verify: bool = True             # False skips the yes/no pass entirely
    keep_unverifiable: bool = False  # keep rows that never got a verdict
    reuse: bool = True               # consult the store's ledger and stored rows

    @field_validator('property_names', mode='after')
    @classmethod
    def _normalize_names(cls, value: list[str]) -> list[str]:
        names = ['_'.join(name.lower().split()) for name in value]
        assert names, 'property_names must not be empty'
        return list(dict.fromkeys(names))


class VerifyRequestEvent(Event):
    rows_by_doi: dict[str, list[PropertyRow]]
    stored_by_doi: dict[str, list[PropertyRow]]  # already verified in an earlier run
    fulltext_by_doi: dict[str, str]     # evidence shown to the verifier
    property_names: list[str]           # rebuilds the dynamic dataset type
    keep_unverifiable: bool
    report: BuildReport


class AssembleEvent(Event):
    rows_by_doi: dict[str, list[PropertyRow]]
    stored_by_doi: dict[str, list[PropertyRow]]
    property_names: list[str]
    report: BuildReport


class ProgressEvent(Event):
    """`done == 0` is emitted before the pass starts: it timestamps the pass.

    Without it a consumer can only clock a pass from its first completion, which
    makes the rate of a pass that reports once meaningless.
    """

    stage: Stage
    done: int
    total: int
    round_index: int = 0  # 0 for extract and verify, 1-based for fill rounds


class DatasetBuilderStopEvent(StopEvent):
    dataset_by_doi: dict[str, MaterialDatasetBase]  # only for dois that made it
    asked_by_property: dict[str, list[str]]         # feeds the store's coverage ledger
    report: BuildReport


class DatasetBuilder(Workflow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.runner = LLMBatchRunner()
        self.db = open_database()
        self.extract_template_path = utils.prompt_path(EXTRACT_TEMPLATE)
        self.fill_template_path = utils.prompt_path(FILL_TEMPLATE)
        self.verify_template_path = utils.prompt_path(VERIFY_TEMPLATE)
        self.reasoning_mode = utils.setting('reasoning_mode', utils.REASONING_MODE)
        self.max_fill_rounds = utils.setting('max_fill_rounds', MAX_FILL_ROUNDS)
        self.verdict_max_tokens = utils.setting('verdict_max_tokens', VERDICT_MAX_TOKENS)

    @staticmethod
    def _progress(ctx: Context, stage: Stage, round_index: int = 0) -> ProgressFn:
        def on_progress(done: int, total: int) -> None:
            ctx.write_event_to_stream(
                ProgressEvent(stage=stage, done=done, total=total, round_index=round_index)
            )

        return on_progress

    @staticmethod
    def _ingest(
        result: BatchResult,
        dataset_type: type[MaterialDatasetBase],
        rows_by_doi: dict[str, list[PropertyRow]],
        records: dict[str, DocumentReport],
        stage: Stage,
    ) -> list[str]:
        """Deduplicate one pass into `rows_by_doi`; returns dois that gained rows."""
        failed = {*result.unresolved, *result.dropped}
        for doi in result.dropped:
            # a fill round may be oversized after rows are already in hand: keep them
            if rows_by_doi[doi]:
                records[doi].detail = 'follow-up prompt over the size limit'
            else:
                records[doi].reason = SkipReason.OVERSIZED
        for doi in result.unresolved:
            records[doi].invalid_payloads += 1

        productive: list[str] = []
        for doi, raw in sorted(result.outputs.items()):
            if doi in failed:
                continue
            record = records[doi]

            try:
                dataset = dataset_type.model_validate_json(raw)
                candidates = [
                    PropertyRow(
                        material_name=material.material_name,
                        discriminator={str(k): str(v)
                                       for k, v in (material.discriminator or {}).items()},
                        property_name=entry.property_name,
                        value=entry.value,
                        unit=entry.unit,
                    )
                    for material in dataset.root
                    for entry in material.properties
                ]
            except Exception:
                record.invalid_payloads += 1
                continue

            seen = {row.identity for row in rows_by_doi[doi]}
            added = 0
            for row in candidates:
                if row.identity in seen:
                    continue
                seen.add(row.identity)
                rows_by_doi[doi].append(row)
                added += 1

            if added:
                record.rows_extracted += added
                if stage is Stage.FILL:
                    record.rows_filled += added
                productive.append(doi)

        return productive

    @step
    async def extract_properties(
        self, ctx: Context, ev: DatasetBuilderStartEvent
    ) -> VerifyRequestEvent | AssembleEvent:
        dataset_type = create_material_dataset(ev.property_names)
        extra_body = {'guided_json': dataset_type.model_json_schema()}
        report = BuildReport(
            records=[DocumentReport(doi=doi) for doi in ev.fulltext_by_doi]
        )
        records = _records(report)

        stored_by_doi: dict[str, list[PropertyRow]] = {}
        asked_by_doi = {doi: list(ev.property_names) for doi in ev.fulltext_by_doi}
        if ev.reuse and self.db is not None and ev.fulltext_by_doi:
            dois = list(ev.fulltext_by_doi)
            covered = await asyncio.to_thread(self.db.coverage, ev.property_names, dois)
            stored_by_doi = _stored_rows(await asyncio.to_thread(
                self.db.property_rows, dois, ev.property_names
            ))
            asked_by_doi = {
                doi: [name for name in ev.property_names if (doi, name) not in covered]
                for doi in dois
            }
            logger.info('ledger: %d of %d (doi, property) pair(s) already attempted',
                        len(covered), len(dois) * len(ev.property_names))

        pending: list[str] = []
        for doi in ev.fulltext_by_doi:
            records[doi].asked = asked_by_doi[doi]
            if asked_by_doi[doi]:
                pending.append(doi)
            elif not stored_by_doi.get(doi):
                records[doi].reason = SkipReason.COVERED

        if not pending:
            return self._assemble_or_verify(ev, report, {}, stored_by_doi)

        rows_by_doi: dict[str, list[PropertyRow]] = {doi: [] for doi in pending}

        batch = HarmonyConversationBatch.from_template_file(
            self.extract_template_path,
            pending,
            REASONING_MODE=self.reasoning_mode,
            PROPERTY_NAMES=[_prose_names(asked_by_doi[doi]) for doi in pending],
            SNAKE_CASE_PROPERTY_NAMES=['|'.join(asked_by_doi[doi]) for doi in pending],
            TEXT=[ev.fulltext_by_doi[doi] for doi in pending],
        )
        start = batch.checkpoint()  # every fill round replays from the first turn

        on_progress = self._progress(ctx, Stage.EXTRACT)
        on_progress(0, len(pending))
        result = await self.runner.run_with_retries(
            batch,
            pending,
            output_schema=dataset_type,
            extra_body=extra_body,
            fallback_text=EMPTY_DATASET,
            on_progress=on_progress,
        )
        self._ingest(result, dataset_type, rows_by_doi, records, Stage.EXTRACT)

        # round 1 re-asks every live document, including ones that came back empty or
        # unparseable; from round 2 only documents that keep yielding new rows continue
        pending = list(rows_by_doi)
        for round_index in range(1, self.max_fill_rounds + 1):
            pending = [doi for doi in pending if records[doi].reason is None]
            if not pending:
                break

            batch.rewind_to(start, keys=pending)
            batch.append_texts(
                [_to_dataset(dataset_type, rows_by_doi[doi]).model_dump_json()
                 for doi in pending],
                keys=pending,
                roles='assistant',
            )
            batch.append_template_file(self.fill_template_path, keys=pending)

            on_progress = self._progress(ctx, Stage.FILL, round_index)
            on_progress(0, len(pending))
            result = await self.runner.run_with_retries(
                batch,
                pending,
                output_schema=dataset_type,
                extra_body=extra_body,
                fallback_text=EMPTY_DATASET,
                on_progress=on_progress,
            )
            for doi in pending:
                records[doi].fill_rounds = round_index
            pending = self._ingest(
                result, dataset_type, rows_by_doi, records, Stage.FILL
            )

        for doi, rows in rows_by_doi.items():
            record = records[doi]
            if record.reason is not None or rows or stored_by_doi.get(doi):
                continue
            record.reason = (
                SkipReason.NO_PAYLOAD if record.invalid_payloads
                else SkipReason.NO_PROPERTIES
            )

        return self._assemble_or_verify(ev, report, rows_by_doi, stored_by_doi)

    @staticmethod
    def _assemble_or_verify(
        ev: DatasetBuilderStartEvent,
        report: BuildReport,
        rows_by_doi: dict[str, list[PropertyRow]],
        stored_by_doi: dict[str, list[PropertyRow]],
    ) -> 'VerifyRequestEvent | AssembleEvent':
        records = _records(report)
        live = {
            doi: rows_by_doi.get(doi, [])
            for doi in ev.fulltext_by_doi
            if records[doi].reason is None
        }
        stored = {doi: stored_by_doi.get(doi, []) for doi in live}

        if ev.verify and any(live.values()):
            return VerifyRequestEvent(
                rows_by_doi=live,
                stored_by_doi=stored,
                fulltext_by_doi={doi: ev.fulltext_by_doi[doi] for doi in live},
                property_names=ev.property_names,
                keep_unverifiable=ev.keep_unverifiable,
                report=report,
            )
        return AssembleEvent(
            rows_by_doi=live,
            stored_by_doi=stored,
            property_names=ev.property_names,
            report=report,
        )

    @step
    async def verify_properties(self, ctx: Context, ev: VerifyRequestEvent) -> AssembleEvent:
        keys: list[RowKey] = []
        rows: list[PropertyRow] = []
        texts: list[str] = []
        for doi, doc_rows in ev.rows_by_doi.items():
            keys += [(doi, index) for index in range(len(doc_rows))]
            rows += doc_rows
            texts += [ev.fulltext_by_doi[doi]] * len(doc_rows)

        batch = HarmonyConversationBatch.from_template_file(
            self.verify_template_path,
            keys,
            REASONING_MODE=self.reasoning_mode,
            TEXT=texts,
            PROPERTY_NAME=[row.property_name for row in rows],
            VALUE=[row.value for row in rows],
            UNIT=[row.unit for row in rows],
            MATERIAL_NAME=[row.material_name for row in rows],
            DISCRIMINATOR=[row.discriminator_json for row in rows],
        )

        on_progress = self._progress(ctx, Stage.VERIFY)
        on_progress(0, len(keys))
        result = await self.runner.run_with_retries(
            batch,
            keys,
            max_tokens=self.verdict_max_tokens,
            extra_body={'guided_choice': ['Yes', 'No']},
            fallback_text=NEGATIVE_VERDICT,
            on_progress=on_progress,
        )

        records = _records(ev.report)
        unanswered = {*result.unresolved, *result.dropped}
        verdicts = {
            key: 'yes' in text.strip().casefold()
            for key, text in result.outputs.items()
            if key not in unanswered
        }

        kept_by_doi: dict[str, list[PropertyRow]] = {doi: [] for doi in ev.rows_by_doi}
        for doi, doc_rows in ev.rows_by_doi.items():
            record = records[doi]
            for index, row in enumerate(doc_rows):
                key = (doi, index)
                if key not in verdicts:  # never asked, or no usable answer
                    record.rows_unverifiable += 1
                    keep = ev.keep_unverifiable
                else:
                    keep = verdicts[key]
                if keep:
                    kept_by_doi[doi].append(row)
                else:
                    record.rows_dropped += 1

        return AssembleEvent(
            rows_by_doi=kept_by_doi,
            stored_by_doi=ev.stored_by_doi,
            property_names=ev.property_names,
            report=ev.report,
        )

    @step
    async def assemble_datasets(
        self, ctx: Context, ev: AssembleEvent
    ) -> DatasetBuilderStopEvent:
        dataset_type = create_material_dataset(ev.property_names)
        records = _records(ev.report)
        dataset_by_doi: dict[str, MaterialDatasetBase] = {}

        for doi, rows in ev.rows_by_doi.items():
            record = records[doi]
            record.rows_kept = len(rows)

            seen = {row.identity for row in rows}
            stored = [row for row in ev.stored_by_doi.get(doi, [])
                      if row.identity not in seen]
            record.rows_stored = len(stored)

            if not rows and not stored:
                record.reason = SkipReason.ALL_DROPPED
                record.detail = f'{record.rows_extracted} row(s) extracted, none kept'
                continue

            dataset_by_doi[doi] = _to_dataset(dataset_type, rows + stored)

        asked_by_property: dict[str, list[str]] = {}
        for record in ev.report.records:
            for name in record.asked:
                asked_by_property.setdefault(name, []).append(record.doi)

        return DatasetBuilderStopEvent(
            dataset_by_doi=dataset_by_doi,
            asked_by_property=asked_by_property,
            report=ev.report,
        )


if __name__ == '__main__':
    import argparse
    import asyncio
    import logging
    import os
    import re
    import sys
    import time
    from dataclasses import dataclass

    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike

    import fulltext_builder as ft
    from llm_batch import CONTEXT_WINDOW, LLM_TEMPERATURE, LLM_TIMEOUT

    WIDTH = 100

    cli = argparse.ArgumentParser(
        description='Build fulltexts from Elsevier XML with FulltextBuilder, extract a '
                    'verified property dataset from them with DatasetBuilder, and show '
                    'every stage: sources, effective config, per-document extraction and '
                    'verification accounting, dropped rows and a consistency check.'
    )
    cli.add_argument('xml', nargs='+', help='.xml files or directories containing them')
    cli.add_argument('-p', '--property', dest='properties', nargs='+', required=True,
                     metavar='NAME',
                     help='property names to extract, e.g. band_gap "melting point"')
    cli.add_argument('-r', '--recursive', action='store_true',
                     help='search directories recursively for .xml files')
    cli.add_argument('--out', help='write fulltext/, dataset/ and the reports here')
    cli.add_argument(
        '--prompt-dir', default=str(utils.PROMPT_DIR),
        help='root holding the rewriting, property and error templates',
    )
    cli.add_argument('--reasoning-mode', default=utils.REASONING_MODE,
                     help='harmony reasoning header')
    cli.add_argument('--no-rewrite', action='store_true',
                     help='skip the fulltext llm pass: blocks are assembled as parsed')
    cli.add_argument('--no-verify', action='store_true', help='skip the yes/no pass entirely')
    cli.add_argument('--db', default='',
                     help='sqlite store; reuses stored fulltext, rows and the coverage ledger')
    cli.add_argument('--no-reuse', action='store_true',
                     help='ignore the store and mine everything again')
    cli.add_argument('--keep-unverifiable', action='store_true',
                     help='keep rows that never got a verdict')
    cli.add_argument('--max-fill-rounds', type=int, default=MAX_FILL_ROUNDS,
                     help='follow-up passes per document')
    cli.add_argument('--strict', action='store_true',
                     help='re-raise parse errors instead of skipping')
    cli.add_argument('--timeout', type=float, default=None,
                     help='workflow timeout in seconds (default: none)')
    cli.add_argument('--doi', help='document to inspect row by row (default: first built)')
    cli.add_argument('--max-rows', type=int, default=20, help='rows shown for that document')
    cli.add_argument('--http-log', action='store_true',
                     help='keep the per-request http client log lines')
    cli.add_argument('-v', '--verbose', action='store_true',
                     help='DEBUG logging and verbose workflow steps')
    args = cli.parse_args()

    class Progress:
        """One rewritable status line on stderr, kept clear of log records.

        The report itself goes to stdout, so redirecting stdout keeps the report
        and leaves the live line on the terminal.
        """

        def __init__(self, stream=sys.stderr) -> None:
            self.stream = stream
            self.live = hasattr(stream, 'isatty') and stream.isatty()
            self.dirty = False

        def update(self, text: str) -> None:
            if not self.live:
                return
            self.stream.write('\r  ' + text[:WIDTH - 2].ljust(WIDTH - 2))
            self.stream.flush()
            self.dirty = True

        def clear(self) -> None:
            if not self.dirty:
                return
            self.stream.write('\r' + ' ' * WIDTH + '\r')
            self.stream.flush()
            self.dirty = False

        def close(self, text: str) -> None:
            """Freeze the line: a finished pass stays on screen."""
            self.clear()
            self.stream.write(f'  {text}\n')
            self.stream.flush()

    progress = Progress()

    class ProgressAwareHandler(logging.StreamHandler):
        def emit(self, record: logging.LogRecord) -> None:
            progress.clear()  # otherwise the record lands inside the status line
            super().emit(record)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
        handlers=[ProgressAwareHandler()],
    )
    if not (args.verbose or args.http_log):
        for noisy in ('httpx', 'httpcore', 'openai', 'openai._base_client'):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def configure_settings() -> None:
        """The one tuning point. Unset keys keep the module defaults."""
        Settings.prompt_dir = Path(args.prompt_dir).expanduser()
        Settings.reasoning_mode = args.reasoning_mode
        Settings.max_fill_rounds = args.max_fill_rounds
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

    def _pct(part: float, whole: float) -> str:
        return f'{100 * part / whole:.1f}%' if whole else 'n/a'

    def _duration(seconds: float | None) -> str:
        if seconds is None:
            return '-'
        if seconds < 60:
            return f'{seconds:.1f}s'
        minutes, secs = divmod(int(round(seconds)), 60)
        if minutes < 60:
            return f'{minutes}m {secs:02d}s'
        hours, minutes = divmod(minutes, 60)
        return f'{hours}h {minutes:02d}m {secs:02d}s'

    def _rate(done: int, seconds: float, unit: str) -> str:
        if done <= 0 or seconds <= 0:
            return '-'
        per_second = done / seconds
        if per_second >= 1:
            return f'{per_second:,.1f} {unit}/s'
        return f'{_duration(seconds / done)}/{unit}'  # slow passes read better inverted

    def _rows(dataset: MaterialDatasetBase) -> int:
        return sum(len(material.properties) for material in dataset.root)

    @dataclass
    class Pass:
        """Wall clock for one pass, clocked from its stage-start event."""

        label: str
        unit: str
        total: int = 0
        done: int = 0
        started: float = 0.0
        seconds: float = 0.0

        def tick(self, done: int, total: int) -> None:
            self.done, self.total = done, total
            self.seconds = time.perf_counter() - self.started

        def line(self, eta: bool = False) -> str:
            text = (f'{self.label:<10} {self.done:>5}/{self.total:<5} '
                    f'{_pct(self.done, self.total):>6} {_duration(self.seconds):>10} '
                    f'{_rate(self.done, self.seconds, self.unit):>14}')
            if eta and 0 < self.done < self.total and self.seconds > 0:
                remaining = (self.total - self.done) * self.seconds / self.done
                text += f'   eta {_duration(remaining)}'
            return text

    def show_run(
        fulltext: ft.FulltextBuilder,
        builder: DatasetBuilder,
        start: ft.FulltextBuilderStartEvent,
    ) -> None:
        _rule('RUN  (effective configuration)')
        runner = builder.runner

        def kv(label: str, value: object) -> None:
            print(f'  {label:<20}: {value}')

        kv('properties', ', '.join(args.properties))
        kv('store', f'{builder.db.path}    reuse: {not args.no_reuse}'
                    if builder.db is not None else 'none')
        kv('rewrite', f'{start.rewrite}    verify: {not args.no_verify}    '
                      f'keep_unverifiable: {args.keep_unverifiable}')
        kv('recursive', f'{start.recursive}    strict: {start.strict}    '
                        f'timeout: {args.timeout}    xml sources: {len(start.xml_paths)}')
        kv('model', getattr(runner.llm, 'model', '?'))
        kv('api_base', getattr(runner.llm, 'api_base', '?'))
        kv('reasoning_mode', builder.reasoning_mode)
        for name in ('prefill_token_budget', 'max_prompt_tokens', 'context_window',
                     'max_output_tokens', 'max_retries'):
            kv(name, f'{getattr(runner, name):,}')
        kv('max_fulltext_tokens', f'{fulltext.max_fulltext_tokens:,}')
        kv('max_fill_rounds', builder.max_fill_rounds)
        kv('verdict_max_tokens', f'{builder.verdict_max_tokens:,}')
        for label, path in (('rewrite template', fulltext.rewrite_template_path),
                            ('extract template', builder.extract_template_path),
                            ('fill template', builder.fill_template_path),
                            ('verify template', builder.verify_template_path),
                            ('retry template', runner.retry_template_path)):
            kv(label, f'{path}' + ('' if path and Path(path).is_file() else '   MISSING'))

    def show_sources(start: ft.FulltextBuilderStartEvent) -> None:
        _rule('SOURCES  (xml handed to the parser)')
        print(f'  {"#":>3}  {"origin":<70} {"size":>12}')
        total = 0
        for index, path in enumerate(start.xml_paths, 1):
            nbytes = path.stat().st_size if path.is_file() else -1
            total += max(nbytes, 0)
            size = _size(nbytes) if nbytes >= 0 else 'MISSING'
            print(f'  {index:>3}  {_clip(str(path), 70):<70} {size:>12}')
        print(f'\n  {len(start.xml_paths)} source(s), {_size(total)} of xml')

    async def run_fulltext(
        builder: ft.FulltextBuilder, start: ft.FulltextBuilderStartEvent
    ) -> tuple[ft.FulltextBuilderStopEvent, Pass]:
        _rule('FULLTEXT PASS' + ('' if start.rewrite else '  (rewrite disabled)'))
        state = Pass(label='rewrite', unit='blk', started=time.perf_counter())
        handler = builder.run(start_event=start)
        async for event in handler.stream_events():
            if isinstance(event, ft.RewriteProgressEvent):
                state.tick(event.done, event.total)
                progress.update(state.line(eta=True))
        stop = await handler
        assert isinstance(stop, ft.FulltextBuilderStopEvent)
        state.seconds = time.perf_counter() - state.started
        progress.close(state.line())
        print(f'  {state.done}/{state.total} block(s) in {_duration(state.seconds)}')
        return stop, state

    def show_fulltexts(stop: ft.FulltextBuilderStopEvent) -> None:
        _rule('FULLTEXTS BUILT  (input to the extraction pass)')
        print(f'  {"doi":<32} {"blocks kept/in":>14} {"chars":>10} {"tokens":>8}  title')
        live = ft._live_records(stop.report)
        for doi, fulltext in stop.fulltext_by_doi.items():
            record = live[doi]
            print(f'  {_clip(doi, 32):<32} '
                  f'{f"{record.blocks_kept}/{record.blocks_in}":>14} '
                  f'{len(fulltext):>10,} {_num(_tokens(fulltext)):>8}  '
                  f'{_clip(stop.metadata_by_doi[doi].get("title"), 24)}')
        if not stop.fulltext_by_doi:
            print('  none')
        report = stop.report
        print(f'\n  {report.built} of {len(report.records)} source(s) built, '
              f'skipped: {report.skipped_by_reason or "none"}')

    async def run_dataset(
        builder: DatasetBuilder, start: DatasetBuilderStartEvent
    ) -> tuple[DatasetBuilderStopEvent, list[Pass], float]:
        _rule('EXTRACTION PASS' + ('' if start.verify else '  (verify disabled)'))
        print(f'  properties: {", ".join(start.property_names)}')
        print(f'  documents : {len(start.fulltext_by_doi)}')
        print(f'  passes    : extract, up to {builder.max_fill_rounds} fill round(s)'
              + (', verify (one call per extracted row)' if start.verify else ''))
        print()

        opened = time.perf_counter()
        passes: list[Pass] = []
        current: Pass | None = None
        handler = builder.run(start_event=start)
        async for event in handler.stream_events():
            if not isinstance(event, ProgressEvent):
                continue
            label = (f'{event.stage.value} {event.round_index}' if event.round_index
                     else event.stage.value)
            if current is None or label != current.label:
                if current is not None:
                    progress.close(current.line())
                unit = 'row' if event.stage is Stage.VERIFY else 'doc'
                current = Pass(label=label, unit=unit, total=event.total,
                               started=time.perf_counter())
                passes.append(current)
            current.tick(event.done, event.total)
            progress.update(current.line(eta=True))
        stop = await handler
        assert isinstance(stop, DatasetBuilderStopEvent)
        if current is not None:
            current.seconds = time.perf_counter() - current.started
            progress.close(current.line())
        return stop, passes, time.perf_counter() - opened

    def show_timing(fulltext: Pass, passes: list[Pass], dataset_seconds: float) -> None:
        _rule('TIMING  (wall clock per pass)')
        total = fulltext.seconds + dataset_seconds
        accounted = sum(state.seconds for state in passes)
        print(f'  {"pass":<10} {"items":>11} {"elapsed":>10} {"rate":>14} {"share":>8}')
        for state in [fulltext, *passes]:
            print(f'  {state.label:<10} {f"{state.done}/{state.total}":>11} '
                  f'{_duration(state.seconds):>10} '
                  f'{_rate(state.done, state.seconds, state.unit):>14} '
                  f'{_pct(state.seconds, total):>8}')
        other = dataset_seconds - accounted
        if other > 0.05:  # parsing, dedup, assembly: everything between the passes
            print(f'  {"other":<10} {"":>11} {_duration(other):>10} '
                  f'{"":>14} {_pct(other, total):>8}')
        print(f'\n  {"total":<10} {"":>11} {_duration(total):>10}')

    def show_documents(stop: DatasetBuilderStopEvent) -> None:
        _rule('DATASETS BUILT  (row accounting per document)')
        print('  a row is one (material, conditions, property) triple')
        print('  extracted  unique rows over every pass  =  kept + dropped')
        print('  stored     rows merged in from the store, never re-extracted')
        print('  filled     of those, rows a follow-up (fill) round added')
        print('  dropped    verifier said no, or no verdict and not kept')
        print('  unverified no usable yes/no verdict came back for the row')
        print('  rounds     fill rounds this document received')
        print('  bad        llm answers that would not parse\n')
        print(f'  {"doi":<32} {"materials":>9} {"kept":>6} {"stored":>6} {"extracted":>9} '
              f'{"filled":>6} {"dropped":>7} {"unverified":>10} {"rounds":>6} {"bad":>4}')
        live = _live_records(stop.report)
        totals = Counter()
        for doi, dataset in stop.dataset_by_doi.items():
            record = live[doi]
            for key, value in (('materials', len(dataset.root)),
                               ('kept', record.rows_kept),
                               ('stored', record.rows_stored),
                               ('extracted', record.rows_extracted),
                               ('filled', record.rows_filled),
                               ('dropped', record.rows_dropped),
                               ('unverified', record.rows_unverifiable),
                               ('bad', record.invalid_payloads)):
                totals[key] += value
            print(f'  {_clip(doi, 32):<32} {len(dataset.root):>9} {record.rows_kept:>6} '
                  f'{record.rows_stored:>6} {record.rows_extracted:>9} {record.rows_filled:>6} '
                  f'{record.rows_dropped:>7} {record.rows_unverifiable:>10} '
                  f'{record.fill_rounds:>6} {record.invalid_payloads:>4}')
        if not stop.dataset_by_doi:
            print('  none')
            return
        print(f'  {"-" * (WIDTH - 4)}')
        print(f'  {"all documents":<32} {totals["materials"]:>9} {totals["kept"]:>6} '
              f'{totals["stored"]:>6} {totals["extracted"]:>9} {totals["filled"]:>6} '
              f'{totals["dropped"]:>7} '
              f'{totals["unverified"]:>10} {"":>6} {totals["bad"]:>4}')

    def show_drops(start: DatasetBuilderStartEvent, report: BuildReport) -> None:
        _rule('ROWS DROPPED  (grouped by cause)')
        rejected: list[tuple[str, int]] = []
        unverifiable: list[tuple[str, int]] = []
        for record in report.records:
            lost = 0 if start.keep_unverifiable else record.rows_unverifiable
            if record.rows_dropped - lost:
                rejected.append((record.doi, record.rows_dropped - lost))
            if record.rows_unverifiable:
                unverifiable.append((record.doi, record.rows_unverifiable))

        kept_label = 'kept' if start.keep_unverifiable else 'dropped'
        groups = (('verifier said no', rejected),
                  (f'no usable verdict ({kept_label})', unverifiable))
        for reason, entries in groups:
            if not entries:
                continue
            print(f'\n  [{reason}] {sum(count for _, count in entries)} row(s)')
            for doi, count in entries:
                print(f'      {_clip(doi, 40):<40} {count:>5}')
        if not (rejected or unverifiable):
            print('  none')

        _rule('DOCUMENTS SKIPPED  (grouped by reason)')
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
                detail = f'  ({_clip(record.detail, 44)})' if record.detail else ''
                print(f'      {_clip(record.doi, 40):<40}{detail}'.rstrip())

    def show_focus(stop: DatasetBuilderStopEvent, doi: str) -> None:
        _rule(f'DATASET ROW BY ROW  ({doi})')
        print(f'  1 of {len(stop.dataset_by_doi)} built dataset(s); '
              f'--doi picks another, --max-rows shows more')
        print('  conditions are the discriminator: what the value holds under\n')
        print(f'  {"material":<30} {"conditions":<24} {"property":<16} '
              f'{"value":>12} {"unit"}')
        dataset = stop.dataset_by_doi[doi]
        shown = 0
        for material in dataset.root:
            conditions = ', '.join(f'{key}={value}'
                                   for key, value in (material.discriminator or {}).items())
            for index, entry in enumerate(material.properties):
                if shown >= args.max_rows:
                    break
                # repeat the material only on its first row: the eye follows the block
                name = _clip(material.material_name, 30) if index == 0 else ''
                print(f'  {name:<30} {_clip(conditions, 24):<24} '
                      f'{_clip(entry.property_name, 16):<16} {entry.value:>12,.6g} '
                      f'{_clip(entry.unit, 8):<8}'.rstrip())
                shown += 1
        total = _rows(dataset)
        if total > shown:
            print(f'  ... {total - shown} more row(s)')
        record = _records(stop.report)[doi]
        print(f'\n  {len(dataset.root)} material(s), {total} row(s) kept, '
              f'{record.rows_dropped} dropped, {record.rows_filled} from a fill round')

    def show_checks(
        ft_stop: ft.FulltextBuilderStopEvent,
        start: DatasetBuilderStartEvent,
        stop: DatasetBuilderStopEvent,
    ) -> None:
        _rule('CONSISTENCY  (what a downstream consumer relies on)')
        report, live = stop.report, _live_records(stop.report)
        records = _records(report)
        skipped = sum(report.skipped_by_reason.values())
        # every count below is documents unless the label says rows
        print(f'  xml sources            {len(ft_stop.report.records):>5}')
        print(f'  fulltexts built        {len(start.fulltext_by_doi):>5}')
        print(f'  documents with rows    {report.extracted:>5}')
        print(f'  documents kept         {report.built:>5}')
        print(f'  documents skipped      {skipped:>5}   {report.skipped_by_reason or "{}"}')
        print(f'  datasets returned      {len(stop.dataset_by_doi):>5}   '
              f'{sum(_rows(d) for d in stop.dataset_by_doi.values())} row(s)')
        print(f'  rows kept              {report.rows_kept:>5}')
        print(f'  rows from the store    {sum(r.rows_stored for r in report.records):>5}')
        print(f'  rows dropped           {report.rows_dropped:>5}\n')

        allowed = set(start.property_names)
        problems: list[str] = []
        if len(report.records) != len(start.fulltext_by_doi):
            problems.append(f'record count {len(report.records)} '
                            f'!= {len(start.fulltext_by_doi)} fulltexts')
        problems += [f'no dataset for built record: {doi}' for doi in live
                     if doi not in stop.dataset_by_doi]
        problems += [f'dataset without a built record: {doi}' for doi in stop.dataset_by_doi
                     if doi not in live]
        problems += [f'unknown doi: {doi}' for doi in stop.dataset_by_doi
                     if doi not in start.fulltext_by_doi]
        problems += [
            f'row accounting off: {doi} '
            f'({record.rows_kept}+{record.rows_dropped} != {record.rows_extracted})'
            for doi, record in records.items()
            if record.rows_kept + record.rows_dropped != record.rows_extracted
        ]
        problems += [f'row count off: {doi} ({_rows(dataset)} != '
                     f'{records[doi].rows_kept}+{records[doi].rows_stored})'
                     for doi, dataset in stop.dataset_by_doi.items()
                     if _rows(dataset) != records[doi].rows_kept + records[doi].rows_stored]
        problems += [f'empty dataset: {doi}' for doi, dataset in stop.dataset_by_doi.items()
                     if not dataset.root]
        problems += [f'unrequested property: {doi} ({entry.property_name})'
                     for doi, dataset in stop.dataset_by_doi.items()
                     for material in dataset.root for entry in material.properties
                     if entry.property_name not in allowed]
        problems += [f'unverifiable rows: {doi} ({record.rows_unverifiable})'
                     for doi, record in records.items() if record.rows_unverifiable]
        problems += [f'invalid payloads: {doi} ({record.invalid_payloads})'
                     for doi, record in records.items() if record.invalid_payloads]
        for line in problems[:10] or ['consistent']:
            print(f'  {line}')
        if len(problems) > 10:
            print(f'  ... and {len(problems) - 10} more')

    def write_outputs(
        ft_stop: ft.FulltextBuilderStopEvent, stop: DatasetBuilderStopEvent, out: Path
    ) -> None:
        _rule('OUTPUT')
        fulltext_dir, dataset_dir = out / 'fulltext', out / 'dataset'
        for directory in (fulltext_dir, dataset_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for doi, fulltext in ft_stop.fulltext_by_doi.items():
            (fulltext_dir / f'{_slug(doi)}.txt').write_text(fulltext, encoding='utf-8')
        for doi, dataset in stop.dataset_by_doi.items():
            (dataset_dir / f'{_slug(doi)}.json').write_text(
                dataset.model_dump_json(indent=2), encoding='utf-8'
            )
        files = {
            'dataset.json': json.dumps(
                {doi: dataset.model_dump(mode='json')
                 for doi, dataset in stop.dataset_by_doi.items()},
                ensure_ascii=False, indent=2),
            'metadata.json': json.dumps(ft_stop.metadata_by_doi, ensure_ascii=False, indent=2),
            'fulltext_report.json': ft_stop.report.model_dump_json(indent=2),
            'dataset_report.json': stop.report.model_dump_json(indent=2),
        }
        for name, payload in files.items():
            (out / name).write_text(payload, encoding='utf-8')
        print(f'  {len(ft_stop.fulltext_by_doi)} fulltext(s) -> {fulltext_dir.resolve()}/')
        print(f'  {len(stop.dataset_by_doi)} dataset(s)  -> {dataset_dir.resolve()}/')
        for name in files:
            print(f'  {name:<21} -> {(out / name).resolve()}')

    async def persist(
        ft_stop: ft.FulltextBuilderStopEvent, stop: DatasetBuilderStopEvent
    ) -> None:
        from sql_store import SQLStore, SQLStoreStartEvent

        _rule('STORE')
        # only these two mean the document could not be processed; anything else
        # was asked and simply yielded nothing, which the ledger records as empty
        failed = {SkipReason.OVERSIZED, SkipReason.NO_PAYLOAD}
        store = SQLStore(timeout=args.timeout)
        result = await store.run(start_event=SQLStoreStartEvent(
            action='write',
            stage='dataset',
            metadata_by_doi=ft_stop.metadata_by_doi,
            fulltext_by_doi=ft_stop.fulltext_by_doi,
            dataset_by_doi=stop.dataset_by_doi,
            attempted_by_property=stop.asked_by_property,
            skipped={record.doi: (record.detail or record.reason.value)
                     for record in stop.report.records if record.reason in failed},
            rewritten=not args.no_rewrite,
            verified=not args.no_verify,
            report=stop.report.model_dump(mode='json'),
        ))
        written = result.write
        print(f'  {store.db_path}')
        print(f'  +{written.documents} document(s), +{written.fulltexts} fulltext(s), '
              f'+{written.properties} value(s) ({written.properties_duplicate} already stored)')
        print(f'  coverage rows: {written.coverage}   totals: {written.totals}')

    async def main() -> int:
        configure_settings()

        fulltext = ft.FulltextBuilder(timeout=args.timeout, verbose=args.verbose)
        builder = DatasetBuilder(timeout=args.timeout, verbose=args.verbose)
        ft_start = ft.FulltextBuilderStartEvent(
            xml_paths=args.xml,
            recursive=args.recursive,
            rewrite=not args.no_rewrite,
            reuse=not args.no_reuse,
            strict=args.strict,
        )

        show_run(fulltext, builder, ft_start)
        show_sources(ft_start)

        ft_stop, ft_pass = await run_fulltext(fulltext, ft_start)
        show_fulltexts(ft_stop)
        if not ft_stop.fulltext_by_doi:
            print('\n  nothing to extract from')
            return 1

        start = DatasetBuilderStartEvent(
            property_names=args.properties,
            fulltext_by_doi=ft_stop.fulltext_by_doi,
            verify=not args.no_verify,
            keep_unverifiable=args.keep_unverifiable,
            reuse=not args.no_reuse,
        )
        stop, passes, dataset_seconds = await run_dataset(builder, start)

        show_timing(ft_pass, passes, dataset_seconds)
        show_documents(stop)
        show_drops(start, stop.report)

        focus = (args.doi or '').strip().lower() or next(iter(stop.dataset_by_doi), None)
        if focus in stop.dataset_by_doi:
            show_focus(stop, focus)
        elif args.doi:
            print(f'\n  {args.doi}: not among the built datasets')

        show_checks(ft_stop, start, stop)

        if args.db:
            await persist(ft_stop, stop)

        if args.out is not None:
            write_outputs(ft_stop, stop, Path(args.out).expanduser())

        return 0 if stop.dataset_by_doi else 1

    raise SystemExit(asyncio.run(main()))