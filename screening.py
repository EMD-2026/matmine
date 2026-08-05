"""Stored values -> the subset that satisfies a stated constraint, keyed by DOI.

DatasetBuilder's verify pass asks whether a row is faithful to the paper. This
asks something else: whether a row that is already known to be faithful meets a
condition the caller cares about -- measured on a thin film, at room temperature,
on a pristine rather than a cycled sample. Extraction is about correctness,
screening is about selection, so it is a separate pass that runs over the store
long after the mining is done, as often as there are questions to ask.

One Yes/No call per (value, constraint) pair, over the same batched runner every
other stage uses. Rows come from whichever of these is given, in order:

    frame              a DataFrame from SQLStore(action='query') -- richest,
                       carries property_id, so the answers can be stored
    dataset_by_doi     fresh from DatasetBuilder, plus fulltext_by_doi
    (nothing)          every stored value whose property_name has a constraint,
                       minus the pairs the ledger has already answered

`verdicts` on the stop event feeds straight back:

    screen = await screener.run(constraints={'band_gap': 'measured on a thin film'})
    await store.run(action='write', verdicts=screen.verdicts)

which fills the `screening` table, so the same constraint is never paid for twice
and `SELECT ... FROM screened WHERE constraint_name = 'band_gap' AND verdict = 1`
is the screened dataset from then on.

__main__ screens the store against constraints given on the command line and
prints every stage: the effective config, the rows collected and where they came
from, the pass itself, per-constraint and per-document accounting, the rows it
rejected, and a consistency check over the returned datasets.
"""
# No `from __future__ import annotations`: workflow steps are dispatched on the
# runtime annotation object of their event parameter. Needs Python >= 3.11.

import asyncio
import json
import logging
from collections import Counter
from enum import Enum

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import utils
from dataset_builder import PropertyRow, _to_dataset
from harmony_batch import HarmonyConversationBatch
from llm_batch import LLMBatchRunner, ProgressFn
from schemas import MaterialDatasetBase, create_material_dataset
from sql_store import open_database

logger = logging.getLogger('screening')

CONSTRAINT_TEMPLATE = 'screening/1_validating_constraints.json'

VERDICT_MAX_TOKENS = 32_768  # generation cap for one yes/no answer
NEGATIVE_VERDICT = 'No'      # last-resort payload for one row

RowKey = tuple[str, int]  # (constraint name, row index within that constraint)


class Source(str, Enum):
    FRAME = 'frame'        # a query result handed in by the caller
    COLLECTOR = 'collector'  # dataset_by_doi straight from DatasetBuilder
    STORE = 'store'        # everything the constraints apply to


class SkipReason(str, Enum):
    NO_TEXT = 'no_text'            # no fulltext to judge the value against
    ALL_REJECTED = 'all_rejected'  # screened, nothing survived


class ScreenRow(PropertyRow):
    """A property row plus the identities the pass needs: its paper and its ledger key."""

    doi: str
    property_id: int | None = None  # None when the row was never stored


class Constraint(BaseModel):
    name: str           # ledger label; unique within one run
    property_name: str  # the values it applies to
    text: str           # what the verifier is asked to check


class ConstraintReport(BaseModel):
    name: str
    property_name: str
    asked: int = 0
    kept: int = 0
    rejected: int = 0
    unanswered: int = 0  # no usable verdict came back


class DocumentReport(BaseModel):
    """One record per doi that owned at least one candidate row.

    rows_kept + rows_rejected == rows_screened. rows_unanswered is a diagnostic
    subset of one of the two, depending on `keep_unanswered`. Rows carried by the
    ledger or by no constraint at all are counted apart and never screened.
    """

    doi: str
    reason: SkipReason | None = None
    detail: str | None = None
    rows_screened: int = 0   # rows at least one constraint applied to
    rows_kept: int = 0       # of those, rows that passed every one of them
    rows_rejected: int = 0
    rows_unanswered: int = 0  # a constraint came back without a usable verdict
    rows_reused: int = 0     # kept on an earlier run's verdict, never re-asked
    rows_untouched: int = 0  # no constraint applied, carried through unchanged


class BuildReport(BaseModel):
    source: Source = Source.STORE
    candidates: int = 0  # rows collected before the ledger was consulted
    reused: int = 0      # of those, already answered in an earlier run
    records: list[DocumentReport] = Field(default_factory=list)
    constraints: list[ConstraintReport] = Field(default_factory=list)

    @computed_field
    @property
    def screened(self) -> int:
        return sum(r.rows_screened for r in self.records)

    @computed_field
    @property
    def kept(self) -> int:
        return sum(r.rows_kept for r in self.records)

    @computed_field
    @property
    def rejected(self) -> int:
        return sum(r.rows_rejected for r in self.records)

    @computed_field
    @property
    def built(self) -> int:
        return sum(r.reason is None for r in self.records)

    @computed_field
    @property
    def untouched(self) -> int:
        return sum(r.rows_untouched for r in self.records)

    @computed_field
    @property
    def skipped_by_reason(self) -> dict[str, int]:
        return dict(Counter(r.reason.value for r in self.records if r.reason))


def _records(report: BuildReport) -> dict[str, DocumentReport]:
    return {r.doi: r for r in report.records}


def _normalize(name: str) -> str:
    return '_'.join(str(name).lower().split())


def _rows_from_frame(frame: pd.DataFrame) -> dict[str, list[ScreenRow]]:
    """Any result carrying the value columns; `property_id` and `fulltext` optional."""
    required = {'doi', 'material_name', 'property_name', 'value', 'unit'}
    if not required <= set(frame.columns):
        raise ValueError(f'frame is missing {sorted(required - set(frame.columns))}')

    rows: dict[str, list[ScreenRow]] = {}
    for record in frame.dropna(subset=['doi', 'property_name', 'value']).itertuples():
        raw = getattr(record, 'discriminator', None)
        try:
            discriminator = json.loads(raw) if isinstance(raw, str) and raw else {}
        except (TypeError, ValueError):
            discriminator = {}
        property_id = getattr(record, 'property_id', None)
        rows.setdefault(str(record.doi), []).append(ScreenRow(
            doi=str(record.doi),
            property_id=None if property_id is None or pd.isna(property_id)
            else int(property_id),
            material_name=str(record.material_name),
            discriminator={str(k): str(v) for k, v in discriminator.items()},
            property_name=str(record.property_name),
            value=float(record.value),
            unit='' if record.unit is None else str(record.unit),
        ))
    return rows


def _rows_from_datasets(
    dataset_by_doi: dict[str, MaterialDatasetBase],
) -> dict[str, list[ScreenRow]]:
    rows: dict[str, list[ScreenRow]] = {}
    for doi, dataset in dataset_by_doi.items():
        for material in getattr(dataset, 'root', []):
            for entry in material.properties:
                rows.setdefault(doi, []).append(ScreenRow(
                    doi=doi,
                    material_name=material.material_name,
                    discriminator={str(k): str(v)
                                   for k, v in (material.discriminator or {}).items()},
                    property_name=entry.property_name,
                    value=float(entry.value),
                    unit=entry.unit,
                ))
    return rows


def _fulltexts_from_frame(frame: pd.DataFrame) -> dict[str, str]:
    if not {'doi', 'fulltext'} <= set(frame.columns):
        return {}
    pairs = frame[['doi', 'fulltext']].dropna().drop_duplicates(subset='doi')
    return {str(row.doi): str(row.fulltext) for row in pairs.itertuples()}


class ScreeningStartEvent(StartEvent):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # dict form is `property_name -> constraint text`, which names the ledger
    # label after the property; the list form separates the two
    constraints: list[Constraint] = Field(...)

    frame: pd.DataFrame | None = None                       # SQLStore query result
    dataset_by_doi: dict[str, MaterialDatasetBase] = Field(default_factory=dict)
    fulltext_by_doi: dict[str, str] = Field(default_factory=dict)
    dois: list[str] = Field(default_factory=list)           # store source: restrict to these
    reuse: bool = True                                      # skip pairs the ledger answered
    keep_unanswered: bool = False                           # keep rows with no verdict
    keep_untouched: bool = True                             # keep rows no constraint applies to

    @field_validator('constraints', mode='before')
    @classmethod
    def _normalize_constraints(cls, value: object) -> list:
        if isinstance(value, dict):
            value = [{'name': name, 'property_name': name, 'text': text}
                     for name, text in value.items()]
        assert isinstance(value, list), f'constraints must be a dict or list, got {type(value)}'
        normalized = []
        for item in value:
            item = dict(item) if isinstance(item, dict) else item.model_dump()
            item['name'] = _normalize(item['name'])
            item['property_name'] = _normalize(item['property_name'])
            assert str(item.get('text', '')).strip(), f'constraint {item["name"]!r} has no text'
            normalized.append(item)
        names = [item['name'] for item in normalized]
        assert names, 'constraints must not be empty'
        assert len(names) == len(set(names)), f'duplicate constraint name in {names}'
        return normalized


class ScreenRequestEvent(Event):
    rows_by_doi: dict[str, list[ScreenRow]]
    fulltext_by_doi: dict[str, str]
    constraints: list[Constraint]
    keep_unanswered: bool
    keep_untouched: bool
    report: BuildReport


class AssembleEvent(Event):
    kept_by_doi: dict[str, list[ScreenRow]]
    verdicts: list[dict]
    report: BuildReport


class ScreeningProgressEvent(Event):
    done: int
    total: int


class ScreeningStopEvent(StopEvent):
    dataset_by_doi: dict[str, MaterialDatasetBase]  # only for dois with survivors
    verdicts: list[dict]                            # SQLStoreStartEvent(verdicts=...)
    report: BuildReport


class ConstraintScreener(Workflow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.runner = LLMBatchRunner()
        self.db = open_database()
        self.constraint_template_path = utils.prompt_path(CONSTRAINT_TEMPLATE)
        self.reasoning_mode = utils.setting('reasoning_mode', utils.REASONING_MODE)
        self.verdict_max_tokens = utils.setting('verdict_max_tokens', VERDICT_MAX_TOKENS)

    @staticmethod
    def _progress(ctx: Context) -> ProgressFn:
        def on_progress(done: int, total: int) -> None:
            ctx.write_event_to_stream(ScreeningProgressEvent(done=done, total=total))

        return on_progress

    @step
    async def collect_rows(
        self, ctx: Context, ev: ScreeningStartEvent
    ) -> ScreenRequestEvent | AssembleEvent:
        property_names = list(dict.fromkeys(c.property_name for c in ev.constraints))
        report = BuildReport(constraints=[
            ConstraintReport(name=c.name, property_name=c.property_name)
            for c in ev.constraints
        ])

        if ev.frame is not None:
            report.source = Source.FRAME
            rows_by_doi = _rows_from_frame(ev.frame)
            fulltext_by_doi = {**_fulltexts_from_frame(ev.frame), **ev.fulltext_by_doi}
        elif ev.dataset_by_doi:
            report.source = Source.COLLECTOR
            rows_by_doi = _rows_from_datasets(ev.dataset_by_doi)
            fulltext_by_doi = dict(ev.fulltext_by_doi)
        else:
            report.source = Source.STORE
            if self.db is None:
                raise RuntimeError(
                    'no rows given and Settings.db_path is unset; pass a frame, a '
                    'dataset_by_doi, or configure a store')
            frame = await asyncio.to_thread(
                self.db.screening_rows, property_names, ev.dois or None
            )
            rows_by_doi = _rows_from_frame(frame) if len(frame) else {}
            fulltext_by_doi = {**_fulltexts_from_frame(frame), **ev.fulltext_by_doi}

        report.candidates = sum(len(rows) for rows in rows_by_doi.values())

        # the ledger only helps when the rows carry the identity it is keyed by
        answered: dict[tuple[int, str], bool] = {}
        if ev.reuse and self.db is not None:
            identified = [row.property_id for rows in rows_by_doi.values()
                          for row in rows if row.property_id is not None]
            if identified:
                answered = await asyncio.to_thread(
                    self.db.verdicts, [c.name for c in ev.constraints], list(rows_by_doi)
                )

        if answered:
            applies = {c.property_name: c.name for c in ev.constraints}
            kept_by_doi: dict[str, list[ScreenRow]] = {}
            for doi, rows in rows_by_doi.items():
                pending = []
                for row in rows:
                    name = applies.get(row.property_name)
                    key = (row.property_id, name)
                    if row.property_id is None or name is None or key not in answered:
                        pending.append(row)
                        continue
                    report.reused += 1
                    if answered[key]:  # an earlier run already let it through
                        kept_by_doi.setdefault(doi, []).append(row)
                rows_by_doi[doi] = pending
            logger.info('ledger: %d of %d row(s) already answered',
                        report.reused, report.candidates)
        else:
            kept_by_doi = {}

        # a doi whose every row the ledger answered still gets a record
        candidates = set(rows_by_doi)
        rows_by_doi = {doi: rows for doi, rows in rows_by_doi.items() if rows}
        report.records = [
            DocumentReport(doi=doi) for doi in sorted(candidates | set(kept_by_doi))
        ]
        records = _records(report)
        for doi, rows in kept_by_doi.items():  # carried over from the ledger
            records[doi].rows_reused += len(rows)

        if not rows_by_doi:
            return AssembleEvent(kept_by_doi=kept_by_doi, verdicts=[], report=report)

        return ScreenRequestEvent(
            rows_by_doi=rows_by_doi,
            fulltext_by_doi=fulltext_by_doi,
            constraints=ev.constraints,
            keep_unanswered=ev.keep_unanswered,
            keep_untouched=ev.keep_untouched,
            report=report,
        )

    @step
    async def screen_rows(self, ctx: Context, ev: ScreenRequestEvent) -> AssembleEvent:
        records = _records(ev.report)
        reports = {c.name: c for c in ev.report.constraints}
        by_property: dict[str, list[Constraint]] = {}
        for constraint in ev.constraints:
            by_property.setdefault(constraint.property_name, []).append(constraint)

        keys: list[RowKey] = []
        texts: list[str] = []
        asked: list[tuple[int, Constraint]] = []  # one entry per prompt
        screened: list[ScreenRow] = []            # one entry per row, indexed by the above
        kept_by_doi: dict[str, list[ScreenRow]] = {}
        counter = Counter()

        for doi, doc_rows in ev.rows_by_doi.items():
            record = records[doi]
            fulltext = ev.fulltext_by_doi.get(doi, '')
            for row in doc_rows:
                applicable = by_property.get(row.property_name, [])
                if not applicable:  # no constraint asks about this property
                    record.rows_untouched += 1
                    if ev.keep_untouched:
                        kept_by_doi.setdefault(doi, []).append(row)
                    continue

                record.rows_screened += 1
                if not fulltext:  # nothing to judge the value against
                    record.reason = SkipReason.NO_TEXT
                    record.detail = 'no fulltext to judge the value against'
                    record.rows_unanswered += 1
                    for constraint in applicable:
                        reports[constraint.name].unanswered += 1
                    if ev.keep_unanswered:
                        record.rows_kept += 1
                        kept_by_doi.setdefault(doi, []).append(row)
                    else:
                        record.rows_rejected += 1
                    continue

                index = len(screened)
                screened.append(row)
                for constraint in applicable:
                    keys.append((constraint.name, counter[constraint.name]))
                    counter[constraint.name] += 1
                    asked.append((index, constraint))
                    texts.append(fulltext)
                    reports[constraint.name].asked += 1

        if not keys:
            return AssembleEvent(kept_by_doi=kept_by_doi, verdicts=[], report=ev.report)

        rows = [screened[index] for index, _ in asked]
        constraints = [constraint for _, constraint in asked]
        batch = HarmonyConversationBatch.from_template_file(
            self.constraint_template_path,
            keys,
            REASONING_MODE=self.reasoning_mode,
            TEXT=texts,
            CONSTRAINT=[c.text for c in constraints],
            PROPERTY_NAME=[row.property_name for row in rows],
            VALUE=[row.value for row in rows],
            UNIT=[row.unit for row in rows],
            MATERIAL_NAME=[row.material_name for row in rows],
            DISCRIMINATOR=[row.discriminator_json for row in rows],
        )

        on_progress = self._progress(ctx)
        on_progress(0, len(keys))
        result = await self.runner.run_with_retries(
            batch,
            keys,
            max_tokens=self.verdict_max_tokens,
            extra_body={'guided_choice': ['Yes', 'No']},
            fallback_text=NEGATIVE_VERDICT,
            on_progress=on_progress,
        )

        unusable = {*result.unresolved, *result.dropped}
        answers = {
            key: 'yes' in text.strip().casefold()
            for key, text in result.outputs.items()
            if key not in unusable
        }

        # a row survives only if every constraint on it says yes
        keep = [True] * len(screened)
        unanswered = [False] * len(screened)
        verdicts: list[dict] = []
        for key, (index, constraint) in zip(keys, asked, strict=True):
            report = reports[constraint.name]
            if key not in answers:  # never asked, or no usable answer
                unanswered[index] = True
                report.unanswered += 1
                if not ev.keep_unanswered:
                    keep[index] = False
                continue
            if answers[key]:
                report.kept += 1
            else:
                report.rejected += 1
                keep[index] = False
            if screened[index].property_id is not None:
                verdicts.append({
                    'property_id': screened[index].property_id,
                    'constraint_name': constraint.name,
                    'verdict': answers[key],
                    'constraint_text': constraint.text,
                })

        for index, row in enumerate(screened):
            record = records[row.doi]
            record.rows_unanswered += int(unanswered[index])
            if keep[index]:
                record.rows_kept += 1
                kept_by_doi.setdefault(row.doi, []).append(row)
            else:
                record.rows_rejected += 1

        return AssembleEvent(
            kept_by_doi=kept_by_doi, verdicts=verdicts, report=ev.report
        )

    @step
    async def assemble_datasets(
        self, ctx: Context, ev: AssembleEvent
    ) -> ScreeningStopEvent:
        records = _records(ev.report)
        dataset_by_doi: dict[str, MaterialDatasetBase] = {}

        names = sorted({row.property_name
                        for rows in ev.kept_by_doi.values() for row in rows})
        dataset_type = create_material_dataset(names) if names else None

        for doi, record in records.items():
            rows = ev.kept_by_doi.get(doi, [])
            if not rows:
                if record.reason is None:
                    record.reason = SkipReason.ALL_REJECTED
                    record.detail = f'{record.rows_screened} row(s) screened, none kept'
                continue
            record.reason = None  # a survivor overrides a per-row NO_TEXT
            dataset_by_doi[doi] = _to_dataset(dataset_type, rows)

        logger.info('screened %d row(s): %d kept, %d rejected, %d document(s) left',
                    ev.report.screened, ev.report.kept, ev.report.rejected,
                    len(dataset_by_doi))

        return ScreeningStopEvent(
            dataset_by_doi=dataset_by_doi, verdicts=ev.verdicts, report=ev.report
        )


if __name__ == '__main__':
    import argparse
    import os
    import re
    import sys
    import time
    from pathlib import Path

    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike

    from llm_batch import CONTEXT_WINDOW, LLM_TEMPERATURE, LLM_TIMEOUT
    from sql_store import SQLStore, SQLStoreStartEvent

    WIDTH = 100

    cli = argparse.ArgumentParser(
        description='Screen stored values against constraints and show every stage: '
                    'the rows collected, the pass, per-constraint and per-document '
                    'accounting, the rows rejected and a consistency check.'
    )
    cli.add_argument('-c', '--constraint', dest='constraints', nargs='+', required=True,
                     metavar='PROPERTY=TEXT',
                     help='e.g. band_gap="measured on a thin film, not bulk"')
    cli.add_argument('--db', required=True, help='sqlite store holding the values')
    cli.add_argument('--sql', help='statement selecting the rows to screen '
                                   '(default: every value the constraints apply to)')
    cli.add_argument('--request', help='natural-language row selection, planned into sql')
    cli.add_argument('--doi', action='append', default=[],
                     help='restrict to this doi; repeatable')
    cli.add_argument('--no-reuse', action='store_true',
                     help='re-screen pairs the ledger already answered')
    cli.add_argument('--keep-unanswered', action='store_true',
                     help='keep rows that never got a verdict')
    cli.add_argument('--persist', action='store_true',
                     help='write the verdicts back to the screening ledger')
    cli.add_argument('--prompt-dir', default=str(utils.PROMPT_DIR),
                     help='root holding screening/ and error/ templates')
    cli.add_argument('--reasoning-mode', default=utils.REASONING_MODE,
                     help='harmony reasoning header')
    cli.add_argument('--max-rows', type=int, default=40, help='rows listed per section')
    cli.add_argument('--timeout', type=float, default=None, help='workflow timeout')
    cli.add_argument('--http-log', action='store_true',
                     help='keep the per-request http client log lines')
    cli.add_argument('-v', '--verbose', action='store_true', help='DEBUG logging')
    args = cli.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )
    if not (args.verbose or args.http_log):
        for noisy in ('httpx', 'httpcore', 'openai', 'openai._base_client'):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def parse_constraints(items: list[str]) -> dict[str, str]:
        parsed: dict[str, str] = {}
        for item in items:
            name, sep, text = item.partition('=')
            if not sep or not text.strip():
                raise SystemExit(f'--constraint expects PROPERTY=TEXT, got {item!r}')
            parsed[name.strip()] = text.strip()
        return parsed

    def configure_settings() -> None:
        """The one tuning point. Unset keys keep the module defaults."""
        Settings.db_path = Path(args.db).expanduser()
        Settings.prompt_dir = Path(args.prompt_dir).expanduser()
        Settings.reasoning_mode = args.reasoning_mode
        Settings.context_window = CONTEXT_WINDOW
        Settings.batched_llm = OpenAILike(
            model=os.environ.get('LLM_MODEL'),  # openai/gpt-oss-120b
            api_base=os.environ.get('LLM_API_BASE'),  # http://localhost:1990/v1
            api_key=os.environ.get('LLM_API_KEY', 'EMPTY'),
            context_window=Settings.context_window,
            is_chat_model=False,  # harmony prompts are pre-tokenized, never re-wrapped
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT,
        )
        if args.request:  # planning talks to /chat/completions, like retrieval.py
            Settings.planner_llm = OpenAILike(
                model=os.environ.get('LLM_MODEL'),
                api_base=os.environ.get('LLM_API_BASE'),
                api_key=os.environ.get('LLM_API_KEY', 'EMPTY'),
                context_window=Settings.context_window,
                is_chat_model=True,
                is_function_calling_model=False,
                temperature=0.0,
                timeout=LLM_TIMEOUT,
            )

    def _rule(title: str) -> None:
        print(f'\n{"=" * WIDTH}\n{title}\n{"=" * WIDTH}')

    def _clip(text: object, width: int) -> str:
        body = ' '.join(str(text or '').split())
        return body if len(body) <= width else body[: width - 1] + '\u2026'

    def _pct(part: int, whole: int) -> str:
        return f'{100 * part / whole:.1f}%' if whole else 'n/a'

    def _rows_of(dataset: MaterialDatasetBase) -> int:
        return sum(len(material.properties) for material in dataset.root)

    def show_run(screener: ConstraintScreener, start: ScreeningStartEvent) -> None:
        _rule('RUN  (effective configuration)')
        runner = screener.runner

        def kv(label: str, value: object) -> None:
            print(f'  {label:<20}: {value}')

        kv('store', screener.db.path if screener.db is not None else 'none')
        kv('rows from', 'sql/request' if start.frame is not None else
                        'collector' if start.dataset_by_doi else 'store')
        kv('reuse', f'{start.reuse}    keep_unanswered: {start.keep_unanswered}    '
                    f'keep_untouched: {start.keep_untouched}')
        kv('model', getattr(runner.llm, 'model', '?'))
        kv('api_base', getattr(runner.llm, 'api_base', '?'))
        kv('reasoning_mode', screener.reasoning_mode)
        kv('verdict_max_tokens', f'{screener.verdict_max_tokens:,}')
        for label, path in (('constraint template', screener.constraint_template_path),
                            ('retry template', runner.retry_template_path)):
            kv(label, f'{path}' + ('' if path and Path(path).is_file() else '   MISSING'))
        print()
        for constraint in start.constraints:
            print(f'  [{constraint.name}] on {constraint.property_name}')
            print(f'      {_clip(constraint.text, WIDTH - 8)}')

    async def select_rows() -> pd.DataFrame | None:
        if not (args.sql or args.request):
            return None
        _rule('ROW SELECTION  (SQLStore query)')
        store = SQLStore(timeout=args.timeout)
        stop = await store.run(start_event=SQLStoreStartEvent(
            action='query', sql=args.sql or '', request=args.request or '',
            materialize=False,
        ))
        print('\n'.join(f'  {line}' for line in stop.sql.splitlines()))
        print(f'\n  {stop.rows} row(s), truncated={stop.truncated}')
        if stop.frame is not None and stop.rows:
            print('\n'.join(f'  {line}'
                            for line in stop.frame.head(5).to_string().splitlines()))
        return stop.frame

    async def run_workflow(
        screener: ConstraintScreener, start: ScreeningStartEvent
    ) -> ScreeningStopEvent:
        _rule('SCREENING PASS  (one yes/no call per value)')
        started = time.perf_counter()
        last = ''
        handler = screener.run(start_event=start)
        async for event in handler.stream_events():
            if not isinstance(event, ScreeningProgressEvent):
                continue
            elapsed = time.perf_counter() - started
            rate = event.done / elapsed if elapsed > 0 else 0.0
            last = (f'  rows {event.done:>6}/{event.total:<6} '
                    f'{_pct(event.done, event.total):>6}  {rate:5.1f} row/s')
            print(f'\r{last}', end='', flush=True)
        stop = await handler
        assert isinstance(stop, ScreeningStopEvent)
        if last:
            print()
        print(f'  done in {time.perf_counter() - started:.1f}s')
        return stop

    def show_constraints(report: BuildReport) -> None:
        _rule('CONSTRAINTS  (verdicts per constraint)')
        print(f'  {"constraint":<28} {"property":<20} {"asked":>7} {"kept":>7} '
              f'{"rejected":>9} {"no verdict":>11} {"pass rate":>10}')
        for entry in report.constraints:
            print(f'  {_clip(entry.name, 28):<28} {_clip(entry.property_name, 20):<20} '
                  f'{entry.asked:>7} {entry.kept:>7} {entry.rejected:>9} '
                  f'{entry.unanswered:>11} {_pct(entry.kept, entry.asked):>10}')
        print(f'\n  {report.candidates} candidate row(s), {report.reused} already '
              f'answered by the ledger, {report.screened} screened now')

    def show_documents(stop: ScreeningStopEvent) -> None:
        _rule('DOCUMENTS  (row accounting per doi)')
        print(f'  {"doi":<34} {"materials":>9} {"screened":>8} {"kept":>6} '
              f'{"rejected":>8} {"no verdict":>10} {"reused":>6} {"untouched":>9}')
        shown = 0
        for doi, record in _records(stop.report).items():
            if shown >= args.max_rows:
                break
            dataset = stop.dataset_by_doi.get(doi)
            print(f'  {_clip(doi, 34):<34} '
                  f'{len(dataset.root) if dataset else 0:>9} {record.rows_screened:>8} '
                  f'{record.rows_kept:>6} {record.rows_rejected:>8} '
                  f'{record.rows_unanswered:>10} {record.rows_reused:>6} '
                  f'{record.rows_untouched:>9}')
            shown += 1
        if not stop.report.records:
            print('  none')
        elif len(stop.report.records) > shown:
            print(f'  ... {len(stop.report.records) - shown} more document(s)')

    def show_skips(report: BuildReport) -> None:
        _rule('DOCUMENTS DROPPED  (grouped by reason)')
        grouped: dict[str, list[DocumentReport]] = {}
        for record in report.records:
            if record.reason is not None:
                grouped.setdefault(record.reason.value, []).append(record)
        if not grouped:
            print('  none')
            return
        for reason, records in sorted(grouped.items()):
            print(f'\n  [{reason}] {len(records)}')
            for record in records[: args.max_rows]:
                detail = f'  ({_clip(record.detail, 44)})' if record.detail else ''
                print(f'      {_clip(record.doi, 40):<40}{detail}'.rstrip())
            if len(records) > args.max_rows:
                print(f'      ... {len(records) - args.max_rows} more')

    def show_checks(start: ScreeningStartEvent, stop: ScreeningStopEvent) -> None:
        _rule('CONSISTENCY  (what a downstream consumer relies on)')
        report = stop.report
        records = _records(report)
        print(f'  candidates        {report.candidates:>6}')
        print(f'  reused            {report.reused:>6}')
        print(f'  screened          {report.screened:>6}')
        print(f'  kept              {report.kept:>6}')
        print(f'  rejected          {report.rejected:>6}')
        print(f'  untouched         {report.untouched:>6}   '
              f'carried through: {start.keep_untouched}')
        print(f'  documents left    {len(stop.dataset_by_doi):>6}')
        print(f'  verdicts to store {len(stop.verdicts):>6}')
        print(f'  skipped           {sum(report.skipped_by_reason.values()):>6}   '
              f'{report.skipped_by_reason or "{}"}\n')

        allowed = {c.property_name for c in start.constraints}
        carried = start.keep_untouched
        problems: list[str] = []
        problems += [
            f'row accounting off: {doi} '
            f'({record.rows_kept}+{record.rows_rejected} != {record.rows_screened})'
            for doi, record in records.items()
            if record.rows_kept + record.rows_rejected != record.rows_screened
        ]
        problems += [f'dataset without a record: {doi}' for doi in stop.dataset_by_doi
                     if doi not in records]
        problems += [
            f'row count off: {doi} ({_rows_of(dataset)} != {records[doi].rows_kept}'
            f'+{records[doi].rows_reused}'
            + (f'+{records[doi].rows_untouched})' if carried else ')')
            for doi, dataset in stop.dataset_by_doi.items()
            if _rows_of(dataset) != records[doi].rows_kept + records[doi].rows_reused
            + (records[doi].rows_untouched if carried else 0)
        ]
        problems += [f'empty dataset: {doi}' for doi, dataset in stop.dataset_by_doi.items()
                     if not dataset.root]
        if not start.keep_untouched:
            problems += [f'unconstrained property survived: {doi} ({entry.property_name})'
                         for doi, dataset in stop.dataset_by_doi.items()
                         for material in dataset.root for entry in material.properties
                         if entry.property_name not in allowed]
        for line in problems[:10] or ['consistent']:
            print(f'  {line}')
        if len(problems) > 10:
            print(f'  ... and {len(problems) - 10} more')

    async def persist(stop: ScreeningStopEvent) -> None:
        _rule('STORE')
        if not stop.verdicts:
            print('  nothing to write: the screened rows carry no property_id')
            return
        store = SQLStore(timeout=args.timeout)
        result = await store.run(start_event=SQLStoreStartEvent(
            action='write', stage='screening', verdicts=stop.verdicts,
            report=stop.report.model_dump(mode='json'),
        ))
        print(f'  {store.db_path}')
        print(f'  {result.write.verdicts} verdict(s) upserted   '
              f'totals: {result.write.totals}')

    async def main() -> int:
        configure_settings()

        screener = ConstraintScreener(timeout=args.timeout, verbose=args.verbose)
        start = ScreeningStartEvent(
            constraints=parse_constraints(args.constraints),
            frame=await select_rows(),
            dois=[doi.strip().lower() for doi in args.doi],
            reuse=not args.no_reuse,
            keep_unanswered=args.keep_unanswered,
        )

        show_run(screener, start)
        stop = await run_workflow(screener, start)

        show_constraints(stop.report)
        show_documents(stop)
        show_skips(stop.report)
        show_checks(start, stop)

        if args.persist:
            await persist(stop)

        return 0 if stop.dataset_by_doi else 1

    raise SystemExit(asyncio.run(main()))