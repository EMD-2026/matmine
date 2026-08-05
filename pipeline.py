"""Integrated mining pipeline: one workflow chaining the five stage workflows.

    scope    SQLStore PLAN       what the store already holds for these properties
    retrieve LiteratureRetriever request/query -> fulltext XML, keyed by DOI
    fulltext FulltextBuilder     XML -> clean plain-text fulltext
    dataset  DatasetBuilder      fulltext -> verified property rows
    store    SQLStore WRITE      persist everything, update the coverage ledger
    screen   ConstraintScreener  rows -> the subset satisfying stated constraints

Every hand-off is the contract the stage workflows already publish:
`xml_by_doi` -> `xml_content`, `fulltext_by_doi` -> `fulltext_by_doi`,
`asked_by_property` -> the coverage ledger, `verdicts` -> the screening ledger.
Stages a run does not need are skipped: local XML bypasses retrieval,
`include_stored` mines the stored corpus with no retrieval at all, persistence
and screening only happen when a store or constraints are given.

Screening runs after persistence on purpose: verdicts are keyed by
`property_id`, which exists only once the rows are stored, so the store-backed
path screens the stored rows (and fills the screening ledger), while the
storeless path screens the collector output directly and returns the screened
datasets without a ledger.

Sub-workflow progress events are re-emitted on this workflow's stream as
`PipelineProgressEvent(phase, stage, done, total)`, so one consumer clocks the
whole run.
"""
# No `from __future__ import annotations`: steps dispatch on runtime annotations.

import asyncio
import json
import logging
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import dataset_builder as dsb
import fulltext_builder as ftb
import retrieval as rtv
import screening as scr
import sql_store as sqs
import utils
from schemas import MaterialDatasetBase

logger = logging.getLogger('pipeline')

PIPELINE_STAGE = 'pipeline'   # value for the `run.stage` column
SCREENING_STAGE = 'screening'


class Phase(str, Enum):
    SCOPE = 'scope'
    RETRIEVE = 'retrieve'
    FULLTEXT = 'fulltext'
    DATASET = 'dataset'
    STORE = 'store'
    SCREEN = 'screen'


class PipelineStartEvent(StartEvent):
    property_names: list[str] = Field(...)

    # retrieval source: natural language, or explicit query arguments
    request: str = ''
    topic: str | None = None
    anywhere: str | None = None
    years: str | None = None
    open_access: bool | None = None
    max_results: int | None = None
    plan: bool = True            # False needs explicit topic/anywhere

    # local sources: used alongside (or instead of) retrieval
    xml_content: list[str] = Field(default_factory=list)
    recursive: bool = False      # must precede xml_paths (FulltextBuilder contract)
    xml_paths: list[Path] = Field(default_factory=list)

    # screening: empty disables the stage; dict form is property_name -> text
    constraints: list[scr.Constraint] = Field(default_factory=list)
    keep_unanswered: bool = False  # keep rows with no usable verdict
    keep_untouched: bool = True    # keep rows no constraint applies to

    # stage toggles
    include_stored: bool = False  # also mine stored fulltexts still pending these properties
    rewrite: bool = True
    verify: bool = True
    keep_unverifiable: bool = False
    reuse: bool = True            # skip stored dois, reuse fulltext, honor the ledgers
    persist: bool = True          # write back when a store is configured
    strict: bool = False

    @field_validator('constraints', mode='before')
    @classmethod
    def _normalize_constraints(cls, value: object) -> list:
        if not value:
            return []
        if isinstance(value, dict):
            value = [{'name': name, 'property_name': name, 'text': text}
                     for name, text in value.items()]
        items = []
        for item in value:
            data = item.model_dump() if isinstance(item, scr.Constraint) else dict(item)
            data['name'] = scr._normalize(data['name'])
            data['property_name'] = scr._normalize(data['property_name'])
            items.append(data)
        return items

    @model_validator(mode='after')
    def _validate(self) -> 'PipelineStartEvent':
        has_retrieval = bool(self.request.strip() or self.topic or self.anywhere)
        has_local = bool(self.xml_content or self.xml_paths)
        if not (has_retrieval or has_local or self.include_stored):
            raise ValueError(
                'provide a retrieval request/query, local XML, or include_stored=True'
            )
        names = {c.name for c in self.constraints}
        if len(names) != len(self.constraints):
            raise ValueError('duplicate constraint name')
        return self

    @property
    def wants_retrieval(self) -> bool:
        return bool(self.request.strip() or self.topic or self.anywhere)


class RetrieveEvent(Event):
    start: PipelineStartEvent
    stored_fulltext: dict[str, str]
    work_plan: sqs.WorkPlan | None


class BuildEvent(Event):
    start: PipelineStartEvent
    xml_content: list[str]
    stored_fulltext: dict[str, str]
    retrieval_metadata: dict[str, dict[str, str]]
    query: dict[str, Any]
    work_plan: sqs.WorkPlan | None
    retrieval_report: rtv.BuildReport | None


class ExtractEvent(Event):
    start: PipelineStartEvent
    fulltext_by_doi: dict[str, str]        # built + stored, what DatasetBuilder sees
    built_fulltext: dict[str, str]         # builder output only, what gets persisted
    metadata_by_doi: dict[str, dict[str, str]]
    query: dict[str, Any]
    work_plan: sqs.WorkPlan | None
    retrieval_report: rtv.BuildReport | None
    fulltext_report: ftb.BuildReport | None


class PersistEvent(Event):
    extract: ExtractEvent
    dataset_by_doi: dict[str, MaterialDatasetBase]
    asked_by_property: dict[str, list[str]]
    dataset_report: dsb.BuildReport


class ScreenEvent(Event):
    extract: ExtractEvent
    dataset_by_doi: dict[str, MaterialDatasetBase]
    asked_by_property: dict[str, list[str]]
    dataset_report: dsb.BuildReport
    write: 'sqs.WriteReport | None'
    stored: bool  # rows are persisted: screen store rows so verdicts carry property_id


class PipelineProgressEvent(Event):
    phase: Phase
    stage: str
    done: int
    total: int
    round_index: int = 0


class PipelineStopEvent(StopEvent):
    query: dict[str, Any] = Field(default_factory=dict)
    work_plan: sqs.WorkPlan | None = None
    metadata_by_doi: dict[str, dict[str, str]] = Field(default_factory=dict)
    fulltext_by_doi: dict[str, str] = Field(default_factory=dict)
    dataset_by_doi: dict[str, MaterialDatasetBase] = Field(default_factory=dict)
    asked_by_property: dict[str, list[str]] = Field(default_factory=dict)
    screened_by_doi: dict[str, MaterialDatasetBase] = Field(default_factory=dict)
    verdicts: list[dict] = Field(default_factory=list)
    retrieval_report: rtv.BuildReport | None = None
    fulltext_report: ftb.BuildReport | None = None
    dataset_report: dsb.BuildReport | None = None
    screening_report: scr.BuildReport | None = None
    write: sqs.WriteReport | None = None
    screening_write: sqs.WriteReport | None = None


class MiningPipeline(Workflow):
    """Construct after `Settings` is configured: children read it at init time."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        child_kwargs = {k: kwargs[k] for k in ('timeout', 'verbose') if k in kwargs}
        self._child_kwargs = child_kwargs
        self.has_store = utils.setting('db_path', None) is not None
        self.retriever = rtv.LiteratureRetriever(**child_kwargs)
        self.fulltext_builder = ftb.FulltextBuilder(**child_kwargs)
        self.dataset_builder = dsb.DatasetBuilder(**child_kwargs)
        self.screener = scr.ConstraintScreener(**child_kwargs)
        self.store = sqs.SQLStore(**child_kwargs) if self.has_store else None

    # -- sub-workflow execution with progress forwarding ---------------------- #

    @staticmethod
    def _translate(phase: Phase, event: Event) -> PipelineProgressEvent | None:
        if isinstance(event, rtv.RetrievalProgressEvent):
            return PipelineProgressEvent(
                phase=phase, stage=event.stage.value, done=event.done, total=event.total
            )
        if isinstance(event, ftb.RewriteProgressEvent):
            return PipelineProgressEvent(
                phase=phase, stage='rewrite', done=event.done, total=event.total
            )
        if isinstance(event, dsb.ProgressEvent):
            return PipelineProgressEvent(
                phase=phase, stage=event.stage.value, done=event.done,
                total=event.total, round_index=event.round_index,
            )
        if isinstance(event, scr.ScreeningProgressEvent):
            return PipelineProgressEvent(
                phase=phase, stage='verdict', done=event.done, total=event.total
            )
        if isinstance(event, sqs.SQLStoreProgressEvent):
            return PipelineProgressEvent(
                phase=phase, stage=event.stage.value, done=event.done, total=event.total
            )
        return None

    async def _run_sub(
        self, ctx: Context, phase: Phase, workflow: Workflow, start_event: StartEvent
    ) -> StopEvent:
        handler = workflow.run(start_event=start_event)
        async for event in handler.stream_events():
            forwarded = self._translate(phase, event)
            if forwarded is not None:
                ctx.write_event_to_stream(forwarded)
        return await handler

    # -- steps ---------------------------------------------------------------- #

    @step
    async def scope(
        self, ctx: Context, ev: PipelineStartEvent
    ) -> RetrieveEvent | BuildEvent:
        stored_fulltext: dict[str, str] = {}
        work_plan: sqs.WorkPlan | None = None

        if ev.include_stored:
            if self.store is None:
                logger.warning('include_stored requested but no store is configured')
            else:
                stop = await self._run_sub(
                    ctx, Phase.SCOPE, self.store,
                    sqs.SQLStoreStartEvent(
                        action=sqs.Action.PLAN,
                        property_names=ev.property_names,
                        refresh=not ev.reuse,
                    ),
                )
                work_plan = stop.plan
                stored_fulltext = dict(stop.fulltext_by_doi)
                logger.info('scope: %d stored fulltext(s) pending these properties',
                            len(stored_fulltext))

        if ev.wants_retrieval:
            return RetrieveEvent(
                start=ev, stored_fulltext=stored_fulltext, work_plan=work_plan
            )
        return BuildEvent(
            start=ev,
            xml_content=list(ev.xml_content),
            stored_fulltext=stored_fulltext,
            retrieval_metadata={},
            query={},
            work_plan=work_plan,
            retrieval_report=None,
        )

    @step
    async def retrieve(self, ctx: Context, ev: RetrieveEvent) -> BuildEvent:
        start = ev.start
        stop = await self._run_sub(
            ctx, Phase.RETRIEVE, self.retriever,
            rtv.RetrievalStartEvent(
                request=start.request,
                topic=start.topic,
                anywhere=start.anywhere,
                years=start.years,
                open_access=start.open_access,
                max_results=start.max_results,
                plan=start.plan,
                skip_stored=start.reuse,
                skip_dois=list(ev.stored_fulltext),
            ),
        )
        metadata = {
            doi: {**meta, 'query': json.dumps(stop.query, ensure_ascii=False)}
            for doi, meta in stop.metadata_by_doi.items()
        }
        return BuildEvent(
            start=start,
            xml_content=[*start.xml_content, *stop.xml_by_doi.values()],
            stored_fulltext=ev.stored_fulltext,
            retrieval_metadata=metadata,
            query=stop.query,
            work_plan=ev.work_plan,
            retrieval_report=stop.report,
        )

    @step
    async def build_fulltexts(
        self, ctx: Context, ev: BuildEvent
    ) -> ExtractEvent | PipelineStopEvent:
        start = ev.start
        built_fulltext: dict[str, str] = {}
        built_metadata: dict[str, dict[str, str]] = {}
        fulltext_report: ftb.BuildReport | None = None

        if ev.xml_content or start.xml_paths:
            stop = await self._run_sub(
                ctx, Phase.FULLTEXT, self.fulltext_builder,
                ftb.FulltextBuilderStartEvent(
                    xml_content=ev.xml_content,
                    recursive=start.recursive,
                    xml_paths=start.xml_paths,
                    rewrite=start.rewrite,
                    reuse=start.reuse,
                    strict=start.strict,
                ),
            )
            built_fulltext = stop.fulltext_by_doi
            built_metadata = stop.metadata_by_doi
            fulltext_report = stop.report

        fulltext_by_doi = {**ev.stored_fulltext, **built_fulltext}
        # parser-derived fields override search metadata; journal/provider survive
        metadata_by_doi = {
            doi: {**ev.retrieval_metadata.get(doi, {}), **built_metadata.get(doi, {})}
            for doi in built_metadata
        }

        if not fulltext_by_doi:
            logger.warning('nothing to extract from')
            return PipelineStopEvent(
                query=ev.query,
                work_plan=ev.work_plan,
                retrieval_report=ev.retrieval_report,
                fulltext_report=fulltext_report,
            )

        return ExtractEvent(
            start=start,
            fulltext_by_doi=fulltext_by_doi,
            built_fulltext=built_fulltext,
            metadata_by_doi=metadata_by_doi,
            query=ev.query,
            work_plan=ev.work_plan,
            retrieval_report=ev.retrieval_report,
            fulltext_report=fulltext_report,
        )

    @step
    async def extract_datasets(
        self, ctx: Context, ev: ExtractEvent
    ) -> PersistEvent | ScreenEvent | PipelineStopEvent:
        start = ev.start
        stop = await self._run_sub(
            ctx, Phase.DATASET, self.dataset_builder,
            dsb.DatasetBuilderStartEvent(
                property_names=start.property_names,
                fulltext_by_doi=ev.fulltext_by_doi,
                verify=start.verify,
                keep_unverifiable=start.keep_unverifiable,
                reuse=start.reuse,
            ),
        )

        if start.persist and self.store is not None:
            return PersistEvent(
                extract=ev,
                dataset_by_doi=stop.dataset_by_doi,
                asked_by_property=stop.asked_by_property,
                dataset_report=stop.report,
            )
        if start.constraints and stop.dataset_by_doi:
            return ScreenEvent(
                extract=ev,
                dataset_by_doi=stop.dataset_by_doi,
                asked_by_property=stop.asked_by_property,
                dataset_report=stop.report,
                write=None,
                stored=False,
            )
        return self._stop(ev, stop.dataset_by_doi, stop.asked_by_property,
                          stop.report, write=None)

    @step
    async def persist_results(
        self, ctx: Context, ev: PersistEvent
    ) -> ScreenEvent | PipelineStopEvent:
        extract, start = ev.extract, ev.extract.start
        failed = {dsb.SkipReason.OVERSIZED, dsb.SkipReason.NO_PAYLOAD}
        stop = await self._run_sub(
            ctx, Phase.STORE, self.store,
            sqs.SQLStoreStartEvent(
                action=sqs.Action.WRITE,
                stage=PIPELINE_STAGE,
                metadata_by_doi=extract.metadata_by_doi,
                fulltext_by_doi=extract.built_fulltext,
                dataset_by_doi=ev.dataset_by_doi,
                attempted_by_property=ev.asked_by_property,
                skipped={
                    record.doi: (record.detail or record.reason.value)
                    for record in ev.dataset_report.records
                    if record.reason in failed
                },
                property_names=start.property_names,
                rewritten=start.rewrite,
                verified=start.verify,
                report=ev.dataset_report.model_dump(mode='json'),
            ),
        )
        write = stop.write
        logger.info('store: +%d document(s), +%d fulltext(s), +%d value(s)',
                    write.documents, write.fulltexts, write.properties)

        if start.constraints and ev.dataset_by_doi:
            return ScreenEvent(
                extract=extract,
                dataset_by_doi=ev.dataset_by_doi,
                asked_by_property=ev.asked_by_property,
                dataset_report=ev.dataset_report,
                write=write,
                stored=True,
            )
        return self._stop(extract, ev.dataset_by_doi, ev.asked_by_property,
                          ev.dataset_report, write=write)

    @step
    async def screen_datasets(self, ctx: Context, ev: ScreenEvent) -> PipelineStopEvent:
        start = ev.extract.start
        if ev.stored:
            # stored rows carry property_id, so the verdicts can fill the ledger
            screen_start = scr.ScreeningStartEvent(
                constraints=start.constraints,
                dois=list(ev.dataset_by_doi),
                reuse=start.reuse,
                keep_unanswered=start.keep_unanswered,
                keep_untouched=start.keep_untouched,
            )
        else:
            screen_start = scr.ScreeningStartEvent(
                constraints=start.constraints,
                dataset_by_doi=ev.dataset_by_doi,
                fulltext_by_doi=ev.extract.fulltext_by_doi,
                reuse=start.reuse,
                keep_unanswered=start.keep_unanswered,
                keep_untouched=start.keep_untouched,
            )
        stop = await self._run_sub(ctx, Phase.SCREEN, self.screener, screen_start)
        logger.info('screen: %d kept, %d rejected, %d reused, %d document(s) left',
                    stop.report.kept, stop.report.rejected, stop.report.reused,
                    len(stop.dataset_by_doi))

        screening_write: sqs.WriteReport | None = None
        if stop.verdicts and self.store is not None:
            written = await self._run_sub(
                ctx, Phase.STORE, self.store,
                sqs.SQLStoreStartEvent(
                    action=sqs.Action.WRITE,
                    stage=SCREENING_STAGE,
                    verdicts=stop.verdicts,
                    report=stop.report.model_dump(mode='json'),
                ),
            )
            screening_write = written.write
            logger.info('store: %d screening verdict(s)', screening_write.verdicts)

        return self._stop(
            ev.extract, ev.dataset_by_doi, ev.asked_by_property, ev.dataset_report,
            write=ev.write,
            screened_by_doi=stop.dataset_by_doi,
            verdicts=stop.verdicts,
            screening_report=stop.report,
            screening_write=screening_write,
        )

    @staticmethod
    def _stop(
        extract: ExtractEvent,
        dataset_by_doi: dict[str, MaterialDatasetBase],
        asked_by_property: dict[str, list[str]],
        dataset_report: dsb.BuildReport,
        write: 'sqs.WriteReport | None',
        screened_by_doi: dict[str, MaterialDatasetBase] | None = None,
        verdicts: list[dict] | None = None,
        screening_report: 'scr.BuildReport | None' = None,
        screening_write: 'sqs.WriteReport | None' = None,
    ) -> PipelineStopEvent:
        return PipelineStopEvent(
            query=extract.query,
            work_plan=extract.work_plan,
            metadata_by_doi=extract.metadata_by_doi,
            fulltext_by_doi=extract.fulltext_by_doi,
            dataset_by_doi=dataset_by_doi,
            asked_by_property=asked_by_property,
            screened_by_doi=screened_by_doi or {},
            verdicts=verdicts or [],
            retrieval_report=extract.retrieval_report,
            fulltext_report=extract.fulltext_report,
            dataset_report=dataset_report,
            screening_report=screening_report,
            write=write,
            screening_write=screening_write,
        )


if __name__ == '__main__':
    import argparse
    import os
    import re
    import sys
    import time
    import tomllib

    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike

    from llm_batch import CONTEXT_WINDOW, LLM_TEMPERATURE, LLM_TIMEOUT

    WIDTH = 96
    PLANNER_TEMPERATURE = 0.0
    PLANNER_TIMEOUT = 600.0
    CONFIG_PATH = 'config.toml'

    # top-level config keys applied to `Settings` verbatim (consumers in utils.py)
    CONFIG_KEYS = frozenset({
        'reasoning_mode', 'prompt_dir', 'db_path', 'elsevier_api_key',
        'max_retries', 'prefill_token_budget', 'max_prompt_tokens',
        'context_window', 'max_output_tokens', 'max_fulltext_tokens',
        'max_fill_rounds', 'verdict_max_tokens', 'max_rows', 'sql_retries',
        'plan_retries', 'max_results', 'max_scan_per_source',
        'search_page_size', 'download_concurrency',
    })
    PATH_KEYS = frozenset({'prompt_dir', 'db_path'})
    LLM_KEYS = frozenset({'model', 'api_base', 'api_key', 'temperature', 'timeout'})
    PLANNER_KEYS = frozenset({'temperature', 'timeout'})

    cli = argparse.ArgumentParser(
        description='Run the full pipeline: retrieve (or read local XML), build '
                    'fulltexts, extract a verified property dataset, persist it, '
                    'and screen the rows against stated constraints.'
    )
    cli.add_argument('xml', nargs='*', help='.xml files or directories (optional)')
    cli.add_argument('-p', '--property', dest='properties', nargs='+', required=True,
                     metavar='NAME', help='property names to extract')
    cli.add_argument('-c', '--constraint', dest='constraints', nargs='+', default=[],
                     metavar='PROPERTY=TEXT',
                     help='e.g. band_gap="measured on a thin film, not bulk"')
    cli.add_argument('--request', default='', help='natural-language literature request')
    cli.add_argument('--topic', help='explicit title/abstract/keyword query (skips the planner)')
    cli.add_argument('--anywhere', help='explicit all-field query (skips the planner)')
    cli.add_argument('--years', help="'2021', '2018-2023', '2020-' or '-2019'")
    cli.add_argument('--open-access', dest='open_access', action='store_true', default=None)
    cli.add_argument('-n', '--max-results', type=int, default=None, help='fulltext budget')
    cli.add_argument('--no-plan', action='store_true', help='requires --topic or --anywhere')
    cli.add_argument('-r', '--recursive', action='store_true')
    cli.add_argument('--include-stored', action='store_true',
                     help='also mine stored fulltexts still pending these properties')
    cli.add_argument('--db', default='', help='sqlite store path')
    cli.add_argument('--no-rewrite', action='store_true')
    cli.add_argument('--no-verify', action='store_true')
    cli.add_argument('--no-reuse', action='store_true')
    cli.add_argument('--no-persist', action='store_true')
    cli.add_argument('--keep-unverifiable', action='store_true')
    cli.add_argument('--keep-unanswered', action='store_true',
                     help='keep rows whose screening verdict never came back')
    cli.add_argument('--drop-untouched', action='store_true',
                     help='drop rows no constraint applies to from the screened datasets')
    cli.add_argument('--strict', action='store_true')
    cli.add_argument('--out', help='write fulltext/, dataset/, screened/ and reports here')
    cli.add_argument('--config', default=None,
                     help=f'TOML config file (default: {CONFIG_PATH} when present)')
    cli.add_argument('--prompt-dir', default=None,
                     help=f'overrides the config file (default: {utils.PROMPT_DIR})')
    cli.add_argument('--reasoning-mode', default=None,
                     help=f'overrides the config file (default: {utils.REASONING_MODE})')
    cli.add_argument('--timeout', type=float, default=None)
    cli.add_argument('-v', '--verbose', action='store_true')
    args = cli.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )
    if not args.verbose:
        for noisy in ('httpx', 'httpcore', 'openai', 'openai._base_client', 'aiohttp'):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def parse_constraints(items: list[str]) -> dict[str, str]:
        parsed: dict[str, str] = {}
        for item in items:
            name, sep, text = item.partition('=')
            if not sep or not text.strip():
                raise SystemExit(f'--constraint expects PROPERTY=TEXT, got {item!r}')
            parsed[name.strip()] = text.strip()
        return parsed

    def load_config() -> dict[str, Any]:
        path = Path(args.config or CONFIG_PATH).expanduser()
        if not path.is_file():
            if args.config:
                raise SystemExit(f'config file not found: {path}')
            return {}
        with path.open('rb') as handle:
            return tomllib.load(handle)

    def configure_settings() -> None:
        config = load_config()
        llm_conf: dict[str, Any] = config.pop('llm', {})
        planner_conf: dict[str, Any] = config.pop('planner', {})

        for prefix, known, found in (('', CONFIG_KEYS, set(config)),
                                     ('llm.', LLM_KEYS, set(llm_conf)),
                                     ('planner.', PLANNER_KEYS, set(planner_conf))):
            unknown = found - known
            if unknown:
                raise SystemExit(
                    'unknown config key(s): '
                    + ', '.join(sorted(prefix + key for key in unknown)))

        # precedence: CLI/environment > config file > built-in defaults
        overrides = {
            'prompt_dir': args.prompt_dir,
            'reasoning_mode': args.reasoning_mode,
            'db_path': args.db or None,
            'elsevier_api_key': os.environ.get('ELSEVIER_API_KEY'),
        }
        config |= {key: value for key, value in overrides.items() if value is not None}
        # explicit: reading `Settings.context_window` back yields llama_index's 3900 default
        config.setdefault('context_window', CONTEXT_WINDOW)
        for key, value in config.items():
            setattr(Settings, key, Path(value).expanduser() if key in PATH_KEYS else value)

        wants_retrieval = bool(args.request.strip() or args.topic or args.anywhere)
        if wants_retrieval and not utils.setting('elsevier_api_key', ''):
            raise SystemExit(
                'ELSEVIER_API_KEY is not set (environment or config `elsevier_api_key`)')

        model = os.environ.get('LLM_MODEL') or llm_conf.get('model')
        api_base = os.environ.get('LLM_API_BASE') or llm_conf.get('api_base')
        api_key = os.environ.get('LLM_API_KEY') or llm_conf.get('api_key') or 'EMPTY'
        # completion endpoint, pre-tokenized harmony prompts
        Settings.batched_llm = OpenAILike(
            model=model, api_base=api_base, api_key=api_key,
            context_window=Settings.context_window,
            is_chat_model=False,
            temperature=llm_conf.get('temperature', LLM_TEMPERATURE),
            timeout=llm_conf.get('timeout', LLM_TIMEOUT),
        )
        # chat endpoint for the retrieval and text-to-sql planners
        Settings.planner_llm = OpenAILike(
            model=model, api_base=api_base, api_key=api_key,
            context_window=Settings.context_window,
            is_chat_model=True, is_function_calling_model=False,
            temperature=planner_conf.get('temperature', PLANNER_TEMPERATURE),
            timeout=planner_conf.get('timeout', PLANNER_TIMEOUT),
        )

    def _slug(doi: str) -> str:
        return re.sub(r'[^0-9a-z]+', '_', doi.lower()).strip('_') or 'document'

    def _rule(title: str) -> None:
        print(f'\n{"=" * WIDTH}\n{title}\n{"=" * WIDTH}')

    def _rows(dataset: MaterialDatasetBase) -> int:
        return sum(len(material.properties) for material in dataset.root)

    async def run_pipeline(
        pipeline: MiningPipeline, start: PipelineStartEvent
    ) -> PipelineStopEvent:
        _rule('PIPELINE  (scope -> retrieve -> fulltext -> dataset -> store -> screen)')
        started = time.perf_counter()
        live = sys.stderr.isatty()
        handler = pipeline.run(start_event=start)
        async for event in handler.stream_events():
            if not (live and isinstance(event, PipelineProgressEvent)):
                continue
            total = f'/{event.total}' if event.total else ''
            extra = f' round {event.round_index}' if event.round_index else ''
            sys.stderr.write(
                f'\r  {event.phase.value:<9} {event.stage:<9} '
                f'{event.done}{total}{extra}'.ljust(WIDTH))
            sys.stderr.flush()
        stop = await handler
        if live:
            sys.stderr.write('\r' + ' ' * WIDTH + '\r')
        assert isinstance(stop, PipelineStopEvent)
        print(f'  done in {time.perf_counter() - started:.1f}s')
        return stop

    def show_summary(stop: PipelineStopEvent) -> None:
        _rule('SUMMARY')
        if stop.query:
            print(f'  query               {json.dumps(stop.query, ensure_ascii=False)}')
        if stop.work_plan is not None:
            plan = stop.work_plan
            print(f'  stored scope        {len(plan.reusable_dois)} reusable, '
                  f'{len(plan.pending_dois)} pending')
        if stop.retrieval_report is not None:
            report = stop.retrieval_report
            print(f'  retrieval           {report.downloaded}/{report.requested} '
                  f'downloaded ({report.attempted} attempted)  '
                  f'{report.skipped_by_reason or "{}"}')
        if stop.fulltext_report is not None:
            report = stop.fulltext_report
            print(f'  fulltext            {report.built} built '
                  f'({report.reused} reused)  {report.skipped_by_reason or "{}"}')
        if stop.dataset_report is not None:
            report = stop.dataset_report
            print(f'  dataset             {report.built} document(s), '
                  f'{report.rows_kept} row(s) kept, {report.rows_dropped} dropped  '
                  f'{report.skipped_by_reason or "{}"}')
        if stop.write is not None:
            write = stop.write
            print(f'  store               +{write.documents} document(s), '
                  f'+{write.fulltexts} fulltext(s), +{write.properties} value(s) '
                  f'({write.properties_duplicate} already stored)')
        if stop.screening_report is not None:
            report = stop.screening_report
            print(f'  screening           {report.kept} kept, {report.rejected} rejected, '
                  f'{report.reused} reused by the ledger '
                  f'({len(stop.screened_by_doi)} document(s) left)  '
                  f'{report.skipped_by_reason or "{}"}')
        if stop.screening_write is not None:
            print(f'  screening ledger    +{stop.screening_write.verdicts} verdict(s)')
        if stop.write is not None:
            print(f'  totals              {stop.write.totals}')

    def show_preview(stop: PipelineStopEvent) -> None:
        source = stop.screened_by_doi or stop.dataset_by_doi
        if not source:
            return
        label = 'SCREENED' if stop.screened_by_doi else 'DATASET'
        doi, dataset = next(iter(source.items()))
        _rule(f'FIRST {label}  ({doi}: {len(dataset.root)} material(s), {_rows(dataset)} row(s))')
        print(dataset.to_markdown())

    def write_outputs(stop: PipelineStopEvent, out: Path) -> None:
        _rule('OUTPUT')
        fulltext_dir, dataset_dir = out / 'fulltext', out / 'dataset'
        screened_dir = out / 'screened'
        for directory in (fulltext_dir, dataset_dir):
            directory.mkdir(parents=True, exist_ok=True)
        if stop.screened_by_doi:
            screened_dir.mkdir(parents=True, exist_ok=True)
        for doi, fulltext in stop.fulltext_by_doi.items():
            (fulltext_dir / f'{_slug(doi)}.txt').write_text(fulltext, encoding='utf-8')
        for doi, dataset in stop.dataset_by_doi.items():
            (dataset_dir / f'{_slug(doi)}.json').write_text(
                dataset.model_dump_json(indent=2), encoding='utf-8')
        for doi, dataset in stop.screened_by_doi.items():
            (screened_dir / f'{_slug(doi)}.json').write_text(
                dataset.model_dump_json(indent=2), encoding='utf-8')
        files = {
            'metadata.json': json.dumps(stop.metadata_by_doi, ensure_ascii=False, indent=2),
            'dataset.json': json.dumps(
                {doi: ds.model_dump(mode='json') for doi, ds in stop.dataset_by_doi.items()},
                ensure_ascii=False, indent=2),
        }
        if stop.screened_by_doi:
            files['screened.json'] = json.dumps(
                {doi: ds.model_dump(mode='json') for doi, ds in stop.screened_by_doi.items()},
                ensure_ascii=False, indent=2)
        for name, report in (('retrieval_report.json', stop.retrieval_report),
                             ('fulltext_report.json', stop.fulltext_report),
                             ('dataset_report.json', stop.dataset_report),
                             ('screening_report.json', stop.screening_report)):
            if report is not None:
                files[name] = report.model_dump_json(indent=2)
        for name, payload in files.items():
            (out / name).write_text(payload, encoding='utf-8')
        print(f'  {len(stop.fulltext_by_doi)} fulltext(s) -> {fulltext_dir.resolve()}/')
        print(f'  {len(stop.dataset_by_doi)} dataset(s)  -> {dataset_dir.resolve()}/')
        if stop.screened_by_doi:
            print(f'  {len(stop.screened_by_doi)} screened   -> {screened_dir.resolve()}/')
        for name in files:
            print(f'  {name:<22} -> {(out / name).resolve()}')

    async def main() -> int:
        configure_settings()

        pipeline = MiningPipeline(timeout=args.timeout, verbose=args.verbose)
        start = PipelineStartEvent(
            property_names=args.properties,
            constraints=parse_constraints(args.constraints),
            request=args.request,
            topic=args.topic,
            anywhere=args.anywhere,
            years=args.years,
            open_access=args.open_access,
            max_results=args.max_results,
            plan=not args.no_plan,
            recursive=args.recursive,
            xml_paths=[Path(p) for p in args.xml],
            include_stored=args.include_stored,
            rewrite=not args.no_rewrite,
            verify=not args.no_verify,
            keep_unverifiable=args.keep_unverifiable,
            keep_unanswered=args.keep_unanswered,
            keep_untouched=not args.drop_untouched,
            reuse=not args.no_reuse,
            persist=not args.no_persist,
            strict=args.strict,
        )

        stop = await run_pipeline(pipeline, start)
        show_summary(stop)
        show_preview(stop)
        if args.out:
            write_outputs(stop, Path(args.out).expanduser())

        return 0 if stop.dataset_by_doi else 1

    raise SystemExit(asyncio.run(main()))