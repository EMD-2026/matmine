"""Natural-language request -> Elsevier fulltext XML, keyed by DOI.

Two steps. `plan_query` turns the request into boolean search arguments with one
structured llm call; `collect_literature` drains Scopus then ScienceDirect and
downloads fulltext XML until the budget is met, backfilling download failures
from the search stream. When `Settings.db_path` is set, dois the store already
holds are passed over, so the budget is spent on papers that are actually new. Explicit `topic`/`anywhere` on the start event skip the
llm entirely.

The XML is returned on the stop event and mirrored into the workflow `Context`
store, so a caller passing its own context can read it there:

    xml_by_doi = await ctx.store.get(FULLTEXT_KEY, default={})

The stop event feeds FulltextBuilder directly:

    FulltextBuilderStartEvent(xml_content=list(stop.xml_by_doi.values()))

`Settings.planner_llm` is not `Settings.batched_llm`: planning is a chat call at
temperature 0 whose schema is enforced by `guided_json`, while the batched llm
consumes pre-tokenized Harmony prompts (`is_chat_model=False`) at temperature 1.
Both may point at the same server; see `configure_settings` in __main__.

__main__ runs one request and prints every stage: the effective config, the
planned query, the http trace, the records per provider, a consistency check
over what a downstream consumer reads, and the XML written to disk.
"""
# No `from __future__ import annotations`: workflow steps are dispatched on the
# runtime annotation object of their event parameter. Needs Python >= 3.10.

import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import aiohttp
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel, Field, computed_field, model_validator
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import utils
from llm_batch import ProgressFn
from sql_store import open_database

logger = logging.getLogger('fulltext_retriever')

# --------------------------------------------------------------------------- #
# Elsevier client layer
# --------------------------------------------------------------------------- #

SCOPUS_URL = 'https://api.elsevier.com/content/search/scopus'
SCIENCEDIRECT_URL = 'https://api.elsevier.com/content/search/sciencedirect'
ARTICLE_URL = 'https://api.elsevier.com/content/article/doi/{doi}'
_ARTICLE_PREFIX = ARTICLE_URL.split('{', 1)[0]

SD_EARLIEST_YEAR = 1800
SD_PAGE_SIZES = (10, 25, 50, 100)  # only values accepted by SD 'display.show'

REQUEST_TIMEOUT = 30.0
SEARCH_PAGE_SIZE = 25
SEARCH_DELAY = 1.0
DOWNLOAD_CONCURRENCY = 8
DOWNLOAD_DELAY = 0.5

ELSEVIER_API_KEY = ''  # set through Settings.elsevier_api_key (see __main__)
MAX_SCAN_PER_SOURCE = 200

# (method, url, params, json_body) -- args into _request()
Request = tuple[str, str, dict | None, dict | None]


@dataclass
class Call:
    """One HTTP call (retries collapsed), for the trace table."""

    seq: int
    api: str                      # scopus | sciencedirect | fulltext
    method: str
    detail: str                   # offset/count, or the requested DOI
    ok: bool
    seconds: float
    nbytes: int
    returned: int | None = None   # entries on this page
    total: int | None = None      # matches the provider claims to have


TRACE: list[Call] = []


def _classify(url: str, params: dict | None, json_body: dict | None) -> tuple[str, str]:
    if url == SCOPUS_URL:
        p = params or {}
        return 'scopus', f'offset={p.get("start")} count={p.get("count")}'
    if url == SCIENCEDIRECT_URL:
        d = (json_body or {}).get('display') or {}
        return 'sciencedirect', f'offset={d.get("offset")} count={d.get("show")}'
    if url.startswith(_ARTICLE_PREFIX):
        return 'fulltext', url[len(_ARTICLE_PREFIX):]
    return 'other', ''


def _parse_years(years: str) -> tuple[int | None, int | None]:
    """'YYYY' | 'YYYY-YYYY' | 'YYYY-' | '-YYYY' -> (lo, hi), None = unbounded."""

    def to_year(token: str) -> int | None:
        token = token.strip()
        if not token:
            return None
        if not (token.isdigit() and len(token) == 4):
            raise ValueError(f'invalid years format: {years!r}')
        return int(token)

    lo_s, dash, hi_s = years.strip().partition('-')
    if not dash:
        hi_s = lo_s
    lo, hi = to_year(lo_s), to_year(hi_s)
    if lo is None and hi is None:
        raise ValueError(f'invalid years format: {years!r}')
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f'years range reversed: {years!r}')
    return lo, hi


class Query(BaseModel):
    topic: str | None = None
    anywhere: str | None = None
    years: str | None = None
    open_access: bool | None = None

    @model_validator(mode='after')
    def _validate(self) -> 'Query':
        if not (self.topic or self.anywhere):
            raise ValueError("provide at least one of 'topic' or 'anywhere'")
        if self.years:
            _parse_years(self.years)
        return self


async def _request(session: aiohttp.ClientSession, method: str, url: str,
                   params: dict | None = None, json_body: dict | None = None,
                   headers: dict | None = None, retries: int = 3) -> str | None:
    """Return the body on HTTP 200, retrying 429/5xx; None on failure.

    Every call is appended to TRACE.
    """
    started = time.perf_counter()
    text: str | None = None
    for attempt in range(retries + 1):
        try:
            async with session.request(method, url, params=params,
                                       json=json_body, headers=headers) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    break
                if resp.status == 429 or resp.status >= 500:
                    wait = float(resp.headers.get('Retry-After', 2 ** attempt))
                    logger.warning('HTTP %d, retrying in %.1fs', resp.status, wait)
                    await asyncio.sleep(wait)
                    continue
                logger.error('HTTP %d: %s', resp.status, (await resp.text())[:300])
                break
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning('request failed: %s (attempt %d)', exc, attempt + 1)
            await asyncio.sleep(2 ** attempt)
    else:
        logger.error('retries exhausted: %s', url)

    api, detail = _classify(url, params, json_body)
    TRACE.append(Call(seq=len(TRACE) + 1, api=api, method=method,
                      detail=detail, ok=text is not None,
                      seconds=time.perf_counter() - started,
                      nbytes=len(text.encode()) if text else 0))
    return text


class _Scopus:
    """Scopus search API: GET with a fielded boolean query string."""

    name = 'scopus'
    offset_cap = 5000  # STANDARD view rejects offsets beyond this

    @staticmethod
    def _year_clause(years: str) -> str:
        lo, hi = _parse_years(years)
        parts = []
        if lo is not None:
            parts.append(f'PUBYEAR > {lo - 1}')
        if hi is not None:
            parts.append(f'PUBYEAR < {hi + 1}')
        return ' AND '.join(parts)

    @classmethod
    def build(cls, query: Query, offset: int, count: int) -> Request:
        clauses = []
        if query.topic:
            clauses.append(f'TITLE-ABS-KEY({query.topic})')
        if query.anywhere:
            clauses.append(f'ALL({query.anywhere})')
        clauses.append('PUBLISHER(Elsevier)')  # fulltext API covers Elsevier only
        if query.open_access is not None:
            clauses.append(f'OPENACCESS({int(query.open_access)})')
        if query.years:
            clauses.append(cls._year_clause(query.years))
        params: dict[str, Any] = {'query': ' AND '.join(clauses),
                                  'view': 'STANDARD', 'sort': 'relevancy',
                                  'start': offset, 'count': count}
        return 'GET', SCOPUS_URL, params, None

    @staticmethod
    def parse(payload: dict) -> tuple[list[dict], int]:
        wrapper = payload.get('search-results', {})
        entries = wrapper.get('entry', [])
        if not entries or 'error' in entries[0]:
            return [], 0
        return entries, int(wrapper.get('opensearch:totalResults', 0) or 0)

    @staticmethod
    def record(entry: dict) -> dict:
        return {'doi': entry.get('prism:doi'), 'title': entry.get('dc:title'),
                'date': entry.get('prism:coverDate'),
                'journal': entry.get('prism:publicationName')}


class _ScienceDirect:
    """ScienceDirect search API: PUT with a JSON body; no title-abs-key scope."""

    name = 'sciencedirect'
    offset_cap = 6000

    @staticmethod
    def _date_range(years: str) -> str:
        lo, hi = _parse_years(years)
        lo = SD_EARLIEST_YEAR if lo is None else lo
        hi = date.today().year if hi is None else hi
        return str(lo) if lo == hi else f'{lo}-{hi}'

    @staticmethod
    def _show(requested: int) -> int:
        return next((s for s in SD_PAGE_SIZES if s >= requested), SD_PAGE_SIZES[-1])

    @classmethod
    def build(cls, query: Query, offset: int, count: int) -> Request:
        parts = [p for p in (query.topic, query.anywhere) if p]
        qs = parts[0] if len(parts) == 1 else ' AND '.join(f'({p})' for p in parts)
        body: dict[str, Any] = {'qs': qs,
                                'display': {'offset': offset,
                                            'show': cls._show(count),
                                            'sortBy': 'relevance'}}
        if query.open_access is not None:
            body['filters'] = {'openAccess': bool(query.open_access)}
        if query.years:
            body['date'] = cls._date_range(query.years)
        return 'PUT', SCIENCEDIRECT_URL, None, body

    @staticmethod
    def parse(payload: dict) -> tuple[list[dict], int]:
        return payload.get('results') or [], int(payload.get('resultsFound', 0) or 0)

    @staticmethod
    def record(entry: dict) -> dict:
        return {'doi': entry.get('doi'), 'title': entry.get('title'),
                'date': entry.get('publicationDate'),
                'journal': entry.get('sourceTitle')}


PROVIDERS = (_Scopus, _ScienceDirect)


async def _iter_records(session: aiohttp.ClientSession, query: Query,
                        exclude: set[str] | None = None,
                        page_size: int = SEARCH_PAGE_SIZE,
                        max_scan_per_source: int | None = None,
                        delay: float = SEARCH_DELAY) -> AsyncIterator[dict]:
    """Yield DOI-deduplicated records, draining each provider before the next."""
    seen = {d.lower() for d in (exclude or set())}
    for provider in PROVIDERS:
        cap = provider.offset_cap
        if max_scan_per_source is not None:
            cap = min(cap, max_scan_per_source)
        offset = 0
        logger.info('[%s] searching...', provider.name)
        while offset < cap:
            method, url, params, body = provider.build(query, offset, page_size)
            text = await _request(session, method, url, params=params,
                                  json_body=body,
                                  headers={'Accept': 'application/json'})
            if text is None:
                logger.warning('[%s] stopping at offset %d after request failure',
                               provider.name, offset)
                break
            try:
                entries, total = provider.parse(json.loads(text))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning('[%s] unparseable page at offset %d: %s',
                               provider.name, offset, exc)
                break
            TRACE[-1].returned, TRACE[-1].total = len(entries), total
            if not entries:
                logger.info('[%s] exhausted at offset %d', provider.name, offset)
                break
            for entry in entries:
                rec = provider.record(entry)
                rec['provider'] = provider.name
                key = (rec['doi'] or '').lower()
                if key:
                    if key in seen:
                        continue
                    seen.add(key)
                yield rec
            offset += len(entries)
            if offset >= total:
                logger.info('[%s] exhausted (%d/%d)', provider.name, offset, total)
                break
            await asyncio.sleep(delay)


async def _download_fulltext(session: aiohttp.ClientSession, dois: list[str],
                             concurrency: int = DOWNLOAD_CONCURRENCY,
                             delay: float = DOWNLOAD_DELAY,
                             on_progress: ProgressFn | None = None) -> dict[str, str]:
    """Return {doi: fulltext_xml} for the DOIs that downloaded successfully."""
    semaphore = asyncio.Semaphore(concurrency)
    contents: dict[str, str] = {}

    async def fetch(doi: str) -> None:
        async with semaphore:
            text = await _request(session, 'GET', ARTICLE_URL.format(doi=doi),
                                  params={'view': 'FULL'},
                                  headers={'Accept': 'text/xml'})
            if text is not None:
                contents[doi] = text
            if on_progress is not None:
                on_progress(len(contents), len(dois))
            await asyncio.sleep(delay)

    await asyncio.gather(*(fetch(d) for d in dois))
    logger.info('[fulltext] downloaded %d/%d', len(contents), len(dois))
    return contents


# --------------------------------------------------------------------------- #
# Workflow
# --------------------------------------------------------------------------- #

# Context store paths, kept from the agent version so downstream consumers that
# share the context are unaffected. Read with `await ctx.store.get(KEY, default={})`.
FULLTEXT_KEY = 'fulltext_xml'       # {doi: fulltext XML}
METADATA_KEY = 'fulltext_meta'      # {doi: {title, journal, date, provider}}
LAST_RESULT_KEY = 'last_retrieval'  # report of the latest run

MAX_RESULTS = 10   # fulltext budget when neither caller nor planner sets one
PLAN_RETRIES = 2   # self-correction rounds after the first planning attempt

FINAL_MARKER = 'assistantfinal'  # only present when the server leaves harmony unparsed

PLAN_SYSTEM_PROMPT = """\
You translate a literature request into Elsevier search arguments.
Answer with one JSON object and nothing else.

- "topic": boolean string over title/abstract/keywords. Prefer this field.
- "anywhere": boolean string over all fields, including full text. Use only for
  terms unlikely to appear in an abstract; otherwise leave it null.
- Boolean syntax: double-quoted phrases, AND / OR / AND NOT, parentheses.
  Example: "\\"deep learning\\" AND (battery OR anode) AND NOT review"
- "years": "2021", "2018-2023", "2020-" (2020 or later), "-2019" (2019 or earlier).
- "open_access": set only when explicitly requested.
- "max_results": how many fulltexts were asked for; null when unspecified.

Do not invent constraints that were not asked for."""

PLAN_RETRY_PROMPT = 'Those arguments were rejected: {error}\nReturn corrected arguments.'


@runtime_checkable
class PlannerLLM(Protocol):
    async def achat(self, messages: list[ChatMessage], **kwargs: Any) -> Any: ...


class Stage(str, Enum):
    PLAN = 'plan'          # one structured call, request -> query arguments
    SEARCH = 'search'      # search pages drained, total unknown up front
    DOWNLOAD = 'download'  # fulltexts against the budget


class SkipReason(str, Enum):
    NO_DOI = 'no_doi'                    # search hit carries no doi, never requested
    ALREADY_STORED = 'already_stored'    # the database already holds it, never requested
    DOWNLOAD_FAILED = 'download_failed'  # fulltext request failed
    NOT_XML = 'not_xml'                  # body came back but is not markup


class RecordReport(BaseModel):
    """One record per search hit. `reason is None` means the XML was kept."""

    doi: str | None = None
    provider: str = ''
    title: str | None = None
    date: str | None = None
    journal: str | None = None
    reason: SkipReason | None = None
    detail: str | None = None
    nbytes: int = 0


class BuildReport(BaseModel):
    """Per-record entries; every aggregate below is derived from them."""

    query: dict[str, Any] = Field(default_factory=dict)
    request: str = ''
    requested: int = 0  # fulltext budget for the run
    records: list[RecordReport] = Field(default_factory=list)

    @computed_field
    @property
    def attempted(self) -> int:
        return len(self.records)

    @computed_field
    @property
    def downloaded(self) -> int:
        return sum(r.reason is None for r in self.records)

    @computed_field
    @property
    def skipped_by_reason(self) -> dict[str, int]:
        return dict(Counter(r.reason.value for r in self.records if r.reason))

    @computed_field
    @property
    def per_provider(self) -> dict[str, dict[str, int]]:
        stats: dict[str, dict[str, int]] = {}
        for record in self.records:
            entry = stats.setdefault(record.provider, {'attempted': 0, 'downloaded': 0})
            entry['attempted'] += 1
            entry['downloaded'] += int(record.reason is None)
        return stats


def _live_records(report: BuildReport) -> dict[str, RecordReport]:
    return {r.doi: r for r in report.records if r.doi and r.reason is None}


class QueryPlan(BaseModel):
    """Llm-facing arguments; the descriptions are the schema the planner sees."""

    topic: str | None = Field(
        default=None, description='boolean query over title, abstract and keywords')
    anywhere: str | None = Field(
        default=None, description='boolean query over all fields including full text')
    years: str | None = Field(
        default=None, description="'2021', '2018-2023', '2020-' or '-2019'")
    open_access: bool | None = Field(
        default=None, description='only when open access was explicitly requested')
    max_results: int | None = Field(
        default=None, description='fulltexts requested; null when unspecified')


# guided decoding, not tool calls: gpt-oss serves the chat endpoint without a
# tool-call parser, so the schema is enforced the way the batched path enforces it
PLAN_EXTRA_BODY: dict[str, Any] = {'guided_json': QueryPlan.model_json_schema()}


class RetrievalStartEvent(StartEvent):
    request: str = ''                  # natural language, planned into a query
    topic: str | None = None           # explicit arguments bypass the planner
    anywhere: str | None = None
    years: str | None = None
    open_access: bool | None = None
    max_results: int | None = None     # None defers to the planner, then MAX_RESULTS
    plan: bool = True                  # False skips the llm pass entirely
    skip_stored: bool = True           # False re-downloads dois the database holds
    skip_dois: list[str] = Field(default_factory=list)  # additional dois to pass over

    @model_validator(mode='after')
    def _validate(self) -> 'RetrievalStartEvent':
        if not (self.request.strip() or self.topic or self.anywhere):
            raise ValueError("provide 'request', or explicit 'topic'/'anywhere'")
        if not self.plan and not (self.topic or self.anywhere):
            raise ValueError("plan=False requires 'topic' or 'anywhere'")
        if self.years:
            _parse_years(self.years)
        return self


class SearchRequestEvent(Event):
    query: Query
    max_results: int
    skip_dois: set[str]
    report: BuildReport


class RetrievalProgressEvent(Event):
    """`total == 0` means unknown: search pages are drained, not counted."""

    stage: Stage
    done: int
    total: int


class RetrievalStopEvent(StopEvent):
    query: dict[str, Any]
    xml_by_doi: dict[str, str]
    metadata_by_doi: dict[str, dict[str, str]]  # only for dois that made it
    report: BuildReport


class LiteratureRetriever(Workflow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # chat endpoint, unlike the pre-tokenized completion Settings.batched_llm
        self.llm: PlannerLLM | None = utils.setting('planner_llm', None)
        self.api_key = utils.setting('elsevier_api_key', ELSEVIER_API_KEY)
        self.plan_extra_body = utils.setting('plan_extra_body', PLAN_EXTRA_BODY)
        self.plan_retries = utils.setting('plan_retries', PLAN_RETRIES)
        self.max_results = utils.setting('max_results', MAX_RESULTS)
        self.max_scan_per_source = utils.setting('max_scan_per_source', MAX_SCAN_PER_SOURCE)
        self.search_page_size = utils.setting('search_page_size', SEARCH_PAGE_SIZE)
        self.download_concurrency = utils.setting('download_concurrency', DOWNLOAD_CONCURRENCY)
        self.db = open_database()

    @staticmethod
    def _progress(ctx: Context, stage: Stage) -> ProgressFn:
        def on_progress(done: int, total: int) -> None:
            ctx.write_event_to_stream(
                RetrievalProgressEvent(stage=stage, done=done, total=total)
            )

        return on_progress

    @staticmethod
    def _parse_plan(text: str) -> QueryPlan:
        opener, closer = utils.get_schema_delimiters(QueryPlan)
        payload = text.rsplit(FINAL_MARKER, 1)[-1]
        return QueryPlan.model_validate_json(
            payload[payload.find(opener): payload.rfind(closer) + 1]
        )

    async def _plan(self, request: str) -> QueryPlan:
        """One guided chat call, retried with the rejection appended."""
        if self.llm is None:
            raise RuntimeError(
                'Settings.planner_llm is unset; set it or pass topic/anywhere')

        messages = [ChatMessage(role=MessageRole.SYSTEM, content=PLAN_SYSTEM_PROMPT),
                    ChatMessage(role=MessageRole.USER, content=request)]
        error: Exception | None = None

        for attempt in range(self.plan_retries + 1):
            answer = ''
            try:
                response = await self.llm.achat(messages, extra_body=self.plan_extra_body)
                answer = response.message.content or ''
                plan = self._parse_plan(answer)
                Query(**plan.model_dump(exclude={'max_results'}, exclude_none=True))
                return plan
            except Exception as exc:
                error = exc
                logger.warning('planning attempt %d rejected: %s', attempt + 1, exc)
                if answer:
                    messages.append(
                        ChatMessage(role=MessageRole.ASSISTANT, content=answer)
                    )
                messages.append(
                    ChatMessage(role=MessageRole.USER,
                                content=PLAN_RETRY_PROMPT.format(error=exc))
                )

        raise RuntimeError(f'could not plan a query from the request: {error}')

    @staticmethod
    async def _publish(ctx: Context, xml_by_doi: dict[str, str],
                       metadata_by_doi: dict[str, dict[str, str]],
                       report: BuildReport) -> None:
        """Merge into the context store, preserving earlier runs. JSON-safe only."""
        stored_xml = await ctx.store.get(FULLTEXT_KEY, default={})
        await ctx.store.set(FULLTEXT_KEY, {**stored_xml, **xml_by_doi})

        stored_meta = await ctx.store.get(METADATA_KEY, default={})
        await ctx.store.set(METADATA_KEY, {**stored_meta, **metadata_by_doi})

        # describes the latest run only, so it is replaced
        await ctx.store.set(LAST_RESULT_KEY, report.model_dump(mode='json'))

    @step
    async def plan_query(
        self, ctx: Context, ev: RetrievalStartEvent
    ) -> SearchRequestEvent:
        on_progress = self._progress(ctx, Stage.PLAN)
        on_progress(0, 1)

        explicit = {
            name: value
            for name, value in (('topic', ev.topic), ('anywhere', ev.anywhere),
                                ('years', ev.years), ('open_access', ev.open_access))
            if value is not None
        }
        max_results = ev.max_results

        if ev.topic or ev.anywhere or not ev.plan:
            query = Query(**explicit)
        else:
            plan = await self._plan(ev.request)
            query = Query(**{**plan.model_dump(exclude={'max_results'}, exclude_none=True),
                             **explicit})
            if max_results is None:
                max_results = plan.max_results

        max_results = max(1, max_results or self.max_results)

        skip_dois = {doi.strip().lower() for doi in ev.skip_dois if doi.strip()}
        if ev.skip_stored and self.db is not None:
            skip_dois |= await asyncio.to_thread(self.db.known_dois)
            logger.info('skipping %d doi(s) already stored', len(skip_dois))

        on_progress(1, 1)
        logger.info('query: %s (budget %d)', query.model_dump(exclude_none=True), max_results)

        return SearchRequestEvent(
            query=query,
            max_results=max_results,
            skip_dois=skip_dois,
            report=BuildReport(query=query.model_dump(exclude_none=True),
                               request=ev.request, requested=max_results),
        )

    @step
    async def collect_literature(
        self, ctx: Context, ev: SearchRequestEvent
    ) -> RetrievalStopEvent:
        report = ev.report
        by_doi: dict[str, RecordReport] = {}
        xml_by_doi: dict[str, str] = {}

        on_search = self._progress(ctx, Stage.SEARCH)
        on_download = self._progress(ctx, Stage.DOWNLOAD)
        on_download(0, ev.max_results)

        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),  # per request
                headers={'X-ELS-APIKey': self.api_key}) as session:
            async with aclosing(_iter_records(
                    session, ev.query,
                    page_size=self.search_page_size,
                    max_scan_per_source=self.max_scan_per_source)) as stream:
                while len(xml_by_doi) < ev.max_results:
                    # pull exactly the shortfall, download it, repeat
                    batch: list[str] = []
                    async for rec in stream:
                        record = RecordReport(doi=rec['doi'], provider=rec['provider'],
                                              title=rec['title'], date=rec['date'],
                                              journal=rec['journal'])
                        report.records.append(record)
                        on_search(len(report.records), 0)
                        if not rec['doi']:
                            record.reason = SkipReason.NO_DOI
                            continue
                        if rec['doi'] in ev.skip_dois:
                            record.reason = SkipReason.ALREADY_STORED
                            continue
                        by_doi[rec['doi']] = record
                        batch.append(rec['doi'])
                        if len(batch) >= ev.max_results - len(xml_by_doi):
                            break
                    if not batch:
                        break  # both sources exhausted

                    done = len(xml_by_doi)
                    got = await _download_fulltext(
                        session, batch,
                        concurrency=self.download_concurrency,
                        on_progress=lambda ok, _: on_download(done + ok, ev.max_results),
                    )
                    for doi in batch:
                        record, text = by_doi[doi], got.get(doi)
                        if text is None:
                            record.reason = SkipReason.DOWNLOAD_FAILED
                        elif not text.lstrip().startswith('<'):
                            record.reason = SkipReason.NOT_XML
                            record.detail = ' '.join(text.split())[:60]
                        else:
                            record.nbytes = len(text.encode())
                            xml_by_doi[doi] = text
                    on_download(len(xml_by_doi), ev.max_results)

        metadata_by_doi = {
            doi: {'doi': doi, 'title': record.title or '', 'journal': record.journal or '',
                  'date': record.date or '', 'provider': record.provider}
            for doi, record in _live_records(report).items()
        }
        await self._publish(ctx, xml_by_doi, metadata_by_doi, report)
        logger.info('collect: %d/%d fulltexts (%d attempted)',
                    len(xml_by_doi), ev.max_results, report.attempted)

        return RetrievalStopEvent(
            query=report.query,
            xml_by_doi=xml_by_doi,
            metadata_by_doi=metadata_by_doi,
            report=report,
        )


if __name__ == '__main__':
    import argparse
    import os
    import re
    from pathlib import Path

    from llama_index.llms.openai_like import OpenAILike

    from llm_batch import CONTEXT_WINDOW

    WIDTH = 96
    PLANNER_TEMPERATURE = 0.0
    PLANNER_TIMEOUT = 600.0

    cli = argparse.ArgumentParser(
        description='Run one retrieval through a two-step workflow and show every '
                    'stage: effective config, planned query, http trace, records per '
                    'provider, a consistency check and the xml written to disk.'
    )
    cli.add_argument('request', nargs='?',
                     default='machine learning for lithium-ion battery degradation '
                             'between 2020 and 2023, excluding reviews; download '
                             '100 fulltexts',
                     help='natural-language literature request')
    cli.add_argument('--topic', help='explicit title/abstract/keyword query (skips the planner)')
    cli.add_argument('--anywhere', help='explicit all-field query (skips the planner)')
    cli.add_argument('--years', help="'2021', '2018-2023', '2020-' or '-2019'")
    cli.add_argument('--open-access', dest='open_access', action='store_true', default=None,
                     help='restrict to open-access articles')
    cli.add_argument('-n', '--max-results', type=int, default=None,
                     help='fulltext budget (default: whatever the planner asks for)')
    cli.add_argument('--no-plan', action='store_true',
                     help='skip the llm pass; requires --topic or --anywhere')
    cli.add_argument('--out', default='retrieval_run',
                     help='write fulltext/<doi>.xml, metadata.json and report.json here '
                          '(empty string disables writing)')
    cli.add_argument('--db', default='',
                     help='sqlite store; dois it already holds are not downloaded again')
    cli.add_argument('--no-skip-stored', action='store_true',
                     help='download dois the store already holds')
    cli.add_argument('--timeout', type=float, default=None,
                     help='workflow timeout in seconds (default: none)')
    cli.add_argument('--max-records', type=int, default=40,
                     help='records listed per provider')
    cli.add_argument('--http-log', action='store_true',
                     help='keep the per-request http client log lines')
    cli.add_argument('-v', '--verbose', action='store_true',
                     help='DEBUG logging and verbose workflow steps')
    args = cli.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )
    if not (args.verbose or args.http_log):
        for noisy in ('httpx', 'httpcore', 'openai', 'openai._base_client', 'aiohttp'):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def _env(name: str, default: str | None = None) -> str:
        value = os.environ.get(name, default)
        if not value:
            raise SystemExit(f'environment variable {name} is not set')
        return value

    def configure_settings() -> None:
        """The one tuning point. Unset keys keep the module defaults."""
        Settings.elsevier_api_key = _env('ELSEVIER_API_KEY')
        Settings.context_window = CONTEXT_WINDOW
        if args.db:
            Settings.db_path = Path(args.db).expanduser()
        # Planning talks to /chat/completions, so this differs from
        # Settings.batched_llm in dataset_builder / fulltext_builder:
        # is_chat_model=True and temperature 0. Function calling stays off; the
        # schema is enforced by guided_json, which needs no tool-call parser on
        # the server. Both llms may share one endpoint.
        Settings.planner_llm = OpenAILike(
            model=os.environ.get('LLM_MODEL'),  # openai/gpt-oss-120b
            api_base=os.environ.get('LLM_API_BASE'),  # http://localhost:1990/v1
            api_key=os.environ.get('LLM_API_KEY', 'EMPTY'),
            context_window=Settings.context_window,
            is_chat_model=True,
            is_function_calling_model=False,
            temperature=PLANNER_TEMPERATURE,
            timeout=PLANNER_TIMEOUT,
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

    def _pct(part: int, whole: int) -> str:
        return f'{100 * part / whole:.1f}%' if whole else 'n/a'

    def show_run(retriever: LiteratureRetriever, start: RetrievalStartEvent) -> None:
        _rule('RUN  (effective configuration)')

        def kv(label: str, value: object) -> None:
            print(f'  {label:<20}: {value}')

        kv('request', _clip(start.request, 70) or '-')
        kv('plan', f'{start.plan}    explicit topic: {bool(start.topic)}    '
                   f'explicit anywhere: {bool(start.anywhere)}')
        kv('max_results', start.max_results if start.max_results is not None
                          else f'planner, else {retriever.max_results}')
        llm = retriever.llm
        kv('planner model', getattr(llm, 'model', '?'))
        kv('planner api_base', getattr(llm, 'api_base', '?'))
        kv('planner mode', f'is_chat_model={getattr(llm, "is_chat_model", "?")}    '
                           f'temperature={getattr(llm, "temperature", "?")}    '
                           f'extra_body={list(retriever.plan_extra_body)}')
        kv('api key', 'set' if retriever.api_key else 'MISSING')
        kv('store', f'{retriever.db.path}    skip_stored: {start.skip_stored}'
                    if retriever.db is not None else 'none')
        for name in ('plan_retries', 'max_scan_per_source',
                     'search_page_size', 'download_concurrency'):
            kv(name, getattr(retriever, name))

    async def run_workflow(
        retriever: LiteratureRetriever, start: RetrievalStartEvent, ctx: Context
    ) -> RetrievalStopEvent:
        _rule('RETRIEVAL  (plan -> search -> download)')
        started = time.perf_counter()
        last = ''
        handler = retriever.run(start_event=start, ctx=ctx)
        async for event in handler.stream_events():
            if not isinstance(event, RetrievalProgressEvent):
                continue
            if event.stage is Stage.PLAN:
                continue
            elapsed = time.perf_counter() - started
            total = f'/{event.total:<5}' if event.total else '      '
            last = (f'  {event.stage.value:<9} {event.done:>5}{total} '
                    f'{_pct(event.done, event.total):>6}  {elapsed:6.1f}s')
            print(f'\r{last}', end='', flush=True)
        stop = await handler
        assert isinstance(stop, RetrievalStopEvent)
        if last:
            print()
        print(f'  done in {time.perf_counter() - started:.1f}s')
        return stop

    def show_query(stop: RetrievalStopEvent) -> None:
        _rule('PLANNED QUERY  (llm: natural language -> search arguments)')
        as_json = json.dumps(stop.query, ensure_ascii=False, indent=2)
        print('\n'.join(f'  {line}' for line in as_json.splitlines()))
        print(f'\n  budget: {stop.report.requested} fulltext(s)')

    def show_trace() -> None:
        _rule('HTTP CALLS  (in order; retries are collapsed into one row)')
        print(f'  {"#":>3}  {"api":<14} {"m":<4} {"detail":<34} {"result":<24} {"sec":>6}')
        for call in TRACE:
            if not call.ok:
                result = 'FAILED'
            elif call.returned is not None:
                result = (f'{call.returned} of {call.total:,} hits'
                          if call.total else f'{call.returned} entries')
            else:
                result = f'ok, {_size(call.nbytes)}'
            print(f'  {call.seq:>3}  {call.api:<14} {call.method:<4} '
                  f'{_clip(call.detail, 34):<34} {result:<24} {call.seconds:>6.2f}')
        searches = sum(c.api != 'fulltext' for c in TRACE)
        print(f'\n  {len(TRACE)} calls total: {searches} search pages, '
              f'{len(TRACE) - searches} fulltext requests, '
              f'{sum(not c.ok for c in TRACE)} failed')

    def show_records(report: BuildReport) -> None:
        _rule('RECORDS ATTEMPTED  (search hit -> fulltext download)')
        for provider in PROVIDERS:
            rows = [r for r in report.records if r.provider == provider.name]
            print(f'\n  [{provider.name}] {len(rows)} attempted')
            if not rows:
                print('      (not reached \u2014 the previous source covered the budget)')
                continue
            for record in rows[: args.max_records]:
                mark = 'ok  ' if record.reason is None else 'FAIL'
                print(f'      [{mark}] {_clip(record.doi, 34):<34} '
                      f'{(record.date or "")[:10]:<10} {_clip(record.title, 40)}')
            if len(rows) > args.max_records:
                print(f'      ... {len(rows) - args.max_records} more record(s)')

    async def show_checks(stop: RetrievalStopEvent, ctx: Context) -> None:
        _rule('CONSISTENCY  (what a downstream consumer reads)')
        report = stop.report
        xml = await ctx.store.get(FULLTEXT_KEY, default={})
        meta = await ctx.store.get(METADATA_KEY, default={})
        nbytes = sum(len(text.encode()) for text in stop.xml_by_doi.values())
        print(f'  attempted   {report.attempted:>5}')
        print(f'  downloaded  {report.downloaded:>5}   {_size(nbytes)}')
        print(f'  requested   {report.requested:>5}')
        print(f'  metadata    {len(stop.metadata_by_doi):>5}')
        print(f'  skipped     {sum(report.skipped_by_reason.values()):>5}   '
              f'{report.skipped_by_reason or "{}"}')
        print(f'  per provider      {report.per_provider}')
        print(f'  {FULLTEXT_KEY:<16} {len(xml):>4} doi(s) in the context store')
        print(f'  {METADATA_KEY:<16} {len(meta):>4} doi(s) in the context store\n')

        problems = [f'no metadata: {doi}' for doi in stop.xml_by_doi
                    if doi not in stop.metadata_by_doi]
        problems += [f'missing from store: {doi}' for doi in stop.xml_by_doi if doi not in xml]
        problems += [f'not xml: {doi}' for doi, text in stop.xml_by_doi.items()
                     if not text.lstrip().startswith('<')]
        problems += [f'kept record without xml: {doi}' for doi in _live_records(report)
                     if doi not in stop.xml_by_doi]
        if report.downloaded != len(stop.xml_by_doi):
            problems.append(f'report says {report.downloaded}, '
                            f'{len(stop.xml_by_doi)} returned')
        for line in problems[:10] or ['consistent']:
            print(f'  {line}')
        if len(problems) > 10:
            print(f'  ... and {len(problems) - 10} more')

    def write_outputs(stop: RetrievalStopEvent, out: Path) -> None:
        _rule('OUTPUT')
        fulltext_dir = out / 'fulltext'
        fulltext_dir.mkdir(parents=True, exist_ok=True)
        for doi, xml in stop.xml_by_doi.items():
            (fulltext_dir / f'{_slug(doi)}.xml').write_text(xml, encoding='utf-8')
        files = {
            'metadata.json': json.dumps(stop.metadata_by_doi, ensure_ascii=False, indent=2),
            'report.json': stop.report.model_dump_json(indent=2),
        }
        for name, payload in files.items():
            (out / name).write_text(payload, encoding='utf-8')
        print(f'  {len(stop.xml_by_doi)} fulltext(s) -> {fulltext_dir.resolve()}/')
        for name in files:
            print(f'  {name:<16} -> {(out / name).resolve()}')

    async def main() -> int:
        configure_settings()

        retriever = LiteratureRetriever(timeout=args.timeout, verbose=args.verbose)
        start = RetrievalStartEvent(
            request=args.request if not (args.topic or args.anywhere) else '',
            topic=args.topic,
            anywhere=args.anywhere,
            years=args.years,
            open_access=args.open_access,
            max_results=args.max_results,
            plan=not args.no_plan,
            skip_stored=not args.no_skip_stored,
        )
        ctx = Context(retriever)  # a downstream workflow can share this store

        show_run(retriever, start)
        stop = await run_workflow(retriever, start, ctx)

        show_query(stop)
        show_trace()
        show_records(stop.report)
        await show_checks(stop, ctx)

        if args.out:
            write_outputs(stop, Path(args.out).expanduser())

        return 0 if stop.xml_by_doi else 1

    raise SystemExit(asyncio.run(main()))