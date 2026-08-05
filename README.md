# Material Property Data-Mining Agent

An LLM-powered workflow that turns publisher full-text XML into a validated,
context-screened database of material properties.

Target properties, search queries, and screening conditions are all runtime
inputs, so the workflow is not tied to any particular material class.

---

## How it works

Three stages run in sequence around a central SQLite store.

| Stage | Code | What it does |
| --- | --- | --- |
| **Retrieve** | `retrieval.py`, `parsers.py`, `fulltext_builder.py` | Plans a boolean query from a natural-language request, drains the Scopus and ScienceDirect APIs, downloads full-text XML, parses it into blocks (title, abstract, paragraphs, tables, captions), and rewrites each block into clean plain text. |
| **Mine** | `dataset_builder.py` | Extracts `(material, discriminator, property, value, unit)` rows, re-asks documents that keep yielding new rows, then validates each row against its source text with a Yes/No pass. |
| **Screen** | `screening.py` | Judges each row against a natural-language condition — "measured on a thin film", "triplet state" — one Yes/No call per (row, condition) pair. |
| **Store** | `sql_store.py` | SQLite file holding documents, full texts, values, the coverage ledger, and screening verdicts. Also does natural-language → SQL. |
| **Orchestrate** | `pipeline.py` | Chains all of the above; the main command-line entry point. |

Supporting modules: `harmony_batch.py` (Harmony-format conversation batches),
`llm_batch.py` (batched completion with token budgeting and self-correction),
`schemas.py` (Pydantic models built from the requested property names),
`utils.py` (configuration and chunking helpers).

**Re-runs are cheap.** A `coverage` ledger records one row per
`(doi, property_name)` *attempted*, so a document mined for band gap and found
empty is never mined for band gap again — while the same document is still
offered to the next run asking for a different property. Stored full texts are
reused verbatim, so mining a second property from an existing corpus costs zero
rewrite calls.

---

## Requirements

The serving side is version-sensitive. This is the tested stack:

| | |
| --- | --- |
| Python | **3.11** |
| vLLM | **0.10.2** |
| Model | `openai/gpt-oss-120b` (open-weights, MXFP4) |
| GPUs | 2 × NVIDIA RTX A6000 (48 GB each), tensor-parallel |

> **Pin vLLM to 0.10.2.** Harmony prompt rendering, the `gpt-oss` MXFP4 path, and
> the guided-decoding backend all changed across neighbouring releases; versions
> far from 0.10.2 raised inference errors in testing. Python 3.11 is likewise
> assumed — the code uses `tomllib` and `Literal[*names]` unpacking, neither of
> which works on 3.10.

An [Elsevier API key](https://dev.elsevier.com/) with Scopus, ScienceDirect, and
Article Retrieval entitlements is needed for the retrieval stage only.

### Install

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
conda create -n mining python=3.11 && conda activate mining
pip install -r requirements.txt
pip install vllm==0.10.2      # serving side; a separate environment also works
```

### Serve the model

```bash
vllm serve openai/gpt-oss-120b \
    --port <PORT> \
    --api-key <YOUR_KEY> \
    --dtype auto \
    --tensor-parallel-size 2
```

`--dtype auto` keeps the released MXFP4 weights, which is what makes 120B fit in
2 × 48 GB. Context length stays at the model default of 131,072 tokens.

Prompts are sent **pre-tokenized to the completions endpoint**, so the server
must not re-apply a chat template (`is_chat_model=False` on the client side).
Structured steps are constrained with `guided_json`, binary judgments with
`guided_choice`.

---

## Configuration

`pipeline.py` reads `config.toml` from the working directory, or an explicit
`--config PATH`. Precedence is **CLI flags / environment variables > config file
> built-in defaults**. Unknown keys are rejected at startup rather than silently
ignored.

```toml
reasoning_mode = "medium"           # harmony header: low | medium | high
prompt_dir = "prompts"
db_path = "~/materials/mining.db"   # omit for a stateless run
elsevier_api_key = ""               # or export ELSEVIER_API_KEY

[llm]                               # batched completion endpoint
model = "openai/gpt-oss-120b"          # or export LLM_MODEL
api_base = "http://localhost:<PORT>/v1"  # or export LLM_API_BASE
api_key = "<YOUR_KEY>"                 # or export LLM_API_KEY
temperature = 1.0
timeout = 3600.0

[planner]                           # chat endpoint for query and text-to-SQL planning
temperature = 1.0
timeout = 600.0
```

`model` must match the name the server advertises — `openai/gpt-oss-120b` unless
`--served-model-name` was passed to `vllm serve`.

Every remaining knob is optional and falls back to the constant in its owning
module. Uncomment only what you need:

| Group | Keys | Owner |
| --- | --- | --- |
| Batching | `context_window`, `max_prompt_tokens`, `max_output_tokens`, `prefill_token_budget`, `max_retries` | `llm_batch.py` |
| Rewriting | `max_fulltext_tokens` | `fulltext_builder.py` |
| Mining | `max_fill_rounds`, `verdict_max_tokens` | `dataset_builder.py` |
| Store | `max_rows`, `sql_retries` | `sql_store.py` |
| Retrieval | `plan_retries`, `max_results`, `max_scan_per_source`, `search_page_size`, `download_concurrency` | `retrieval.py` |

See `config.toml` in this repository for the annotated template.

### Prompts

Every LLM call is rendered from a JSON template under `prompt_dir`:

```
prompts/
├── rewriting/rewriting.json                 # XML block → refined plain text
├── property/1_initial_extracting.json       # first extraction pass
├── property/2_extracting_missings.json      # iterative recovery pass
├── property/3_validating_property.json      # Yes/No validation
├── screening/1_validating_constraints.json  # Yes/No contextual screening
└── error/correcting.json                    # self-correction on a format failure
```

A template is a `{"messages": [...]}` file with `system` / `developer` / `user`
roles and `{PLACEHOLDER}` fields filled at run time.

---

## Usage

Retrieve, mine, store, and screen in one command:

```bash
python pipeline.py \
    --request "papers reporting exciton binding energies, up to 2024" \
    -p exciton_binding_energy optical_bandgap \
    -c exciton_binding_energy="measured on a hexagonal 2D monolayer" \
    -n 500 --out run_01
```

Mine local XML instead of retrieving:

```bash
python pipeline.py ./xml_dir -r -p exciton_binding_energy
```

Mine a *new* property from the corpus already in the store — no retrieval, no
rewriting, only documents the ledger has never been asked about:

```bash
python pipeline.py --include-stored -p exciton_diffusion_length
```

### Main options

| Flag | Meaning |
| --- | --- |
| `-p, --property NAME ...` | properties to extract (required) |
| `-c, --constraint PROP="text"` | screening condition, repeatable |
| `--request` / `--topic` / `--anywhere` | natural-language request, or explicit boolean queries that skip the planner |
| `--years '2018-2023'` | publication-year filter (`'2021'`, `'2020-'`, `'-2019'`) |
| `-n, --max-results` | full-text download budget |
| `--include-stored` | also mine stored full texts still pending these properties |
| `--db PATH` | SQLite store; overrides `db_path` |
| `--no-rewrite` / `--no-verify` / `--no-reuse` / `--no-persist` | disable individual stages |
| `--keep-unverifiable` / `--keep-unanswered` | keep rows whose verdict never came back |
| `--reasoning-mode low\|medium\|high` | Harmony reasoning effort |
| `--out DIR` | write `fulltext/`, `dataset/`, `screened/` and JSON reports |

`--out` also writes `retrieval_report.json`, `fulltext_report.json`,
`dataset_report.json`, and `screening_report.json` — one record per document with
the exact reason anything was skipped or dropped.

### Running a single stage

Each module has its own `__main__` that prints every step, which is useful for
inspecting one part in isolation:

```bash
python retrieval.py "exciton binding energy in 2D materials" -n 50 --out retrieval_run
python fulltext_builder.py ./xml_dir -r --out fulltext_run
python dataset_builder.py ./xml_dir -p exciton_binding_energy --out dataset_run
python screening.py --db mining.db -c total_exciton_lifetime="the lifetime is that of a triplet state"
python sql_store.py     # end-to-end exercise against a temporary database
```

### Python API

```python
import asyncio
from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from pipeline import MiningPipeline, PipelineStartEvent

BASE, KEY = 'http://localhost:<PORT>/v1', '<YOUR_KEY>'
Settings.db_path = 'mining.db'
Settings.batched_llm = OpenAILike(model='openai/gpt-oss-120b', api_base=BASE, api_key=KEY,
                                  is_chat_model=False, context_window=131072, temperature=1.0)
Settings.planner_llm = OpenAILike(model='openai/gpt-oss-120b', api_base=BASE, api_key=KEY,
                                  is_chat_model=True, is_function_calling_model=False)

async def main():
    stop = await MiningPipeline().run(start_event=PipelineStartEvent(
        property_names=['exciton_binding_energy'],
        request='exciton binding energy in halide perovskites',
        constraints=[{'name': 'thin_film',
                      'property_name': 'exciton_binding_energy',
                      'text': 'measured on a thin film rather than bulk'}],
        max_results=100,
    ))
    for doi, dataset in stop.screened_by_doi.items():
        print(doi, dataset.to_markdown())

asyncio.run(main())
```

---

## Database

Six tables, three views, and an FTS5 index over the full text where SQLite
supports it. DOI is the key throughout, so re-running a corpus updates rows
instead of duplicating them.

| Object | Contents |
| --- | --- |
| `document` | one row per DOI: title, journal, publisher, year, provider, search query |
| `fulltext` | refined plain text per DOI, with character and token counts |
| `property` | one row per value: material, discriminator (JSON), property, value, unit, verified flag |
| `coverage` | the ledger — one row per `(doi, property_name)` attempted |
| `screening` | one verdict per `(property_id, constraint_name)` |
| `run` | provenance of every write, with the full stage report |
| `measurement` *(view)* | `property` joined to its paper |
| `screened` *(view)* | `measurement` joined to its verdicts |
| `corpus` *(view)* | per-document coverage summary |

```sql
SELECT material_name, value, unit, doi
FROM screened
WHERE constraint_name = 'hexagonal_2d' AND verdict = 1;
```

Query it in natural language instead:

```python
stop = await sqs.SQLStore().run(
    action='query',
    request='full texts of perovskite papers with no band gap extracted yet')
print(stop.frame.head())
```

---

## License

MIT. See [LICENSE](LICENSE).
