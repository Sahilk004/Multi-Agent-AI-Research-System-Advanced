# 🔎 Multi-Agent AI Research System

A LangGraph research assistant with a Streamlit interface and a CLI. A supervisor
routes questions to Tavily, OpenAlex, and uploaded documents. The workflow
collects evidence, assesses coverage, and revises its draft when the quality checks find issues.

## How it works

```mermaid
flowchart LR
    Supervisor --> Workers
    Workers --> Coverage
    Coverage -->|Research more| Supervisor
    Coverage -->|Draft| Writer
    Writer --> Verification
    Verification --> Review
    Review -->|Revise| Writer
    Review -->|Seek evidence| Supervisor
    Review -->|Pass or stop| Report
```

The supervisor emits structured tasks, and the graph checks that each worker
is allowed for the current mode. It skips repeated worker/query pairs and
runs within the configured research-round limit. Drafts are checked against
the supplied citation IDs, verified claim by claim, and reviewed for relevance,
grounding, and clarity.
If wording or citations need work, the writer revises. If the critic finds
an evidence gap, the graph can use remaining research rounds before another
draft. If the limits are reached, the best reviewed draft is returned with a
visible quality warning and the applicable feedback.

## Project structure

| File | Responsibility |
|---|---|
| `pipeline.py` | Shared research graph and CLI |
| `research_execution.py` | Bounded concurrent task dispatch with results in plan order |
| `evaluation/` | Evaluation cases, deterministic and RAGAS metrics, and benchmark results |
| `state.py`, `config.py` | Typed state, structured plans, and run limits |
| `supervisor.py` | Planning, coverage, writing, revision, and structured review prompts |
| `report_quality.py` | Citation ID checks, draft ranking, and feedback formatting |
| `verification.py` | Claim extraction, evidence comparison, and quote validation |
| `research_workers.py`, `evidence.py` | Source retrieval, aggregation, and citation IDs |
| `rag.py`, `retrieval.py` | Document indexing and retrieval |
| `app.py`, `document_research.py` | Streamlit research and document interface |
| `evaluation_dashboard.py` | Saved benchmark comparisons in Streamlit |
| `baseline_pipeline.py`, `agents.py`, `tools.py` | Original workflow and shared Tavily tool |

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Tavily API key](https://app.tavily.com) (free tier available)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Set up environment variables

Copy `.env.example` to `.env` or set values in your environment. Git ignores
`.env`. The supervisor needs `OPENAI_API_KEY`. Web research needs
`TAVILY_API_KEY`, and academic research needs `OPENALEX_API_KEY`.

```bash
cp -n .env.example .env
```

---

## ▶️ Usage

### Web app (Streamlit)

```bash
streamlit run app.py
```

Open the URL shown in the terminal and select **Research** in the sidebar. Choose a research mode. **Auto** and
**Hybrid** can select from the public workers and any currently indexed
documents. Public workers are available when their provider keys are configured. **Web**, **Academic**, and **Documents** restrict the available
sources. Use **Documents** to index files or run a document-only report. This
mode keeps public search workers out of the run. OpenAI processes selected
excerpts for coverage evaluation, drafting, and review.

Results show the report, critic feedback, source excerpts, supervisor decisions,
selected tasks, and timings. **Collected Evidence** can filter web, academic,
and document excerpts when several sources contributed. **Fact Verification**
shows status counts, claim citations, explanations, and matching excerpts with
page numbers when available. Revisit reports from session history or download
them as Markdown. The report also shows chat tokens and estimated chat cost
when usage and model prices are available.

### Search uploaded documents and websites

1. Start Streamlit and select **Documents** in **Research mode**.
2. Upload PDF, DOCX, or UTF-8 TXT files and select **Index documents**. To add
   a public page, open **Import a website**, enter its URL, and select **Index website**.
3. Pick **All indexed documents** or a single file under **Search scope**.
4. Enter a question and select **Find passages**. Results show excerpts in
   similarity order with file names and one-based PDF page numbers where available.
5. To remove a file from this session's index, select it in **Search scope**
   and choose **Delete selected document**.

Document search requires `OPENAI_API_KEY`. Extracted text and questions are sent
to OpenAI for embeddings and are kept out of Tavily requests. Set
`OPENAI_EMBEDDING_MODEL` before starting the session to change the default
`text-embedding-3-small` model.

Website import requires `TAVILY_API_KEY`. The app sends public URLs to
Tavily's extraction API and keeps up to 50,000 characters of returned text.
Indexed website excerpts retain their source URLs. The app talks to Tavily's
fixed endpoint and leaves public page fetching to that service. URLs with
credentials, IP literals, or nonstandard ports are rejected before submission.

Text is split into chunks of up to 1,000 characters with up to 200 characters
of overlap. PDF chunks keep their original page numbers. Qdrant stores vectors
and text on disk in a separate `.rag-store/` directory for each Streamlit
session. Re-uploading identical bytes skips indexing, even under a new filename.
A new browser session starts with an empty workspace. Session directories can
remain on disk after disconnect, so use the deletion control to remove indexed
documents while the session is open.

The upload limit is 10 MB per file, with additional limits of 200 PDF pages and
250 chunks per document. Run OCR on image-only PDFs before uploading. Basic
similarity search ranks passages and may return weak matches for unrelated
questions. Select **Find passages** for evidence excerpts or use the report
form below the document controls for a document-only research report.

#### Advanced retrieval

Open **Retrieval settings** to compare ranking methods on the same index.

- **Vector** ranks by embedding similarity. **Keyword** uses BM25+ over indexed
  text, so searching existing documents in this mode needs no embedding call.
- **Hybrid** uses reciprocal rank fusion to combine vector and keyword rankings.
  A passage near the top of both lists receives a larger rank contribution.
- **PDF page number** and **Search scope** restrict candidates before ranking.
- **Retry weak matches** allows at most one retry. Weak vector searches can switch
  to hybrid search. If you also enable rewriting, OpenAI receives the question
  alone and can supply a different query. The weak-match heuristic uses a
  similarity threshold of 0.35 or the presence of keyword matches. It is not an
  answer-quality score.
- **Rerank passages** scores the shortlisted query and passage pairs together
  with a local CPU cross-encoder. Install the optional dependency below.
  The default MiniLM model downloads on first use. In a restricted environment,
  set `RERANKER_MODEL` to a directory containing a compatible local model.
  Retrieval still returns its original ranking if reranking cannot run.

```bash
python -m pip install -r requirements-rerank.txt
```

**Semantic chunking** is an opt-in setting for new uploads. Recursive splitting
uses text separators and a size limit. Semantic splitting first compares
adjacent sentence embeddings within each page, groups similar sentences, then
applies the same chunk size limit. It costs an additional embedding batch.
Delete and re-index an existing file to change its chunking strategy.

### Inspect evidence from research workers

Run the public workers directly to view citation groups as JSON.

```bash
python -m research_workers "solar cell degradation" --source both
python -m research_workers "solar cell degradation" --source web --prefer-domain nrel.gov
python -m research_workers "solar cell degradation" --source academic
```

The web worker uses `TAVILY_API_KEY` and requests text from multiple results
in the same Tavily search. It labels a fallback search snippet separately from
a page excerpt. Use `--prefer-domain` to rank known primary sources higher.
The academic worker uses `OPENALEX_API_KEY` and the OpenAlex Works API.
It returns titles, authors, publication dates, source links, and abstracts when
available. A metadata-only citation does not count as supporting text.
The OpenAlex abstracts do not represent a full-paper review.

The **Documents** mode uses the same evidence format while keeping retrieval
inside the selected workspace. Its citations group excerpts by uploaded file
and preserve each PDF page number. Uploaded passages are kept out of requests
to Tavily and OpenAlex.

Each returned citation has an ID and one or more findings. `by_task` maps
queries to citation IDs, `missing_tasks` identifies tasks without excerpts, and
`notes` reports provider errors or missing content while retaining other results.
Collected text is untrusted evidence. Citation grouping does not verify claims
or resolve contradictions. In Cloud, live academic search needs access to
`api.openalex.org` in addition to a valid key.

### Command line

```bash
python pipeline.py
python pipeline.py "What affects perovskite cell stability?" --mode academic --max-rounds 2 --max-revisions 1
```

Without a topic, the CLI prompts for one. The CLI collects public evidence.
Use the Streamlit workspace for a report based on uploaded files.

### As a Python module

```python
from pipeline import run_research_pipeline

state = run_research_pipeline("Impact of AI on healthcare")

print(state["report"])
print(state["feedback"])
```

The returned state includes `report`, `feedback`, `evidence`, `research_round`,
`attempted`, and `coverage`. The legacy `search_results` and
`scraped_content` fields contain text summaries.

---

## 💡 Example Topics

- Latest advances in quantum computing
- Impact of AI on healthcare
- Future of renewable energy in India

---

## ⚙️ Configuration

| Setting | Default |
|---|---|
| `RESEARCH_MODEL` | `gpt-4o-mini` |
| `RESEARCH_MAX_ROUNDS` | 3, configurable from 1 to 10 |
| `RESEARCH_MAX_CONCURRENCY` | 3 concurrent tasks, configurable from 1 to 4 |
| `RESEARCH_MAX_REVISIONS` | 3 after the initial draft, configurable from 0 to 3 |
| `RESEARCH_QUALITY_THRESHOLD` | 8 out of 10, configurable from 0 to 10 |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` |

The supervisor can schedule up to four tasks per round. The model coverage
check, writer, and reviewer get a bounded excerpt sample of up to 24 passages.
Public workers receive only questions and planned subqueries. Follow-up
planning uses prior task queries and counts without document excerpts or
model-generated coverage gaps.

The final draft must meet the configured threshold, have no citation ID
errors, and pass the coverage and critic checks. The app generates references
from collected sources cited in the selected draft. It keeps the strongest
reviewed draft when a revision fails or scores lower.

The model response limit is 2,200 tokens per call. Excerpts, previous-draft
feedback, research rounds, and revision attempts are bounded.

## Parallel research

The supervisor still plans one round at a time. Independent tasks in each round
use an asyncio semaphore to limit concurrency and worker threads for blocking
network calls. Results are returned in plan order, which keeps task associations
and citation IDs stable even when some workers finish earlier. A failed worker
adds a note and successful workers keep their evidence. Streamlit shows each
task's duration, and the Research timing measures wall time across rounds.

Single tasks take the synchronous path. Document tasks sharing one local
Qdrant workspace run one at a time and can overlap with public searches.
Public requests use provider timeouts and at most one retry for a transient
failure. For an HTTP rate limit, a longer `Retry-After` ends the current
attempt so other evidence can still be returned.

Use `--max-concurrency 1` for sequential execution.

```bash
python pipeline.py "Solar cell research" --max-concurrency 3
python benchmark_parallel.py --max-concurrency 3 --repetitions 5
```

The local benchmark ran the same four fixture tasks under each setting, with
0.24-second web delays and 0.16-second academic delays. It alternated run
order and measured dispatch through evidence aggregation. On this cloud
instance, the five-run medians were **0.801 s sequential** and **0.323 s
concurrent**, a **2.48× speedup** for this simulated workload. Live Tavily,
OpenAlex, and end-to-end report latency remain unmeasured.

## Fact verification

The verifier extracts up to 16 material claims per draft. It anchors each
claim to a report sentence and reads citation IDs from that sentence. An
uncited claim or an ID absent from the supplied context is **Unsupported**.
For valid IDs, the verifier compares the claim with the cited excerpts.

| Status | Meaning |
|---|---|
| Supported | The cited evidence directly supports the claim. |
| Uncertain | The evidence is partial, ambiguous, or conflicting, or a verdict could not be validated. |
| Unsupported | The draft supplies no usable support for the claim. |
| Contradicted | A cited excerpt directly conflicts with the claim under comparable conditions. |

Python checks that quotations used to support or contradict claims actually
occur in the cited excerpts. The final quality gate requires a completed
verification pass. When a check fails, the critic and writer receive the
findings and the graph can revise within the existing limits. The verifier
checks the excerpts supplied to the writer. It does not independently browse
sources or guarantee that extraction found every factual statement. If a report
is incomplete or the verification model is unavailable, the quality warning
remains visible.

## Baseline and tests

Run `python baseline_pipeline.py` from the project root to use the original
sequential CLI workflow. It runs Tavily search, reads one page, writes a report,
and asks the critic for feedback. The baseline still imports the original
agents and tools. Commit `696e214` records the original versions of those
modules and prompts. Keep their behavior available to the baseline when
introducing new agents so future benchmarks compare the intended workflows.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The baseline test substitutes all four research stages and checks their order
and data flow. It requires no API calls or paid credentials.

## Evaluation benchmark

The starter suite contains 10 curated questions. The full suite adds 40
questions for a total of 50. The public questions were checked against the
CPython 3.12 documentation, and document questions use synthetic fixtures
with stated measurements or explicit omissions. Each case records a
reference answer, supporting context, expected source and worker, and
answer terms used by the deterministic score.

Install the optional RAGAS dependency to run model-judged metrics. A benchmark
needs `OPENAI_API_KEY` and, for web cases, `TAVILY_API_KEY`.

```bash
python -m pip install -r requirements-eval.txt
python -m evaluation.benchmark --output evaluation/results/starter.json
python -m evaluation.benchmark --suite full --output evaluation/results/full.json
python -m evaluation.benchmark --ragas --case bool-subclass --output evaluation/results/judged.json
```

The CLI runs both systems on the same public questions using web search.
It reports document cases separately because only the supervised system
can index and retrieve documents. Document evaluation uses local Qdrant
and BM25+ over the supplied fixture. It creates a fresh index in each run
and uses local placeholder vectors because keyword ranking reads only text. Use
`--case` to repeatably select a smaller case set. Existing result files
are protected from accidental overwrite.

The JSON has one row per case and system, separate web and document
aggregates, and a paired web summary. The paired summary compares the same
case IDs and reports the number available for each metric.

| Measurement | Interpretation |
|---|---|
| Task success | All reviewed answer-term groups appeared in the report. This lexical proxy can miss paraphrases and accept incorrect wording. |
| Citation accuracy | Fraction of numeric references and URLs that resolve to known sources. This measures referential validity. |
| Citation coverage | Fraction of substantive sentences with a resolvable citation. This sentence-level proxy does not establish claim support. |
| Faithfulness, answer relevancy, context precision, and context recall | Optional RAGAS judgments. The baseline supplies search and scraper summaries as writer context. The supervised system supplies its selected evidence excerpts. |
| Latency | Wall time for the pipeline, including document fixture indexing where applicable. Judge time is excluded. |
| Chat tokens and estimated cost | Reported chat usage by model. The estimate uses configured input and output rates and excludes search charges and judge calls. |

Supply `--pricing prices.json` with exact reported model IDs such as
`gpt-4o-mini-2024-07-18`. Each model entry accepts `input_per_million`
and `output_per_million` in USD. Missing pricing, token data, or judge
scores are recorded as JSON `null`. An unavailable score never enters a
mean as zero.

### Streamlit evaluation dashboard

Select **Evaluation** in the sidebar. Choose a saved benchmark from
`evaluation/results/`, then select **Paired web** for matched comparisons or
**Documents** for the supervised document results. Charts and tables use the
saved measurements. Missing values appear as **Unavailable**, with each
aggregate showing how many pairs or runs contributed. Expand **Case results**
to see individual outcomes and any scorer notes, or download the original JSON.
The dashboard reads completed files without launching model or provider calls.

Optionally set `RESEARCH_PRICING_FILE` to the path of a pricing JSON to show
estimated chat cost on Streamlit research reports. This uses the same format
as the benchmark's `--pricing` option. Search and embedding charges are
outside the chat estimate.

### Measured sample

The live run used two paired web questions and one separate document fixture.
The supervised run used one research round and zero revisions. Both systems
used GPT-4o mini and the judge used GPT-4o mini through RAGAS. The scores below
are means over the two web questions and describe this sample only.

| Metric | Baseline | Supervised |
|---|---:|---:|
| Faithfulness | 0.644 | 0.744 |
| Answer relevancy | 0.671 | 0.861 |
| Context precision | 1.000 | 0.808 |
| Context recall | 1.000 | 1.000 |
| Citation accuracy | 100.0% | 100.0% |
| Citation coverage | 0.0% | 35.6% |
| Task success | 100.0% | 100.0% |
| Pipeline latency (s) | 23.62 | 18.88 |
| Reported chat tokens | 6,185.5 | 7,623.0 |

The document case matched the required answer terms in
**11.69 s** and used **3,319** reported
chat tokens. The baseline has no document result. All three supervised answers
matched the required terms but failed the pipeline's stricter quality gate.
No pricing configuration was supplied for this run, so the cost estimate is
unavailable. [Measured benchmark JSON](evaluation/results/phase8-measured.json)

## Implementation roadmap

0. Preserve the sequential baseline and make setup repeatable.
1. Add document ingestion, chunking, embeddings, and basic Qdrant retrieval.
2. Add configurable hybrid retrieval, reranking, and adaptive retrieval.
3. Add specialized Tavily, OpenAlex, and document workers and aggregate evidence.
4. Add a LangGraph supervisor with structured routing and research limits.
5. Add bounded report revision based on structured feedback.
6. Verify claims against evidence and check citation IDs.
7. Run independent research tasks concurrently and measure the latency.
8. Compare against the baseline on reviewed evaluation questions.
9. Integrate progress, verification, and measured evaluation results in Streamlit.

---

## 🧰 Tech Stack

- [LangChain](https://python.langchain.com/) & [LangGraph](https://langchain-ai.github.io/langgraph/)
- [OpenAI](https://platform.openai.com/) 
- [Tavily](https://tavily.com) for web search
- [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/) + Requests for scraping
- [Streamlit](https://streamlit.io) for the UI
- [Rich](https://github.com/Textualize/rich) for terminal output

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 🙌 Contributing

Issues and pull requests are welcome. Feel free to open an issue to discuss what you'd like to change.