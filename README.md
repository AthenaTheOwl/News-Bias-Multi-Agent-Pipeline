# News Bias Multi-Agent Pipeline

Hand a lazy bias demo a source its lookup table never scored and it shrugs and calls the thing neutral, because the CSV ran out of adjectives. This app keeps source context visible, checks spans verbatim, and makes the critic argue with a real bias judgment.

## What it does

The app builds a framing brief from an article set. It answers three reader questions:

- What framing is visible?
- Which evidence supports that judgment?
- What should I check before I trust or share the story?

The public claim stays narrow. This is a source-framing and evidence-discipline demo, with limits spelled out in `docs/limitations.md`.

## Why there are three implementations

The same pipeline is implemented three ways so the framework differences can be inspected without changing the product claim.

| Implementation | File | What it teaches |
|---|---|---|
| Static Python | `impls/static/pipeline.py` | The baseline sequence with no framework |
| LangChain | `impls/langchain/pipeline.py` | Bounded runnable composition |
| LangGraph | `impls/langgraph/pipeline.py` | Explicit state-machine nodes and edges |

The UI should lead with the brief. The implementation comparison belongs under the hood, where it can help builders without confusing readers.

## Read a published source pack

The opening pack, **Who caused the shortfall?**, puts three explanations of one event side by side. PJM's December 22 capacity auction fell 16,313 MW short of its reliability requirement. PJM cites higher demand and lower supply. Its market monitor blames data center connections. A coal trade group blames the rules behind plant retirements. The keyword rules cannot tell you who is right, so open each source and check what evidence it offers. [PJM report, p. 3](https://www.pjm.com/-/media/DotCom/markets-ops/rpm/rpm-auction-info/2029-2030/2029-2030-bra-results-report.pdf#page=6) · [Bisnow](https://www.bisnow.com/news/national/data-center-power/swamped-by-data-centers-the-largest-us-grid-falls-far-short-of-securing-enough-power) · [Utility Dive](https://www.utilitydive.com/news/pjm-auction-falls-16-gw-short-of-reliability-requirement-prices-hit-cap-ag/886687/)

The second pack, **Who might lose power?**, follows a single December 16 grid warning. PJM names the conditions under which it might interrupt service. AP names the households exposed. TechRadar leads with the summer deadline. Open **What changes if one source is removed?** to read each passage in context, then **Compare source selections** to see which judgments survive each omission. The comparison works offline and runs the same keyword rules on every row. [PJM](https://insidelines.pjm.com/we-are-at-a-reliability-crossroads/) · [Associated Press](https://apnews.com/article/pjm-states-data-centers-power-electricity-transmission-outages-e7c300d2645e4e9cbeaa42231fc68a00) · [TechRadar](https://www.techradar.com/ai-platforms-assistants/us-power-grid-giant-warns-of-mid-2027-blackouts-over-ai-demand-controlled-customer-outages-could-hit-washington-dc-region-without-urgent-action)

Choose **Three claims about coding-agent costs** to compare a December 1–7 product launch and two research abstracts. The papers tested different systems. All three published packs leave the reference label open. The four fictional packs retain their synthetic controls. [GitHub launch](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · [HarnessTax](https://arxiv.org/abs/2612.05657v1) · [Freehand](https://arxiv.org/abs/2612.02442v1)

## Live app

Live Streamlit app: <https://news-bias-multi-agent-pipeline.streamlit.app/>

Streamlit Cloud entrypoint:

```text
streamlit_app.py
```

The app is BYOK. Visitors paste model and GNews keys into the sidebar for the current browser session. The no-key `heuristic` provider runs without external model calls and is the default for CI and quick review.

## What changed in the 2026 overhaul

- The bias detector is wired into the runtime. The critic reviews a real `StructuredBiasJudgment`.
- Outputs are Pydantic models: `StructuredSummary`, `StructuredBiasJudgment`, `StructuredCritique`, `ReconciledReport`, and `PipelineTrace`.
- Every cited span is verified verbatim against article text.
- The three promised implementations share the same core.
- Provider selection is explicit: `heuristic`, `anthropic`, `openai`, `google`, or `ollama`.
- Source-context cues identify common think tanks, opinion outlets, wire services, and public broadcasters. Uncataloged sources stay visible for the reader.
- Story selections can be shared with URL parameters. The URL never includes pasted API keys.
- `scripts/post_deploy_canary.py` checks the public Streamlit URL and verifies story packs do not collapse to one generic label or confidence.
- CI runs unit tests, eval fixtures, and import/build smoke checks.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m pytest
python main.py "AI regulation last week" --impl static --provider heuristic
python -m streamlit run streamlit_app.py
python scripts/post_deploy_canary.py --skip-url
```

Optional local env:

```powershell
Copy-Item .env.example .env
# Fill only the keys you want to use locally.
```

## Provider modes

| Provider | Key source | Notes |
|---|---|---|
| `heuristic` | none | Default. Deterministic, testable, no model calls |
| `anthropic` | sidebar or `ANTHROPIC_API_KEY` for CLI | Direct HTTP call |
| `openai` | sidebar or `OPENAI_API_KEY` for CLI | Direct Responses API call |
| `google` | sidebar or `GOOGLE_API_KEY` for CLI | Direct Gemini API call |
| `ollama` | local `OLLAMA_HOST` | Keeps the old local path |

## Project structure

- `app.py` - canonical Streamlit app.
- `streamlit_app.py` - Streamlit Cloud entrypoint.
- `main.py` - CLI entry point.
- `core/` - schemas, provider adapter, citation verifier, search, extraction, prompts, and pipeline stages.
- `impls/` - static, LangChain, and LangGraph implementations.
- `tests/` - unit, eval, and smoke tests.
- `docs/requirements.md` - traceable R-NB requirements.
- `docs/product_vision.md` - product end state and next increments.
- `docs/three_implementations.md` - framework comparison.
- `docs/limitations.md` - what the demo cannot claim.
- `docs/trust_model.md` - BYOK and deployment trust boundary.
- `docs/research.md` - sources used to shape the overhaul.
- `docs/deploy.md` - Streamlit Community Cloud deployment notes.
- `docs/roadmap.md` - shipped work and next iteration.
- `docs/evidence-first-critic-experiment.md` - proposed critic-relay ablation (not run).

## Evaluation

The [evidence-first critic experiment](docs/evidence-first-critic-experiment.md)
specifies a paired ablation for checking whether the critic relays an earlier
label. It preserves the current runtime as the control and defines clean,
unsupported and undetermined cases, human labels, and evidence-based outcomes.
It targets model-backed providers: the heuristic critic reads only the
detector's label and confidence, so it relays the label by construction.

`tests/eval/golden_fixtures.yaml` contains ten small labeled fixtures: left, right, mixed, neutral, and undetermined cases. The gate requires each implementation to hit at least 80 percent agreement in heuristic mode.

This gate catches regression in the demo fixtures. Research-grade bias measurement would need a larger labeled corpus and independent annotation.

## Connects to

- `ai-field-brief` for source-scouting discipline and source registry patterns.
- `LLM-evaluation-framework` for judge and deterministic evaluation patterns.
- `trace-to-eval-harness` for turning pipeline traces into review packets.

## Security note

Earlier history contained a hardcoded GNews key. The current code reads keys from explicit caller inputs or environment variables for local CLI only. The Streamlit app keeps keys in session state and never writes them to disk.
