
# NeuroRoute: Self-Optimizing AI Inference Architecture

NeuroRoute is an adaptive AI inference system that dynamically selects computational pathways based on input complexity, task requirements, and modality.

Instead of sending every request through the same expensive pipeline, NeuroRoute aims to allocate computation according to the needs of each request.

## Key Features

- **Adaptive complexity estimation:** Classifies requests as low, medium, or high complexity.
- **Dynamic model routing:** Selects between lightweight and larger local language models.
- **Tool selection:** Routes calculation and coding-related tasks to computational tools when appropriate.
- **Retrieval-Augmented Generation (RAG):** Supports document ingestion, embedding, and semantic retrieval.
- **Multimodal processing:** Includes image analysis and audio transcription components.
- **Confidence estimation:** Calculates a heuristic confidence score for generated responses.
- **Automatic escalation:** Can retry or escalate responses when execution or verification results require it.
- **Verification:** Supports an additional model-based verification step.
- **Performance tracking:** Records execution time, quality estimates, confidence, and model-call counters.
- **Historical learning:** Uses recorded execution history to recommend strategies within permitted routing choices.
- **Interactive dashboard:** Provides workspace, routing inspection, performance, benchmarking, and learning views.

## Architecture

```text
                 User Input
                     |
                     v
             Modality Detection
                     |
                     v
            Complexity Estimator
                     |
                     v
              Adaptive Router
                     |
          +----------+----------+
          |          |          |
          v          v          v
       LLM Model   RAG/Tools   Vision/Audio
          |          |          |
          +----------+----------+
                     |
                     v
                Execution
                     |
                     v
             Confidence Check
                     |
                     v
              Verification
                     |
                     v
           Escalation / Retry
                     |
                     v
                Final Output
                     |
                     v
             History and Metrics
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Local language models | Ollama |
| Language models | Qwen 2.5 1.5B and 3B |
| Vision model | Moondream |
| Embeddings | Sentence Transformers |
| Vector search | FAISS |
| Audio transcription | MLX Whisper |
| Document processing | PyMuPDF |
| Data storage | SQLite |
| Visualization | Plotly |
| Testing | Python unittest |

## Requirements

- Python 3.12 recommended
- macOS with Apple Silicon recommended for MLX Whisper audio processing
- Ollama installed separately
- Sufficient memory and disk space for the selected local models

Audio transcription through MLX Whisper is configured for macOS Apple Silicon. Other application components may have different platform requirements.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/neethureddyaruna-star/NeuroRoute.git
cd NeuroRoute
```

Replace the placeholder with your repository URL.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
ollama pull moondream:latest
```

Start Ollama if it is not already running:

```bash
ollama serve
```

Keep Ollama running while using NeuroRoute.

The sentence-transformer embedding model, `all-MiniLM-L6-v2`, may be downloaded automatically the first time it is needed.

### 5. Launch NeuroRoute

In another terminal, activate the environment and run:

```bash
cd NeuroRoute
source .venv/bin/activate
streamlit run app.py
```

Streamlit will display the local application URL in the terminal.

## Application Pages

1. **AI Workspace** — Submit prompts and inspect generated responses and execution details.
2. **Routing Inspector** — Examine complexity classification and selected execution pathways.
3. **Performance Dashboard** — Review execution history and performance metrics.
4. **Benchmark Lab** — Compare fixed-pipeline and adaptive-pipeline execution.
5. **Learning & History** — Inspect recorded executions and historical strategy recommendations.

## Running Tests

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

Check installed dependency consistency:

```bash
pip check
```

The current development test suite contains 16 tests covering routing, execution, escalation, calculator integration, and quality evaluation.

## Benchmarking

NeuroRoute includes benchmarking utilities for comparing a fixed execution pipeline with its adaptive pipeline.

The current preliminary benchmark results from two small runs were:

| Metric | Fixed pipeline | NeuroRoute |
|---|---:|---:|
| Average heuristic quality score | 72.00 | 77.33 |
| Average latency | 10.57 s | 38.10 s |
| Successful comparisons | 6/6 | 6/6 |
| Average retries per run | 0 | 1 |

These results are preliminary, based on only three prompts per run with one repetition. They are not sufficient to establish general performance improvements.

In these runs, NeuroRoute achieved a higher heuristic quality score but took longer on average. Latency can vary with model loading, caching, hardware, and other execution conditions.

## Evaluation and Limitations

Some evaluation metrics are heuristic estimates rather than independently validated measures:

- Complexity classification uses rule-based scoring.
- Confidence scores are heuristic and are not calibrated probabilities.
- Response quality uses keyword relevance, completeness, and text clarity; it does not establish factual correctness.
- Verification provides an additional review signal, not a guarantee of accuracy.
- Latency cost tiers represent elapsed-time categories, not actual monetary or energy costs.
- Historical learning recommends strategies based on recorded execution results; it is not a trained model-selection system.
- Model-call counters in the executor do not include every possible multimodal inference call.

The benchmark results should therefore be interpreted as early experimental measurements, not proof that NeuroRoute is faster or more accurate in general.

## Project Structure

```text
NeuroRoute/
├── app.py
├── config.py
├── requirements.txt
├── core/
│   ├── complexity.py
│   ├── router.py
│   ├── executor.py
│   ├── confidence.py
│   ├── escalation.py
│   ├── cost_tracker.py
│   ├── learning.py
│   └── modality.py
├── models/
│   ├── llm_manager.py
│   ├── embeddings.py
│   └── verifier.py
├── tools/
│   ├── calculator.py
│   ├── document_reader.py
│   ├── image_processor.py
│   └── audio_processor.py
├── rag/
│   ├── ingestion.py
│   └── retrieval.py
├── evaluation/
│   ├── baseline.py
│   ├── benchmark.py
│   ├── metrics.py
│   ├── quality.py
│   └── strategy_experiment.py
├── database/
│   └── db_manager.py
├── data/
├── tests/
│   ├── test_routing.py
│   ├── test_executor.py
│   └── test_quality.py
└── README.md
```

## Project Goal

NeuroRoute explores adaptive inference orchestration: selecting computational resources and execution strategies according to the requirements of each AI request.

The long-term goal is to reduce unnecessary computation while maintaining useful response quality, reliability, and transparency.
