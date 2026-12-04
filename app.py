
import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core.complexity import estimate_complexity
from core.router import select_route
from core.executor import execute_route
from core.modality import detect_modality
from rag.ingestion import process_document
from database.db_manager import (
    get_execution_history,
    get_execution_count
)
from core.learning import analyze_strategy_performance


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuroRoute | AI Inference Control Center",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# ==================================================
# ==================================================
# CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
    /* Main application */
    .stApp {
        background-color: #f4f7fb;
        color: #172033;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }

    [data-testid="stSidebar"] * {
        color: #26354b;
    }

    /* Headings and text */
    h1, h2, h3, h4, h5 {
        color: #172b4d !important;
    }

    p, label, li,
    [data-testid="stMarkdownContainer"] {
        color: #334155;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e5eaf2;
        padding: 18px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b !important;
    }

    [data-testid="stMetricValue"] {
        color: #172b4d !important;
    }

    /* Welcome header */
    .hero {
        background: linear-gradient(120deg, #e8f4ff, #e8f8f5);
        border: 1px solid #d5e8f0;
        border-radius: 16px;
        padding: 26px;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: #17365d !important;
        margin-bottom: 5px;
    }

    .hero p {
        color: #40566f !important;
        margin-bottom: 0;
    }

    .section-label {
        color: #087e8b;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    /* Status cards */
    .status-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 10px;
        color: #26354b;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
        border: 1px solid #0d9488;
        color: #087e78;
        background-color: #ffffff;
    }

    div.stButton > button[kind="primary"] {
        background-color: #0d9488;
        color: #ffffff;
        border-color: #0d9488;
    }

    /* Input fields */
    .stTextInput input,
    .stTextArea textarea {
        background-color: #ffffff;
        color: #172033;
        border: 1px solid #cbd5e1;
        border-radius: 9px;
    }

    [data-baseweb="select"] > div {
        background-color: #ffffff;
        color: #172033;
        border-color: #cbd5e1;
    }

    /* Tables and separators */
    [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        background-color: #ffffff;
    }

    hr {
        border-color: #e2e8f0;
    }

    /* Links */
    a {
        color: #087e8b !important;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "document_context": None,
    "document_cache_key": None,
    "last_result": None,
    "last_route": None,
    "last_complexity": None,
    "last_user_input": None
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def save_uploaded_file(uploaded_file):
    upload_directory = Path("data/uploads")
    upload_directory.mkdir(parents=True, exist_ok=True)

    safe_name = Path(uploaded_file.name).name
    file_path = upload_directory / safe_name

    file_path.write_bytes(uploaded_file.getvalue())

    return str(file_path)


def load_document(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if (
        st.session_state.document_cache_key == file_hash
        and st.session_state.document_context is not None
    ):
        return st.session_state.document_context

    file_path = save_uploaded_file(uploaded_file)

    with st.spinner("Reading document and creating search index..."):
        document_result = process_document(file_path)

    if not document_result:
        raise ValueError("Document processing returned no result.")

    st.session_state.document_context = {
        "chunks": document_result["chunks"],
        "index": document_result["index"]
    }

    st.session_state.document_cache_key = file_hash

    return st.session_state.document_context


def show_execution_flow(route, result):
    """Display the actual routing and execution stages."""

    stages = [
        ("Input", True),
        ("Complexity", True),
        ("Routing", True),
        ("Execution", bool(result)),
        ("Verification", (
            bool(result.get("verification"))
            or not route.get("verification", False)
        )),
        ("Decision", bool(result.get("escalation")))
    ]

    columns = st.columns(len(stages))

    for column, (name, completed) in zip(columns, stages):
        with column:
            symbol = "✓" if completed else "○"
            st.markdown(
                f"""
                <div class="status-card" style="text-align:center;">
                    <div style="font-size:24px;">
                        {"🟢" if completed else "⚪"}
                    </div>
                    <strong>{symbol} {name}</strong>
                </div>
                """,
                unsafe_allow_html=True
            )


def show_execution_result(result, route, complexity_result):
    """Display the latest execution result and its metrics."""

    response = result.get("response", "No response was returned.")

    st.markdown("### 🤖 AI Response")
    st.markdown(response)

    st.divider()

    quality = result.get("quality") or {}
    confidence = result.get("confidence") or {}
    cost = result.get("cost_info") or {}
    escalation = result.get("escalation") or {}
    verification = result.get("verification") or {}

    complexity_score = complexity_result.get("score", "N/A")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Complexity",
            str(route.get("complexity", "N/A")).upper(),
            help=f"Estimator score: {complexity_score}"
        )

    with col2:
        st.metric(
            "Selected Model",
            result.get("selected_model", route.get("model", "N/A"))
        )

    with col3:
        st.metric(
            "Quality",
            quality.get("quality_score", "N/A"),
            help="Heuristic quality score, not factual accuracy."
        )

    with col4:
        st.metric(
            "Confidence",
            confidence.get("confidence_score", "N/A"),
            help="Heuristic score, not calibrated probability."
        )

    with col5:
        execution_time = cost.get("execution_time_seconds")

        st.metric(
            "Latency",
            f"{execution_time:.2f} s"
            if isinstance(execution_time, (int, float))
            else "N/A"
        )

    st.markdown("### Execution Pipeline")

    show_execution_flow(route, result)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("**Execution status**")
        st.write(result.get("execution_status", "unknown"))

    with col2:
        st.write("**Estimated cost tier**")
        st.write(cost.get("estimated_cost_level", "N/A"))

    with col3:
        st.write("**Escalation decision**")
        st.write(escalation.get("decision", "N/A"))

    with st.expander("Model selection and retry details"):
        st.write(
            "**Initial model:**",
            result.get("initial_model", route.get("model"))
        )
        st.write("**Final selected model:**", result.get("selected_model"))
        st.write("**Retry attempted:**", result.get("retry_attempted", False))
        st.write("**Retry improved result:**", result.get("retry_improved", False))
        st.write(
            "**Initial confidence:**",
            result.get("initial_confidence_score", "N/A")
        )

    with st.expander("Routing decisions"):
        st.json(route)

    if result.get("tool_results"):
        with st.expander("Tool execution results"):
            for item in result["tool_results"]:
                st.write(item)

    if result.get("retrieved_context"):
        with st.expander("Retrieved document context"):
            for index, item in enumerate(result["retrieved_context"]):
                similarity = item.get("similarity", 0)

                st.markdown(
                    f"**Retrieved passage {index + 1} — "
                    f"Similarity: {similarity:.3f}**"
                )
                st.write(item.get("text", ""))

    if verification:
        with st.expander("Verification details"):
            st.write(
                "**Verification status:**",
                verification.get("verification_status", "N/A")
            )
            st.write(verification.get("verification_result", ""))

    if escalation:
        with st.expander("Escalation explanation"):
            st.write(escalation.get("decision", "N/A"))
            st.caption(escalation.get("reason", ""))

    st.caption(
        "Quality and confidence are preliminary heuristic metrics. "
        "Estimated cost is a relative latency tier, not a monetary cost."
    )


def show_history_table(history, limit=100):
    if not history:
        st.info("No execution history available yet.")
        return

    df = pd.DataFrame(history)

    st.dataframe(
        df.head(limit),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# BENCHMARK REPORT HELPERS
# ==================================================

REPORT_DIRECTORY = (
    Path(__file__).resolve().parent
    / "evaluation"
    / "reports"
)


def load_benchmark_reports():
    """
    Load saved JSON benchmark reports.

    Only reads files. Does not execute models.
    """

    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    reports = []

    for report_file in sorted(
        REPORT_DIRECTORY.glob("*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True
    ):
        try:
            with report_file.open("r", encoding="utf-8") as file:
                report_data = json.load(file)

            if isinstance(report_data, dict):
                reports.append({
                    "filename": report_file.name,
                    "path": str(report_file),
                    "data": report_data
                })

        except (OSError, json.JSONDecodeError) as error:
            reports.append({
                "filename": report_file.name,
                "path": str(report_file),
                "error": str(error),
                "data": None
            })

    return reports


def get_report_metric(summary, pipeline_names, metric_names):
    """Find a metric across supported report field names."""

    for pipeline_name in pipeline_names:
        pipeline = summary.get(pipeline_name)

        if not isinstance(pipeline, dict):
            continue

        for metric_name in metric_names:
            value = pipeline.get(metric_name)

            if isinstance(value, (int, float)):
                return value

    return None


def show_benchmark_lab():
    """Display saved pipeline and strategy benchmark reports."""

    st.header("🧪 Benchmark Lab")

    st.write(
        "Compare saved benchmark results, inspect execution "
        "performance and evaluate NeuroRoute against a fixed pipeline."
    )

    st.info(
        "This page reads saved JSON reports. Opening it does not "
        "run any AI models or start a new benchmark."
    )

    reports = load_benchmark_reports()

    if not reports:
        st.warning(
            "No benchmark reports found yet. "
            "Run a benchmark using evaluation/benchmark.py "
            "to generate reports."
        )
        st.code(
            "evaluation/reports/",
            language="text"
        )
        return

    valid_reports = [
        report for report in reports
        if report.get("data") is not None
    ]

    invalid_reports = [
        report for report in reports
        if report.get("data") is None
    ]

    st.subheader("Saved Benchmark Reports")

    st.metric("Available reports", len(valid_reports))

    if not valid_reports:
        st.warning("No readable benchmark reports are available.")
        return

    report_names = [
        report["filename"] for report in valid_reports
    ]

    selected_name = st.selectbox(
        "Select a benchmark report",
        report_names,
        index=0
    )

    selected_report = next(
        report for report in valid_reports
        if report["filename"] == selected_name
    )

    report_data = selected_report["data"]

    st.caption(f"File: {selected_report['path']}")

    st.divider()

    st.subheader("Benchmark Overview")

    st.write(
        "**Benchmark type:**",
        report_data.get("benchmark_type", "Not specified")
    )

    st.write(
        "**Created at (UTC):**",
        report_data.get("created_at_utc", "Not recorded")
    )

    st.write(
        "**Repetitions:**",
        report_data.get("repetitions", "Not specified")
    )

    prompts = report_data.get("prompts", [])

    if isinstance(prompts, list):
        st.write("**Number of prompts:**", len(prompts))

    summary = report_data.get("summary", {})

    if not isinstance(summary, dict):
        summary = {}

    fixed_names = ["fixed_pipeline", "fixed", "baseline"]
    adaptive_names = ["neuroroute", "adaptive_pipeline", "adaptive"]

    quality_fields = [
        "average_quality",
        "avg_quality",
        "mean_quality"
    ]

    latency_fields = [
        "average_time",
        "average_latency",
        "average_execution_time",
        "avg_latency",
        "mean_latency"
    ]

    fixed_quality = get_report_metric(
        summary,
        fixed_names,
        quality_fields
    )

    adaptive_quality = get_report_metric(
        summary,
        adaptive_names,
        quality_fields
    )

    fixed_latency = get_report_metric(
        summary,
        fixed_names,
        latency_fields
    )

    adaptive_latency = get_report_metric(
        summary,
        adaptive_names,
        latency_fields
    )

    st.divider()

    st.subheader("Fixed Pipeline vs NeuroRoute")

    if any(
        value is not None
        for value in [
            fixed_quality,
            adaptive_quality,
            fixed_latency,
            adaptive_latency
        ]
    ):

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Fixed Quality",
                f"{fixed_quality:.2f}/100"
                if fixed_quality is not None else "N/A"
            )

        with col2:
            st.metric(
                "NeuroRoute Quality",
                f"{adaptive_quality:.2f}/100"
                if adaptive_quality is not None else "N/A"
            )

        with col3:
            st.metric(
                "Fixed Latency",
                f"{fixed_latency:.2f} s"
                if fixed_latency is not None else "N/A"
            )

        with col4:
            st.metric(
                "NeuroRoute Latency",
                f"{adaptive_latency:.2f} s"
                if adaptive_latency is not None else "N/A"
            )

        quality_values = []
        latency_values = []

        if fixed_quality is not None:
            quality_values.append({
                "Pipeline": "Fixed Pipeline",
                "Average Quality": fixed_quality
            })

        if adaptive_quality is not None:
            quality_values.append({
                "Pipeline": "NeuroRoute",
                "Average Quality": adaptive_quality
            })

        if quality_values:
            quality_df = pd.DataFrame(quality_values)

            fig = px.bar(
                quality_df,
                x="Pipeline",
                y="Average Quality",
                title="Average Heuristic Quality Comparison",
                text_auto=".2f"
            )

            fig.update_layout(
                yaxis_range=[0, 100],
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        if fixed_latency is not None:
            latency_values.append({
                "Pipeline": "Fixed Pipeline",
                "Average Latency": fixed_latency
            })

        if adaptive_latency is not None:
            latency_values.append({
                "Pipeline": "NeuroRoute",
                "Average Latency": adaptive_latency
            })

        if latency_values:
            latency_df = pd.DataFrame(latency_values)

            fig = px.bar(
                latency_df,
                x="Pipeline",
                y="Average Latency",
                title="Average Execution Latency Comparison",
                text_auto=".2f"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(fig, use_container_width=True)

        if (
            fixed_latency is not None
            and adaptive_latency is not None
            and fixed_latency > 0
        ):
            percentage_change = (
                (adaptive_latency - fixed_latency)
                / fixed_latency
            ) * 100

            st.write("**NeuroRoute latency change:**")

            if percentage_change > 0:
                st.warning(
                    f"NeuroRoute was {percentage_change:.1f}% slower "
                    "than the fixed pipeline in this benchmark."
                )
            elif percentage_change < 0:
                st.success(
                    f"NeuroRoute was {abs(percentage_change):.1f}% "
                    "faster than the fixed pipeline in this benchmark."
                )
            else:
                st.info("Both pipelines had equal average latency.")

    else:
        st.warning(
            "The selected report does not contain recognized "
            "pipeline comparison metrics. Inspect the full report below."
        )

    st.divider()

    st.subheader("Benchmark Details")

    results = report_data.get("results")

    if results is not None:
        st.json(results)
    else:
        st.info("No detailed results field was found in this report.")

    with st.expander("View complete JSON report"):
        st.json(report_data)

    if invalid_reports:
        with st.expander("Reports that could not be read"):
            for report in invalid_reports:
                st.write(report["filename"])
                st.error(report.get("error", "Unknown file error"))

    st.caption(
        "Benchmark metrics depend on the saved evaluation data. "
        "Small sample sizes and heuristic quality scores do not "
        "establish general performance or factual accuracy."
    )


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div class="section-label">AI INFERENCE CONTROL CENTER</div>
    <h1>🧠 NeuroRoute</h1>
    <p>
        Self-Optimizing AI Inference Architecture
        <br>
        Intelligent routing • Adaptive execution •
        Retrieval • Verification • Performance analytics
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("🧠 NeuroRoute")
st.sidebar.caption("Inference Control Center")

page = st.sidebar.radio(
    "Navigation",
    [
        "AI Workspace",
        "Routing Inspector",
        "Performance Dashboard",
        "Benchmark Lab",
        "Learning & History"
    ]
)

st.sidebar.divider()

try:
    total_executions = get_execution_count()
    st.sidebar.metric("Total Executions", total_executions)
except Exception:
    st.sidebar.metric("Total Executions", "Unavailable")

st.sidebar.markdown("---")
st.sidebar.caption("Local AI execution")
st.sidebar.caption("Ollama model runtime")
st.sidebar.caption("Qwen 2.5 • Moondream • MLX Whisper")

st.sidebar.divider()

st.sidebar.caption("NeuroRoute Project")
st.sidebar.caption("Adaptive AI inference research")


# ==================================================
# PAGE 1: AI WORKSPACE
# ==================================================

if page == "AI Workspace":

    st.header("💬 AI Workspace")

    st.write(
        "Submit a request or upload a document, image, or audio file. "
        "NeuroRoute will estimate complexity and select an execution route."
    )

    uploaded_file = st.file_uploader(
        "Upload a file (optional)",
        type=[
            "pdf", "txt",
            "png", "jpg", "jpeg", "webp", "bmp",
            "wav", "mp3", "m4a", "flac", "ogg"
        ]
    )

    if uploaded_file:
        st.success(f"Selected file: {uploaded_file.name}")

    user_input = st.text_area(
        "Your request",
        placeholder=(
            "Example: Explain artificial intelligence in simple terms."
        ),
        height=130
    )

    run_button = st.button(
        "🚀 Execute with NeuroRoute",
        type="primary",
        use_container_width=True
    )

    if run_button:

        if not user_input.strip():
            st.warning("Please enter a request.")

        else:
            try:
                document_context = None
                file_path = None
                modality = "text"

                if uploaded_file:
                    file_path = save_uploaded_file(uploaded_file)
                    extension = Path(uploaded_file.name).suffix.lower()

                    if extension in [".pdf", ".txt"]:
                        document_context = load_document(uploaded_file)
                        modality = "text"

                    else:
                        modality_result = detect_modality(
                            user_input=user_input,
                            file_path=file_path
                        )

                        modality = modality_result["modality"]

                with st.spinner("Estimating request complexity..."):
                    complexity_result = estimate_complexity(user_input)

                route = select_route(
                    complexity_result,
                    modality=modality,
                    user_input=user_input
                )

                if document_context:
                    route["retrieval"] = True

                st.session_state.last_route = route
                st.session_state.last_complexity = complexity_result
                st.session_state.last_user_input = user_input

                with st.spinner(
                    "Executing selected model, tools and verification..."
                ):
                    result = execute_route(
                        user_input=user_input,
                        route=route,
                        document_context=document_context,
                        file_path=(
                            file_path
                            if modality in ["image", "audio"]
                            else None
                        )
                    )

                st.session_state.last_result = result

                st.success("NeuroRoute execution finished.")

            except Exception as error:
                st.error(f"Execution failed: {error}")

    if (
        st.session_state.last_result
        and st.session_state.last_route
        and st.session_state.last_complexity
    ):
        show_execution_result(
            st.session_state.last_result,
            st.session_state.last_route,
            st.session_state.last_complexity
        )


# ==================================================
# PAGE 2: ROUTING INSPECTOR
# ==================================================

elif page == "Routing Inspector":

    st.header("🔀 Routing Inspector")

    st.write(
        "Inspect how NeuroRoute selected its computational pathway."
    )

    route = st.session_state.last_route
    complexity = st.session_state.last_complexity
    result = st.session_state.last_result

    if not route:
        st.info(
            "Run a request in AI Workspace to inspect its routing decisions."
        )

    else:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Complexity",
                str(route.get("complexity", "N/A")).upper()
            )

        with col2:
            st.metric("Model", route.get("model", "N/A"))

        with col3:
            st.metric(
                "Strategy",
                str(route.get("strategy", "N/A")).upper()
            )

        with col4:
            st.metric(
                "Budget",
                str(route.get("budget", "N/A")).upper()
            )

        if complexity:
            st.subheader("Complexity Estimation")
            st.write(
                "**Complexity score:**",
                complexity.get("score", "N/A")
            )

            for reason in complexity.get("reasons", []):
                st.write("•", reason)

        st.divider()

        st.subheader("Dynamic Routing Decisions")

        routing_data = {
            "Decision": [
                "Selected model",
                "Selected strategy",
                "Default strategy",
                "Learning recommendation",
                "Input modality",
                "Retrieval enabled",
                "Verification enabled",
                "Computational budget",
                "Selected tools"
            ],
            "Result": [
                route.get("model"),
                route.get("strategy"),
                route.get("default_strategy"),
                route.get("recommended_strategy") or "None",
                route.get("modality"),
                str(route.get("retrieval")),
                str(route.get("verification")),
                route.get("budget"),
                ", ".join(route.get("tools", [])) or "None"
            ]
        }

        st.dataframe(
            pd.DataFrame(routing_data),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Routing Explanation")
        st.info(route.get("description", "No explanation available."))

        st.write(
            "**Learning explanation:**",
            route.get("learning_reason", "Default routing selected.")
        )

        st.subheader("Execution Architecture")

        if result:
            show_execution_flow(route, result)
        else:
            st.info("Execution information is not available.")

        if result:
            with st.expander("Complete execution result"):
                st.json({
                    "initial_model": result.get("initial_model"),
                    "selected_model": result.get("selected_model"),
                    "retry_attempted": result.get("retry_attempted"),
                    "retry_improved": result.get("retry_improved"),
                    "execution_status": result.get("execution_status"),
                    "escalation": result.get("escalation")
                })


# ==================================================
# PAGE 3: PERFORMANCE DASHBOARD
# ==================================================

elif page == "Performance Dashboard":

    st.header("📊 Performance Dashboard")

    st.write(
        "Analyze execution latency, heuristic quality, confidence "
        "and routing strategy performance."
    )

    try:
        history = get_execution_history(limit=1000)

    except Exception as error:
        history = []
        st.error(f"Could not retrieve execution history: {error}")

    if not history:
        st.info("Run some requests to populate performance analytics.")

    else:
        df = pd.DataFrame(history)

        total = len(df)

        average_time = (
            df["execution_time"].dropna().mean()
            if "execution_time" in df.columns else 0
        )

        average_quality = (
            df["quality_score"].dropna().mean()
            if "quality_score" in df.columns else 0
        )

        average_confidence = (
            df["confidence_score"].dropna().mean()
            if "confidence_score" in df.columns else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Recorded Executions", total)

        with col2:
            st.metric("Average Latency", f"{average_time:.2f} s")

        with col3:
            st.metric("Average Quality", f"{average_quality:.1f}/100")

        with col4:
            st.metric(
                "Average Confidence",
                f"{average_confidence:.1f}/100"
            )

        st.divider()

        if "strategy" in df.columns and "quality_score" in df.columns:

            st.subheader("Quality by Strategy")

            valid_quality = df.dropna(
                subset=["strategy", "quality_score"]
            )

            if not valid_quality.empty:
                strategy_quality = (
                    valid_quality.groupby("strategy")["quality_score"]
                    .mean()
                    .reset_index()
                )

                fig = px.bar(
                    strategy_quality,
                    x="strategy",
                    y="quality_score",
                    title="Average Heuristic Quality by Strategy",
                    labels={
                        "strategy": "Strategy",
                        "quality_score": "Average quality"
                    },
                    text_auto=".1f"
                )

                fig.update_layout(
                    yaxis_range=[0, 100],
                    template="plotly_dark"
                )

                st.plotly_chart(fig, use_container_width=True)

        if "strategy" in df.columns and "execution_time" in df.columns:

            st.subheader("Latency by Strategy")

            valid_time = df.dropna(
                subset=["strategy", "execution_time"]
            )

            if not valid_time.empty:
                strategy_time = (
                    valid_time.groupby("strategy")["execution_time"]
                    .mean()
                    .reset_index()
                )

                fig = px.bar(
                    strategy_time,
                    x="strategy",
                    y="execution_time",
                    title="Average Execution Latency",
                    labels={
                        "strategy": "Strategy",
                        "execution_time": "Seconds"
                    },
                    text_auto=".2f"
                )

                fig.update_layout(template="plotly_dark")

                st.plotly_chart(fig, use_container_width=True)

        if "complexity" in df.columns:

            st.subheader("Request Complexity Distribution")

            complexity_counts = (
                df["complexity"]
                .value_counts()
                .rename_axis("complexity")
                .reset_index(name="count")
            )

            fig = px.pie(
                complexity_counts,
                names="complexity",
                values="count",
                title="Complexity Distribution"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Execution Records")

        display_columns = [
            column for column in [
                "id",
                "complexity",
                "strategy",
                "modality",
                "execution_time",
                "quality_score",
                "confidence_score",
                "verification_status",
                "created_at"
            ]
            if column in df.columns
        ]

        st.dataframe(
            df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Latency is measured execution time. Quality and confidence "
            "are heuristic estimates, not verified factual accuracy."
        )


# ==================================================
# PAGE 4: BENCHMARK LAB
# ==================================================

elif page == "Benchmark Lab":

    show_benchmark_lab()


# ==================================================
# PAGE 5: LEARNING AND HISTORY
# ==================================================

elif page == "Learning & History":

    st.header("🧠 Adaptive Learning & Execution History")

    st.write(
        "Review historical strategy performance and the "
        "recommendations generated from previous executions."
    )

    try:
        analysis = analyze_strategy_performance()
        strategies = analysis.get("strategies", {})

        if not strategies:
            st.info("Not enough execution history for analysis.")

        else:
            for complexity, performance in strategies.items():

                st.subheader(
                    f"{complexity.capitalize()} Complexity"
                )

                rows = []

                for strategy, stats in performance.items():
                    rows.append({
                        "Strategy": strategy,
                        "Executions": stats.get("execution_count", 0),
                        "Average Quality": stats.get("average_quality"),
                        "Average Time (seconds)": stats.get("average_time")
                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True
                )

        st.caption(
            "The current learning module requires at least five "
            "executions per strategy before recommending a strategy. "
            "It learns strategy preferences, not new model weights."
        )

    except Exception as error:
        st.error(f"Learning analysis failed: {error}")

    st.divider()

    st.subheader("Recent Execution History")

    try:
        history = get_execution_history(limit=50)
        show_history_table(history, limit=50)

    except Exception as error:
        st.error(f"History retrieval failed: {error}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "NeuroRoute | Self-Optimizing AI Inference Architecture | "
    "Local AI execution and adaptive routing"
)
