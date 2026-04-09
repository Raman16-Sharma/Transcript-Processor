import streamlit as st
import json
import altair as alt
import pandas as pd
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Page config ───────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
DEFAULT_FILE = BASE_DIR / "data" / "meeting_01.txt"
OUTPUT_FILE  = BASE_DIR / "module3_langchain" / "processed_transcript.json"

st.set_page_config(
    page_title="Transcript Processor",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1e2130;
        border: 1px solid #2e3250;
        border-radius: 10px;
        padding: 12px 16px;
    }

    /* Section cards */
    .panel-card {
        background: #1e2130;
        border: 1px solid #2e3250;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }

    /* Chunk card */
    .chunk-card {
        background: #161824;
        border-left: 3px solid #7c6af7;
        border-radius: 6px;
        padding: 14px 18px;
        margin: 8px 0;
        font-family: monospace;
        font-size: 13px;
        line-height: 1.6;
        color: #cdd6f4;
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Metadata badge */
    .meta-badge {
        display: inline-block;
        background: #2e3250;
        color: #89b4fa;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-family: monospace;
        margin: 2px;
    }

    /* Step badge */
    .step-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #2e3250;
        color: #cba6f7;
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
        margin: 4px 4px 4px 0;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1e2130 0%, #2e1e4f 100%);
        border: 1px solid #3d3060;
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 24px;
    }

    /* Hide default streamlit footer */
    footer { visibility: hidden; }

    /* Sidebar styling */
    [data-testid="stSidebar"] { background-color: #161824; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h2 style="margin:0; color:#cdd6f4;">🧩 Transcript Processor</h2>
    <p style="margin:6px 0 12px 0; color:#6c7086; font-size:14px;">
        Process a raw meeting transcript into searchable, contextual chunks
    </p>
    <span class="step-badge">① Load Text</span>
    <span class="step-badge">② Split into Chunks</span>
    <span class="step-badge">③ Attach Metadata</span>
    <span class="step-badge">④ Export JSON</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Input File")
    uploaded_file = st.file_uploader(
        "Upload .txt transcript",
        type=["txt"],
        help="Upload any plain-text file. Defaults to meeting_01.txt.",
    )

    st.divider()
    st.markdown("### ⚙️ Chunking Parameters")
    chunk_size    = st.slider("Chunk Size (chars)", 200, 2000, 800, step=50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 400, 100, step=10)

    if chunk_size != 800 or chunk_overlap != 100:
        st.warning("DIY 1 standard: 800 size / 100 overlap")

    st.divider()
    st.markdown("### 🏷️ Metadata")
    # Resolve file before sidebar metadata (needed for source default)
    if uploaded_file:
        default_source = Path(uploaded_file.name).stem
    else:
        default_source = DEFAULT_FILE.stem
    source_name = st.text_input("source", value=default_source)
    doc_type    = st.text_input("type",   value="transcript")

    st.divider()
    run = st.button("▶ Run Processor", use_container_width=True, type="primary")

# ── Resolve raw text ──────────────────────────────────────────────────────────
if uploaded_file:
    raw_text  = uploaded_file.read().decode("utf-8")
    file_name = uploaded_file.name
else:
    raw_text  = DEFAULT_FILE.read_text(encoding="utf-8")
    file_name = DEFAULT_FILE.name

# ── Columns ───────────────────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="medium")

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT — INPUT
# ═══════════════════════════════════════════════════════════════════════════════
with left:
    st.markdown("### 📄 Input — Raw Transcript")

    c1, c2, c3 = st.columns(3)
    c1.metric("File", file_name.replace(".txt", ""))
    c2.metric("Characters", f"{len(raw_text):,}")
    c3.metric("Lines", f"{len(raw_text.splitlines()):,}")

    if uploaded_file:
        st.success(f"Using uploaded file: **{file_name}**")
    else:
        st.info("Using default: **meeting_01.txt**")

    st.text_area("", raw_text, height=460, disabled=True, label_visibility="collapsed")

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT — OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════
with right:
    st.markdown("### 🔍 Output — Processed Chunks")

    if run:
        with st.spinner("Splitting transcript..."):
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", " ", ""],
            )
            raw_chunks = splitter.split_text(raw_text)

            chunks = [
                {
                    "chunk_id": i,
                    "content": c,
                    "metadata": {"source": source_name, "type": doc_type},
                    "char_count": len(c),
                }
                for i, c in enumerate(raw_chunks)
            ]

            OUTPUT_FILE.write_text(
                json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        # ── Metrics ───────────────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Chunks", len(chunks))
        m2.metric("Avg Size", f"{sum(c['char_count'] for c in chunks) // len(chunks)} ch")
        m3.metric("Chunk Size", chunk_size)
        m4.metric("Overlap", chunk_overlap)

        st.success(f"✓ {len(chunks)} chunks saved to `processed_transcript.json`")

        st.download_button(
            label="⬇ Download processed_transcript.json",
            data=json.dumps(chunks, indent=2, ensure_ascii=False),
            file_name="processed_transcript.json",
            mime="application/json",
            use_container_width=True,
        )

        # ── Chart: chunk size distribution ────────────────────────────────────
        st.markdown("#### Chunk Size Distribution")
        df = pd.DataFrame({"chunk_id": range(len(chunks)), "chars": [c["char_count"] for c in chunks]})
        chart = (
            alt.Chart(df)
            .mark_bar(color="#7c6af7", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("chunk_id:O", title="Chunk ID", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("chars:Q", title="Characters"),
                tooltip=["chunk_id", "chars"],
            )
            .properties(height=180)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=False, labelColor="#6c7086", titleColor="#6c7086")
            .configure_mark(opacity=0.9)
        )
        st.altair_chart(chart, use_container_width=True)

        # ── Chunk Explorer ────────────────────────────────────────────────────
        st.markdown("#### Chunk Explorer")
        selected = st.slider("", 0, len(chunks) - 1, 0, label_visibility="collapsed",
                             format="Chunk %d")
        chunk = chunks[selected]

        st.markdown(
            f'<span class="meta-badge">chunk_id: {chunk["chunk_id"]}</span>'
            f'<span class="meta-badge">{chunk["char_count"]} chars</span>'
            f'<span class="meta-badge">source: {chunk["metadata"]["source"]}</span>'
            f'<span class="meta-badge">type: {chunk["metadata"]["type"]}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="chunk-card">{chunk["content"]}</div>', unsafe_allow_html=True)

        # ── Full JSON ─────────────────────────────────────────────────────────
        with st.expander("View Full JSON Output", expanded=False):
            st.json(chunks)

    else:
        st.markdown("""
        <div style="background:#1e2130; border:1px dashed #2e3250; border-radius:12px;
                    padding:40px; text-align:center; color:#6c7086; margin-top:8px;">
            <div style="font-size:40px;">⚙️</div>
            <div style="margin-top:8px; font-size:15px;">
                Set parameters in the sidebar<br>and click <strong style="color:#cba6f7">▶ Run Processor</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if OUTPUT_FILE.exists():
            st.divider()
            existing = json.loads(OUTPUT_FILE.read_text())
            st.markdown(f"**Last saved output** — `{len(existing)}` chunks")
            st.download_button(
                "⬇ Download last output",
                data=OUTPUT_FILE.read_text(),
                file_name="processed_transcript.json",
                mime="application/json",
                use_container_width=True,
            )
            with st.expander("View JSON", expanded=False):
                st.json(existing)

# ── Stack info footer ─────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="display:flex; gap:10px; flex-wrap:wrap; justify-content:center; padding:8px 0;">
    <span class="meta-badge">🐍 Python 3.13</span>
    <span class="meta-badge">🎈 Streamlit</span>
    <span class="meta-badge">🦜 LangChain — RecursiveCharacterTextSplitter</span>
    <span class="meta-badge">📊 Altair</span>
    <span class="meta-badge">🐼 Pandas</span>
    <span class="meta-badge">📦 JSON</span>
</div>
""", unsafe_allow_html=True)
