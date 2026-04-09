"""
DIY 1: The Transcript Processor (Text to Chunks)
Objective: Process a long meeting transcript into searchable, contextual chunks.
Concepts: Text Loading, Recursive Character Splitting.

Steps:
1. Load the raw meeting transcript text file
2. Use RecursiveCharacterTextSplitter — 800-char chunks, 100-char overlap
3. Attach metadata to every chunk: {"source": "meeting_01", "type": "transcript"}
4. Export all chunks to processed_transcript.json
"""

import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── File paths ────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
INPUT_FILE = BASE_DIR / "data" / "meeting_01.txt"
OUTPUT_FILE = Path(__file__).parent / "processed_transcript.json"


# ── Step 1: Load raw transcript ───────────────────────────────────────────────
def load_transcript(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ── Step 2 + 3: Split and attach metadata ─────────────────────────────────────
def chunk_transcript(text: str) -> list[dict]:
    """
    RecursiveCharacterTextSplitter splits on ["\n\n", "\n", " ", ""]
    in that order — so it preserves paragraph breaks where possible
    before falling back to word or character boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # each chunk is at most 800 characters
        chunk_overlap=100,    # 100-char overlap keeps context across boundaries
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    raw_chunks = splitter.split_text(text)

    # Attach metadata to every chunk
    chunks = []
    for i, content in enumerate(raw_chunks):
        chunks.append({
            "chunk_id": i,
            "content": content,
            "metadata": {
                "source": "meeting_01",
                "type": "transcript",
            },
            "char_count": len(content),
        })

    return chunks


# ── Step 4: Export to JSON ────────────────────────────────────────────────────
def save_chunks(chunks: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading transcript...")
    text = load_transcript(INPUT_FILE)
    print(f"  ✓ Loaded {len(text):,} characters from {INPUT_FILE.name}")

    print("\nChunking...")
    chunks = chunk_transcript(text)
    print(f"  ✓ Created {len(chunks)} chunks (800 chars / 100 overlap)")

    print("\nSaving...")
    save_chunks(chunks, OUTPUT_FILE)
    print(f"  ✓ Saved to {OUTPUT_FILE}")

    print("\n--- Preview: First 3 Chunks ---")
    for chunk in chunks[:3]:
        print(f"\n[chunk_id={chunk['chunk_id']}] ({chunk['char_count']} chars) metadata={chunk['metadata']}")
        print(chunk["content"][:200], "...")
