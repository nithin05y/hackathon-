#!/usr/bin/env python3
"""
diagnose.py — Run this if ask.py says "No reliable source in knowledge
base" for a question that SHOULD be in the demo (CMP, SECS/GEM, cleanroom).

It prints exactly what the agent sees: paths, how many documents are
loaded, and the real distance numbers for a test query — so we can tell
whether the knowledge base is empty, in the wrong place, or just needs a
threshold adjustment.

Usage:
    python diagnose.py
"""
import os
import sys
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))

print("=" * 70)
print("  SemiKong demo diagnostics")
print("=" * 70)

# ── 1. What does the environment look like BEFORE we touch anything? ─────────
print("\n[1] Environment variables BEFORE this script changes anything:")
for var in ("FAKE_EMBEDDINGS", "CHROMA_DIR", "BM25_PATH", "VLLM_URL",
            "MODEL_PATH", "DISTANCE_THRESHOLD"):
    val = os.environ.get(var)
    print(f"    {var:20s} = {val!r}" if val is not None
          else f"    {var:20s} = (not set)")

# ── 2. Force the local paths, same as ask.py does ────────────────────────────
os.environ["FAKE_EMBEDDINGS"] = "1"
os.environ["CHROMA_DIR"] = os.path.join(HERE, "chroma_db")
os.environ["BM25_PATH"]  = os.path.join(HERE, "bm25.pkl")
os.environ.setdefault("VLLM_URL",   "http://localhost:8000/v1")
os.environ.setdefault("MODEL_PATH", "mock-semikong")
sys.path.insert(0, HERE)

print("\n[2] Paths this script will actually use:")
print(f"    CHROMA_DIR = {os.environ['CHROMA_DIR']}")
print(f"    BM25_PATH  = {os.environ['BM25_PATH']}")
print(f"    (exists? CHROMA_DIR: {os.path.isdir(os.environ['CHROMA_DIR'])}"
      f"   BM25_PATH: {os.path.isfile(os.environ['BM25_PATH'])})")

# ── 3. BM25 index ─────────────────────────────────────────────────────────────
print("\n[3] BM25 index:")
if os.path.isfile(os.environ["BM25_PATH"]):
    with open(os.environ["BM25_PATH"], "rb") as f:
        bm25_data = pickle.load(f)
    chunks = bm25_data.get("chunks", [])
    print(f"    {len(chunks)} chunk(s) found")
    for c in chunks[:3]:
        print(f"      - {c['id']}  ({c.get('doc_type','?')})  "
              f"{c['text'][:60]!r}...")
    if len(chunks) > 3:
        print(f"      ... and {len(chunks)-3} more")
else:
    print("    FILE NOT FOUND -- run: bash run_demo.sh")
    sys.exit(1)

# ── 4. ChromaDB collection ────────────────────────────────────────────────────
print("\n[4] ChromaDB collection:")
import agent.retrieval as ret
ret._reset()
try:
    ret._load()
    raw_count = ret._chroma._collection.count()
    print(f"    Collection '{ret.COLLECTION_NAME}' has {raw_count} item(s)")
except Exception as e:
    print(f"    ERROR loading ChromaDB: {e}")
    sys.exit(1)

print(f"\n    DISTANCE_THRESHOLD in use: {ret.DISTANCE_THRESHOLD}")

# ── 5. Real distances for a known in-domain query ────────────────────────────
test_query = "Operator reports dishing on tungsten plugs after CMP polishing"
print(f"\n[5] Top-5 raw distances for test query:")
print(f"    {test_query!r}")
try:
    results = ret._chroma.similarity_search_with_score(test_query, k=5)
    if not results:
        print("    ChromaDB returned ZERO results -- the collection is empty"
              " or unreadable from this process.")
    else:
        for doc, dist in results:
            below = "OK (below threshold)" if dist <= ret.DISTANCE_THRESHOLD \
                    else "ABOVE threshold -- would abstain"
            cid = doc.metadata.get("id") or doc.metadata.get("chunk_id")
            print(f"      dist={dist:.4f}  id={cid:<24s}  {below}")
except Exception as e:
    print(f"    ERROR running similarity search: {e}")

print("\n" + "=" * 70)
print("  If [4] shows 0 items, or [5] shows ZERO results / all distances")
print("  ABOVE threshold, copy this entire output and send it back for a fix.")
print("=" * 70)
