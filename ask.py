#!/usr/bin/env python3
"""
ask.py - Ask the SemiKong agent your own troubleshooting question.

Usage:
    python ask.py "Operator sees particle defects after PECVD deposition"
    python ask.py
        (with no question -- it will prompt you to type one)

Requires:
    - The mock vLLM server running (start it once with: bash start_server.sh)
    - The corpus already ingested (run_demo.sh does this automatically;
      if ./chroma_db and ./bm25.pkl don't exist yet, run run_demo.sh first)

Note: this script ALWAYS uses the chroma_db/ and bm25.pkl that live in the
same folder as this file, regardless of any CHROMA_DIR / BM25_PATH /
FAKE_EMBEDDINGS environment variables that may already be set elsewhere
(e.g. by a pod bootstrap script) -- that's the most common cause of
"No reliable source in knowledge base" for every question.
"""
import os
import sys
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))

# Force (not setdefault) -- this tool always queries the local demo indices.
os.environ["FAKE_EMBEDDINGS"] = "1"
os.environ["CHROMA_DIR"] = os.path.join(HERE, "chroma_db")
os.environ["BM25_PATH"]  = os.path.join(HERE, "bm25.pkl")
os.environ.setdefault("VLLM_URL",   "http://localhost:8000/v1")
os.environ.setdefault("MODEL_PATH", "mock-semikong")

sys.path.insert(0, HERE)


def _check_index():
    """Make sure the local knowledge base exists and isn't empty.
    Returns the chunk count, or exits with a friendly message."""
    bm25_path = os.environ["BM25_PATH"]
    if not os.path.exists(bm25_path):
        print("\n  The knowledge base hasn't been built in this folder yet.")
        print(f"  Expected to find: {bm25_path}")
        print("  Fix: run this first ->  bash run_demo.sh\n")
        sys.exit(1)
    with open(bm25_path, "rb") as f:
        data = pickle.load(f)
    n = len(data.get("chunks", []))
    if n == 0:
        print("\n  The knowledge base is empty (0 documents).")
        print("  Fix: run this first ->  bash run_demo.sh\n")
        sys.exit(1)
    return n


from agent.orchestrator import troubleshoot  # noqa: E402


def main():
    n_chunks = _check_index()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Ask a fab troubleshooting question: ").strip()

    if not query:
        print("No question entered -- exiting.")
        return

    print("\n" + "=" * 70)
    print(f"  Question: {query}")
    print(f"  (knowledge base: {n_chunks} document section(s) loaded)")
    print("=" * 70)

    try:
        result = troubleshoot(query)
    except Exception as e:
        print(f"\n  Something went wrong: {e}")
        print("  Is the server running? Try: bash start_server.sh")
        return

    print()
    if result["abstained"]:
        print(f"  No confident answer.")
        print(f"  Reason: {result['abstain_reason']}")
        if result.get("suggested_action"):
            print(f"  Suggested action: {result['suggested_action']}")
    else:
        for c in result.get("claims", []):
            verdict = c.get("critic_verdict", "")
            tag = " (double-checked OK)" if verdict == "SUPPORTED" else ""
            print(f"  - {c['text']}{tag}")
        if result.get("suggested_action"):
            print(f"\n  Suggested action: {result['suggested_action']}")

    trace = result.get("trace", {})
    status = trace.get("retrieval_status", "?")
    n_ids  = len(trace.get("retrieved_ids", []))
    print(f"\n  [search status: {status} | documents checked: {n_ids}]")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
