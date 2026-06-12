#!/usr/bin/env python3
"""
ask.py — Ask the SemiKong agent your own troubleshooting question.

Usage:
    python ask.py "Operator sees particle defects after PECVD deposition"
    python ask.py
        (with no question — it will prompt you to type one)

Requires:
    - The mock vLLM server running (start it once with: bash start_server.sh)
    - The corpus already ingested (run_demo.sh does this automatically;
      if ./chroma_db and ./bm25.pkl don't exist yet, run run_demo.sh first)
"""
import os
import sys

# Same defaults run_demo.sh uses — set BEFORE importing the agent package.
os.environ.setdefault("FAKE_EMBEDDINGS", "1")
os.environ.setdefault("CHROMA_DIR", "./chroma_db")
os.environ.setdefault("BM25_PATH", "./bm25.pkl")
os.environ.setdefault("VLLM_URL", "http://localhost:8000/v1")
os.environ.setdefault("MODEL_PATH", "mock-semikong")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.orchestrator import troubleshoot  # noqa: E402


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Ask a fab troubleshooting question: ").strip()

    if not query:
        print("No question entered — exiting.")
        return

    print("\n" + "=" * 70)
    print(f"  Question: {query}")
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
