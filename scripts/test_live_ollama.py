"""Explicit live smoke test through the API, with no cloud requests."""
import argparse
import json
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--query", default="How much does Fiber 100 Mbps cost?")
    args = p.parse_args()
    req = Request(args.url.rstrip("/") + "/v1/chat",
                  data=json.dumps({"query": args.query, "mode": "offline"}).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    print(json.dumps({k: result.get(k) for k in (
        "answer", "generation_mode", "provider", "model", "citations",
        "fallback_used", "provider_attempts", "latency_ms", "abstention_reason"
    )}, indent=2, ensure_ascii=False))
    if result.get("generation_mode") != "llm" or result.get("provider") != "ollama":
        print("Ollama generation not confirmed. Check attempts, guard and configuration.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
