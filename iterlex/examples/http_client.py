"""Call a running `iterlex serve` from any RAG stack (stdlib only).

    iterlex index --corpus examples/en_demo/corpus.jsonl --out /tmp/idx
    iterlex serve --index /tmp/idx --port 8080 --judge lexrel &
    python examples/http_client.py "Where was the director of Alpha Film born?"
"""
import json
import sys
import urllib.request

q = sys.argv[1] if len(sys.argv) > 1 else "Where was the director of Alpha Film born?"
req = urllib.request.Request("http://127.0.0.1:8080/search", data=json.dumps({"question": q, "k": 5}).encode(),
                             headers={"Content-Type": "application/json"})
res = json.load(urllib.request.urlopen(req, timeout=300))
# Feed res["evidence"] (judge-accepted chain) -- or res["ranking"] (chain + BM25 back-fill) -- to your generator.
context = "\n\n".join(f"[{e['doc_id']}] {e['title']}\n{e['text']}" for e in (res["evidence"] or res["ranking"]))
print(context)
print("\ntrace:", json.dumps(res["trace"]["rounds"], ensure_ascii=False)[:800])
