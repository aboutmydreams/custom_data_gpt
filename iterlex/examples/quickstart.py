"""Quickstart: explainable multi-hop retrieval over a JSONL corpus, no LLM needed.

    python examples/quickstart.py
"""
import os

from iterlex.service import Pipeline, format_text

HERE = os.path.dirname(os.path.abspath(__file__))

# 1) a judge that knows nothing about your data: lexical coverage (free, weak)
pipe = Pipeline.from_jsonl(os.path.join(HERE, "en_demo", "corpus.jsonl"), lang="en",
                           judge="lexrel", selector="tfidf", config={"cands_per_round": 3})
print(format_text(pipe.search("Where was the director of Alpha Film born?", k=3)))

# 2) any callable can be the judge: (question, evidence, candidates, query) -> [P(necessary)]
def my_judge(question, evidence, candidates, query=None):
    # toy rule standing in for your reranker / LLM / business logic
    return [1.0 if ("Alpha Film" in c.content or "Zorblat Quenn is" in c.content) else 0.0
            for c in candidates]

pipe = Pipeline(pipe.index, judge=my_judge, config={"cands_per_round": 3})
res = pipe.search("Where was the director of Alpha Film born?")
print("\nEvidence chain:", [(e["doc_id"], e["round"]) for e in res["evidence"]])
for rd in res["trace"]["rounds"]:
    print(f"  round {rd['round']}: expansion terms {rd['expansion_terms']} from {rd['expanded_from']}")
