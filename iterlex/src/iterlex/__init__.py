"""iterlex: vector-free iterative lexical retrieval (BM25 + evidence judge + query-time expansion)."""
from .data import Dataset, Passage, Query, load, load_jsonl
from .engine import EngineConfig, IterativeRetriever, Trace, bm25_trace, rerank_trace
from .expand import SELECTORS, DFBandSelector, EntitySelector, TfidfSelector, TitleSelector, UnionSelector
from .expand_plus import PLUS_SELECTORS, BridgeSelector, EntityBandSelector, LinkTfidfSelector
from .index import LexicalIndex
from .judges import (LexicalRelevanceJudge, LLMJudge, MixtureJudge, NoisyOracleJudge, OracleJudge,
                     anthropic_backend, claude_cli_backend)
from .metrics import fmt_table, per_query, summarize
from .sag2_like import Sag2Config, Sag2Retriever

__version__ = "0.1.0"
from . import runner
