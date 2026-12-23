"""Runnable opt-in entry point. See docs/knowledge-base.md. No network by default."""
import argparse
import os

from knowledge_base import KnowledgeBase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="local SQLite index file")
    parser.add_argument("--embedding-model", help="opt in to provider embeddings")
    parser.add_argument("--api-base", help="OpenAI-compatible .../v1 endpoint")
    parser.add_argument("--chat-model", help="generate answers instead of printing raw evidence")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("init").add_argument("directory", help="UTF-8 .txt and .md directory")
    query = sub.add_parser("ask")
    query.add_argument("question")
    query.add_argument("--fast", action="store_true", help="skip the query embedding")
    query.add_argument("--stream", action="store_true", help="stream the configured chat model")
    args = parser.parse_args()
    provider, cfg = None, {}
    if args.chat_model or args.embedding_model:
        if not args.api_base:
            parser.error("explicit --api-base required when enabling a model")
        from knowledge_provider import OpenAIKnowledgeProvider
        provider = OpenAIKnowledgeProvider(api_base=args.api_base,
                                           api_key=os.environ.get("KNOWLEDGE_API_KEY"),
                                           embedding_model=args.embedding_model, chat_model=args.chat_model)
        if args.embedding_model:
            cfg = dict(embed=provider.embed, embedding_id=args.api_base.rstrip("/") + "|" + args.embedding_model)
    with KnowledgeBase(args.db, **cfg) as kb:
        if args.action == "init":
            print(kb.index_files(args.directory))
            return
        opts = dict(mode="fast" if args.fast else "auto")
        if args.stream:
            if not args.chat_model:
                parser.error("--stream requires --chat-model")
            for kind, value in kb.stream(args.question, provider.stream, **opts):
                if kind == "sources":
                    sources = value
                else:
                    print(value, end="", flush=True)
            print()
        else:
            answer = kb.ask(args.question, generate=provider.complete if args.chat_model else None, **opts)
            print(answer.text)
            sources = answer.sources
        for label, hit in enumerate(sources, 1):
            print(f"[{label}] {hit.source} ({hit.start}:{hit.end})")


if __name__ == "__main__":
    main()
