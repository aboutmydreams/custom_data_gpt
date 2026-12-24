"""Postgres schema and connections."""
import os
import threading

import psycopg

from saas.errors import HTTPError

VERSION = 1
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS app_schema(version int NOT NULL);
CREATE TABLE IF NOT EXISTS users(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email text NOT NULL UNIQUE,
    d1v_sub text UNIQUE,
    pro_until timestamptz,
    created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS login_codes(
    email text PRIMARY KEY, salt text NOT NULL, hash text NOT NULL,
    attempts int NOT NULL DEFAULT 0, expires_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS oauth_states(
    hash text PRIMARY KEY, verifier text NOT NULL, expires_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
    hash text PRIMARY KEY, user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    expires_at timestamptz NOT NULL);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS api_keys(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    name text NOT NULL, hint text NOT NULL, hash text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now(), last_used_at timestamptz);
CREATE INDEX IF NOT EXISTS api_keys_user ON api_keys(user_id);
CREATE TABLE IF NOT EXISTS rate_limits(
    key text PRIMARY KEY, count int NOT NULL, expires_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS usage(
    user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE, month date NOT NULL,
    questions int NOT NULL DEFAULT 0, indexed_chars bigint NOT NULL DEFAULT 0,
    PRIMARY KEY(user_id, month));
CREATE TABLE IF NOT EXISTS orders(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid REFERENCES users ON DELETE SET NULL,
    amount numeric NOT NULL, currency text NOT NULL, days int NOT NULL,
    transaction_id text UNIQUE, created_at timestamptz NOT NULL DEFAULT now(), paid_at timestamptz);
CREATE INDEX IF NOT EXISTS orders_user ON orders(user_id);
CREATE TABLE IF NOT EXISTS knowledge_bases(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    name text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), UNIQUE(user_id, name));
CREATE TABLE IF NOT EXISTS documents(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kb_id uuid NOT NULL REFERENCES knowledge_bases ON DELETE CASCADE,
    name text NOT NULL, digest text NOT NULL, chars int NOT NULL, content text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(), UNIQUE(kb_id, name));
CREATE TABLE IF NOT EXISTS chunks(
    id bigserial PRIMARY KEY,
    kb_id uuid NOT NULL REFERENCES knowledge_bases ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
    start int NOT NULL, text text NOT NULL, terms tsvector NOT NULL, term_count int NOT NULL,
    model text, vec vector);
CREATE TABLE IF NOT EXISTS messages(
    id bigserial PRIMARY KEY,
    kb_id uuid NOT NULL REFERENCES knowledge_bases ON DELETE CASCADE,
    question text NOT NULL, answer text NOT NULL, sources jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS messages_kb ON messages(kb_id, id);
CREATE INDEX IF NOT EXISTS chunks_kb ON chunks(kb_id);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS chunks_terms ON chunks USING gin(terms);
"""

_ready = False
_lock = threading.Lock()


def _migrate(db):
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(7203114)")
        db.execute(SCHEMA)
        db.execute("DELETE FROM app_schema")
        db.execute("INSERT INTO app_schema VALUES(%s)", (VERSION,))


def connect():
    """One short-lived autocommit connection per request. Never hold it during a model call."""
    global _ready
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise HTTPError(503, "服务还没有配置数据库")
    # Prepared statements do not survive a transaction-mode pooler.
    db = psycopg.connect(url, autocommit=True, connect_timeout=10, prepare_threshold=None)
    try:
        if not _ready:
            with _lock:
                if not _ready:
                    current = db.execute("SELECT to_regclass('app_schema')").fetchone()[0]
                    row = current and db.execute("SELECT version FROM app_schema").fetchone()
                    if not row or row[0] < VERSION:
                        _migrate(db)
                    _ready = True
    except BaseException:
        db.close()
        raise
    return db


def limit(db, key, maximum, seconds, message="操作太频繁，请稍后再试"):
    """Fixed-window rate limit, counted atomically."""
    count = db.execute("""
        INSERT INTO rate_limits VALUES(%(k)s, 1, now() + make_interval(secs => %(s)s))
        ON CONFLICT(key) DO UPDATE SET
            count = CASE WHEN rate_limits.expires_at <= now() THEN 1 ELSE rate_limits.count + 1 END,
            expires_at = CASE WHEN rate_limits.expires_at <= now() THEN excluded.expires_at ELSE rate_limits.expires_at END
        RETURNING count""", {"k": key, "s": seconds}).fetchone()[0]
    if count > maximum:
        raise HTTPError(429, message)


def prune(db):
    for table in ("rate_limits", "login_codes", "oauth_states", "sessions"):
        db.execute(f"DELETE FROM {table} WHERE expires_at < now()")
