"""Plan limits, price and metering. Change prices and quotas here."""
from saas.errors import HTTPError

PLANS = {
    "free": {"name": "免费版", "knowledge_bases": 1, "chars": 200_000, "questions": 50},
    "pro": {"name": "专业版", "knowledge_bases": 20, "chars": 5_000_000, "questions": 3000},
}
# One payment buys this many days of Pro; it never renews by itself. The d1v Pay product must have this price.
PRO_PRICE = {"amount": "9.90", "currency": "usd", "days": 30}
# Replacing documents re-embeds them, so monthly indexing is capped at a multiple of the storage quota.
REINDEX_FACTOR = 5


def plan_of(db, user_id):
    row = db.execute("SELECT coalesce(pro_until > now(), false) FROM users WHERE id=%s", (user_id,)).fetchone()
    return "pro" if row and row[0] else "free"


def reserve(db, user_id, column, amount, maximum, message):
    """Atomically add to this month's usage, or raise 402 without changing it."""
    assert column in ("questions", "indexed_chars")
    row = db.execute(f"""
        INSERT INTO usage(user_id,month,{column}) SELECT %(u)s, date_trunc('month', now())::date, %(n)s WHERE %(n)s <= %(m)s
        ON CONFLICT(user_id,month) DO UPDATE SET {column}=usage.{column}+excluded.{column}
        WHERE usage.{column}+excluded.{column} <= %(m)s RETURNING 1""", {"u": user_id, "n": amount, "m": maximum}).fetchone()
    if not row:
        raise HTTPError(402, message)


def refund(db, user_id, column, amount):
    assert column in ("questions", "indexed_chars")
    db.execute(f"""UPDATE usage SET {column}=greatest(0,{column}-%s)
                   WHERE user_id=%s AND month=date_trunc('month', now())::date""", (amount, user_id))


def overview(db, user_id):
    email, pro_until, linked = db.execute(
        "SELECT email, pro_until, d1v_sub IS NOT NULL FROM users WHERE id=%s", (user_id,)).fetchone()
    plan = plan_of(db, user_id)
    questions = db.execute("""SELECT questions FROM usage WHERE user_id=%s
                              AND month=date_trunc('month', now())::date""", (user_id,)).fetchone()
    bases, chars = db.execute("""SELECT count(DISTINCT k.id), coalesce(sum(d.chars),0)::bigint FROM knowledge_bases k
                                 LEFT JOIN documents d ON d.kb_id=k.id WHERE k.user_id=%s""", (user_id,)).fetchone()
    return {"email": email, "d1v": linked, "plan": plan, "limits": PLANS[plan],
            "pro_until": pro_until.isoformat() if plan == "pro" else None,
            "usage": {"questions": questions[0] if questions else 0, "knowledge_bases": bases, "chars": chars}}
