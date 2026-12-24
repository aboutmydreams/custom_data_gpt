"""One-time Pro purchases through d1v Pay. The Pay API, not the browser redirect, decides what was paid."""
import os
import traceback
from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode

from saas.db import connect, limit
from saas.errors import HTTPError
from saas.http import UpstreamError, call
from saas.plans import PRO_PRICE


def live():
    return os.environ.get("BILLING_MODE") == "live"


def _token():
    return os.environ.get("PAY_API_TOKEN" if live() else "PAY_TEST_API_TOKEN")


def enabled():
    return bool(os.environ.get("BILLING_PRODUCT_ID") and os.environ.get("PAY_BASE_URL") and _token())


def _pay(path, **options):
    return call(os.environ["PAY_BASE_URL"].rstrip("/") + path, headers={"Authorization": f"Bearer {_token()}"}, **options)


def _matches(amount, currency, expected_amount, expected_currency):
    try:
        return Decimal(str(amount)) == Decimal(str(expected_amount)) and str(currency).lower() == expected_currency
    except InvalidOperation:
        return False


def checkout(user_id, origin):
    if not enabled():
        raise HTTPError(503, "付费功能还没有开通")
    with connect() as db:
        limit(db, f"checkout:{user_id}", 10, 3600)
        email = db.execute("SELECT email FROM users WHERE id=%s", (user_id,)).fetchone()[0]
        order = db.execute("INSERT INTO orders(user_id,amount,currency,days) VALUES(%s,%s,%s,%s) RETURNING id",
                           (user_id, PRO_PRICE["amount"], PRO_PRICE["currency"], PRO_PRICE["days"])).fetchone()[0]
    link = _pay("/create-payment-link", body={
        "productId": os.environ["BILLING_PRODUCT_ID"], "clientReferenceId": str(order), "customerEmail": email,
        "successUrl": origin + "/app?paid=1#plan", "cancelUrl": origin + "/app#plan"})
    price = link.get("price") or {}
    if not _matches(price.get("amount"), price.get("currency"), PRO_PRICE["amount"], PRO_PRICE["currency"]) or price.get("interval"):
        raise UpstreamError(f"Pay product price {price} differs from PRO_PRICE")
    if not str(link.get("url", "")).startswith("https://"):
        raise UpstreamError("Pay returned no checkout URL")
    return {"url": link["url"]}


def settle(user_id):
    """Grant any of this user's recent orders that Pay reports as paid. Safe to call repeatedly."""
    if not enabled():
        return
    with connect() as db:
        orders = db.execute("""SELECT id, amount, currency, days FROM orders WHERE user_id=%s AND paid_at IS NULL
                               AND created_at > now() - interval '3 days' ORDER BY created_at DESC LIMIT 5""",
                            (user_id,)).fetchall()
        if not orders:
            return
        try:
            limit(db, f"settle:{user_id}", 1, 2)
        except HTTPError:
            return
    for order, amount, currency, days in orders:
        try:
            found = _pay("/transactions?" + urlencode({"client_reference_id": str(order), "limit": 10}))
        except UpstreamError:
            traceback.print_exc()
            return
        for payment in found if isinstance(found, list) else []:
            if (payment.get("status") == "succeeded" and payment.get("clientReferenceId") == str(order)
                    and payment.get("productId") == os.environ["BILLING_PRODUCT_ID"]
                    and _matches(payment.get("amount"), payment.get("currency"), amount, currency)):
                _grant(order, user_id, str(payment["id"]), days)
                break


def _grant(order, user_id, transaction, days):
    with connect() as db, db.transaction():
        if db.execute("""UPDATE orders SET paid_at=now(), transaction_id=%s WHERE id=%s AND paid_at IS NULL
                         AND NOT EXISTS(SELECT 1 FROM orders WHERE transaction_id=%s) RETURNING 1""",
                      (transaction, order, transaction)).fetchone():
            db.execute("UPDATE users SET pro_until=greatest(now(), pro_until) + make_interval(days => %s) WHERE id=%s",
                       (days, user_id))
