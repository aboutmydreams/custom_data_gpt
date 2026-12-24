"""Vercel entry point for the product in saas/. See docs/product.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saas.web import app as application  # noqa: E402

app = application
