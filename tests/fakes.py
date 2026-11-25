"""Test doubles. FakeLLM lets tests script exactly what the 'model' returns and inspect the prompts it received."""
from __future__ import annotations

import json
import textwrap
from typing import Callable

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.handler: Callable[[str, str], str] | None = None

    async def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.handler:
            return self.handler(system, user)
        return json.dumps({"answer": "Fake answer.", "support": "explicit", "used_sources": [1]})

    def reply(self, answer: str = "Fake answer.", support: str = "explicit", used: list[int] | None = None) -> None:
        payload = json.dumps({"answer": answer, "support": support, "used_sources": [1] if used is None else used})
        self.handler = lambda s, u: payload

    def raw(self, text: str) -> None:
        self.handler = lambda s, u: text


def make_pdf(pages: list[str]) -> bytes:
    """Generate a small text PDF (one string per page). Empty strings give pages without any text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for text in pages:
        c.setFont("Helvetica", 11)
        y = 740
        for line in textwrap.wrap(text, 90):
            c.drawString(60, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


REPORT_PAGES = [
    "Annual Report 2025. Company revenue increased by 18% in 2025 compared to 2024, driven by strong subscription growth "
    "across all regions. Operating margin remained stable throughout the fiscal year.",
    "Employee headcount grew to 420 people during the year. The engineering team opened a new office in Lisbon to support "
    "European customers and hiring.",
    "Risk factors include supply chain delays and currency fluctuations. The board approved a share buyback programme "
    "after reviewing the capital allocation policy.",
]
