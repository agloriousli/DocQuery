"""Tool-calling layer for external actions."""
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pathlib import Path
from typing import Optional

import arxiv
import bibtexparser
from bibtexparser.bparser import BibTexParser
from bibtexparser.bwriter import BibTexWriter

from config import BIBTEX_PATH


def email_summary(to_email: str, subject: str, summary: str, smtp_config: Optional[dict] = None) -> str:
    """Email a summary to the specified address."""
    if smtp_config is None:
        smtp_config = {}
    try:
        msg = MIMEMultipart()
        msg["From"] = smtp_config.get("user", "")
        msg["To"] = to_email
        msg["Subject"] = subject or "PDF Research Summary"
        msg.attach(MIMEText(summary, "plain"))

        with smtplib.SMTP(smtp_config.get("host", "localhost"), smtp_config.get("port", 587)) as server:
            if smtp_config.get("starttls", True):
                server.starttls()
            if smtp_config.get("user") and smtp_config.get("password"):
                server.login(smtp_config["user"], smtp_config["password"])
            server.send_message(msg)
        return f"Summary emailed successfully to {to_email}"
    except Exception as e:
        return f"Failed to send email: {e}"


def add_bibtex_citation(
    key: str,
    title: str,
    author: str,
    year: str,
    url: str = "",
    abstract: str = "",
    extra_fields: Optional[dict] = None,
) -> str:
    """Add a citation to the BibTeX file."""
    BIBTEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    parser = BibTexParser(common_strings=True)
    if BIBTEX_PATH.exists():
        with open(BIBTEX_PATH, encoding="utf-8") as f:
            db = bibtexparser.load(f, parser=parser)
    else:
        db = bibtexparser.bibdatabase.BibDatabase()

    entry = {
        "ENTRYTYPE": "article",
        "ID": key,
        "title": title,
        "author": author,
        "year": year,
        "url": url or "",
        "abstract": abstract or "",
    }
    if extra_fields:
        entry.update(extra_fields)

    db.entries.append(entry)
    writer = BibTexWriter()
    writer.indent = "  "
    with open(BIBTEX_PATH, "w", encoding="utf-8") as f:
        bibtexparser.dump(db, f, writer=writer)

    return f"Added citation '{key}' to {BIBTEX_PATH}"


def search_arxiv(query: str, max_results: int = 5) -> str:
    """Search arXiv for related papers."""
    try:
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        results = []
        for r in client.results(search):
            results.append(
                f"- {r.title}\n  Authors: {', '.join(a.name for a in r.authors)}\n  URL: {r.entry_id}\n  Abstract: {r.summary[:200]}..."
            )
        if not results:
            return "No papers found."
        return "\n\n".join(results)
    except Exception as e:
        return f"arXiv search failed: {e}"
