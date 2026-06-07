"""
crawler.py
----------
Playwright-based async web crawler.
Discovers emails, names, roles from public company pages.
"""

import asyncio
import re
import time
import logging
from typing import Optional
from playwright.async_api import async_playwright, TimeoutError as PWTimeout
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# ── Regex patterns ──────────────────────────────────────────────────
EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
)
OBFUSCATED_RE = re.compile(
    r"([a-zA-Z0-9._%+\-]+)\s*[\[\(]?at[\]\)]?\s*([a-zA-Z0-9.\-]+)\s*[\[\(]?dot[\]\)]?\s*([a-zA-Z]{2,})",
    re.IGNORECASE
)

# Pages to crawl per domain
TARGET_PATHS = [
    "/", "/about", "/about-us", "/team", "/our-team",
    "/people", "/contact", "/contact-us", "/careers",
    "/press", "/media", "/leadership", "/company",
    "/marketing", "/hr", "/partnerships"
]

# Role keywords for sniffing page context
ROLE_KEYWORDS = {
    "hr":         ["hr ", "human resource", "talent", "recruiter", "recruiting",
                   "people ops", "people operations", "workforce"],
    "marketing":  ["marketing", "brand", "growth", "digital", "seo", "content",
                   "communications", "social media", "campaign"],
    "pr":         ["pr ", "public relation", "press", "media", "spokesperson",
                   "communications", "news"],
    "tech":       ["cto", "engineering", "developer", "software", "it ", "data",
                   "platform", "infrastructure", "devops"],
    "sales":      ["sales", "business development", "account executive", "revenue",
                   "partnerships", "bd "],
    "leadership": ["ceo", "coo", "cfo", "president", "vice president", "vp ",
                   "director", "head of", "chief"],
}


async def crawl_domain(domain: str, progress_cb=None, max_pages: int = 10) -> list[dict]:
    """
    Crawls a single domain and returns a list of raw contact dicts.
    progress_cb(message: str) is called to stream status to the UI.
    """
    if not domain.startswith("http"):
        base_url = f"https://{domain}"
    else:
        base_url = domain.rstrip("/")

    contacts = []
    seen_emails = set()
    pages_tried = 0

    def _log(msg):
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            ignore_https_errors=True,
        )
        page = await context.new_page()

        for path in TARGET_PATHS[:max_pages]:
            url = base_url + path
            try:
                _log(f"  → Crawling: {url}")
                await page.goto(url, timeout=15000, wait_until="domcontentloaded")
                await asyncio.sleep(1)
                html = await page.content()
                pages_tried += 1

                found = _extract_contacts(html, url, seen_emails)
                contacts.extend(found)
                for c in found:
                    seen_emails.add(c["email"])

            except PWTimeout:
                _log(f"  ⚠ Timeout: {url}")
            except Exception as e:
                _log(f"  ⚠ Error on {url}: {str(e)[:80]}")

        await browser.close()

    _log(f"  ✓ {domain}: {len(contacts)} contacts from {pages_tried} pages")
    return contacts


def _extract_contacts(html: str, source_url: str, seen_emails: set) -> list[dict]:
    """Parse HTML → list of {email, name, role, department, source_url, context_snippet}"""
    soup = BeautifulSoup(html, "html.parser")
    full_text = soup.get_text(separator=" ", strip=True)
    results = []

    # ── 1. Direct emails in href="mailto:..." ──
    for tag in soup.find_all("a", href=True):
        href = tag["href"]
        if href.startswith("mailto:"):
            email = href[7:].split("?")[0].strip().lower()
            if _valid_email(email) and email not in seen_emails:
                ctx = _surrounding_text(soup, email)
                name, role, dept = _infer_name_role(ctx, full_text)
                results.append(_build_contact(email, name, role, dept, source_url, ctx))
                seen_emails.add(email)

    # ── 2. Emails in plain text ──
    for email in EMAIL_RE.findall(full_text):
        email = email.lower().strip(".,;")
        if _valid_email(email) and email not in seen_emails:
            ctx = _surrounding_text(soup, email)
            name, role, dept = _infer_name_role(ctx, full_text)
            results.append(_build_contact(email, name, role, dept, source_url, ctx))
            seen_emails.add(email)

    # ── 3. Obfuscated emails ──
    for m in OBFUSCATED_RE.finditer(full_text):
        email = f"{m.group(1)}@{m.group(2)}.{m.group(3)}".lower()
        if _valid_email(email) and email not in seen_emails:
            ctx = full_text[max(0, m.start()-100):m.end()+100]
            name, role, dept = _infer_name_role(ctx, full_text)
            results.append(_build_contact(email, name, role, dept, source_url, ctx))
            seen_emails.add(email)

    return results


def _valid_email(email: str) -> bool:
    """Basic email validity check."""
    blocked_domains = {
        "example.com", "test.com", "email.com", "domain.com",
        "sentry.io", "w3.org", "schema.org", "placeholder.com"
    }
    if not email or "@" not in email:
        return False
    parts = email.split("@")
    if len(parts) != 2:
        return False
    local, domain = parts
    if len(local) < 2 or len(domain) < 4:
        return False
    if "." not in domain:
        return False
    if any(bad in email for bad in ["...", "@@", " "]):
        return False
    dom = domain.lower()
    if any(dom == b for b in blocked_domains):
        return False
    return True


def _surrounding_text(soup: BeautifulSoup, target: str, window: int = 200) -> str:
    """Get text surrounding a target string for context inference."""
    text = soup.get_text(separator=" ", strip=True)
    idx = text.lower().find(target.lower())
    if idx == -1:
        return ""
    return text[max(0, idx - window): idx + len(target) + window]


def _infer_name_role(context: str, full_text: str) -> tuple[str, str, str]:
    """Heuristically infer name, role title, and department from context."""
    ctx_lower = context.lower()
    full_lower = full_text.lower()

    # Detect department
    dept = "general"
    for d, keywords in ROLE_KEYWORDS.items():
        if any(kw in ctx_lower for kw in keywords):
            dept = d
            break

    # Simple role extraction: look for common title patterns near the email
    role_patterns = [
        r"(ceo|cto|coo|cfo|president|vp\s+\w+|vice\s+president\s+\w+)",
        r"(head\s+of\s+\w+)",
        r"(director\s+of\s+\w+)",
        r"(manager\s+of\s+\w+|[\w]+\s+manager)",
        r"(recruiter|hr\s+\w+|talent\s+\w+)",
        r"([\w]+\s+specialist|[\w]+\s+coordinator)",
    ]
    role = "Contact"
    for pattern in role_patterns:
        m = re.search(pattern, ctx_lower)
        if m:
            role = m.group(1).title()
            break

    # Try to find a name (capitalized words before/after email)
    name_m = re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})", context)
    name = name_m.group(1) if name_m else ""

    return name, role, dept


def _build_contact(email, name, role, dept, source_url, ctx) -> dict:
    return {
        "email":           email,
        "name":            name,
        "role":            role,
        "department":      dept,
        "source_url":      source_url,
        "context_snippet": ctx[:200].replace("\n", " ").strip(),
    }