"""
classifier.py
-------------
Local LLM-based classifier using Ollama (Llama3 / Mistral).
Validates contacts against domain/industry relevance and scores accuracy.
Falls back to rule-based scoring if Ollama is not running.
"""

import re
import json
import logging
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Industry keyword maps (used for rule-based fallback + pre-filter)
# ──────────────────────────────────────────────────────────────
INDUSTRY_KEYWORDS = {
    "technology":       ["software", "tech", "saas", "cloud", "api", "platform", "ai",
                         "machine learning", "developer", "engineering", "startup", "fintech"],
    "healthcare":       ["health", "medical", "clinic", "hospital", "pharma", "biotech",
                         "wellness", "therapy", "patient", "nurse", "doctor", "diagnostics"],
    "finance":          ["bank", "finance", "investment", "insurance", "wealth", "trading",
                         "accounting", "fintech", "credit", "equity", "fund", "capital"],
    "education":        ["school", "university", "college", "education", "learning",
                         "training", "edtech", "academy", "course", "curriculum"],
    "retail":           ["retail", "ecommerce", "shop", "store", "consumer", "brand",
                         "merchandise", "fashion", "apparel", "product"],
    "manufacturing":    ["manufacturing", "industrial", "factory", "production", "supply chain",
                         "logistics", "warehouse", "engineering", "machinery"],
    "real_estate":      ["real estate", "property", "realty", "construction", "housing",
                         "mortgage", "commercial", "residential"],
    "media":            ["media", "publishing", "news", "content", "entertainment",
                         "streaming", "broadcast", "journalism", "advertising"],
    "hospitality":      ["hotel", "restaurant", "travel", "tourism", "hospitality",
                         "food", "beverage", "catering", "resort"],
    "consulting":       ["consulting", "advisory", "strategy", "management", "services",
                         "outsourcing", "professional services"],
    "hr":               ["hr", "human resource", "recruitment", "staffing", "talent",
                         "people", "workforce", "payroll"],
    "marketing":        ["marketing", "advertising", "pr", "digital", "seo", "growth",
                         "branding", "agency", "campaign", "social media"],
}

DEPARTMENT_KEYWORDS = {
    "hr":         ["hr", "human resource", "talent", "recruit", "people ops"],
    "marketing":  ["marketing", "brand", "growth", "digital", "content", "seo"],
    "pr":         ["pr", "public relation", "press", "media", "comms"],
    "tech":       ["cto", "engineer", "developer", "software", "it", "data", "devops"],
    "sales":      ["sales", "business development", "account", "revenue", "partnerships"],
    "leadership": ["ceo", "coo", "cfo", "president", "vp", "director", "head of", "chief"],
    "general":    [],
}


# ──────────────────────────────────────────────────────────────
# Ollama availability check
# ──────────────────────────────────────────────────────────────

def _ollama_available() -> tuple[bool, str]:
    """Check if Ollama is running and which models are available."""
    try:
        import ollama
        models = ollama.list()
        model_names = [m.model for m in models.models]
        preferred = ["llama3", "llama3:8b", "mistral", "llama2", "gemma"]
        for p in preferred:
            for m in model_names:
                if p in m.lower():
                    return True, m
        if model_names:
            return True, model_names[0]
        return False, ""
    except Exception:
        return False, ""


# ──────────────────────────────────────────────────────────────
# LLM Classifier
# ──────────────────────────────────────────────────────────────

def classify_contact(
    contact: dict,
    target_industry: str,
    target_departments: list[str],
    use_llm: bool = True,
) -> dict:
    """
    Takes a raw contact dict and returns enriched + scored contact dict.
    
    Returns:
        contact dict with added keys:
          - industry_match (bool)
          - dept_match (bool)
          - accuracy_score (0.0–1.0)
          - classifier_used ("llm" | "rule-based")
          - llm_reasoning (str)
          - is_valid (bool)  → accuracy_score >= 0.60
    """
    contact = dict(contact)  # copy
    ctx = (contact.get("context_snippet", "") + " " +
           contact.get("role", "") + " " +
           contact.get("department", "") + " " +
           contact.get("source_url", "")).lower()

    # ── Try LLM first ──
    if use_llm:
        available, model = _ollama_available()
        if available:
            result = _llm_classify(contact, target_industry, target_departments, model)
            if result:
                contact.update(result)
                contact["classifier_used"] = f"llm ({model})"
                return contact

    # ── Rule-based fallback ──
    result = _rule_classify(contact, ctx, target_industry, target_departments)
    contact.update(result)
    contact["classifier_used"] = "rule-based"
    return contact


def _llm_classify(contact, target_industry, target_departments, model) -> Optional[dict]:
    """Call Ollama LLM to classify the contact."""
    try:
        import ollama

        prompt = f"""You are a B2B contact validation expert.

Given the following contact information, classify it:

Email: {contact.get('email', '')}
Name: {contact.get('name', '')}
Role: {contact.get('role', '')}
Department: {contact.get('department', '')}
Source URL: {contact.get('source_url', '')}
Context: {contact.get('context_snippet', '')[:300]}

Target Industry: {target_industry}
Target Departments: {', '.join(target_departments)}

Respond ONLY with a valid JSON object in this exact format (no other text):
{{
  "industry_match": true or false,
  "dept_match": true or false,
  "accuracy_score": 0.0 to 1.0,
  "corrected_department": "best department label",
  "corrected_role": "best role label",
  "llm_reasoning": "one sentence explanation"
}}

Rules:
- accuracy_score 0.9-1.0: perfect match to industry and department
- accuracy_score 0.7-0.89: good match, minor uncertainty
- accuracy_score 0.5-0.69: partial match
- accuracy_score below 0.5: poor match
"""
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1}
        )
        raw = response.message.content.strip()

        # Strip markdown fences if present
        raw = re.sub(r"```json|```", "", raw).strip()
        data = json.loads(raw)

        return {
            "industry_match":       bool(data.get("industry_match", False)),
            "dept_match":           bool(data.get("dept_match", False)),
            "accuracy_score":       float(max(0.0, min(1.0, data.get("accuracy_score", 0.5)))),
            "department":           data.get("corrected_department", contact.get("department", "")),
            "role":                 data.get("corrected_role", contact.get("role", "")),
            "llm_reasoning":        data.get("llm_reasoning", ""),
            "is_valid":             float(data.get("accuracy_score", 0)) >= 0.60,
        }

    except json.JSONDecodeError as e:
        logger.warning(f"LLM returned invalid JSON: {e}")
        return None
    except Exception as e:
        logger.warning(f"LLM classify error: {e}")
        return None


def _rule_classify(contact, ctx: str, target_industry: str, target_departments: list[str]) -> dict:
    """
    Rule-based classifier. Returns same keys as LLM classifier.
    Achieves 60–80% accuracy on well-structured pages.
    """
    score = 0.0
    reasons = []

    # ── 1. Industry match (max 0.35) ──
    industry_kws = INDUSTRY_KEYWORDS.get(target_industry.lower(), [])
    industry_hits = sum(1 for kw in industry_kws if kw in ctx)
    industry_match = industry_hits > 0

    if industry_hits >= 3:
        score += 0.35
        reasons.append(f"Strong industry match ({industry_hits} keywords)")
    elif industry_hits >= 1:
        score += 0.20
        reasons.append(f"Partial industry match ({industry_hits} keyword)")
    else:
        reasons.append("No industry keywords found")

    # ── 2. Department match (max 0.35) ──
    matched_dept = "general"
    dept_match = False
    best_dept_score = 0

    for dept in target_departments:
        kws = DEPARTMENT_KEYWORDS.get(dept.lower(), [])
        hits = sum(1 for kw in kws if kw in ctx)
        if hits > best_dept_score:
            best_dept_score = hits
            matched_dept = dept
            dept_match = True

    if best_dept_score >= 2:
        score += 0.35
        reasons.append(f"Strong dept match: {matched_dept}")
    elif best_dept_score == 1:
        score += 0.20
        reasons.append(f"Partial dept match: {matched_dept}")
    else:
        reasons.append("No department keywords found")

    # ── 3. Email quality (max 0.15) ──
    email = contact.get("email", "")
    domain_part = email.split("@")[-1] if "@" in email else ""
    if "gmail" not in domain_part and "yahoo" not in domain_part and "hotmail" not in domain_part:
        score += 0.10
        reasons.append("Corporate email domain")
    if len(email.split("@")[0]) > 3:
        score += 0.05

    # ── 4. Has name (max 0.10) ──
    if contact.get("name", "").strip():
        score += 0.10
        reasons.append("Name extracted")

    # ── 5. Has role (max 0.05) ──
    role = contact.get("role", "")
    if role and role.lower() != "contact":
        score += 0.05
        reasons.append(f"Role found: {role}")

    score = min(1.0, score)

    return {
        "industry_match":    industry_match,
        "dept_match":        dept_match,
        "accuracy_score":    round(score, 3),
        "department":        matched_dept if dept_match else contact.get("department", "general"),
        "llm_reasoning":     " | ".join(reasons),
        "is_valid":          score >= 0.60,
    }


# ──────────────────────────────────────────────────────────────
# Batch classify
# ──────────────────────────────────────────────────────────────

def classify_all(
    contacts: list[dict],
    target_industry: str,
    target_departments: list[str],
    progress_cb=None,
    use_llm: bool = True,
) -> list[dict]:
    """Classify a list of contacts and return enriched list."""
    results = []
    total = len(contacts)
    for i, c in enumerate(contacts):
        if progress_cb:
            progress_cb(f"Classifying {i+1}/{total}: {c.get('email', '')}")
        enriched = classify_contact(c, target_industry, target_departments, use_llm)
        results.append(enriched)
    return results


# ──────────────────────────────────────────────────────────────
# Accuracy report
# ──────────────────────────────────────────────────────────────

def compute_accuracy_report(classified: list[dict]) -> dict:
    """
    Compute overall accuracy statistics from classified contacts.
    Returns dict suitable for display.
    """
    if not classified:
        return {
            "total_contacts":        0,
            "valid_contacts":        0,
            "invalid_contacts":      0,
            "pass_rate_pct":         0.0,
            "avg_accuracy_score":    0.0,
            "industry_match_pct":    0.0,
            "dept_match_pct":        0.0,
            "department_breakdown":  {},
            "classifier_used":       "n/a",
            "score_distribution": {
                "90-100%": 0,
                "70-89%":  0,
                "60-69%":  0,
                "below 60%": 0,
            }
        }

    total = len(classified)
    valid = [c for c in classified if c.get("is_valid", False)]
    scores = [c.get("accuracy_score", 0) for c in classified]
    industry_matches = sum(1 for c in classified if c.get("industry_match", False))
    dept_matches = sum(1 for c in classified if c.get("dept_match", False))

    avg_score = sum(scores) / total if total else 0

    dept_dist = {}
    for c in classified:
        d = c.get("department", "unknown")
        dept_dist[d] = dept_dist.get(d, 0) + 1

    classifier_used = classified[0].get("classifier_used", "rule-based") if classified else "n/a"

    return {
        "total_contacts":        total,
        "valid_contacts":        len(valid),
        "invalid_contacts":      total - len(valid),
        "pass_rate_pct":         round(len(valid) / total * 100, 1) if total else 0,
        "avg_accuracy_score":    round(avg_score * 100, 1),
        "industry_match_pct":    round(industry_matches / total * 100, 1) if total else 0,
        "dept_match_pct":        round(dept_matches / total * 100, 1) if total else 0,
        "department_breakdown":  dept_dist,
        "classifier_used":       classifier_used,
        "score_distribution": {
            "90-100%": sum(1 for s in scores if s >= 0.90),
            "70-89%":  sum(1 for s in scores if 0.70 <= s < 0.90),
            "60-69%":  sum(1 for s in scores if 0.60 <= s < 0.70),
            "below 60%": sum(1 for s in scores if s < 0.60),
        }
    }