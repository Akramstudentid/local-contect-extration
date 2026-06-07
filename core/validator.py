"""
validator.py
------------
Validates and exports contacts to CSV.
Also validates uploaded CSV files against domain/industry criteria.
"""

import re
import io
import csv
import time
import pandas as pd
from datetime import datetime
from pathlib import Path


REQUIRED_COLUMNS = ["email", "name", "role", "department",
                    "accuracy_score", "is_valid", "source_url"]

GENERIC_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "icloud.com", "aol.com", "mail.com", "protonmail.com"
}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


# ─────────────────────────────────────────────────
# Export discovered contacts to CSV
# ─────────────────────────────────────────────────

def export_to_csv(contacts: list[dict], filepath: str = None) -> tuple[str, bytes]:
    """
    Export classified contacts to CSV.
    Returns (filepath, csv_bytes).
    """
    if not contacts:
        df = pd.DataFrame(columns=REQUIRED_COLUMNS + ["discovered_at"])
    else:
        df = pd.DataFrame(contacts)

    # Ensure all expected columns exist
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Round score
    if "accuracy_score" in df.columns:
        df["accuracy_score"] = df["accuracy_score"].apply(
            lambda x: f"{float(x)*100:.1f}%" if x != "" else ""
        )

    # Add timestamp
    df["discovered_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Column order
    cols_order = [
        "email", "name", "role", "department", "accuracy_score",
        "is_valid", "industry_match", "dept_match",
        "source_url", "classifier_used", "llm_reasoning",
        "context_snippet", "discovered_at"
    ]
    cols_order = [c for c in cols_order if c in df.columns]
    df = df[cols_order]

    if filepath:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return filepath or "", buf.getvalue().encode("utf-8")


# ─────────────────────────────────────────────────
# Validate an uploaded CSV
# ─────────────────────────────────────────────────

def validate_uploaded_csv(
    uploaded_file,
    target_industry: str,
    target_departments: list[str],
) -> dict:
    """
    Validates an uploaded CSV file.
    Returns a validation report dict + annotated DataFrame.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        return {"error": f"Could not read CSV: {e}", "df": None}

    report = {
        "total_rows":           len(df),
        "columns_found":        list(df.columns),
        "missing_columns":      [],
        "valid_emails":         0,
        "invalid_emails":       0,
        "generic_emails":       0,
        "corporate_emails":     0,
        "industry_relevant":    0,
        "dept_relevant":        0,
        "accuracy_pass":        0,
        "accuracy_fail":        0,
        "avg_score":            0.0,
        "overall_pass_rate":    0.0,
        "row_issues":           [],
        "df":                   None,
    }

    # Check columns
    if "email" not in df.columns:
        report["error"] = "CSV must contain an 'email' column"
        return report

    # Annotate dataframe
    df["_email_valid"]    = df["email"].apply(_check_email)
    df["_is_corporate"]   = df["email"].apply(_is_corporate)
    df["_industry_hit"]   = df.apply(lambda r: _check_industry(r, target_industry), axis=1)
    df["_dept_hit"]       = df.apply(lambda r: _check_dept(r, target_departments), axis=1)
    df["_row_score"]      = df.apply(lambda r: _row_score(r, target_industry, target_departments), axis=1)
    df["_row_valid"]      = df["_row_score"] >= 0.60
    df["_validation_note"] = df.apply(_make_note, axis=1)

    report["valid_emails"]      = int(df["_email_valid"].sum())
    report["invalid_emails"]    = int((~df["_email_valid"]).sum())
    report["corporate_emails"]  = int(df["_is_corporate"].sum())
    report["generic_emails"]    = int((~df["_is_corporate"]).sum())
    report["industry_relevant"] = int(df["_industry_hit"].sum())
    report["dept_relevant"]     = int(df["_dept_hit"].sum())
    report["accuracy_pass"]     = int(df["_row_valid"].sum())
    report["accuracy_fail"]     = int((~df["_row_valid"]).sum())
    report["avg_score"]         = round(float(df["_row_score"].mean()) * 100, 1)
    report["overall_pass_rate"] = round(
        report["accuracy_pass"] / report["total_rows"] * 100, 1
    ) if report["total_rows"] else 0.0

    # Surface row-level issues
    bad_rows = df[~df["_row_valid"]][["email", "_validation_note"]].head(20)
    report["row_issues"] = bad_rows.to_dict("records")
    report["df"] = df

    return report


# ─────────────────────────────────────────────────
# Row-level helpers
# ─────────────────────────────────────────────────

def _check_email(email) -> bool:
    if pd.isna(email):
        return False
    email = str(email).strip().lower()
    return bool(EMAIL_RE.match(email))


def _is_corporate(email) -> bool:
    if pd.isna(email):
        return False
    domain = str(email).split("@")[-1].lower()
    return domain not in GENERIC_DOMAINS


def _check_industry(row, target_industry: str) -> bool:
    text = " ".join(str(v) for v in row.values).lower()
    from core.classifier import INDUSTRY_KEYWORDS
    kws = INDUSTRY_KEYWORDS.get(target_industry.lower(), [])
    return any(kw in text for kw in kws)


def _check_dept(row, target_departments: list[str]) -> bool:
    text = " ".join(str(v) for v in row.values).lower()
    from core.classifier import DEPARTMENT_KEYWORDS
    for dept in target_departments:
        kws = DEPARTMENT_KEYWORDS.get(dept.lower(), [])
        if any(kw in text for kw in kws):
            return True
    return False


def _row_score(row, target_industry: str, target_departments: list[str]) -> float:
    score = 0.0
    # If there's already an accuracy score column, trust it
    for col in ["accuracy_score", "score", "confidence"]:
        if col in row.index and row[col] != "" and not pd.isna(row[col]):
            try:
                val = str(row[col]).replace("%", "")
                s = float(val)
                if s > 1:
                    s = s / 100
                return round(min(1.0, max(0.0, s)), 3)
            except Exception:
                pass

    email = str(row.get("email", ""))
    if _check_email(email):
        score += 0.25
    if _is_corporate(email):
        score += 0.15
    if _check_industry(row, target_industry):
        score += 0.35
    if _check_dept(row, target_departments):
        score += 0.25
    return round(min(1.0, score), 3)


def _make_note(row) -> str:
    notes = []
    if not row.get("_email_valid"):
        notes.append("invalid email")
    if not row.get("_is_corporate"):
        notes.append("generic email domain")
    if not row.get("_industry_hit"):
        notes.append("industry mismatch")
    if not row.get("_dept_hit"):
        notes.append("dept mismatch")
    return "; ".join(notes) if notes else "OK"