"""
app.py  —  Local AI Contact Discovery System
============================================
Streamlit UI:
  Tab 1 → Discover contacts by domain + industry
  Tab 2 → Validate an uploaded CSV file
"""

import sys
import os
import asyncio
import time
import threading
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd

# ── Path setup ──────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from core.crawler    import crawl_domain
from core.classifier import classify_all, compute_accuracy_report, _ollama_available
from core.validator  import export_to_csv, validate_uploaded_csv

# ── Constants ────────────────────────────────────────────────────
INDUSTRIES = [
    "Technology", "Healthcare", "Finance", "Education", "Retail",
    "Manufacturing", "Real_estate", "Media", "Hospitality",
    "Consulting", "HR", "Marketing"
]
DEPARTMENTS = ["HR", "Marketing", "PR", "Tech", "Sales", "Leadership", "General"]

EXPORT_DIR = Path(__file__).parent / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

# ── Time estimation table (seconds per domain) ───────────────────
# Format: (pages_crawled, classify_mode) → seconds_per_domain
TIME_PER_DOMAIN = {
    "llm":   45,   # Playwright + LLM classify
    "rules": 18,   # Playwright + rule-based
}

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Local AI Contact Discovery",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header {
    background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 100%);
    padding: 28px 32px; border-radius: 12px; margin-bottom: 24px;
    color: white;
  }
  .main-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
  .main-header p  { margin: 4px 0 0 0; opacity: 0.85; font-size: 1rem; }

  .metric-card {
    background: white; border-radius: 10px; padding: 20px;
    border-left: 5px solid #2E75B6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    margin-bottom: 8px;
  }
  .metric-card.green  { border-left-color: #27AE60; }
  .metric-card.red    { border-left-color: #E74C3C; }
  .metric-card.orange { border-left-color: #F39C12; }

  .metric-card .label { font-size: 0.78rem; color: #888; font-weight: 500; text-transform: uppercase; }
  .metric-card .value { font-size: 1.9rem; font-weight: 700; color: #1F4E79; }
  .metric-card .sub   { font-size: 0.8rem;  color: #999; }

  .time-banner {
    background: #EBF5FB; border: 1px solid #AED6F1; border-radius: 8px;
    padding: 14px 18px; margin: 12px 0;
  }
  .time-banner b { color: #1F4E79; }

  .status-ok  { color: #27AE60; font-weight: 600; }
  .status-bad { color: #E74C3C; font-weight: 600; }

  .section-title {
    font-size: 1.1rem; font-weight: 700; color: #1F4E79;
    border-bottom: 2px solid #2E75B6; padding-bottom: 6px; margin-bottom: 14px;
  }

  div[data-testid="stProgress"] > div { background-color: #2E75B6 !important; }

  .score-high   { background: #D5F5E3; color: #1E8449; padding: 2px 8px; border-radius: 10px; font-weight: 600; }
  .score-mid    { background: #FEF9E7; color: #B7770D; padding: 2px 8px; border-radius: 10px; font-weight: 600; }
  .score-low    { background: #FADBD8; color: #C0392B; padding: 2px 8px; border-radius: 10px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # Ollama check
    available, model_name = _ollama_available()
    if available:
        st.success(f"🤖 LLM Ready: `{model_name}`")
        use_llm = st.toggle("Use LLM Classifier", value=True,
                            help="Uncheck to use fast rule-based classifier instead")
    else:
        st.warning("⚠️ Ollama not detected — using rule-based classifier\n\n"
                   "Install Ollama + run `ollama pull llama3` to enable LLM mode")
        use_llm = False

    st.divider()
    st.markdown("### 🎯 Target Filter")

    target_industry = st.selectbox(
        "Industry / Domain",
        INDUSTRIES,
        index=0,
        help="Filter contacts relevant to this industry"
    )

    target_departments = st.multiselect(
        "Target Departments",
        DEPARTMENTS,
        default=["HR", "Marketing"],
        help="Only keep contacts from these departments"
    )

    min_accuracy = st.slider(
        "Minimum Accuracy Score",
        min_value=60, max_value=95, value=60, step=5,
        help="Contacts below this score are flagged as invalid"
    )

    st.divider()
    st.markdown("### ℹ️ About")
    st.caption(
        "**Stack:** Python · Playwright · BeautifulSoup · Ollama (Llama3/Mistral) · Streamlit\n\n"
        "All processing runs **100% locally** — no paid APIs."
    )


# ════════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
  <h1>🔍 Local AI Contact Discovery System</h1>
  <p>Discover · Classify · Validate · Export — fully local, zero API costs</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🚀 Discover Contacts", "✅ Validate CSV"])


# ════════════════════════════════════════════════════════════════
# TAB 1 — DISCOVER
# ════════════════════════════════════════════════════════════════

with tab1:
    st.markdown('<div class="section-title">Enter Target Domains</div>', unsafe_allow_html=True)

    col_inp, col_time = st.columns([3, 2])

    with col_inp:
        domains_raw = st.text_area(
            "Company domains (one per line)",
            placeholder="example.com\nacmecorp.io\nstartupxyz.com",
            height=130,
            help="Enter bare domains — https:// is added automatically"
        )

    with col_time:
        # ── Time estimator ──────────────────────────────────────
        domain_list_preview = [
            d.strip() for d in domains_raw.strip().splitlines() if d.strip()
        ] if domains_raw else []
        n_domains = len(domain_list_preview)
        mode = "llm" if use_llm else "rules"
        est_seconds = n_domains * TIME_PER_DOMAIN[mode]
        est_min = est_seconds // 60
        est_sec = est_seconds % 60

        if n_domains:
            time_label = f"{est_min}m {est_sec}s" if est_min else f"{est_sec}s"
            classifier_label = f"LLM ({model_name})" if use_llm and available else "Rule-based"
            st.markdown(f"""
<div class="time-banner">
  <b>⏱ Estimated Time</b><br>
  Domains: <b>{n_domains}</b><br>
  Classifier: <b>{classifier_label}</b><br>
  Per domain: <b>~{TIME_PER_DOMAIN[mode]}s</b><br>
  <br>
  <span style="font-size:1.3rem; font-weight:700; color:#1F4E79;">Total: ~{time_label}</span>
  <br><small style="color:#888">Crawls up to 10 pages per domain</small>
</div>
""", unsafe_allow_html=True)
        else:
            st.info("Enter domains above to see time estimate.")

    btn_col, _ = st.columns([1, 3])
    with btn_col:
        run_btn = st.button("🚀 Start Discovery", type="primary",
                            disabled=(not domain_list_preview))

    # ── Run pipeline ────────────────────────────────────────────
    if run_btn and domain_list_preview:
        st.divider()
        log_area      = st.empty()
        progress_bar  = st.progress(0, text="Initialising…")
        status_box    = st.empty()

        all_contacts = []
        log_lines    = []

        def log(msg):
            log_lines.append(msg)
            log_area.code("\n".join(log_lines[-30:]), language="")

        start_time = time.time()

        for i, domain in enumerate(domain_list_preview):
            pct = int(i / len(domain_list_preview) * 60)
            progress_bar.progress(pct, text=f"Crawling {domain}… ({i+1}/{len(domain_list_preview)})")
            log(f"[{datetime.now().strftime('%H:%M:%S')}] Crawling: {domain}")

            try:
                contacts = asyncio.run(
                    crawl_domain(domain, progress_cb=log, max_pages=10)
                )
                all_contacts.extend(contacts)
                log(f"  → Found {len(contacts)} raw contacts")
            except Exception as e:
                log(f"  ✗ Failed: {e}")

        # Classify
        log(f"\n[{datetime.now().strftime('%H:%M:%S')}] Classifying {len(all_contacts)} contacts…")
        progress_bar.progress(65, text="Running AI classification…")

        classified = classify_all(
            all_contacts,
            target_industry=target_industry,
            target_departments=target_departments,
            progress_cb=log,
            use_llm=use_llm,
        )

        # Apply minimum accuracy filter
        for c in classified:
            c["is_valid"] = c.get("accuracy_score", 0) >= (min_accuracy / 100)

        progress_bar.progress(90, text="Generating report…")
        log(f"\n[{datetime.now().strftime('%H:%M:%S')}] Building accuracy report…")

        report = compute_accuracy_report(classified)
        elapsed = round(time.time() - start_time, 1)

        progress_bar.progress(100, text="✅ Complete!")
        log(f"\n✅ Done in {elapsed}s")

        # ── Save CSV ────────────────────────────────────────────
        csv_bytes = b""
        if classified:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = str(EXPORT_DIR / f"contacts_{ts}.csv")
            _, csv_bytes = export_to_csv(classified, csv_path)
            log(f"💾 Saved: {csv_path}")
        else:
            log("⚠ No contacts were discovered to export. CSV generation skipped.")

        # Store in session for display
        st.session_state["last_classified"] = classified
        st.session_state["last_report"]     = report
        st.session_state["last_csv_bytes"]  = csv_bytes
        st.session_state["last_elapsed"]    = elapsed

    # ── Results display ─────────────────────────────────────────
    if "last_report" in st.session_state:
        report    = st.session_state["last_report"]
        classified = st.session_state["last_classified"]
        elapsed   = st.session_state["last_elapsed"]

        st.divider()
        st.markdown("### 📊 Results & Accuracy Report")

        # Actual vs estimated time
        if "last_elapsed" in st.session_state:
            st.caption(f"⏱ Actual run time: **{elapsed}s**")

        # ── KPI cards ──
        c1, c2, c3, c4, c5 = st.columns(5)
        def metric_card(col, label, value, sub="", color=""):
            col.markdown(f"""
<div class="metric-card {color}">
  <div class="label">{label}</div>
  <div class="value">{value}</div>
  <div class="sub">{sub}</div>
</div>""", unsafe_allow_html=True)

        metric_card(c1, "Total Contacts", report["total_contacts"])
        metric_card(c2, "Valid (≥60%)", report["valid_contacts"], "pass threshold", "green")
        metric_card(c3, "Invalid", report["invalid_contacts"], "below threshold", "red")
        pct = report["pass_rate_pct"]
        color = "green" if pct >= 75 else ("orange" if pct >= 60 else "red")
        metric_card(c4, "Pass Rate", f"{pct}%", "of all contacts", color)
        metric_card(c5, "Avg Score", f"{report['avg_accuracy_score']}%", f"via {report['classifier_used']}")

        # ── Score distribution ──
        st.markdown("#### Score Distribution")
        dist = report.get("score_distribution", {})
        dist_df = pd.DataFrame([
            {"Band": k, "Count": v, "Pct": f"{round(v/report['total_contacts']*100,1)}%" if report['total_contacts'] else "0%"}
            for k, v in dist.items()
        ])
        st.dataframe(dist_df, width='stretch', hide_index=True)

        # ── Department breakdown ──
        if report.get("department_breakdown"):
            st.markdown("#### Department Breakdown")
            dept_df = pd.DataFrame([
                {"Department": k, "Count": v}
                for k, v in report["department_breakdown"].items()
            ]).sort_values("Count", ascending=False)
            st.bar_chart(dept_df.set_index("Department"))

        # ── Contact table ──
        st.markdown("#### Contact Details")
        df = pd.DataFrame(classified)
        if "accuracy_score" in df.columns:
            df["Score %"] = df["accuracy_score"].apply(lambda x: f"{x*100:.1f}%")
        if "is_valid" in df.columns:
            df["Status"] = df["is_valid"].apply(lambda x: "✅ Valid" if x else "❌ Invalid")

        display_cols = [c for c in ["email", "name", "role", "department",
                                     "Score %", "Status", "source_url",
                                     "llm_reasoning"] if c in df.columns]
        st.dataframe(df[display_cols], width='stretch', hide_index=True)

        # ── Download ──
        if st.session_state.get("last_csv_bytes"):
            st.download_button(
                label="⬇️ Download CSV",
                data=st.session_state["last_csv_bytes"],
                file_name=f"contacts_{target_industry}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="primary"
            )
        else:
            st.info("No CSV was generated because no contacts were discovered.")


# ════════════════════════════════════════════════════════════════
# TAB 2 — VALIDATE CSV
# ════════════════════════════════════════════════════════════════

with tab2:
    st.markdown('<div class="section-title">Upload a CSV to Validate</div>', unsafe_allow_html=True)

    st.markdown(
        "Upload any contact CSV. The system will validate emails, "
        "check industry/department relevance, compute per-row accuracy scores, "
        "and flag rows below the minimum threshold."
    )

    uploaded = st.file_uploader(
        "Upload CSV file", type=["csv"],
        help="Must have at least an 'email' column. Extra columns help improve scoring."
    )

    if uploaded:
        with st.spinner("Validating…"):
            result = validate_uploaded_csv(
                uploaded,
                target_industry=target_industry,
                target_departments=target_departments,
            )

        if "error" in result and result.get("df") is None:
            st.error(result["error"])
        else:
            df = result.get("df")

            st.divider()
            st.markdown("### 📊 Validation Report")

            # KPI cards
            c1, c2, c3, c4 = st.columns(4)
            def vcard(col, label, value, color=""):
                col.markdown(f"""
<div class="metric-card {color}">
  <div class="label">{label}</div>
  <div class="value">{value}</div>
</div>""", unsafe_allow_html=True)

            vcard(c1, "Total Rows", result["total_rows"])
            vcard(c2, "Valid Rows", result["accuracy_pass"], "green")
            vcard(c3, "Failed Rows", result["accuracy_fail"], "red")
            pct = result["overall_pass_rate"]
            vcard(c4, "Pass Rate",
                  f"{pct}%",
                  "green" if pct >= 75 else ("orange" if pct >= 60 else "red"))

            # Detail metrics
            st.markdown("#### Email Quality")
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Valid Emails",    result["valid_emails"])
            ec2.metric("Invalid Emails",  result["invalid_emails"])
            ec3.metric("Corporate",       result["corporate_emails"])
            ec4.metric("Generic (Gmail…)", result["generic_emails"])

            st.markdown("#### Relevance")
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Industry Match", f"{result['industry_relevant']} rows")
            rc2.metric("Dept Match",     f"{result['dept_relevant']} rows")
            rc3.metric("Avg Score",      f"{result['avg_score']}%")

            # Accuracy gauge
            avg = result["avg_score"]
            if avg >= 75:
                gauge_color = "#27AE60"
                gauge_label = "GOOD"
            elif avg >= 60:
                gauge_color = "#F39C12"
                gauge_label = "ACCEPTABLE"
            else:
                gauge_color = "#E74C3C"
                gauge_label = "BELOW THRESHOLD"

            st.markdown(f"""
<div style="background:#f8f9fa; border-radius:10px; padding:20px; text-align:center; margin:16px 0;">
  <div style="font-size:0.85rem; color:#888; font-weight:500;">OVERALL ACCURACY</div>
  <div style="font-size:3.5rem; font-weight:800; color:{gauge_color};">{avg}%</div>
  <div style="font-size:1rem; font-weight:700; color:{gauge_color};">{gauge_label}</div>
  <div style="color:#999; font-size:0.8rem;">Minimum required: {min_accuracy}%</div>
</div>
""", unsafe_allow_html=True)

            # Annotated table
            if df is not None:
                st.markdown("#### Annotated Rows")
                show_cols = [c for c in df.columns
                             if not c.startswith("_")] + ["_row_score", "_row_valid", "_validation_note"]
                show_cols = [c for c in show_cols if c in df.columns]
                display_df = df[show_cols].copy()
                display_df["_row_score"] = display_df["_row_score"].apply(
                    lambda x: f"{x*100:.1f}%"
                )
                display_df.columns = [
                    c.replace("_row_score", "Score")
                     .replace("_row_valid", "Valid")
                     .replace("_validation_note", "Notes")
                    for c in display_df.columns
                ]
                st.dataframe(display_df, width='stretch', hide_index=True)

            # Issues
            if result.get("row_issues"):
                with st.expander(f"⚠️ Failed Rows ({result['accuracy_fail']} total — showing first 20)"):
                    for row in result["row_issues"]:
                        st.markdown(
                            f"- `{row.get('email','?')}` → {row.get('_validation_note','')}"
                        )

            # Download annotated CSV
            if df is not None:
                buf = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Annotated CSV",
                    data=buf,
                    file_name=f"validated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )