"""
app.py
------
Streamlit front-end for the AI Resume Analyzer.

Run with:
    streamlit run app.py

Features:
    - Upload a resume (PDF or DOCX)
    - Paste a job description
    - View ATS Score, skill breakdown, matching/missing skills,
      similarity percentage, and improvement suggestions
    - Interactive charts powered by Plotly

Author: AI Resume Analyzer
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from resume_parser import extract_text, get_word_count
from skill_matcher import match_skills
from ats_scorer    import calculate_ats_score

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — clean, modern aesthetic
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* ── Global ─────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        /* ── Header banner ───────────────────── */
        .header-banner {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem 2.5rem;
            border-radius: 16px;
            margin-bottom: 2rem;
            color: white;
        }
        .header-banner h1 { font-size: 2.4rem; font-weight: 700; margin: 0; }
        .header-banner p  { font-size: 1.1rem; margin: 0.5rem 0 0; opacity: 0.9; }

        /* ── Metric cards ────────────────────── */
        .metric-card {
            background: #ffffff;
            border: 1px solid #e8ecf0;
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,.06);
        }
        .metric-card .label { font-size: 0.85rem; color: #6b7280; font-weight: 500; }
        .metric-card .value { font-size: 2rem;   color: #1f2937; font-weight: 700; }
        .metric-card .sub   { font-size: 0.8rem;  color: #9ca3af; }

        /* ── Score gauge colours ─────────────── */
        .score-excellent { color: #10b981; }
        .score-good      { color: #3b82f6; }
        .score-fair      { color: #f59e0b; }
        .score-poor      { color: #ef4444; }

        /* ── Suggestion cards ────────────────── */
        .suggestion {
            background: #f8fafc;
            border-left: 4px solid #667eea;
            padding: 0.75rem 1rem;
            border-radius: 0 8px 8px 0;
            margin-bottom: 0.6rem;
            font-size: 0.92rem;
        }

        /* ── Skill pill tags ─────────────────── */
        .skill-tag {
            display: inline-block;
            background: #ede9fe;
            color: #5b21b6;
            border-radius: 20px;
            padding: 3px 12px;
            margin: 3px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .skill-tag-red {
            background: #fee2e2; color: #991b1b;
            border-radius: 20px; padding: 3px 12px;
            margin: 3px; font-size: 0.82rem; font-weight: 500;
            display: inline-block;
        }
        .skill-tag-green {
            background: #d1fae5; color: #065f46;
            border-radius: 20px; padding: 3px 12px;
            margin: 3px; font-size: 0.82rem; font-weight: 500;
            display: inline-block;
        }

        /* ── Section divider ─────────────────── */
        .section-title {
            font-size: 1.15rem; font-weight: 600;
            color: #1f2937; margin: 1.5rem 0 0.8rem;
            border-bottom: 2px solid #e5e7eb; padding-bottom: 0.4rem;
        }

        /* Remove Streamlit default top padding */
        .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helper render functions
# ---------------------------------------------------------------------------

def _score_color_class(score: float) -> str:
    if score >= 80: return "score-excellent"
    if score >= 60: return "score-good"
    if score >= 40: return "score-fair"
    return "score-poor"


def render_score_gauge(score: float, grade: str) -> go.Figure:
    """Render an animated gauge chart for the ATS score."""
    color = (
        "#10b981" if score >= 80 else
        "#3b82f6" if score >= 60 else
        "#f59e0b" if score >= 40 else
        "#ef4444"
    )
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = score,
        delta = {"reference": 70, "valueformat": ".1f"},
        title = {"text": f"ATS Score  •  Grade {grade}", "font": {"size": 18}},
        gauge = {
            "axis":  {"range": [0, 100], "tickwidth": 1, "tickcolor": "#6b7280"},
            "bar":   {"color": color, "thickness": 0.25},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "#fee2e2"},
                {"range": [40, 60], "color": "#fef3c7"},
                {"range": [60, 80], "color": "#dbeafe"},
                {"range": [80, 100],"color": "#d1fae5"},
            ],
            "threshold": {
                "line":  {"color": "#6b7280", "width": 2},
                "thickness": 0.75,
                "value": 70,
            },
        },
        number={"suffix": "/100", "font": {"size": 36, "color": color}},
    ))
    fig.update_layout(
        height=280, margin=dict(t=60, b=20, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_breakdown_bar(breakdown: dict) -> go.Figure:
    """Horizontal bar chart for score breakdown."""
    categories = list(breakdown.keys())
    values     = list(breakdown.values())
    max_vals   = {"Keyword Matching": 35, "Skill Alignment": 25,
                  "Resume Length": 15, "Section Structure": 25}

    colors = []
    for cat, val in breakdown.items():
        pct = val / max_vals.get(cat, 25)
        colors.append(
            "#10b981" if pct >= 0.8 else
            "#3b82f6" if pct >= 0.6 else
            "#f59e0b" if pct >= 0.4 else
            "#ef4444"
        )

    fig = go.Figure(go.Bar(
        x=values, y=categories, orientation="h",
        marker_color=colors, text=[f"{v:.1f}" for v in values],
        textposition="inside", insidetextanchor="middle",
    ))
    fig.update_layout(
        height=220, margin=dict(t=10, b=10, l=10, r=60),
        xaxis=dict(range=[0, 35], title="Score"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
    )
    return fig


def render_skill_donut(n_match: int, n_missing: int, n_extra: int) -> go.Figure:
    """Donut chart showing skill distribution."""
    labels = ["Matching", "Missing", "Extra (bonus)"]
    values = [n_match, n_missing, n_extra]
    colors = ["#10b981", "#ef4444", "#3b82f6"]

    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.55, marker_colors=colors,
        textinfo="label+percent",
        hovertemplate="%{label}: %{value} skills<extra></extra>",
    ))
    fig.update_layout(
        height=280, margin=dict(t=10, b=10, l=10, r=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_skill_pills(skills: list, css_class: str) -> str:
    """Render a list of skills as coloured pill badges."""
    if not skills:
        return "<em style='color:#9ca3af'>None detected</em>"
    return "".join(
        f'<span class="{css_class}">{s}</span>' for s in skills
    )


def render_category_chart(skills_by_category: dict) -> go.Figure:
    """Bar chart for resume skills grouped by category."""
    if not skills_by_category:
        return None
    cats   = list(skills_by_category.keys())
    counts = [len(v) for v in skills_by_category.values()]
    fig = px.bar(
        x=counts, y=cats, orientation="h",
        color=counts,
        color_continuous_scale=["#a78bfa", "#7c3aed"],
        labels={"x": "Count", "y": "Category"},
    )
    fig.update_layout(
        height=200, margin=dict(t=10, b=10, l=10, r=60),
        coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/000000/resume.png", width=72
    )
    st.markdown("## ⚙️ Settings")
    show_raw = st.checkbox("Show extracted resume text", value=False)
    st.markdown("---")
    st.markdown(
        """
        **How it works**
        1. 📤 Upload your resume (PDF/DOCX)
        2. 📋 Paste the job description
        3. 🚀 Click **Analyze**
        4. 📊 Review your ATS report

        ---
        **Tech stack**
        - spaCy · scikit-learn
        - PyPDF2 · python-docx
        - Streamlit · Plotly
        """
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="header-banner">
        <h1>📄 AI Resume Analyzer</h1>
        <p>Get an instant ATS compatibility score and actionable improvement tips</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Input columns
# ---------------------------------------------------------------------------

col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.markdown("### 📤 Upload Resume")
    uploaded_file = st.file_uploader(
        "Supported formats: PDF, DOCX",
        type=["pdf", "docx"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        st.success(f"✅ **{uploaded_file.name}** uploaded successfully")

with col_right:
    st.markdown("### 📋 Job Description")
    job_description = st.text_area(
        "Paste the full job description here",
        height=200,
        placeholder="Paste the job description you are applying for...",
        label_visibility="collapsed",
    )

st.markdown("<br>", unsafe_allow_html=True)

# Centred analyse button
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    analyse_clicked = st.button("🚀 Analyze Resume", use_container_width=True, type="primary")

st.divider()

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

if analyse_clicked:
    if not uploaded_file:
        st.error("⚠️  Please upload a resume file (PDF or DOCX).")
        st.stop()
    if not job_description.strip():
        st.error("⚠️  Please paste a job description.")
        st.stop()

    # ── Progress bar ──────────────────────────────────────────────────────
    progress = st.progress(0, text="Starting analysis...")

    # Step 1 — Extract text
    progress.progress(15, text="📄 Extracting resume text...")
    try:
        resume_text = extract_text(uploaded_file)
    except Exception as e:
        st.error(f"❌ Failed to parse resume: {e}")
        st.stop()

    if not resume_text.strip():
        st.error(
            "❌ No text could be extracted from the resume. "
            "Ensure it is not an image-only PDF."
        )
        st.stop()

    # Step 2 — Skill matching
    progress.progress(45, text="🧠 Extracting and matching skills...")
    match_result = match_skills(resume_text, job_description)

    # Step 3 — ATS scoring
    progress.progress(75, text="📊 Calculating ATS score...")
    ats_result = calculate_ats_score(resume_text, match_result)

    progress.progress(100, text="✅ Analysis complete!")
    progress.empty()

    # ── Optional raw text ─────────────────────────────────────────────────
    if show_raw:
        with st.expander("📝 Extracted Resume Text"):
            st.text(resume_text[:3000] + ("..." if len(resume_text) > 3000 else ""))

    # =========================================================================
    # SECTION 1 — Top-level metrics
    # =========================================================================
    st.markdown("<div class='section-title'>📊 Overall Results</div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        clr = _score_color_class(ats_result.total_score)
        st.markdown(
            f"""<div class="metric-card">
                <div class="label">ATS Score</div>
                <div class="value {clr}">{ats_result.total_score:.0f}</div>
                <div class="sub">out of 100</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""<div class="metric-card">
                <div class="label">Grade</div>
                <div class="value {clr}">{ats_result.grade}</div>
                <div class="sub">{ats_result.grade_label}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m3:
        sim_clr = _score_color_class(match_result.similarity_pct)
        st.markdown(
            f"""<div class="metric-card">
                <div class="label">Similarity</div>
                <div class="value {sim_clr}">{match_result.similarity_pct:.1f}%</div>
                <div class="sub">TF-IDF Cosine</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m4:
        wc = get_word_count(resume_text)
        st.markdown(
            f"""<div class="metric-card">
                <div class="label">Word Count</div>
                <div class="value">{wc}</div>
                <div class="sub">resume words</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION 2 — Charts row
    # =========================================================================
    st.markdown("<div class='section-title'>📈 Score Breakdown</div>", unsafe_allow_html=True)

    ch1, ch2, ch3 = st.columns([1.2, 1.3, 1])

    with ch1:
        st.plotly_chart(
            render_score_gauge(ats_result.total_score, ats_result.grade),
            use_container_width=True,
        )

    with ch2:
        st.markdown("**Component scores**")
        st.plotly_chart(
            render_breakdown_bar(ats_result.score_breakdown),
            use_container_width=True,
        )

    with ch3:
        st.markdown("**Skill distribution**")
        n_match   = len(match_result.matching_skills)
        n_missing = len(match_result.missing_skills)
        n_extra   = len(match_result.extra_skills)
        if n_match + n_missing + n_extra > 0:
            st.plotly_chart(
                render_skill_donut(n_match, n_missing, n_extra),
                use_container_width=True,
            )
        else:
            st.info("No skills detected in either document.")

    # =========================================================================
    # SECTION 3 — Skills detail
    # =========================================================================
    st.markdown("<div class='section-title'>🛠️ Skills Analysis</div>", unsafe_allow_html=True)

    sk1, sk2, sk3 = st.columns(3)

    with sk1:
        st.markdown(
            f"**✅ Matching Skills** &nbsp; "
            f"<span style='background:#d1fae5;color:#065f46;border-radius:12px;"
            f"padding:2px 10px;font-size:0.8rem'>{n_match}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            render_skill_pills(match_result.matching_skills, "skill-tag-green"),
            unsafe_allow_html=True,
        )

    with sk2:
        st.markdown(
            f"**❌ Missing Skills** &nbsp; "
            f"<span style='background:#fee2e2;color:#991b1b;border-radius:12px;"
            f"padding:2px 10px;font-size:0.8rem'>{n_missing}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            render_skill_pills(match_result.missing_skills, "skill-tag-red"),
            unsafe_allow_html=True,
        )

    with sk3:
        st.markdown(
            f"**🔵 Resume Skills** &nbsp; "
            f"<span style='background:#ede9fe;color:#5b21b6;border-radius:12px;"
            f"padding:2px 10px;font-size:0.8rem'>{len(match_result.resume_skills)}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            render_skill_pills(match_result.resume_skills[:20], "skill-tag"),
            unsafe_allow_html=True,
        )

    # Skills by category chart
    if match_result.skills_by_category:
        cat_fig = render_category_chart(match_result.skills_by_category)
        if cat_fig:
            with st.expander("📂 Skills by Category"):
                st.plotly_chart(cat_fig, use_container_width=True)
                for cat, skills in match_result.skills_by_category.items():
                    st.markdown(f"**{cat}:** {', '.join(skills)}")

    # =========================================================================
    # SECTION 4 — Sections detected
    # =========================================================================
    st.markdown("<div class='section-title'>📋 Resume Sections</div>", unsafe_allow_html=True)

    sec_col1, sec_col2 = st.columns(2)
    with sec_col1:
        st.markdown("**Detected sections**")
        for sec in ats_result.detected_sections:
            st.markdown(f"✅ {sec}")
    with sec_col2:
        st.markdown("**Missing sections**")
        if ats_result.missing_sections:
            for sec in ats_result.missing_sections:
                st.markdown(f"❌ {sec}")
        else:
            st.markdown("🎉 All sections present!")

    # =========================================================================
    # SECTION 5 — Improvement suggestions
    # =========================================================================
    st.markdown(
        "<div class='section-title'>💡 Improvement Suggestions</div>",
        unsafe_allow_html=True,
    )

    for suggestion in ats_result.suggestions:
        st.markdown(
            f'<div class="suggestion">{suggestion}</div>',
            unsafe_allow_html=True,
        )

    # =========================================================================
    # SECTION 6 — Summary table (exportable)
    # =========================================================================
    with st.expander("📥 Export Summary Table"):
        summary_df = pd.DataFrame({
            "Metric": [
                "ATS Score", "Grade", "Similarity %",
                "Resume Skills", "Matching Skills", "Missing Skills",
                "Word Count", "Detected Sections",
            ],
            "Value": [
                f"{ats_result.total_score}/100",
                f"{ats_result.grade} – {ats_result.grade_label}",
                f"{match_result.similarity_pct}%",
                len(match_result.resume_skills),
                len(match_result.matching_skills),
                len(match_result.missing_skills),
                get_word_count(resume_text),
                len(ats_result.detected_sections),
            ],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------
elif not analyse_clicked:
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem 1rem; color: #9ca3af;">
            <div style="font-size: 4rem;">📄</div>
            <h3 style="color:#6b7280">Upload your resume and paste a job description to get started</h3>
            <p>The analyzer will check ATS compatibility, extract skills, and give you<br>
            actionable tips to improve your chances of getting shortlisted.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
