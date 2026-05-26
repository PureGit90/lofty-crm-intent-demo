import os
import json
import streamlit as st
import plotly.graph_objects as go
import anthropic
import pandas as pd

st.set_page_config(
    page_title="Lead Intent Detector",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1a1a2e; margin-bottom: 0.2rem; }
    .sub-header { color: #6b7280; font-size: 1rem; margin-bottom: 2rem; }
    .intent-hot  { background:#fee2e2; color:#dc2626; padding:0.3rem 0.9rem; border-radius:999px; font-weight:700; font-size:1rem; }
    .intent-warm { background:#fef9c3; color:#b45309; padding:0.3rem 0.9rem; border-radius:999px; font-weight:700; font-size:1rem; }
    .intent-cold { background:#dbeafe; color:#1d4ed8; padding:0.3rem 0.9rem; border-radius:999px; font-weight:700; font-size:1rem; }
    .score-bar { height: 12px; border-radius: 6px; background: #e2e8f0; overflow: hidden; margin: 0.4rem 0 1rem; }
    .score-fill-hot  { height: 100%; background: #dc2626; border-radius: 6px; }
    .score-fill-warm { height: 100%; background: #b45309; border-radius: 6px; }
    .score-fill-cold { height: 100%; background: #1d4ed8; border-radius: 6px; }
    .zap-box {
        background: #f0f9ff; border-left: 4px solid #0284c7;
        border-radius: 4px; padding: 1rem 1.25rem; margin-bottom: 0.75rem;
    }
    .template-box {
        background: #f0fdf4; border-left: 4px solid #16a34a;
        border-radius: 4px; padding: 1rem 1.25rem; margin-bottom: 0.75rem;
        font-style: italic;
    }
    .signal-pill {
        display: inline-block; background: #f1f5f9; border: 1px solid #e2e8f0;
        border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.82rem;
        margin: 0.15rem; color: #374151;
    }
    .card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:1.25rem 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Example inquiries ────────────────────────────────────────────────────────
EXAMPLES = {
    "Hot Seller (English)": (
        "Hi, I need to sell my house in Riverside within the next 30 days -- "
        "we're relocating for a job offer and the start date is July 1st. "
        "I want to know what we can realistically list at and how fast you can move it. "
        "We already have a new place lined up in Denver."
    ),
    "Cold Browser (Spanish)": (
        "Hola, solo estoy mirando cuanto valen las casas en mi vecindario. "
        "No tengo planes de vender por ahora pero me gustaria saber el precio aproximado. "
        "Gracias."
    ),
    "Warm Mover (Bilingual Household)": (
        "We've been talking about moving for a while -- the kids are done with middle school "
        "so after the summer would make sense. No rush but we want to understand the process. "
        "Mi esposo quiere quedarse en el mismo distrito escolar. "
        "Can someone walk us through what selling looks like?"
    ),
}

ZAP_MAP = {
    "Hot": {
        "zap": "Zap 3 -- Seller Fast Track Enrollment",
        "sequence": "30-Day Seller Fast Track",
        "delay": "Immediate (within 5 minutes)",
        "lofty_action": "Create Seller Lead, set priority = Hot, assign to listing agent",
        "fello_action": "Trigger seller home valuation flow",
        "template_subject": "Your Riverside home -- let's talk this week",
        "template_body": (
            "Hi [Name] -- I saw your inquiry and with your July 1st timeline we should move fast. "
            "I've pulled comps for your neighborhood and have a realistic price range ready. "
            "Can we jump on a 15-minute call tomorrow morning? "
            "I'll send a calendar link right now."
        ),
    },
    "Warm": {
        "zap": "Zap 7 -- Warm Nurture Sequence",
        "sequence": "Summer Timeline Nurture (6-week)",
        "delay": "1 hour",
        "lofty_action": "Create Seller Lead, set priority = Warm, assign to inside sales",
        "fello_action": "Add to neighborhood value alert list",
        "template_subject": "Thinking about moving after summer? Here's where to start",
        "template_body": (
            "Hi [Name] -- summer is actually a great time to start the conversation, "
            "especially with school district considerations in mind. "
            "I'll send you a no-pressure overview of the selling process and "
            "current market values in your area. No commitment needed."
        ),
    },
    "Cold": {
        "zap": "Zap 12 -- Cold Market Update",
        "sequence": "Monthly Market Report (ongoing)",
        "delay": "24 hours",
        "lofty_action": "Create Contact, set status = Cold, add to market report list",
        "fello_action": "Subscribe to automated home value alerts",
        "template_subject": "Your neighborhood home values -- May 2026",
        "template_body": (
            "Hola [Name] -- aqui tienes un resumen del mercado en tu vecindario. "
            "Los precios han subido un 4.2% en los ultimos 6 meses. "
            "Te enviare actualizaciones automaticas cada mes. "
            "Si en algun momento quieres hablar con un agente, estamos aqui."
        ),
    },
}

SYSTEM_PROMPT = """You are an AI lead analyst for a real estate CRM. Analyze the homeowner inquiry and return a valid JSON object with these exact keys:
- intent_level: one of ["Hot", "Warm", "Cold"]
- intent_score: integer 0-100 (Hot = 75-100, Warm = 40-74, Cold = 0-39)
- language_primary: the main language of the inquiry ("English", "Spanish", "Bilingual")
- urgency_signals: list of 2-4 specific phrases from the inquiry that indicate urgency or timeline
- timeline: estimated decision timeline extracted from the text (e.g., "30 days", "After summer", "No timeline stated")
- seller_motivation: one or two sentences summarizing why they might sell
- language_flag: true if the household appears to be bilingual, false otherwise

Respond with ONLY the JSON object, no markdown."""

def detect_intent(text: str) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        if "30 days" in text.lower() or "july" in text.lower() or "relocat" in text.lower():
            return {
                "intent_level": "Hot",
                "intent_score": 94,
                "language_primary": "English",
                "urgency_signals": ["within the next 30 days", "relocating for a job", "start date is July 1st", "new place lined up"],
                "timeline": "30 days",
                "seller_motivation": "Job relocation with hard deadline -- highly motivated to close quickly.",
                "language_flag": False,
                "_demo_mode": True,
            }
        elif "solo estoy mirando" in text.lower() or "no tengo planes" in text.lower():
            return {
                "intent_level": "Cold",
                "intent_score": 12,
                "language_primary": "Spanish",
                "urgency_signals": ["solo estoy mirando", "no tengo planes de vender"],
                "timeline": "No timeline stated",
                "seller_motivation": "Curiosity-driven -- no active intent to sell, just checking neighborhood values.",
                "language_flag": False,
                "_demo_mode": True,
            }
        else:
            return {
                "intent_level": "Warm",
                "intent_score": 52,
                "language_primary": "Bilingual",
                "urgency_signals": ["after the summer would make sense", "kids are done with middle school"],
                "timeline": "After summer (3-4 months)",
                "seller_motivation": "Life stage transition -- kids finishing school is the trigger, school district is a key constraint.",
                "language_flag": True,
                "_demo_mode": True,
            }
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Analyze this homeowner inquiry:\n\n{text}"}],
    )
    raw = msg.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)

# ── Pre-seeded lead log ──────────────────────────────────────────────────────
LEAD_LOG = [
    {"Name": "Sarah M.", "Intent": "Hot", "Score": 91, "Language": "English", "Timeline": "21 days", "Zap Triggered": "Zap 3", "Sequence": "Seller Fast Track"},
    {"Name": "Carlos R.", "Intent": "Cold", "Score": 8,  "Language": "Spanish", "Timeline": "No timeline", "Zap Triggered": "Zap 12", "Sequence": "Monthly Market Report"},
    {"Name": "Johnson Family", "Intent": "Warm", "Score": 58, "Language": "Bilingual", "Timeline": "3-4 months", "Zap Triggered": "Zap 7", "Sequence": "Summer Nurture"},
    {"Name": "Linda K.", "Intent": "Hot", "Score": 88, "Language": "English", "Timeline": "45 days", "Zap Triggered": "Zap 3", "Sequence": "Seller Fast Track"},
    {"Name": "Maria G.", "Intent": "Warm", "Score": 44, "Language": "Spanish", "Timeline": "6 months", "Zap Triggered": "Zap 7", "Sequence": "Summer Nurture"},
]

# ── UI ───────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">Lead Intent Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Claude AI classifies homeowner inquiries, detects language, scores intent, and fires the right Zapier sequence automatically.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["Inquiry Input", "Intent Analysis", "Zapier Trigger", "Lead Log"])

# ── Tab 1: Input ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Analyze a Homeowner Inquiry")
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("#### Use a pre-loaded example")
        selected = st.selectbox(
            "Choose an example inquiry:",
            ["(none)"] + list(EXAMPLES.keys()),
            key="inquiry_select",
        )
        if selected != "(none)":
            if st.session_state.get("_last_inquiry") != selected:
                st.session_state["inquiry_text"] = EXAMPLES[selected]
                st.session_state["_last_inquiry"] = selected
        else:
            if st.session_state.get("_last_inquiry") is not None:
                st.session_state["inquiry_text"] = ""
                st.session_state["_last_inquiry"] = None

    with col_right:
        st.markdown("#### Or paste an inquiry")
        inquiry_input = st.text_area(
            "Homeowner inquiry text:",
            height=220,
            key="inquiry_text",
            placeholder="Paste the inquiry here...",
        )

    st.markdown("---")
    if inquiry_input.strip():
        st.success(f"Inquiry loaded -- {len(inquiry_input.split())} words. Click Analyze.")
    else:
        st.info("Select an example or paste an inquiry, then click Analyze.")

    if st.button("Analyze with Claude", type="primary", use_container_width=True, disabled=not inquiry_input.strip()):
        with st.spinner("Detecting intent..."):
            try:
                result = detect_intent(inquiry_input.strip())
                st.session_state["intent_result"] = result
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.session_state["intent_result"] = None

# ── Tab 2: Intent Analysis ───────────────────────────────────────────────────
with tab2:
    st.subheader("Intent Analysis")
    result = st.session_state.get("intent_result")

    if not result:
        st.warning("No analysis yet. Go to Inquiry Input and click Analyze.")
    else:
        if result.get("_demo_mode"):
            st.warning("Demo mode -- ANTHROPIC_API_KEY not set. Showing placeholder result.")

        level = result.get("intent_level", "Cold")
        score = result.get("intent_score", 0)
        tag_class = {"Hot": "intent-hot", "Warm": "intent-warm", "Cold": "intent-cold"}.get(level, "intent-cold")
        fill_class = {"Hot": "score-fill-hot", "Warm": "score-fill-warm", "Cold": "score-fill-cold"}.get(level, "score-fill-cold")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(f"**Intent Level:** <span class='{tag_class}'>{level}</span>", unsafe_allow_html=True)
        with col_b:
            st.markdown(f"**Intent Score:** {score}/100")
            st.markdown(
                f'<div class="score-bar"><div class="{fill_class}" style="width:{score}%;"></div></div>',
                unsafe_allow_html=True,
            )
        with col_c:
            lang = result.get("language_primary", "")
            bilingual = result.get("language_flag", False)
            st.markdown(f"**Language:** {lang} {'(Bilingual household)' if bilingual else ''}")

        st.markdown(f"**Timeline:** `{result.get('timeline', 'N/A')}`")
        st.markdown(f"**Motivation:** {result.get('seller_motivation', '')}")

        st.markdown("#### Urgency Signals Detected")
        signals_html = " ".join([f'<span class="signal-pill">{s}</span>' for s in result.get("urgency_signals", [])])
        st.markdown(signals_html, unsafe_allow_html=True)

# ── Tab 3: Zapier Trigger ────────────────────────────────────────────────────
with tab3:
    st.subheader("Zapier Trigger Output")
    result = st.session_state.get("intent_result")

    if not result:
        st.warning("No analysis yet. Go to Inquiry Input and click Analyze.")
    else:
        level = result.get("intent_level", "Cold")
        zap = ZAP_MAP.get(level, ZAP_MAP["Cold"])

        st.markdown(
            f'<div class="zap-box">'
            f'<strong>Zap Triggered:</strong> <code>{zap["zap"]}</code><br>'
            f'<strong>Sequence:</strong> {zap["sequence"]}<br>'
            f'<strong>Delay:</strong> {zap["delay"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Lofty CRM Action**")
            st.code(zap["lofty_action"], language=None)
        with col2:
            st.markdown("**Fello Action**")
            st.code(zap["fello_action"], language=None)

        st.markdown("#### Follow-Up Template")
        st.markdown(f"**Subject:** `{zap['template_subject']}`")
        st.markdown(
            f'<div class="template-box">{zap["template_body"]}</div>',
            unsafe_allow_html=True,
        )

# ── Tab 4: Lead Log ──────────────────────────────────────────────────────────
with tab4:
    st.subheader("Recent Lead Log")
    st.markdown("Every inquiry processed by Claude -- with intent level, score, and Zap triggered.")

    df = pd.DataFrame(LEAD_LOG)

    def color_intent(val):
        return {
            "Hot":  "background-color:#fee2e2; color:#dc2626;",
            "Warm": "background-color:#fef9c3; color:#b45309;",
            "Cold": "background-color:#dbeafe; color:#1d4ed8;",
        }.get(val, "")

    styled = df.style.map(color_intent, subset=["Intent"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    hot_count = sum(1 for r in LEAD_LOG if r["Intent"] == "Hot")
    warm_count = sum(1 for r in LEAD_LOG if r["Intent"] == "Warm")
    cold_count = sum(1 for r in LEAD_LOG if r["Intent"] == "Cold")

    with col1:
        st.markdown(
            f'<div class="card"><div style="font-size:1.8rem;font-weight:700;color:#dc2626;">{hot_count}</div>'
            f'<div style="color:#6b7280;font-size:0.85rem;">Hot leads -- Fast Track</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="card"><div style="font-size:1.8rem;font-weight:700;color:#b45309;">{warm_count}</div>'
            f'<div style="color:#6b7280;font-size:0.85rem;">Warm leads -- Nurture</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="card"><div style="font-size:1.8rem;font-weight:700;color:#1d4ed8;">{cold_count}</div>'
            f'<div style="color:#6b7280;font-size:0.85rem;">Cold leads -- Market Reports</div></div>',
            unsafe_allow_html=True,
        )
