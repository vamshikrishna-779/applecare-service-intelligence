import os
from dotenv import load_dotenv
import streamlit as st
import pandas as pd

load_dotenv()
import uuid
import base64
from datetime import datetime
from src.data_processing import load_data, get_kpis, filter_data, append_record, append_dataframe
from src.analytics import plot_monthly_trend, plot_failure_distribution, plot_top_failures_horizontal, get_product_intelligence, get_single_product_details, detect_anomalies, plot_model_comparison, plot_warranty_distribution, get_model_comparison_table, plot_monthly_trend_with_warranty, get_single_model_details
from src.forecasting import forecast_service_cases, plot_forecast
from src.ai_analysis import (
    extract_failure_theme, generate_insights,
    analyze_common_failure, analyze_highest_failure_rate,
    analyze_increasing_failures, analyze_priority_product, analyze_critical_issues,
    run_product_analysis, run_failure_analysis, run_product_comparison,
    run_trend_analysis, run_service_summary, process_copilot_query
)

# --- Page Config ---
st.set_page_config(page_title="APPLECARE | Service Intelligence", layout="wide", initial_sidebar_state="expanded")

# Helper for images - defined early so it can be used for sidebar bg
def get_image_base64(path):
    try:
        with open(path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except:
        return ""

def render_copilot_result(res):
    if not res:
        return
    if isinstance(res, str):
        title = "VERIFIED RESULT"
        evidence_items = []
        meaning = res
        action = ""
        source = st.session_state.get('copilot_source', 'Verified Service Records')
        status = "Deterministic Calculation"
    else:
        title = res.get("title", "VERIFIED RESULT")
        evidence = res.get("evidence", [])
        meaning = res.get("meaning", "")
        action = res.get("action", "")
        source = res.get("source") or st.session_state.get('copilot_source', 'Verified Service Records')
        status = res.get("status", "Deterministic Calculation")
        
        evidence_items = []
        if isinstance(evidence, list):
            for item in evidence:
                if isinstance(item, tuple) and len(item) == 2:
                    evidence_items.append(f'<li style="margin-bottom:6px;"><strong style="color:#ffffff;">{item[0]}:</strong> {item[1]}</li>')
                else:
                    item_str = str(item)
                    if ':' in item_str and not item_str.startswith('http'):
                        parts = item_str.split(':', 1)
                        evidence_items.append(f'<li style="margin-bottom:6px;"><strong style="color:#ffffff;">{parts[0].strip()}:</strong> {parts[1].strip()}</li>')
                    else:
                        evidence_items.append(f'<li style="margin-bottom:6px;">{item_str}</li>')
        elif evidence:
            evidence_items.append(f'<li style="margin-bottom:6px;">{evidence}</li>')

    evidence_html = "".join(evidence_items)
    evidence_section = ""
    if evidence_html:
        evidence_section = f"""
        <div style="font-weight:700; color:#8b949e; font-size:0.78rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;">KEY EVIDENCE</div>
        <ul style="color:#c9d1d9; font-size:0.92rem; margin-top:0; margin-bottom:16px; padding-left:20px; line-height:1.6;">
            {evidence_html}
        </ul>
        """

    meaning_section = ""
    if meaning:
        meaning_section = f"""
        <div style="font-weight:700; color:#8b949e; font-size:0.78rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;">WHAT THIS MEANS</div>
        <div style="color:#f0f6fc; font-size:0.95rem; line-height:1.5; margin-bottom:16px;">{meaning}</div>
        """

    action_section = ""
    if action:
        action_section = f"""
        <div style="font-weight:700; color:#8b949e; font-size:0.78rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;">RECOMMENDED ACTION</div>
        <div style="color:#8b949e; font-size:0.9rem; line-height:1.5; margin-bottom:16px;">{action}</div>
        """

    card_html = f"""
    <div style="background: rgba(13, 22, 40, 0.9); border: 1px solid rgba(88, 166, 255, 0.4);
                border-radius: 14px; padding: 22px; margin-top: 16px; margin-bottom: 24px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.5); backdrop-filter: blur(12px);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
            <span style="font-size:0.85rem; font-weight:800; color:#58a6ff; letter-spacing:1.5px; text-transform:uppercase;">VERIFIED RESULT</span>
            <span style="font-size:0.75rem; background:rgba(63,185,80,0.18); color:#3fb950; border:1px solid rgba(63,185,80,0.3); padding:3px 10px; border-radius:12px; font-weight:600;">✓ Grounded in Dataset</span>
        </div>
        <h3 style="color:#ffffff; margin-top:0; margin-bottom:16px; font-size:1.15rem; font-weight:700;">{title}</h3>
        {evidence_section}
        {meaning_section}
        {action_section}
        <div style="margin-top:16px; padding-top:12px; border-top:1px dashed rgba(255,255,255,0.12); display:flex; justify-content:space-between; font-size:0.78rem; color:#8b949e;">
            <span>SOURCE DATASET: <b style="color:#c9d1d9;">{source}</b></span>
            <span>STATUS: <b style="color:#3fb950;">{status}</b></span>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# --- CSS / 3D Effects + Sidebar Redesign ---
# Load sidebar background as base64 once at module level
_sidebar_bg_b64 = get_image_base64("assets/sidebar_bg.jpg")

def inject_full_css(sidebar_bg_b64):
    sidebar_bg_style = ""
    if sidebar_bg_b64:
        sidebar_bg_style = f"""
        /* Sidebar background image */
        section[data-testid="stSidebar"] {{
            background-image: url("data:image/jpeg;base64,{sidebar_bg_b64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
            background-attachment: local !important;
            min-height: 100vh;
            padding: 0 !important;
        }}
        /* Dark glass overlay using ::before pseudo-element via wrapper */
        section[data-testid="stSidebar"] > div:first-child {{
            background-color: rgba(5, 8, 15, 0.72) !important;
            backdrop-filter: blur(2px) !important;
            min-height: 100vh;
            padding: 1rem 0.75rem !important;
        }}
        /* Sidebar scrollbar styling */
        section[data-testid="stSidebar"] ::-webkit-scrollbar {{ width: 4px; }}
        section[data-testid="stSidebar"] ::-webkit-scrollbar-track {{ background: transparent; }}
        section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,0.2); border-radius: 2px; }}
        /* Hide default Streamlit sidebar radio widget completely */
        section[data-testid="stSidebar"] .stRadio {{ display: none !important; }}
        /* Hide default sidebar separator lines */
        section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.1) !important; }}
        /* Sidebar text color overrides */
        section[data-testid="stSidebar"] label, 
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {{
            color: rgba(255,255,255,0.8) !important;
        }}
        /* Sidebar selectbox styling */
        section[data-testid="stSidebar"] .stSelectbox > div > div {{
            background-color: rgba(255,255,255,0.07) !important;
            border: 1px solid rgba(255,255,255,0.18) !important;
            border-radius: 10px !important;
            color: #fff !important;
        }}
        """

    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        
        html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
        
        /* ===== MAIN APP & MICRO-INTERACTIONS ===== */
        .stApp {{ background-color: #0d1117; color: #c9d1d9; }}
        
        button, div, a, input, select {{
            transition: background-color 200ms ease, border-color 200ms ease, box-shadow 200ms ease, transform 200ms ease, opacity 200ms ease !important;
        }}
        /* .prod-card: JS owns transform timing — do NOT let the global rule above
           apply a slow transition that fights requestAnimationFrame tilt updates */
        .prod-card {{
            transition: border-color 200ms ease, box-shadow 200ms ease !important;
        }}
        
        /* ===== TOP HEADER ===== */
        .top-header {{
            display: flex; justify-content: space-between; align-items: center;
            padding: 10px 20px; background-color: #161b22;
            border-bottom: 1px solid #30363d; margin-bottom: 20px; border-radius: 8px;
            overflow: hidden;
        }}
        .top-header h2 {{ margin: 0; font-size: 1.4rem; color: #ffffff; font-weight: 800; text-shadow: 0 1px 8px rgba(0,0,0,0.8); }}
        
        /* ===== KPI CARDS ===== */
        .metric-card {{
            background-color: #161b22; border-radius: 12px; padding: 20px 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.08);
            transition: transform 200ms ease, border-color 200ms ease, box-shadow 200ms ease !important;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(88,166,255,0.3);
            box-shadow: 0 6px 16px rgba(0,0,0,0.5);
        }}
        .metric-value {{ font-size: 2.2rem; font-weight: 800; color: #58a6ff; margin-bottom: 4px; }}
        .metric-label {{ font-size: 0.85rem; color: #8b949e; text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px; }}

        /* ===== DASHBOARD PRODUCT CARDS (Clean 3D Card Perspective) ===== */
        .prod-card-container {{ perspective: 900px; margin-bottom: 15px; }}
        .prod-card {{
            background-color: #161b22;
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            /* JS owns the transform; CSS transition only for border/shadow */
            transition: border-color 200ms ease, box-shadow 200ms ease !important;
            transform-style: preserve-3d;
            box-shadow: 0 4px 16px rgba(0,0,0,0.4);
            position: relative;
            height: 380px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            will-change: transform;
            /* overflow:visible is REQUIRED for 3D perspective to render correctly */
            overflow: visible;
            cursor: default;
        }}
        /* Blue border + glow state – toggled by JS classList */
        .prod-card.tilt-active {{
            border-color: #3b82f6 !important;
            box-shadow:
                0 16px 40px rgba(0,0,0,0.70),
                0 0 0 1px rgba(59,130,246,0.60),
                0 0 20px rgba(59,130,246,0.30),
                0 0 50px rgba(59,130,246,0.12) !important;
        }}
        .prod-img-container {{
            width: 100%; height: 160px; display: flex; align-items: center; justify-content: center;
            background: rgba(0,0,0,0.25); border-radius: 10px; margin-bottom: 14px;
            padding: 8px; overflow: hidden; border: 1px solid rgba(255,255,255,0.04);
        }}
        .prod-image {{ 
            max-width: 100%; max-height: 100%; width: auto; height: auto;
            object-fit: contain; border-radius: 6px;
        }}
        .prod-title {{ font-size: 1.15rem; color: #ffffff; font-weight: 700; margin-bottom: 10px; }}
        .prod-stats {{ font-size: 0.88rem; color: #8b949e; text-align: left; margin-bottom: 10px; }}
        
        /* ===== AI ELEMENTS & GLOW ===== */
        .ai-accent-card {{
            position: relative;
            background: linear-gradient(135deg, rgba(88, 166, 255, 0.10) 0%, rgba(31, 111, 235, 0.04) 100%);
            border: 1px solid rgba(88, 166, 255, 0.35) !important;
            box-shadow: 0 0 20px rgba(88, 166, 255, 0.12), 0 4px 16px rgba(0,0,0,0.3) !important;
            border-radius: 12px;
            transition: box-shadow 250ms ease, border-color 250ms ease !important;
        }}
        .ai-accent-card:hover {{
            box-shadow: 0 0 25px rgba(88, 166, 255, 0.22), 0 6px 20px rgba(0,0,0,0.4) !important;
            border-color: rgba(88, 166, 255, 0.55) !important;
        }}
        
        /* ===== COPILOT BUTTONS (main area) ===== */
        .main .stButton>button, [data-testid="stMain"] .stButton>button {{
            border-radius: 8px; font-weight: 600; border: 1px solid rgba(255,255,255,0.15); width: 100%;
            transition: all 200ms ease !important;
        }}
        .main .stButton>button:hover, [data-testid="stMain"] .stButton>button:hover {{
            border-color: rgba(88,166,255,0.5);
            background: rgba(88,166,255,0.1);
        }}

        /* ===== SIDEBAR BRANDING ===== */
        .sb-brand {{
            text-align: center;
            padding: 20px 8px 16px 8px;
            margin-bottom: 8px;
        }}
        .sb-brand-title {{
            font-size: 1.35rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: 2px;
            text-shadow: 0 0 20px rgba(200,170,100,0.5);
        }}
        .sb-brand-sub {{
            font-size: 0.72rem;
            color: rgba(200,200,200,0.65);
            letter-spacing: 1.5px;
            text-transform: uppercase;
            margin-top: 4px;
        }}
        .sb-brand-divider {{
            margin: 12px auto;
            border: none;
            height: 1px;
            background: linear-gradient(to right, transparent, rgba(200,170,100,0.5), transparent);
        }}
        
        /* ===== NAV SECTION LABEL ===== */
        .sb-nav-label {{
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 2px;
            color: rgba(255,255,255,0.35);
            text-transform: uppercase;
            padding: 0 4px;
            margin-bottom: 6px;
            margin-top: 4px;
        }}

        /* ===== CSS @property: allows animating the conic-gradient angle in-place ===== */
        @property --sb-angle {{
            syntax: '<angle>';
            initial-value: 0deg;
            inherits: false;
        }}

        /* Keyframe: only the gradient angle changes — element never moves */
        @keyframes sb-border-spin {{
            0%   {{ --sb-angle: 0deg;   }}
            100% {{ --sb-angle: 360deg; }}
        }}

        /* ===== SIDEBAR NAVIGATION BUTTONS ===== */
        /* Wrapper: stacking context for the ::before ring */
        section[data-testid="stSidebar"] .stButton {{
            position: relative !important;
            border-radius: 12px !important;
            isolation: isolate !important;
        }}

        /* ::before is the gradient ring, locked to the button's exact bounding box */
        section[data-testid="stSidebar"] .stButton::before {{
            content: '' !important;
            position: absolute !important;
            inset: -2px !important;           /* 2 px outside button on all four sides  */
            border-radius: 13px !important;    /* matches button's 12px + 1px bleed       */
            background: conic-gradient(
                from var(--sb-angle),
                #3b82f6,   /* blue   */
                #06b6d4,   /* cyan   */
                #8b5cf6,   /* violet */
                #ec4899,   /* pink   */
                #ef4444,   /* red    */
                #22c55e,   /* green  */
                #e2e8f0,   /* soft white */
                #3b82f6    /* back to blue */
            ) !important;
            -webkit-mask:
                linear-gradient(#fff 0 0) content-box,
                linear-gradient(#fff 0 0) !important;
            -webkit-mask-composite: xor !important;
                    mask-composite: exclude !important;
            padding: 2px !important;
            opacity: 0 !important;
            transition: opacity 0.30s ease !important;
            animation: sb-border-spin 2.4s linear infinite !important;
            animation-play-state: paused !important;
            z-index: 0 !important;
        }}

        /* On hover: reveal and start spinning */
        section[data-testid="stSidebar"] .stButton:hover::before {{
            opacity: 1 !important;
            animation-play-state: running !important;
        }}

        /* Button sits on top of the ::before ring */
        section[data-testid="stSidebar"] .stButton>button {{
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            padding: 10px 14px !important;
            margin-bottom: 5px !important;
            border-radius: 12px !important;
            background: rgba(255,255,255,0.05) !important;
            border: 1px solid rgba(255,255,255,0.12) !important;
            color: rgba(220,220,220,0.85) !important;
            font-size: 0.875rem !important;
            font-weight: 500 !important;
            font-family: 'Inter', sans-serif !important;
            cursor: pointer !important;
            transition: background 0.20s ease, color 0.20s ease,
                        border-color 0.20s ease, filter 0.20s ease, box-shadow 0.25s ease !important;
            backdrop-filter: blur(6px) !important;
            -webkit-backdrop-filter: blur(6px) !important;
            text-align: left !important;
            letter-spacing: 0.2px !important;
            line-height: 1.3 !important;
            min-height: 44px !important;
            position: relative !important;
            z-index: 1 !important;
            box-shadow: none !important;
        }}

        /* Subtle 1-2px visual lift/brightness transition on sidebar hover */
        section[data-testid="stSidebar"] .stButton>button:hover {{
            background: rgba(20,32,60,0.88) !important;
            border-color: transparent !important;
            color: #ffffff !important;
            filter: brightness(1.15) !important;
            box-shadow:
                0 0 14px rgba(59,130,246,0.22),
                0 0 28px rgba(139,92,246,0.12),
                0 4px 14px rgba(0,0,0,0.35) !important;
        }}

        section[data-testid="stSidebar"] .stButton>button:focus {{
            outline: none !important;
            box-shadow: 0 0 0 2px rgba(88,166,255,0.35) !important;
        }}

        /* Active nav button — visually distinct, subtle background, brighter text, restrained accent */
        section[data-testid="stSidebar"] .stButton[data-nav-active="true"]>button {{
            background: linear-gradient(90deg, rgba(31, 111, 235, 0.25) 0%, rgba(88, 166, 255, 0.12) 100%) !important;
            border-color: rgba(88, 166, 255, 0.6) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 10px rgba(31, 111, 235, 0.2), inset 0 0 12px rgba(88, 166, 255, 0.1) !important;
            border-left: 3px solid #58a6ff !important;
        }}
        
        /* ===== SIDEBAR INFO CARD ===== */
        .sb-info-card {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 11px;
            padding: 14px;
            margin-top: 10px;
            backdrop-filter: blur(6px);
        }}
        .sb-info-label {{ font-size: 0.65rem; color: rgba(255,255,255,0.4); text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 6px; font-weight: 700; }}
        .sb-info-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; }}
        .sb-info-key {{ font-size: 0.78rem; color: rgba(200,200,200,0.65); }}
        .sb-info-val {{ font-size: 0.78rem; color: rgba(255,255,255,0.9); font-weight: 600; }}
        .sb-ai-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #3fb950; margin-right: 5px; box-shadow: 0 0 6px #3fb950; }}
        
        {sidebar_bg_style}
    </style>
    """, unsafe_allow_html=True)

_sidebar_bg_b64 = get_image_base64("assets/sidebar_bg.jpg")
_header_bg_b64 = get_image_base64("assets/header_bg.jpg")
_copilot_bg_b64 = get_image_base64("assets/copilot_bg.jpg")
_apple_logo_b64 = get_image_base64("assets/apple_logo.jpg")
inject_full_css(_sidebar_bg_b64)


# --- State Management ---
if 'refresh_trigger' not in st.session_state: st.session_state.refresh_trigger = 0
if 'active_page' not in st.session_state: st.session_state.active_page = "Overview"
if 'selected_product' not in st.session_state: st.session_state.selected_product = "All Products"
if 'selected_model' not in st.session_state: st.session_state.selected_model = None
if 'gemini_api_key' not in st.session_state: st.session_state.gemini_api_key = os.getenv("GEMINI_API_KEY", "")

# --- Load Data ---
@st.cache_data(show_spinner=False)
def load_and_cache_data(trigger):
    try:
        return load_data()
    except:
        return pd.DataFrame()

df = load_and_cache_data(st.session_state.refresh_trigger)
if df.empty:
    from src.data_processing import _DEFAULT_CSV
    st.error(f"Dataset not found. Expected CSV at: `{_DEFAULT_CSV}`")
    st.stop()
# --- Top Header ---
_header_style = (
    f'background-image: linear-gradient(rgba(5,8,15,0.70), rgba(5,8,15,0.65)), '
    f'url("data:image/jpeg;base64,{_header_bg_b64}"); '
    'background-size: cover; background-position: center; background-repeat: no-repeat;'
    if _header_bg_b64 else 'background-color: #161b22;'
)
latest_date_str = df['service_date'].max().strftime('%b %d, %Y') if 'service_date' in df.columns and not df.empty else "Up to date"
_logo_circle_html = (
    f'<img src="data:image/jpeg;base64,{_apple_logo_b64}" '
    f'style="width:100%; height:100%; object-fit:contain; display:block; border-radius:50%;">'
    if _apple_logo_b64 else ''
)
st.markdown(f"""
<style>
    @keyframes appleLogoOrbit {{
        0%   {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    .apple-logo-ring-wrapper {{
        position: relative;
        width: 78px;
        height: 78px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    /* Rotating light ring — sits behind the logo via z-index */
    .apple-logo-ring-wrapper::before {{
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 50%;
        /* Conic gradient creates the "traveling light" look */
        background: conic-gradient(
            from 0deg,
            transparent 0deg,
            transparent 270deg,
            rgba(220,225,235,0.05) 300deg,
            rgba(200,210,225,0.15) 320deg,
            rgba(215,220,230,0.4) 335deg,
            rgba(235,240,250,0.85) 348deg,
            rgba(255,255,255,1) 356deg,
            rgba(235,240,250,0.85) 358deg,
            rgba(215,220,230,0.4) 359deg,
            transparent 360deg
        );
        animation: appleLogoOrbit 3s linear infinite;
        z-index: 1;
        /* Mask to create a thin ring from the gradient */
        -webkit-mask: radial-gradient(circle, transparent 64%, black 66%, black 100%);
                mask: radial-gradient(circle, transparent 64%, black 66%, black 100%);
    }}
    /* Subtle dim border underneath so the ring track is visible */
    .apple-logo-ring-wrapper::after {{
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 50%;
        border: 1.5px solid rgba(255,255,255,0.08);
        z-index: 0;
    }}
    /* The actual logo circle */
    .apple-logo-inner {{
        position: relative;
        z-index: 2;
        width: 72px;
        height: 72px;
        border-radius: 50%;
        overflow: hidden;
        background: #000000;
        display: flex;
        align-items: center;
        justify-content: center;
    }}
</style>
<div style="
    width: 100%;
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 10px 0 12px 0;
    margin: 0;
">
    <div class="apple-logo-ring-wrapper">
        <div class="apple-logo-inner">{_logo_circle_html}</div>
    </div>
</div>
<div class="top-header" style="{_header_style}">
    <h2>APPLECARE <span style="font-weight: 400; color: rgba(200,210,230,0.85);">| Service Intelligence</span></h2>
    <div style="display:flex; align-items:center; gap:18px;">
        <div style="display:flex; align-items:center; gap:6px; background:rgba(255,255,255,0.06); padding:4px 12px; border-radius:20px; border:1px solid rgba(255,255,255,0.12); font-size:0.8rem; color:rgba(200,225,255,0.85);">
            <span style="display:inline-block; width:7px; height:7px; border-radius:50%; background:#3fb950; box-shadow:0 0 6px #3fb950;"></span>
            <span>Latest service record: <b>{latest_date_str}</b></span>
        </div>
        <span style="color:rgba(255,255,255,0.85); font-size:1.1rem; cursor:pointer;" title="Notifications">🔔</span>
        <span style="color:rgba(255,255,255,0.85); font-size:1.1rem; cursor:pointer;" title="Settings">⚙️</span>
        <div style="background:#238636; border-radius:50%; width:32px; height:32px; display:flex; align-items:center; justify-content:center; color:white; font-weight:bold; font-size:0.9rem;">A</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar: Premium Glassmorphism Redesign ---
pages = [
    "Overview", "Failure Intelligence", "Product Intelligence", "Trends",
    "Forecast Center", "AI Service Copilot", "Service Records",
    "Add Record", "Import Data", "Reports"
]
nav_icons = {
    "Overview": "📊",
    "Failure Intelligence": "🧠",
    "Product Intelligence": "▦",
    "Trends": "📈",
    "Forecast Center": "🔮",
    "AI Service Copilot": "🤖",
    "Service Records": "📁",
    "Add Record": "＋",
    "Import Data": "⬆",
    "Reports": "📑",
}

# Branding
st.sidebar.markdown("""
<div class="sb-brand">
    <div class="sb-brand-title">APPLECARE</div>
    <div class="sb-brand-sub">Service Intelligence</div>
    <hr class="sb-brand-divider">
</div>
<div class="sb-nav-label">Navigation</div>
""", unsafe_allow_html=True)

# Real Streamlit nav buttons — styled directly via CSS (no decorative duplicate divs)
_active_page = st.session_state.active_page
_active_btn_css_parts = []
for _p in pages:
    if _p == _active_page:
        _safe_key = f"nav_{_p}".replace(" ", "_").replace("/", "_")
        _active_btn_css_parts.append(f"""
        .sb-active-marker-{_safe_key} + div[data-testid="stButton"] > button {{
            background: rgba(88,166,255,0.18) !important;
            border-color: rgba(88,166,255,0.6) !important;
            color: #7ec8ff !important;
            font-weight: 700 !important;
            box-shadow: 0 0 18px rgba(88,166,255,0.2), inset 0 0 8px rgba(88,166,255,0.07) !important;
            border-left: 3px solid #58a6ff !important;
        }}
        """)

if _active_btn_css_parts:
    st.sidebar.markdown(f"<style>{''.join(_active_btn_css_parts)}</style>", unsafe_allow_html=True)

for p in pages:
    is_active = (p == _active_page)
    icon = nav_icons.get(p, "•")
    label = f"{icon}  {p}"
    safe_key = f"nav_{p}".replace(" ", "_").replace("/", "_")
    if is_active:
        # Marker div immediately before the button for CSS adjacent sibling targeting
        st.sidebar.markdown(
            f'<div class="sb-active-marker-{safe_key}" style="display:none;"></div>',
            unsafe_allow_html=True
        )
    if st.sidebar.button(label, key=f"nav_{p}", use_container_width=True):
        st.session_state.active_page = p
        st.session_state.selected_model = None
        st.rerun()

page = st.session_state.active_page

# Info card
st.sidebar.markdown(f"""
<div class="sb-info-card">
    <div class="sb-info-label">Dataset</div>
    <div class="sb-info-row">
        <span class="sb-info-key">Records</span>
        <span class="sb-info-val">{len(df):,}</span>
    </div>
    <div class="sb-info-row">
        <span class="sb-info-key">AI Mode</span>
        <span class="sb-info-val"><span class="sb-ai-dot"></span>Connected</span>
    </div>
    <div class="sb-info-row">
        <span class="sb-info-key">Version</span>
        <span class="sb-info-val">Enterprise v2.1</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Filters
filtered_df = df.copy()
if page in ["Overview", "Trends", "Forecast Center", "Service Records", "Product Intelligence"]:
    st.sidebar.markdown("<div style='margin-top:12px; margin-bottom:4px;'><div class='sb-nav-label'>Filters</div></div>", unsafe_allow_html=True)
    products_list = ["All Products"] + list(df['product_category'].unique())
    idx = products_list.index(st.session_state.selected_product) if st.session_state.selected_product in products_list else 0
    st.session_state.selected_product = st.sidebar.selectbox("Product", products_list, index=idx, label_visibility="collapsed")
    if st.session_state.selected_product != "All Products":
        filtered_df = df[df['product_category'] == st.session_state.selected_product]

st.sidebar.markdown("<br><br>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='sb-nav-label'>🔑 AI Settings</div>", unsafe_allow_html=True)
# Hide the API key input if it's already set in the environment
if not os.getenv("GEMINI_API_KEY"):
    st.session_state.gemini_api_key = st.sidebar.text_input(
        "Google AI Studio API Key",
        value=st.session_state.gemini_api_key,
        type="password",
        help="Enter your Gemini API key to enable generative AI Copilot."
    )
else:
    st.sidebar.markdown("<div style='color:#3fb950; font-size:0.85rem;'>✅ API Key loaded from secure environment.</div>", unsafe_allow_html=True)

# ==========================================
# PAGE: OVERVIEW & SERVICE INTELLIGENCE
# ==========================================
if page == "Overview":
    st.markdown("### SERVICE INTELLIGENCE OVERVIEW")
    
    # --- Dynamic AI-Generated Insight Section ---
    top_failure_mode = df['failure_mode'].value_counts().idxmax() if not df.empty else "N/A"
    fail_mode_counts = df[df['failure_mode'] == top_failure_mode]
    top_fail_count = len(fail_mode_counts)
    top_fail_pct = (top_fail_count / len(df) * 100) if len(df) > 0 else 0
    highest_mode_product = fail_mode_counts['product_category'].value_counts().idxmax() if not fail_mode_counts.empty else "MacBook Pro"
    
    st.markdown(f"""
    <div class="ai-accent-card" style="padding: 20px; margin-bottom: 24px;">
        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;">
            <div style="display:flex; align-items:center; gap:8px; color:#58a6ff; font-weight:700; font-size:0.95rem; letter-spacing:0.5px;">
                <span>💡</span> <span>AI-GENERATED INSIGHT</span>
            </div>
            <span style="font-size:0.75rem; background:rgba(88,166,255,0.18); color:#7ec8ff; border:1px solid rgba(88,166,255,0.3); padding:2px 8px; border-radius:12px; font-weight:600;">Root Cause Mined</span>
        </div>
        <div style="font-size: 1.08rem; color: #f0f6fc; font-weight: 600; line-height: 1.5; margin-bottom: 12px;">
            "{top_failure_mode}-related failures account for <span style="color:#58a6ff; font-weight:800;">{top_fail_pct:.1f}%</span> of recorded failures ({top_fail_count:,} cases), with <span style="color:#79c0ff; font-weight:700;">{highest_mode_product}</span> showing the highest occurrence."
        </div>
        <div style="font-size: 0.88rem; color: #8b949e; margin-bottom: 14px;">
            <b style="color: #c9d1d9;">Recommended Action:</b> Prioritize {top_failure_mode.lower()} component inspection and identify recurring service-note patterns across recent batches.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Button to navigate directly to Root Cause / Product Intelligence
    ic1, _, _ = st.columns([1.5, 1, 1])
    with ic1:
        if st.button("View Root Cause →", key="btn_view_root_cause", use_container_width=True):
            st.session_state.selected_product = highest_mode_product
            st.session_state.active_page = "Product Intelligence"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # --- AI Service Copilot Entry Card ---
    st.markdown("""
    <div class="ai-accent-card" style="padding: 18px 22px; margin-bottom: 24px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <div style="font-weight:700; color:#ffffff; font-size:1.05rem; display:flex; align-items:center; gap:8px;">
                    <span>🤖</span> <span>AI SERVICE COPILOT</span>
                </div>
                <div style="font-size:0.85rem; color:#8b949e; margin-top:3px;">
                    Ask questions about your service records and failure patterns.
                </div>
                <div style="font-size:0.8rem; color:#58a6ff; margin-top:6px; font-style:italic;">
                    Example prompt: "What is the most common failure for MacBook Pro?"
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    cc1, _, _ = st.columns([1.5, 1, 1])
    with cc1:
        if st.button("Ask Copilot →", key="btn_ask_copilot_card", use_container_width=True):
            st.session_state.active_page = "AI Service Copilot"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### PRODUCT INTELLIGENCE CARDS")
    
    products_to_show = [
        {"name": "MacBook Pro", "display_name": "MacBook Pro", "img": "assets/MacBook_Pro.jpg"},
        {"name": "MacBook Air", "display_name": "MacBook Air", "img": "assets/MacBook_Air.jpg"},
        {"name": "iPhone", "display_name": "iPhone", "img": "assets/iPhone.jpg"},
        {"name": "iPad", "display_name": "iPad", "img": "assets/iPad.jpg"},
        {"name": "Apple Watch", "display_name": "Apple Watch / Smartwatch", "img": "assets/Apple_Watch.jpg"},
        {"name": "AirPods", "display_name": "Earbuds", "img": "assets/AirPods.jpg"}
    ]
    
    def render_card(prod, col):
        # Calculate dynamic stats
        p_df = df[df['product_category'] == prod['name']]
        cases = len(p_df)
        fail_rate = (cases / len(df) * 100) if len(df) > 0 else 0
        top_fail = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
        img_b64 = get_image_base64(prod['img'])
        img_src = f"data:image/jpeg;base64,{img_b64}" if img_b64 else ""
        
        display_title = prod.get('display_name', prod['name'])
        
        card_html = f"""
        <div class="prod-card-container">
            <div class="prod-card" style="padding: 18px;">
                <div class="prod-img-container">
                    <img class="prod-image" src="{img_src}" alt="{display_title}">
                </div>
                <div class="prod-title" style="font-size: 1.05rem; margin-bottom: 10px; height: 28px; display:flex; align-items:center; justify-content:center;">{display_title}</div>
                <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; text-align: left;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-size:0.8rem; color:#8b949e;">Service Cases</span>
                        <span style="font-size:0.95rem; font-weight:800; color:#58a6ff;">{cases:,}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-size:0.8rem; color:#8b949e;">Failure Rate</span>
                        <span style="font-size:0.85rem; font-weight:700; color:#c9d1d9;">{fail_rate:.1f}%</span>
                    </div>
                    <div style="width:100%; background:rgba(255,255,255,0.1); height:4px; border-radius:2px; margin-bottom:8px;">
                        <div style="width:{min(fail_rate*2.5, 100):.1f}%; background:#58a6ff; height:4px; border-radius:2px;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.8rem; color:#8b949e;">🔥 Top Failure</span>
                        <span style="font-size:0.82rem; font-weight:700; color:#f85149;">{top_fail}</span>
                    </div>
                </div>
            </div>
        </div>
        """
        with col:
            st.markdown(card_html, unsafe_allow_html=True)
            if st.button("View Intelligence →", key=f"btn_{prod['name']}", use_container_width=True):
                st.session_state.selected_product = prod['name']
                st.session_state.active_page = "Product Intelligence"
                st.rerun()

    # Top Row (3 items)
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    render_card(products_to_show[0], r1_c1)
    render_card(products_to_show[1], r1_c2)
    render_card(products_to_show[2], r1_c3)
    
    # Bottom Row (3 items)
    st.markdown("<br>", unsafe_allow_html=True)
    r2_c1, r2_c2, r2_c3 = st.columns(3)
    render_card(products_to_show[3], r2_c1)
    render_card(products_to_show[4], r2_c2)
    render_card(products_to_show[5], r2_c3)

    # ── 3-D tilt + blue-border hover ──────────────────────────────────────────
    # st.markdown strips BOTH inline event handlers AND <script> tags.
    # st.components.v1.html() creates a real iframe where JS executes freely.
    # From inside the iframe, window.parent.document accesses the Streamlit
    # page's actual DOM — this is the standard proven pattern for JS injection.
    import streamlit.components.v1 as components
    components.html("""
<script>
(function() {
    var MAX_ROT  = 5;
    var LIFT     = -5;
    var SCALE    = 1.03;
    var PERSP    = 900;
    var EASE_OUT = 'transform 350ms cubic-bezier(0.23,1,0.32,1), border-color 220ms ease, box-shadow 220ms ease';
    var EASE_ON  = 'border-color 150ms ease, box-shadow 150ms ease';

    function attachTilt(card) {
        if (card.__tiltOK) return;
        card.__tiltOK = true;

        var raf = null, rx = 0, ry = 0;

        function draw() {
            raf = null;
            card.style.transform =
                'perspective(' + PERSP + 'px) ' +
                'rotateX(' + rx.toFixed(2) + 'deg) ' +
                'rotateY(' + ry.toFixed(2) + 'deg) ' +
                'translateY(' + LIFT + 'px) ' +
                'scale(' + SCALE + ')';
        }

        card.addEventListener('mouseenter', function() {
            card.classList.add('tilt-active');
            card.style.transition = EASE_ON;
        });

        card.addEventListener('mousemove', function(e) {
            var r  = card.getBoundingClientRect();
            var cx = (e.clientX - r.left) / r.width  - 0.5;
            var cy = (e.clientY - r.top)  / r.height - 0.5;
            ry =  cx * MAX_ROT * 2;
            rx = -cy * MAX_ROT * 2;
            if (!raf) raf = requestAnimationFrame(draw);
        });

        card.addEventListener('mouseleave', function() {
            if (raf) { cancelAnimationFrame(raf); raf = null; }
            card.classList.remove('tilt-active');
            card.style.transition = EASE_OUT;
            card.style.transform =
                'perspective(' + PERSP + 'px) rotateX(0deg) rotateY(0deg) translateY(0px) scale(1)';
        });
    }

    function bindAll() {
        var doc = window.parent.document;
        doc.querySelectorAll('.prod-card').forEach(attachTilt);
    }

    /* Cards may not be in the DOM yet — poll until they appear */
    var tries = 0;
    function tryBind() {
        bindAll();
        tries++;
        if (tries < 30) setTimeout(tryBind, 300);
    }
    tryBind();

    /* Also watch the parent document for Streamlit re-renders */
    var observer = new MutationObserver(function() { bindAll(); });
    observer.observe(window.parent.document.body, { childList: true, subtree: true });
})();
</script>
""", height=0)
    # ── end 3-D tilt injection ─────────────────────────────────────────────────

    st.markdown("---")
    st.markdown("### EXECUTIVE OVERVIEW")
    kpis = get_kpis(filtered_df)
    total_records = kpis.get('total_records', 0)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Service Cases</div><div class='metric-value'>{total_records:,}</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Top Failure</div><div class='metric-value' style='color:#f85149; font-size:1.8rem;'>{kpis.get('top_failure', 'N/A')}</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Most Affected</div><div class='metric-value' style='color:#d29922; font-size:1.8rem;'>{kpis.get('top_product', 'N/A')}</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(plot_monthly_trend(filtered_df), use_container_width=True)


# ==========================================
# PAGE: AI SERVICE COPILOT (ChatGPT-Style)
# ==========================================
elif page == "AI Service Copilot":
    if 'copilot_messages' not in st.session_state:
        st.session_state.copilot_messages = []

    # --- Inject background & ChatGPT CSS styles for Copilot ---
    if _copilot_bg_b64:
        st.markdown(f"""
        <style>
        /* Copilot page main background */
        [data-testid="stAppViewContainer"] > section[data-testid="stMain"] {{
            background-image:
                linear-gradient(rgba(7, 11, 22, 0.76), rgba(7, 11, 22, 0.76)),
                url("data:image/jpeg;base64,{_copilot_bg_b64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
            background-attachment: local !important;
        }}
        [data-testid="stMain"] .block-container {{
            background: transparent !important;
            max-width: 900px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 6rem !important;
        }}
        /* Suggested Questions glass button styling */
        .copilot-suggest-btn > button {{
            background: rgba(15, 23, 42, 0.65) !important;
            border: 1px solid rgba(88, 166, 255, 0.3) !important;
            border-radius: 12px !important;
            color: #e2e8f0 !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            padding: 12px 16px !important;
            text-align: left !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
            transition: all 0.2s ease !important;
            min-height: 48px !important;
            width: 100% !important;
        }}
        .copilot-suggest-btn > button:hover {{
            background: rgba(30, 41, 59, 0.85) !important;
            border-color: #58a6ff !important;
            color: #ffffff !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 4px 16px rgba(88, 166, 255, 0.2) !important;
        }}
        /* Chat Input styling */
        [data-testid="stChatInput"] {{
            background: rgba(15, 23, 42, 0.85) !important;
            border: 1px solid rgba(88, 166, 255, 0.35) !important;
            border-radius: 14px !important;
            backdrop-filter: blur(16px) !important;
            box-shadow: 0 8px 32px rgba(0,0,0,0.5) !important;
        }}
        [data-testid="stChatInput"] textarea {{
            color: #ffffff !important;
            font-size: 0.95rem !important;
        }}
        /* Chat Message Styling */
        [data-testid="stChatMessage"] {{
            background: rgba(15, 23, 42, 0.7) !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 14px !important;
            margin-bottom: 12px !important;
            backdrop-filter: blur(10px) !important;
            padding: 16px !important;
        }}
        [data-testid="stChatMessage"][data-testid*="user"] {{
            background: rgba(30, 58, 138, 0.35) !important;
            border-color: rgba(99, 102, 241, 0.3) !important;
        }}
        </style>
        """, unsafe_allow_html=True)

    # --- Header ---
    c_head1, c_head2 = st.columns([4, 1])
    with c_head1:
        st.markdown("""
        <div style="margin-bottom: 16px;">
            <h2 style="color: #ffffff; font-weight: 800; font-size: 1.6rem; margin: 0; display: flex; align-items: center; gap: 10px;">
                <span>🤖</span> APPLECARE <span style="font-weight: 400; color: rgba(200,225,255,0.75);">| AI SERVICE COPILOT</span>
            </h2>
            <div style="color: rgba(200,225,255,0.7); font-size: 0.9rem; margin-top: 4px;">
                Ask questions about your service intelligence data.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c_head2:
        if st.session_state.copilot_messages:
            if st.button("🗑️ Clear Chat", key="btn_clear_chat", use_container_width=True):
                st.session_state.copilot_messages = []
                st.rerun()

    # Variable to capture clicked suggested question
    selected_suggested_q = None

    # --- Suggested Questions (Shown at top when empty or as shortcuts) ---
    if not st.session_state.copilot_messages:
        st.markdown("<div style='font-size:0.85rem; font-weight:700; color:#8b949e; margin-bottom:10px; letter-spacing:1px;'>SUGGESTED QUESTIONS</div>", unsafe_allow_html=True)
        sq_col1, sq_col2 = st.columns(2)
        with sq_col1:
            st.markdown('<div class="copilot-suggest-btn">', unsafe_allow_html=True)
            if st.button(" Which product has the highest failure rate?", key="sq1", use_container_width=True):
                selected_suggested_q = "Which product has the highest failure rate?"
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="copilot-suggest-btn">', unsafe_allow_html=True)
            if st.button(" Compare MacBook Pro and MacBook Air.", key="sq3", use_container_width=True):
                selected_suggested_q = "Compare MacBook Pro and MacBook Air."
            st.markdown('</div>', unsafe_allow_html=True)

        with sq_col2:
            st.markdown('<div class="copilot-suggest-btn">', unsafe_allow_html=True)
            if st.button(" Which product has the most service cases?", key="sq2", use_container_width=True):
                selected_suggested_q = "Which product has the most service cases?"
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="copilot-suggest-btn">', unsafe_allow_html=True)
            if st.button(" What is the most common failure mode?", key="sq4", use_container_width=True):
                selected_suggested_q = "What is the most common failure mode?"
            st.markdown("<br>", unsafe_allow_html=True)

    # --- Conversation Display Area ---
    for msg in st.session_state.copilot_messages:
        role = msg["role"]
        content = msg["content"]
        avatar = "👤" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(content)

    # --- Sticky Chat Input ---
    chat_input_text = st.chat_input("Ask about your service data...")
    
    prompt_to_process = chat_input_text or selected_suggested_q
    
    if prompt_to_process:
        # Add user prompt to message history
        st.session_state.copilot_messages.append({"role": "user", "content": prompt_to_process})
        
        # Display immediately in chat stream
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt_to_process)
            
        # Generate response from grounded data engine
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Analyzing service records..."):
                response_text = process_copilot_query(
                    prompt_to_process,
                    st.session_state.copilot_messages[:-1],
                    df,
                    st.session_state.gemini_api_key
                )
                st.markdown(response_text)
                
        # Append assistant response to history
        st.session_state.copilot_messages.append({"role": "assistant", "content": response_text})
        st.rerun()


# ==========================================
# PAGE: PRODUCT INTELLIGENCE
# ==========================================
elif page == "Product Intelligence":
    st.markdown("### ▦ PRODUCT INTELLIGENCE")
    
    all_prods = ["All Products"] + sorted(list(df['product_category'].unique()))
    idx_pi = all_prods.index(st.session_state.selected_product) if st.session_state.selected_product in all_prods else 0
    
    st.markdown("<div style='margin-bottom:6px; font-weight:600; font-size:0.9rem; color:#8b949e;'>Product:</div>", unsafe_allow_html=True)
    selected_prod = st.selectbox("Product:", all_prods, index=idx_pi, key="pi_page_prod_select", label_visibility="collapsed")
    if selected_prod != st.session_state.selected_product:
        st.session_state.selected_product = selected_prod
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.selected_model:
        model_info = get_single_model_details(df, st.session_state.selected_model)
        if model_info:
            st.markdown(f"#### Model Intelligence: {st.session_state.selected_model}")
            if st.button("← Back to Product", key="btn_back_prod"):
                st.session_state.selected_model = None
                st.rerun()
                
            st.markdown("<br>", unsafe_allow_html=True)
            
            # KPI Bar
            mk1, mk2, mk3, mk4, mk5 = st.columns(5)
            with mk1:
                st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Total Cases</div><div style='font-size:1.3rem; font-weight:800; color:#58a6ff; margin-top:2px;'>{model_info['cases']:,}</div></div>", unsafe_allow_html=True)
            with mk2:
                st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>In Warranty</div><div style='font-size:1.3rem; font-weight:800; color:#3fb950; margin-top:2px;'>{model_info['in_warranty']:,}</div></div>", unsafe_allow_html=True)
            with mk3:
                st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Out of Warranty</div><div style='font-size:1.3rem; font-weight:800; color:#f85149; margin-top:2px;'>{model_info['out_of_warranty']:,}</div></div>", unsafe_allow_html=True)
            with mk4:
                st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Top Failure</div><div style='font-size:1.0rem; font-weight:800; color:#f85149; margin-top:2px;'>{model_info['top_failure']}</div></div>", unsafe_allow_html=True)
            with mk5:
                st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Avg Cases/Mo</div><div style='font-size:1.3rem; font-weight:800; color:#c9d1d9; margin-top:2px;'>{model_info['avg_monthly']:.1f}</div></div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            
            # Monthly Cases
            st.markdown("#### Monthly Service Cases")
            fig_monthly = plot_monthly_trend_with_warranty(model_info['model_df'])
            if fig_monthly:
                st.plotly_chart(fig_monthly, use_container_width=True)
                
            # Distribution Charts
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Warranty Status")
                fig_war = plot_warranty_distribution(model_info['model_df'])
                if fig_war:
                    st.plotly_chart(fig_war, use_container_width=True)
            with c2:
                st.markdown("#### Failure Modes")
                fig_fail = plot_failure_distribution(model_info['model_df'])
                if fig_fail:
                    st.plotly_chart(fig_fail, use_container_width=True)
                    
            st.markdown("#### Verified Model Insight")
            st.markdown(f"""
            <div style="background: rgba(88, 166, 255, 0.08); border: 1px solid rgba(88, 166, 255, 0.3); border-radius: 10px; padding: 18px; line-height: 1.5; color: #f0f6fc; font-size: 0.98rem; font-weight: 500;">
                <span style="font-weight:700; color:#58a6ff;">💡 DATASET INSIGHT:</span> {model_info['insight']}
            </div>
            """, unsafe_allow_html=True)
            
    else:
        if selected_prod == "All Products":
            st.markdown("#### Product Comparison Overview")
            st.dataframe(get_product_intelligence(df), use_container_width=True, hide_index=True)
        else:
            prod_info = get_single_product_details(df, selected_prod)
            if prod_info:
                st.markdown(f"#### Product Intelligence: {selected_prod}")
                
                # KPI Bar
                pk1, pk2, pk3, pk4, pk5 = st.columns(5)
                with pk1:
                    st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Service Cases</div><div style='font-size:1.3rem; font-weight:800; color:#58a6ff; margin-top:2px;'>{prod_info['cases']:,}</div></div>", unsafe_allow_html=True)
                with pk2:
                    st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Failure Rate</div><div style='font-size:1.3rem; font-weight:800; color:#c9d1d9; margin-top:2px;'>{prod_info['failure_rate']:.1f}%</div></div>", unsafe_allow_html=True)
                with pk3:
                    st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Top Failure</div><div style='font-size:1.1rem; font-weight:800; color:#f85149; margin-top:2px;'>{prod_info['top_failure']}</div></div>", unsafe_allow_html=True)
                with pk4:
                    st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Trend</div><div style='font-size:1.1rem; font-weight:800; color:#79c0ff; margin-top:2px;'>{prod_info['trend']}</div></div>", unsafe_allow_html=True)
                with pk5:
                    status_color = "#f85149" if prod_info['risk_status'] == "Attention" else "#3fb950"
                    st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Risk Status</div><div style='font-size:1.1rem; font-weight:800; color:{status_color}; margin-top:2px;'>{prod_info['risk_status']}</div></div>", unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"#### {selected_prod} Models")
                
                # Model Cards Grid
                models = prod_info['product_df']['product_model'].unique()
                cols = st.columns(3)
                for idx, model_name in enumerate(models):
                    m_info = get_single_model_details(df, model_name)
                    if m_info:
                        card_html = f"""
                        <div class='metric-card' style='padding:16px; margin-bottom:16px;'>
                            <div style='font-size:1.05rem; font-weight:700; color:#ffffff; margin-bottom:12px;'>{model_name}</div>
                            <div style='display:flex; justify-content:space-between; margin-bottom:6px;'>
                                <span style='font-size:0.8rem; color:#8b949e;'>Total Cases</span>
                                <span style='font-size:0.9rem; font-weight:600; color:#58a6ff;'>{m_info['cases']:,}</span>
                            </div>
                            <div style='display:flex; justify-content:space-between; margin-bottom:6px;'>
                                <span style='font-size:0.8rem; color:#8b949e;'>In Warranty</span>
                                <span style='font-size:0.9rem; font-weight:600; color:#3fb950;'>{m_info['in_warranty']:,}</span>
                            </div>
                            <div style='display:flex; justify-content:space-between; margin-bottom:6px;'>
                                <span style='font-size:0.8rem; color:#8b949e;'>Out of Warranty</span>
                                <span style='font-size:0.9rem; font-weight:600; color:#f85149;'>{m_info['out_of_warranty']:,}</span>
                            </div>
                            <div style='display:flex; justify-content:space-between; margin-bottom:12px;'>
                                <span style='font-size:0.8rem; color:#8b949e;'>Top Failure</span>
                                <span style='font-size:0.8rem; font-weight:600; color:#d29922;'>{m_info['top_failure']}</span>
                            </div>
                        </div>
                        """
                        with cols[idx % 3]:
                            st.markdown(card_html, unsafe_allow_html=True)
                            if st.button(f"View {model_name} Analytics", key=f"btn_model_{idx}"):
                                st.session_state.selected_model = model_name
                                st.rerun()
                                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Model Comparison Table")
                comp_table = get_model_comparison_table(prod_info['product_df'])
                st.dataframe(comp_table, use_container_width=True, hide_index=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Failure Mode Distribution")
                st.plotly_chart(plot_failure_distribution(prod_info['product_df']), use_container_width=True)
                
                st.markdown("#### Verified Product Insight")
                st.markdown(f"""
                <div style="background: rgba(88, 166, 255, 0.08); border: 1px solid rgba(88, 166, 255, 0.3); border-radius: 10px; padding: 18px; line-height: 1.5; color: #f0f6fc; font-size: 0.98rem; font-weight: 500;">
                    <span style="font-weight:700; color:#58a6ff;">💡 DATASET INSIGHT:</span> {prod_info['insight']}
                </div>
                """, unsafe_allow_html=True)



# ==========================================
# PAGE: ADD RECORD
# ==========================================
elif page == "Add Record":
    st.markdown("### + Add Service Record")
    
    c1, c2 = st.columns(2)
    with c1:
        case_id = st.text_input("Customer/Case ID", value=f"CASE-{uuid.uuid4().hex[:6].upper()}")
        prod_cat = st.selectbox("Product Category", df['product_category'].unique())
        
        # Filter models dynamically
        available_models = df[df['product_category'] == prod_cat]['product_model'].unique()
        prod_model = st.selectbox("Product Model", available_models)
        
        service_date = st.date_input("Service Date", datetime.today())
        serial_range = st.text_input("Serial Number")
        
    with c2:
        failure_mode = st.selectbox("Failure Mode", df['failure_mode'].unique())
        warranty_status = st.selectbox("Warranty Status", ["In Warranty", "Out of Warranty"])
        service_outcome = st.selectbox("Service Outcome", ["Repaired", "Replaced", "Returned Unrepaired", "Pending Parts"])
        priority = st.selectbox("Severity", ["Low", "Medium", "High", "Critical"])
        status = st.selectbox("Repair Status", ["Open", "In Progress", "Resolved"])
        delay_reason = st.selectbox("Delay Reason", ["None", "Awaiting Customer Approval", "Part Backordered", "Escalated to Engineering"])
        
    service_note = st.text_area("Symptom Note", height=80)
    fix_note = st.text_area("Fix/Action Taken", height=80)
    
    if st.button("Save Record", use_container_width=True):
        if not prod_model or not service_note:
            st.error("Missing required fields.")
        else:
            new_record = {
                "record_id": case_id,
                "product_category": prod_cat,
                "product_model": prod_model,
                "serial_range": serial_range,
                "service_date": service_date.strftime("%Y-%m-%d"),
                "symptom_text": service_note,
                "fix_text": fix_note,
                "failure_mode": failure_mode,
                "warranty_status": warranty_status,
                "service_outcome": service_outcome,
                "delay_reason": delay_reason,
                "severity": priority,
                "repair_status": status
            }
            append_record(new_record)
            st.session_state.refresh_trigger += 1
            st.success(f"Record {case_id} saved successfully!")
            st.rerun()

# ==========================================
# PAGE: IMPORT DATA
# ==========================================
elif page == "Import Data":
    st.markdown("### 📤 Import Service Records")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            new_data = pd.read_csv(uploaded_file)
            st.success(f"{len(new_data)} records detected.")
            if st.button("Import Records"):
                append_dataframe(new_data)
                st.session_state.refresh_trigger += 1
                st.success("Imported successfully!")
        except Exception as e:
            st.error(f"Error: {e}")

# ==========================================
# OTHER PAGES (Trends, Forecast, Records, Failure)
# ==========================================
elif page == "Failure Intelligence":
    st.markdown("### 🧠 Failure Intelligence")
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(plot_failure_distribution(df), use_container_width=True)
    with c2: st.plotly_chart(plot_top_failures_horizontal(df), use_container_width=True)

elif page == "Trends":
    st.markdown("### 📈 TREND ANALYSIS")
    
    # 1. Dynamically obtain unique products from the dataset
    all_dataset_products = sorted(list(df['product_category'].unique()))
    trend_filter_options = ["All Products"] + all_dataset_products
    
    # Ensure current filter selection is tracked seamlessly
    if 'trend_product' not in st.session_state or st.session_state.trend_product not in trend_filter_options:
        st.session_state.trend_product = st.session_state.selected_product if st.session_state.selected_product in trend_filter_options else "All Products"
    
    # Product filter control (Horizontal Tab Buttons)
    st.markdown("<div style='margin-bottom: 12px; font-size: 0.85rem; font-weight: 600; color: #8b949e;'>Filter Trend by Product:</div>", unsafe_allow_html=True)
    
    cols = st.columns(len(trend_filter_options))
    for i, prod_name in enumerate(trend_filter_options):
        with cols[i]:
            is_selected = (st.session_state.trend_product == prod_name)
            btn_label = f"✓ {prod_name}" if is_selected else prod_name
            if st.button(btn_label, key=f"trend_btn_{prod_name}", use_container_width=True):
                st.session_state.trend_product = prod_name
                st.session_state.selected_product = prod_name
                st.rerun()

    # Filter data dynamically based on selection
    selected_trend_prod = st.session_state.trend_product
    if selected_trend_prod == "All Products":
        trend_df = df.copy()
        chart_title = "All Products — Monthly Service Cases"
    else:
        trend_df = df[df['product_category'] == selected_trend_prod].copy()
        chart_title = f"{selected_trend_prod} — Monthly Service Cases"

    # Calculate actual summary metrics from dataset
    total_cases = len(trend_df)
    if not trend_df.empty and 'year_month' in trend_df.columns:
        monthly_counts = trend_df.groupby('year_month').size()
        peak_month = monthly_counts.idxmax() if not monthly_counts.empty else "N/A"
        peak_cases = monthly_counts.max() if not monthly_counts.empty else 0
    else:
        peak_month = "N/A"
        peak_cases = 0

    # Summary KPI Bar
    st.markdown("<br>", unsafe_allow_html=True)
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Selected Product</div><div style='font-size:1.1rem; font-weight:800; color:#ffffff; margin-top:2px;'>{selected_trend_prod}</div></div>", unsafe_allow_html=True)
    with sc2:
        st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Total Cases</div><div style='font-size:1.1rem; font-weight:800; color:#58a6ff; margin-top:2px;'>{total_cases:,}</div></div>", unsafe_allow_html=True)
    with sc3:
        st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Peak Month</div><div style='font-size:1.1rem; font-weight:800; color:#79c0ff; margin-top:2px;'>{peak_month}</div></div>", unsafe_allow_html=True)
    with sc4:
        st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Peak Cases</div><div style='font-size:1.1rem; font-weight:800; color:#f85149; margin-top:2px;'>{peak_cases:,}</div></div>", unsafe_allow_html=True)

    # Plot dynamic monthly graph
    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(plot_monthly_trend(trend_df, title=chart_title), use_container_width=True)
    
    # Anomaly alerts
    anomalies = detect_anomalies(trend_df)
    if anomalies:
        for a in anomalies:
            st.warning(f"Spike Detected: {a['failure_mode']} for {a['product_category']} in {a['year_month']}")

elif page == "Forecast Center":
    st.markdown("### 🔮 FORECAST CENTER")
    st.markdown("<div style='font-size:0.88rem; color:#8b949e; margin-bottom:16px;'>Product-specific predictive intelligence engine powered by historical service patterns.</div>", unsafe_allow_html=True)
    
    # 1. Product Selection Controls (using normalized dataset options)
    fc_product_options = ["All Products"] + sorted(list(df['product_category'].unique()))
    
    if 'forecast_product' not in st.session_state or st.session_state.forecast_product not in fc_product_options:
        st.session_state.forecast_product = st.session_state.selected_product if st.session_state.selected_product in fc_product_options else "All Products"
        
    fc_c1, fc_c2, fc_c3 = st.columns([2.5, 2, 1.5])
    
    with fc_c1:
        idx_fc = fc_product_options.index(st.session_state.forecast_product) if st.session_state.forecast_product in fc_product_options else 0
        selected_fc_product = st.selectbox("Product Category", fc_product_options, index=idx_fc, key="fc_prod_select")
        st.session_state.forecast_product = selected_fc_product
        st.session_state.selected_product = selected_fc_product
        
    with fc_c2:
        forecast_period = st.radio("Forecast Period", [6, 12], index=0, horizontal=True, key="fc_period_select")
        
    with fc_c3:
        st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
        generate_btn = st.button("Generate Forecast ✨", use_container_width=True, key="fc_generate_btn")

    # Filter data dynamically for forecasting
    if selected_fc_product == "All Products":
        fc_df = df.copy()
        chart_title = f"All Products — {forecast_period} Month Service Forecast"
    else:
        fc_df = df[df['product_category'] == selected_fc_product].copy()
        chart_title = f"{selected_fc_product} — {forecast_period} Month Service Forecast"

    # Run product-specific forecasting model
    res = forecast_service_cases(fc_df, months_ahead=forecast_period)
    
    if res and not res[0].empty:
        forecast_df, trend_df = res
        
        # Calculate summary metrics dynamically
        total_predicted = forecast_df['predicted_cases'].sum()
        avg_monthly = forecast_df['predicted_cases'].mean()
        peak_forecast_row = forecast_df.loc[forecast_df['predicted_cases'].idxmax()]
        peak_month = peak_forecast_row['year_month']
        peak_cases = peak_forecast_row['predicted_cases']
        
        # Display Forecast Summary Cards
        st.markdown("<br>", unsafe_allow_html=True)
        f_c1, f_c2, f_c3, f_c4 = st.columns(4)
        with f_c1:
            st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Selected Product</div><div style='font-size:1.05rem; font-weight:800; color:#ffffff; margin-top:2px;'>{selected_fc_product}</div></div>", unsafe_allow_html=True)
        with f_c2:
            st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Predicted Total ({forecast_period}M)</div><div style='font-size:1.1rem; font-weight:800; color:#fca311; margin-top:2px;'>{total_predicted:,} cases</div></div>", unsafe_allow_html=True)
        with f_c3:
            st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Avg Monthly Cases</div><div style='font-size:1.1rem; font-weight:800; color:#58a6ff; margin-top:2px;'>{avg_monthly:.1f}</div></div>", unsafe_allow_html=True)
        with f_c4:
            st.markdown(f"<div class='metric-card' style='padding:14px 18px;'><div class='metric-label' style='font-size:0.75rem;'>Expected Peak Month</div><div style='font-size:1.05rem; font-weight:800; color:#79c0ff; margin-top:2px;'>{peak_month} ({peak_cases:,})</div></div>", unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(plot_forecast(trend_df, forecast_df, title=chart_title), use_container_width=True)
        
        # Display tabular forecast details
        with st.expander("📋 Detailed Monthly Forecast Values"):
            st.dataframe(
                forecast_df[['year_month', 'predicted_cases', 'lower_bound', 'upper_bound']].rename(columns={
                    'year_month': 'Month',
                    'predicted_cases': 'Predicted Cases',
                    'lower_bound': 'Lower Bound (Min)',
                    'upper_bound': 'Upper Bound (Max)'
                }),
                use_container_width=True,
                hide_index=True
            )
    else:
        st.warning(f"Insufficient historical data to generate a reliable forecast for {selected_fc_product}.")

elif page == "Service Records":
    st.markdown("### 📁 Service Records")
    
    with st.expander("🔍 Filters", expanded=True):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            f_prod = st.selectbox("Product", ["All"] + list(df['product_category'].unique()))
            f_model_options = ["All"] + list(df[df['product_category'] == f_prod]['product_model'].unique()) if f_prod != "All" else ["All"]
            f_model = st.selectbox("Model", f_model_options)
        with fc2:
            f_war = st.selectbox("Warranty Status", ["All", "In Warranty", "Out of Warranty"])
            f_fail = st.selectbox("Failure Mode", ["All"] + list(df['failure_mode'].unique()))
        with fc3:
            f_out_options = ["All"] + list(df['service_outcome'].unique()) if 'service_outcome' in df.columns else ["All"]
            f_out = st.selectbox("Service Outcome", f_out_options)
            
    filtered = df.copy()
    if f_prod != "All": filtered = filtered[filtered['product_category'] == f_prod]
    if f_model != "All": filtered = filtered[filtered['product_model'] == f_model]
    if f_war != "All": filtered = filtered[filtered['warranty_status'] == f_war]
    if f_fail != "All": filtered = filtered[filtered['failure_mode'] == f_fail]
    if f_out != "All" and 'service_outcome' in filtered.columns: filtered = filtered[filtered['service_outcome'] == f_out]
    
    disp_cols = ['record_id', 'service_date', 'product_category', 'product_model', 'failure_mode', 'warranty_status', 'service_outcome', 'repair_status']
    available_cols = [c for c in disp_cols if c in filtered.columns]
    
    st.markdown(f"**Showing {len(filtered):,} records**")
    st.dataframe(filtered[available_cols], use_container_width=True, hide_index=True)

elif page == "Reports":
    st.markdown("### 📑 Reports")
    st.download_button("Download Dataset", data=df.to_csv(index=False).encode('utf-8'), file_name='full.csv', mime='text/csv')
