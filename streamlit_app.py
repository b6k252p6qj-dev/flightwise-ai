"""FlightWise AI — Conversation-First Autonomous AI Travel Agent (Streamlit).

Strictly preserves design-system/flightwise-ai/MASTER.md (UI/UX Pro Max:
Minimalism & Swiss Style, 3-Step Funnel, Poppins + Open Sans, Sky Blue +
Booking Orange palette, SVG icons, zero emojis, accessible focus & motion).
"""

from __future__ import annotations

import html
import os
import re
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

import flight_agent as agent
from travel_assistant import (
    PRIORITY_LABELS,
    AssistantReply,
    FlightWiseAssistant,
    TravelState,
    format_duration,
    format_price,
)


# =============================================================================
# PAGE CONFIGURATION & ENVIRONMENT
# =============================================================================

st.set_page_config(
    page_title="FlightWise AI — AI Travel Agent",
    layout="wide",
    initial_sidebar_state="collapsed",
)

agent.load_local_env()


def sync_streamlit_secrets():
    """Safely load configured Streamlit Cloud secrets into os.environ without exposing values."""
    allowed_keys = (
        "DRCT_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
    )
    try:
        secrets_obj = st.secrets
        sources = [secrets_obj]
        for section in ("secrets", "env", "general"):
            if section in secrets_obj and hasattr(secrets_obj[section], "__contains__"):
                sources.append(secrets_obj[section])
        for src in sources:
            for key in allowed_keys:
                if key not in os.environ and key in src:
                    val = str(src[key]).strip()
                    if val:
                        os.environ[key] = val
    except Exception:
        # Local runs without .streamlit/secrets.toml use .env cleanly
        pass


sync_streamlit_secrets()


# =============================================================================
# LUCIDE-STYLE SVG ICONS (NO EMOJIS PER MASTER.MD)
# =============================================================================

ICONS: Dict[str, str] = {
    "plane": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M17.8 19.2 16 11l3.5-3.5C21 6 21.5 4 21 3c-1-.5-3 0-4.5 1.5L13 8 4.8 6.2c-.5-.1-.9.1-1.1.5l-.3.5c-.2.5-.1 1 .3 1.3L9 12l-2 3H4l-1 1 3 2 2 3 1-1v-3l3-2 3.5 5.3c.3.4.8.5 1.3.3l.5-.2c.4-.3.6-.7.5-1.2z"/>'
        "</svg>"
    ),
    "sparkles": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
        "</svg>"
    ),
    "cpu": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
        "</svg>"
    ),
    "wrench": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>'
        "</svg>"
    ),
    "clock": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'
        "</svg>"
    ),
    "luggage": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M6 20h0a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h0"/>'
        '<path d="M8 18V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v14"/>'
        '<path d="M10 20h4"/><circle cx="16" cy="20" r="2"/><circle cx="8" cy="20" r="2"/>'
        "</svg>"
    ),
    "check": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M20 6 9 17l-5-5"/>'
        "</svg>"
    ),
    "alert": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
        "</svg>"
    ),
    "user": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>'
        "</svg>"
    ),
    "layers": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>'
        "</svg>"
    ),
}


def icon(name: str) -> str:
    return f'<span class="fw-icon">{ICONS.get(name, "")}</span>'


# =============================================================================
# DESIGN SYSTEM CSS (STRICTLY FOLLOWING design-system/flightwise-ai/MASTER.md)
# =============================================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@300;400;500;600;700&family=Poppins:wght@400;500;600;700&display=swap');

    :root {
        --color-primary: #1E3A8A;
        --color-on-primary: #FFFFFF;
        --color-secondary: #3B82F6;
        --color-on-secondary: #000000;
        --color-accent: #EA580C;
        --color-on-accent: #000000;
        --color-background: #EFF6FF;
        --color-foreground: #1E40AF;
        --color-card: #FFFFFF;
        --color-card-foreground: #1E40AF;
        --color-muted: #E9EEF5;
        --color-muted-foreground: #475569;
        --color-border: #BFDBFE;
        --color-destructive: #DC2626;
        --color-on-destructive: #FFFFFF;
        --color-ring: #1E3A8A;

        --space-xs: 4px;
        --space-sm: 8px;
        --space-md: 16px;
        --space-lg: 24px;
        --space-xl: 32px;

        --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.05);
        --shadow-md: 0 4px 6px rgba(0, 0, 0, 0.08);
        --shadow-lg: 0 10px 15px rgba(0, 0, 0, 0.10);
    }

    html, body, [class*="st-"] {
        font-family: 'Open Sans', sans-serif;
        color: #0F172A;
    }

    h1, h2, h3, h4, .fw-heading {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: var(--color-background);
    }

    header[data-testid="stHeader"] {
        background: rgba(239, 246, 255, 0.96);
        border-bottom: 1px solid var(--color-border);
    }

    .block-container {
        max-width: 1380px;
        padding-top: 1.4rem;
        padding-bottom: 5.5rem;
    }

    .fw-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        vertical-align: middle;
        flex-shrink: 0;
    }

    /* Header & 3-Step Funnel */
    .fw-topbar {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 20px;
        box-shadow: var(--shadow-md);
    }

    .fw-topbar-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        flex-wrap: wrap;
    }

    .fw-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .fw-brand-mark {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: var(--color-primary);
        color: var(--color-on-primary);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: var(--shadow-sm);
    }

    .fw-brand h1 {
        color: var(--color-primary);
        font-size: clamp(20px, 2vw, 26px);
        line-height: 1.15;
        margin: 0;
        font-weight: 700;
    }

    .fw-brand p {
        color: var(--color-muted-foreground);
        font-size: 13px;
        margin: 2px 0 0 0;
    }

    .fw-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        border: 1px solid var(--color-border);
        background: var(--color-background);
        color: var(--color-primary);
    }

    .fw-status-pill.is-fallback {
        background: #FEF3C7;
        border-color: #F59E0B;
        color: #78350F;
    }

    .fw-status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #16A34A;
        display: inline-block;
    }

    .fw-status-pill.is-fallback .fw-status-dot {
        background: #D97706;
    }

    .fw-funnel {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-top: 14px;
        padding-top: 14px;
        border-top: 1px solid var(--color-muted);
    }

    .fw-step {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 9px 12px;
        border-radius: 10px;
        border: 1px solid var(--color-muted);
        background: #F8FAFC;
        transition: border-color 200ms ease, background 200ms ease;
    }

    .fw-step.is-active {
        border-color: var(--color-primary);
        background: var(--color-background);
    }

    .fw-step.is-done {
        border-color: #93C5FD;
        background: #F0F9FF;
    }

    .fw-step-num {
        width: 24px;
        height: 24px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 700;
        background: var(--color-muted);
        color: var(--color-muted-foreground);
        flex-shrink: 0;
    }

    .fw-step.is-active .fw-step-num,
    .fw-step.is-done .fw-step-num {
        background: var(--color-primary);
        color: var(--color-on-primary);
    }

    .fw-step-title {
        font-family: 'Poppins', sans-serif;
        font-size: 12.5px;
        font-weight: 600;
        color: var(--color-primary);
        line-height: 1.2;
    }

    .fw-step-sub {
        font-size: 11.5px;
        color: var(--color-muted-foreground);
    }

    /* Agent Welcome Hero (Landing State) */
    .fw-welcome {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 16px;
        padding: 32px 28px;
        margin-bottom: 18px;
        box-shadow: var(--shadow-md);
    }

    .fw-welcome h2 {
        color: var(--color-primary);
        font-size: clamp(24px, 2.5vw, 32px);
        line-height: 1.2;
        margin: 0 0 8px 0;
    }

    .fw-welcome p {
        color: var(--color-muted-foreground);
        font-size: 15px;
        line-height: 1.6;
        margin: 0;
        max-width: 760px;
    }

    .fw-cap-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-top: 20px;
    }

    .fw-cap-card {
        background: var(--color-background);
        border: 1px solid var(--color-border);
        border-radius: 12px;
        padding: 14px 16px;
    }

    .fw-cap-card h4 {
        color: var(--color-primary);
        font-size: 13.5px;
        margin: 8px 0 4px 0;
    }

    .fw-cap-card p {
        color: var(--color-muted-foreground);
        font-size: 12.5px;
        line-height: 1.45;
        margin: 0;
    }

    /* Panel Headings */
    .fw-panel-title {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-family: 'Poppins', sans-serif;
        font-size: 17px;
        font-weight: 700;
        color: var(--color-primary);
        margin: 0;
    }

    /* Conversation Bubbles */
    .fw-msg {
        display: flex;
        gap: 10px;
        margin-bottom: 14px;
        align-items: flex-start;
    }

    .fw-msg.is-user {
        flex-direction: row-reverse;
    }

    .fw-avatar {
        width: 32px;
        height: 32px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
    }

    .fw-avatar.is-assistant {
        background: var(--color-primary);
        color: var(--color-on-primary);
    }

    .fw-avatar.is-user {
        background: #DBEAFE;
        color: var(--color-primary);
        border: 1px solid var(--color-border);
    }

    .fw-bubble {
        max-width: 88%;
        padding: 13px 16px;
        border-radius: 14px;
        font-size: 14px;
        line-height: 1.6;
        border: 1px solid var(--color-border);
        background: var(--color-card);
        color: #0F172A;
        box-shadow: var(--shadow-sm);
    }

    .fw-msg.is-user .fw-bubble {
        background: var(--color-primary);
        color: var(--color-on-primary);
        border-color: var(--color-primary);
    }

    .fw-bubble-meta {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-top: 10px;
        flex-wrap: wrap;
    }

    .fw-meta-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 999px;
        background: var(--color-muted);
        color: #334155;
        font-weight: 600;
        font-size: 11px;
    }

    /* Active Memory Context Strip */
    .fw-memory-bar {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        padding: 10px 14px;
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 12px;
        margin-bottom: 14px;
        font-size: 12.5px;
    }

    .fw-memory-label {
        font-weight: 700;
        color: var(--color-primary);
        margin-right: 4px;
    }

    /* KPI Strip */
    .fw-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }

    .fw-kpi {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: var(--shadow-sm);
    }

    .fw-kpi-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--color-muted-foreground);
        margin-bottom: 4px;
    }

    .fw-kpi-value {
        font-family: 'Poppins', sans-serif;
        font-size: 17px;
        font-weight: 700;
        color: var(--color-primary);
        line-height: 1.2;
    }

    .fw-kpi-sub {
        font-size: 12px;
        color: var(--color-muted-foreground);
        margin-top: 2px;
    }

    /* Flight Offer Cards */
    .fw-flight-card {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
        box-shadow: var(--shadow-md);
        transition: border-color 200ms ease, box-shadow 200ms ease;
    }

    .fw-flight-card:hover {
        border-color: var(--color-secondary);
        box-shadow: var(--shadow-lg);
    }

    .fw-flight-card.is-top {
        border: 2px solid var(--color-primary);
    }

    .fw-badge-row {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
        margin-bottom: 12px;
    }

    .fw-rank-pill {
        background: var(--color-primary);
        color: var(--color-on-primary);
        font-family: 'Poppins', sans-serif;
        font-size: 12px;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 6px;
    }

    .fw-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 600;
        background: var(--color-background);
        color: var(--color-primary);
        border: 1px solid var(--color-border);
    }

    .fw-badge.is-accent {
        background: #FFEDD5;
        border-color: #FB923C;
        color: #7C2D12;
    }

    .fw-badge.is-ok {
        background: #DCFCE7;
        border-color: #86EFAC;
        color: #14532D;
    }

    .fw-badge.is-over {
        background: #FEE2E2;
        border-color: #FCA5A5;
        color: #7F1D1D;
    }

    .fw-card-main {
        display: grid;
        grid-template-columns: 1.7fr 1fr;
        gap: 16px;
        align-items: center;
    }

    .fw-airline-line {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--color-primary);
        margin-bottom: 8px;
    }

    .fw-airline-sub {
        font-weight: 500;
        color: var(--color-muted-foreground);
    }

    .fw-timeline {
        display: flex;
        align-items: center;
        gap: 14px;
        flex-wrap: wrap;
    }

    .fw-time-block {
        min-width: 78px;
    }

    .fw-time {
        font-family: 'Poppins', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
    }

    .fw-code {
        font-size: 13px;
        font-weight: 700;
        color: var(--color-foreground);
    }

    .fw-date-small {
        font-size: 11.5px;
        color: var(--color-muted-foreground);
    }

    .fw-leg-line {
        flex: 1;
        min-width: 110px;
        text-align: center;
    }

    .fw-leg-duration {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 12.5px;
        font-weight: 600;
        color: #334155;
    }

    .fw-leg-bar {
        height: 2px;
        background: var(--color-border);
        margin: 5px 0;
    }

    .fw-leg-stops {
        font-size: 12px;
        color: var(--color-muted-foreground);
    }

    .fw-price-col {
        text-align: right;
        border-left: 1px solid var(--color-muted);
        padding-left: 16px;
    }

    .fw-price {
        font-family: 'Poppins', sans-serif;
        font-size: 26px;
        font-weight: 700;
        color: var(--color-primary);
        line-height: 1.15;
    }

    .fw-price-sub {
        font-size: 12px;
        color: var(--color-muted-foreground);
        margin-top: 3px;
    }

    .fw-bag-row {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        margin-top: 12px;
    }

    .fw-bag-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 10px;
        border-radius: 8px;
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        font-size: 12px;
        color: #1E293B;
        font-weight: 500;
    }

    .fw-reason-box {
        margin-top: 12px;
        padding: 10px 12px;
        border-radius: 10px;
        background: var(--color-background);
        border-left: 3px solid var(--color-primary);
        font-size: 13px;
        color: #1E293B;
        line-height: 1.5;
    }

    .fw-reason-label {
        font-weight: 700;
        color: var(--color-primary);
    }

    /* Head-to-Head Comparison Cards */
    .fw-comp-card {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 12px;
        padding: 16px;
        height: 100%;
        box-shadow: var(--shadow-sm);
    }

    .fw-comp-card.is-top {
        border: 2px solid var(--color-primary);
    }

    .fw-comp-metric {
        display: flex;
        justify-content: space-between;
        padding: 6px 0;
        border-bottom: 1px solid var(--color-muted);
        font-size: 13px;
        gap: 8px;
    }

    .fw-comp-metric:last-child {
        border-bottom: none;
    }

    /* Error Banner */
    .fw-error-banner {
        background: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 4px solid var(--color-destructive);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 16px;
        color: #7F1D1D;
    }

    .fw-error-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-family: 'Poppins', sans-serif;
        font-size: 14.5px;
        font-weight: 700;
        color: #991B1B;
        margin-bottom: 4px;
    }

    /* Accessible Buttons & Interactive Controls (MASTER.md) */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid var(--color-border);
        background: var(--color-card);
        color: var(--color-primary);
        font-weight: 600;
        font-size: 13px;
        cursor: pointer;
        transition: background 200ms ease, border-color 200ms ease, box-shadow 200ms ease;
    }

    .stButton > button:hover {
        background: var(--color-background);
        border-color: var(--color-primary);
        color: var(--color-primary);
    }

    .stButton > button[kind="primary"] {
        background: var(--color-accent);
        color: var(--color-on-accent);
        border: 1px solid var(--color-accent);
        font-weight: 700;
    }

    .stButton > button[kind="primary"]:hover {
        background: #C2410C;
        border-color: #C2410C;
        color: #FFFFFF;
    }

    button:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    [role="tab"]:focus-visible {
        outline: 3px solid var(--color-ring) !important;
        outline-offset: 2px !important;
    }

    [role="tab"],
    div[data-testid="stExpander"] summary {
        cursor: pointer;
    }

    [role="tab"] {
        font-family: 'Poppins', sans-serif;
        font-weight: 600;
    }

    @media (max-width: 900px) {
        .fw-funnel,
        .fw-cap-grid {
            grid-template-columns: 1fr;
        }
        .fw-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .fw-card-main {
            grid-template-columns: 1fr;
        }
        .fw-price-col {
            text-align: left;
            border-left: none;
            border-top: 1px solid var(--color-muted);
            padding-left: 0;
            padding-top: 12px;
        }
    }

    @media (max-width: 480px) {
        .block-container {
            padding: 0.75rem 0.75rem 5.5rem;
        }
        .fw-topbar,
        .fw-welcome {
            padding: 16px;
        }
        .fw-kpi-grid {
            grid-template-columns: 1fr;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition-duration: 0.01ms !important;
            animation-duration: 0.01ms !important;
            scroll-behavior: auto !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# CACHED RESOURCES & SESSION STATE
# =============================================================================

@st.cache_data(show_spinner=False)
def get_airports_db():
    return agent.load_airports()


def init_session_state():
    if "travel_state" not in st.session_state:
        st.session_state["travel_state"] = TravelState()

    has_cloud_llm_key = any(
        os.environ.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "LLM_API_KEY")
    )
    if (
        "engine_status" not in st.session_state
        or (not st.session_state["engine_status"].get("available") and has_cloud_llm_key)
    ):
        st.session_state["engine_status"] = agent.detect_llm_engine(timeout=2.0)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None


init_session_state()


def get_assistant() -> FlightWiseAssistant:
    return FlightWiseAssistant(
        airports_db=get_airports_db(),
        use_llm=True,
        engine_status=st.session_state["engine_status"],
    )


def process_user_prompt(prompt_text: str):
    prompt_text = prompt_text.strip()
    if not prompt_text:
        return
    assistant = get_assistant()
    state: TravelState = st.session_state["travel_state"]
    history = st.session_state["messages"]

    with st.spinner("FlightWise AI is interpreting your request and running travel tools..."):
        reply: AssistantReply = assistant.handle_message(prompt_text, state, history=history)

    st.session_state["messages"].append({"role": "user", "content": prompt_text})
    st.session_state["messages"].append({
        "role": "assistant",
        "content": reply.message,
        "mode_label": reply.mode_label,
        "mode_used": reply.mode_used,
        "intent": reply.intent,
        "tool_trace": [
            {
                "step": tc.step,
                "tool": tc.tool,
                "arguments": tc.arguments,
                "status": tc.status,
                "summary": tc.summary,
            }
            for tc in reply.tool_trace
        ],
    })


if st.session_state.get("pending_prompt"):
    queued = st.session_state["pending_prompt"]
    st.session_state["pending_prompt"] = None
    process_user_prompt(queued)


# =============================================================================
# SHARED RENDER HELPERS
# =============================================================================

def clean_html_block(markup: str) -> str:
    """Strip leading indentation and empty lines so CommonMark never splits HTML blocks or renders literal </div>."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def format_safe_markdown(text: str) -> str:
    escaped = html.escape(str(text or ""))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped.replace("\n", "<br>")


def build_chat_message_html(msg: Dict[str, Any]) -> str:
    """Build clean, blank-line-free HTML for a single chat bubble (never leaves dangling </div> in Markdown)."""
    is_user = msg.get("role") == "user"
    role_cls = "is-user" if is_user else "is-assistant"
    avatar_icon = icon("user") if is_user else icon("sparkles")
    formatted_body = format_safe_markdown(msg.get("content", ""))

    meta_html = ""
    if not is_user and msg.get("mode_label"):
        trace = msg.get("tool_trace") or []
        trace_chip = (
            f'<span class="fw-meta-chip">{icon("wrench")} {len(trace)} tool call{"s" if len(trace) != 1 else ""}</span>'
            if trace
            else ""
        )
        meta_html = (
            f'<div class="fw-bubble-meta">'
            f'<span class="fw-meta-chip">{icon("cpu")} {html.escape(str(msg["mode_label"]))}</span>'
            f"{trace_chip}"
            f"</div>"
        )

    parts = [
        f'<div class="fw-msg {role_cls}">',
        f'<div class="fw-avatar {role_cls}">{avatar_icon}</div>',
        '<div class="fw-bubble">',
        f'<div>{formatted_body}</div>',
    ]
    if meta_html:
        parts.append(meta_html)
    parts.extend(["</div>", "</div>"])
    return "".join(parts)


def render_error_banner(error_info: Dict[str, str]):
    category = error_info.get("category", "error")
    message = html.escape(error_info.get("message", "Flight search failed."))
    details = error_info.get("details", "")

    hints = {
        "dns_error": (
            "DNS resolution for sandbox-api.drct.aero failed. Verify internet access, "
            "VPN/DNS settings, or ensure Streamlit is running outside a network-restricted environment."
        ),
        "timeout": "The flight API timed out. Ask the agent to retry in a moment.",
        "auth_error": "Verify that DRCT_API_KEY is valid in your local .env file or Streamlit Cloud App Settings -> Secrets.",
        "auth_missing": "Add DRCT_API_KEY to your local .env file (or Streamlit Cloud -> App Settings -> Secrets) and reload.",
        "network_error": "Check your network connection and proxy settings, then retry.",
    }
    hint_text = html.escape(hints.get(category, "Check your request details and try again."))

    st.markdown(
        clean_html_block(
            f"""
            <div class="fw-error-banner" role="alert">
                <div class="fw-error-title">{icon("alert")} <span>Flight Search Tool Error</span></div>
                <div style="font-size: 13.5px; margin-bottom: 4px;">{message}</div>
                <div style="font-size: 12.5px; color: #991B1B;"><strong>Next step:</strong> {hint_text}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    if details:
        with st.expander("Technical diagnostic details", expanded=False):
            st.code(details, language="text")


def render_conversation_thread(messages: List[Dict[str, Any]], container_height: int = 520):
    chat_box = st.container(height=container_height, border=True)
    with chat_box:
        for msg in messages:
            is_user = msg.get("role") == "user"
            st.markdown(build_chat_message_html(msg), unsafe_allow_html=True)

            if not is_user and msg.get("tool_trace"):
                with st.expander(f"Agent tool execution trace ({len(msg['tool_trace'])} step(s))", expanded=False):
                    for tc in msg["tool_trace"]:
                        step_num = tc.get("step", 1)
                        args_str = ", ".join(
                            f"{k}={v!r}" for k, v in (tc.get("arguments") or {}).items() if v is not None
                        )
                        st.markdown(
                            f"- **Step {step_num} · `{tc['tool']}({args_str})`** — `{tc['status']}`: {tc['summary']}"
                        )


def render_flight_card(offer: Dict[str, Any]):
    is_top = offer.get("rank") == 1
    top_cls = "is-top" if is_top else ""

    badges_html = f'<span class="fw-rank-pill">Option #{offer["rank"]}</span>'
    for badge in offer.get("badges", []):
        b_cls = "is-accent" if badge == "Top Recommendation" else ""
        badges_html += f'<span class="fw-badge {b_cls}">{html.escape(badge)}</span>'

    if offer.get("within_budget") is True:
        badges_html += f'<span class="fw-badge is-ok">{icon("check")} Within Budget</span>'
    elif offer.get("within_budget") is False:
        badges_html += '<span class="fw-badge is-over">Above Budget</span>'

    airline_name = html.escape(str(offer.get("airline") or "Airline"))
    fnums = html.escape(" · ".join(offer.get("flight_numbers") or []))
    fare_bits = [x for x in (offer.get("cabin_class"), offer.get("fare_name")) if x]
    fare_meta = html.escape(" · ".join(fare_bits))
    meta_parts = " | ".join(p for p in (fnums, fare_meta) if p)

    dep_time = html.escape(str(offer.get("departure_time") or "--:--"))
    arr_time = html.escape(str(offer.get("arrival_time") or "--:--"))
    dep_date = html.escape(str(offer.get("departure_date") or ""))
    arr_date = html.escape(str(offer.get("arrival_date") or ""))
    orig_code = html.escape(str(offer.get("origin") or ""))
    dest_code = html.escape(str(offer.get("destination") or ""))
    dur_str = html.escape(format_duration(offer.get("duration_seconds")))

    stops = int(offer.get("stops") or 0)
    if stops == 0:
        stops_label = "Direct flight"
    else:
        hubs = [lv.get("airport_code", "") for lv in offer.get("layovers", []) if lv.get("airport_code")]
        hub_str = f" via {', '.join(hubs)}" if hubs else ""
        stops_label = f"{stops} stop{'s' if stops != 1 else ''}{hub_str}"
    stops_label_esc = html.escape(stops_label)

    price_str = html.escape(format_price(offer.get("price"), offer.get("currency", "EUR")))
    if offer.get("base_fare") is not None and offer.get("taxes") is not None:
        price_sub = html.escape(
            f"Base {format_price(offer['base_fare'], offer['currency'])} + "
            f"Taxes {format_price(offer['taxes'], offer['currency'])}"
        )
    else:
        price_sub = html.escape(f"Total fare ({offer.get('currency', 'EUR')})")

    bag_chips = ""
    if offer.get("baggage"):
        for item in offer["baggage"]:
            bag_chips += f'<span class="fw-bag-chip">{icon("luggage")} {html.escape(item)}</span>'
    else:
        bag_chips = f'<span class="fw-bag-chip">{icon("luggage")} Baggage details not provided by API</span>'

    reason_text = html.escape(str(offer.get("recommendation_reason") or ""))

    st.markdown(
        clean_html_block(
            f"""
            <div class="fw-flight-card {top_cls}">
                <div class="fw-badge-row">{badges_html}</div>
                <div class="fw-card-main">
                    <div>
                        <div class="fw-airline-line">
                            {airline_name}
                            {f'<span class="fw-airline-sub"> · {meta_parts}</span>' if meta_parts else ''}
                        </div>
                        <div class="fw-timeline">
                            <div class="fw-time-block">
                                <div class="fw-time">{dep_time}</div>
                                <div class="fw-code">{orig_code}</div>
                                <div class="fw-date-small">{dep_date}</div>
                            </div>
                            <div class="fw-leg-line">
                                <div class="fw-leg-duration">{icon("clock")} {dur_str}</div>
                                <div class="fw-leg-bar"></div>
                                <div class="fw-leg-stops">{stops_label_esc}</div>
                            </div>
                            <div class="fw-time-block">
                                <div class="fw-time">{arr_time}</div>
                                <div class="fw-code">{dest_code}</div>
                                <div class="fw-date-small">{arr_date}</div>
                            </div>
                        </div>
                    </div>
                    <div class="fw-price-col">
                        <div class="fw-price">{price_str}</div>
                        <div class="fw-price-sub">{price_sub}</div>
                    </div>
                </div>
                <div class="fw-bag-row">{bag_chips}</div>
                <div class="fw-reason-box">
                    <span class="fw-reason-label">Why FlightWise recommends this: </span>{reason_text}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.expander(f"Itinerary, layovers & fare details — Option #{offer['rank']}", expanded=False):
        layovers = offer.get("layovers", [])
        for idx, seg in enumerate(offer.get("segments", []), start=1):
            st.markdown(
                f"**Segment {idx}: {seg['origin_code']} → {seg['destination_code']}** "
                f"({seg['airline']} · {seg['flight_number']})"
            )
            st.write(
                f"{seg['origin_name'] or seg['origin_code']} ({seg['departure_date']} {seg['departure_time']}) "
                f"→ {seg['destination_name'] or seg['destination_code']} ({seg['arrival_date']} {seg['arrival_time']})"
            )
            meta_line = [f"Flight time: {format_duration(seg.get('duration_seconds'))}"]
            if seg.get("aircraft"):
                meta_line.append(f"Aircraft: {seg['aircraft']}")
            st.caption(" | ".join(meta_line))

            if idx - 1 < len(layovers):
                lv = layovers[idx - 1]
                wait_str = format_duration(lv.get("wait_seconds"))
                hub_label = lv.get("airport_name") or lv.get("airport_code") or "Connection airport"
                st.info(f"Connection wait at {hub_label} ({lv.get('airport_code', '')}): {wait_str}")

        fare_summary = []
        if offer.get("cabin_class"):
            fare_summary.append(f"Cabin: {offer['cabin_class']}")
        if offer.get("fare_name"):
            fare_summary.append(f"Fare class: {offer['fare_name']}")
        if offer.get("channel"):
            fare_summary.append(f"Provider channel: {offer['channel']}")
        if fare_summary:
            st.caption(" | ".join(fare_summary))


def render_comparison_view(ranked_offers: List[Dict[str, Any]]):
    top_slice = ranked_offers[:3]
    if len(top_slice) >= 2:
        st.markdown(
            f'<div class="fw-panel-title" style="margin-bottom: 12px;">{icon("layers")} Top {len(top_slice)} Head-to-Head Comparison</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(len(top_slice))
        for col, offer in zip(cols, top_slice):
            with col:
                is_top_cls = "is-top" if offer["rank"] == 1 else ""
                layover_txt = (
                    "Direct"
                    if offer["stops"] == 0
                    else ", ".join(
                        f"{lv.get('airport_code', '')} ({format_duration(lv.get('wait_seconds'))})"
                        for lv in offer.get("layovers", [])
                    )
                )
                bag_txt = ", ".join(offer["baggage"]) if offer.get("baggage") else "Not listed"
                budget_txt = (
                    f"{format_price(offer['budget_delta'], offer['currency'])} under"
                    if offer.get("within_budget") is True
                    else (
                        f"{format_price(abs(offer['budget_delta']), offer['currency'])} over"
                        if offer.get("within_budget") is False
                        else "Not set"
                    )
                )
                st.markdown(
                    clean_html_block(
                        f"""
                        <div class="fw-comp-card {is_top_cls}">
                            <div class="fw-badge-row" style="margin-bottom: 8px;">
                                <span class="fw-rank-pill">Option #{offer['rank']}</span>
                                {f'<span class="fw-badge is-accent">{html.escape(offer["badges"][0])}</span>' if offer.get("badges") else ''}
                            </div>
                            <div style="font-family:Poppins,sans-serif;font-weight:700;color:#1E3A8A;font-size:15px;">
                                {html.escape(offer['airline'])}
                            </div>
                            <div style="font-family:Poppins,sans-serif;font-weight:700;color:#0F172A;font-size:22px;margin:4px 0 10px 0;">
                                {html.escape(format_price(offer['price'], offer['currency']))}
                            </div>
                            <div class="fw-comp-metric"><span>Duration</span><strong>{html.escape(format_duration(offer['duration_seconds']))}</strong></div>
                            <div class="fw-comp-metric"><span>Departure</span><strong>{html.escape(offer['departure_time'])} ({html.escape(offer['departure_date'])})</strong></div>
                            <div class="fw-comp-metric"><span>Arrival</span><strong>{html.escape(offer['arrival_time'])} ({html.escape(offer['arrival_date'])})</strong></div>
                            <div class="fw-comp-metric"><span>Stops / Layover</span><strong>{html.escape(layover_txt)}</strong></div>
                            <div class="fw-comp-metric"><span>Baggage</span><strong>{html.escape(bag_txt)}</strong></div>
                            <div class="fw-comp-metric"><span>Budget Fit</span><strong>{html.escape(budget_txt)}</strong></div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="fw-panel-title" style="margin: 20px 0 10px 0;">All Returned Offers</div>',
        unsafe_allow_html=True,
    )
    rows = []
    for o in ranked_offers:
        layover_str = (
            "Direct"
            if o["stops"] == 0
            else ", ".join(
                f"{lv.get('airport_code', '')} ({format_duration(lv.get('wait_seconds'))})"
                for lv in o.get("layovers", [])
            )
        )
        rows.append({
            "Rank": f"#{o['rank']}",
            "Airline": o["airline"],
            "Flights": ", ".join(o.get("flight_numbers") or []),
            "Departure": f"{o['departure_date']} {o['departure_time']}",
            "Arrival": f"{o['arrival_date']} {o['arrival_time']}",
            "Duration": format_duration(o["duration_seconds"]),
            "Stops / Layover": layover_str,
            "Price": format_price(o["price"], o["currency"]),
            "Baggage": ", ".join(o.get("baggage") or ["Not specified"]),
            "Budget Fit": (
                "Within budget" if o.get("within_budget") is True
                else ("Above budget" if o.get("within_budget") is False else "N/A")
            ),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# =============================================================================
# HEADER & 3-STEP CONVERSION FUNNEL
# =============================================================================

state: TravelState = st.session_state["travel_state"]
engine_status = st.session_state["engine_status"]
llm_ready = bool(engine_status.get("available") and engine_status.get("model"))
last_assistant_msgs = [m for m in st.session_state["messages"] if m.get("role") == "assistant"]
last_used_fallback = bool(last_assistant_msgs and last_assistant_msgs[-1].get("mode_used") == "fallback")
active_llm = llm_ready and not last_used_fallback
engine_badge_class = "" if active_llm else "is-fallback"
provider_label = html.escape(str(engine_status.get("provider_label") or "AI"))
if active_llm:
    engine_badge_text = f"Autonomous Agent: {html.escape(str(engine_status.get('model')))} ({provider_label})"
elif llm_ready and state.last_llm_error:
    engine_badge_text = f"Rule-Based Fallback ({html.escape(state.last_llm_error)})"
else:
    engine_badge_text = "Rule-Based Fallback (Live DRCT Search)"

has_messages = bool(st.session_state["messages"])
has_offers = bool(state.offers)

step1_cls = "is-done" if has_messages else "is-active"
step2_cls = "is-done" if has_offers else ("is-active" if has_messages else "")
step3_cls = "is-active" if has_offers else ""

st.markdown(
    clean_html_block(
        f"""
        <div class="fw-topbar">
            <div class="fw-topbar-row">
                <div class="fw-brand">
                    <div class="fw-brand-mark">{icon("plane")}</div>
                    <div>
                        <h1>FlightWise AI</h1>
                        <p>Autonomous tool-using AI travel agent powered by real DRCT flight offers.</p>
                    </div>
                </div>
                <div class="fw-status-pill {engine_badge_class}" title="Active agent reasoning engine">
                    <span class="fw-status-dot"></span>
                    {icon("cpu")}
                    <span>{engine_badge_text}</span>
                </div>
            </div>
            <div class="fw-funnel" aria-label="Agent workflow progress">
                <div class="fw-step {step1_cls}">
                    <span class="fw-step-num">1</span>
                    <div>
                        <div class="fw-step-title">Ask Naturally</div>
                        <div class="fw-step-sub">Tell the agent your route, dates &amp; priorities</div>
                    </div>
                </div>
                <div class="fw-step {step2_cls}">
                    <span class="fw-step-num">2</span>
                    <div>
                        <div class="fw-step-title">Agent Calls Tools</div>
                        <div class="fw-step-sub">Airport lookup, DRCT search &amp; ranking</div>
                    </div>
                </div>
                <div class="fw-step {step3_cls}">
                    <span class="fw-step-num">3</span>
                    <div>
                        <div class="fw-step-title">Compare &amp; Follow Up</div>
                        <div class="fw-step-sub">Grounded picks, trade-offs &amp; Q&amp;A</div>
                    </div>
                </div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


# =============================================================================
# ADAPTIVE AGENT-FIRST WORKSPACE (NO MANUAL FILTER FORMS)
# =============================================================================

if not has_offers:
    # Centered conversation-first canvas before flight results arrive
    _, center_col, _ = st.columns([0.12, 1.76, 0.12])
    with center_col:
        if not has_messages:
            st.markdown(
                clean_html_block(
                    f"""
                    <div class="fw-welcome">
                        <h2>Where would you like to fly?</h2>
                        <p>
                            Describe your trip in natural language — including origin, destination, date, budget, or priorities.
                            FlightWise AI decides which tools to call, fetches live DRCT flight offers, ranks real trade-offs,
                            and answers follow-up questions in conversation.
                        </p>
                        <div class="fw-cap-grid">
                            <div class="fw-cap-card">
                                <div style="color:#1E3A8A;">{icon("sparkles")}</div>
                                <h4>Natural Conversation</h4>
                                <p>Say "Find me an affordable flight from Baghdad to Zurich under €1,500" — the agent clarifies missing details automatically.</p>
                            </div>
                            <div class="fw-cap-card">
                                <div style="color:#1E3A8A;">{icon("wrench")}</div>
                                <h4>Real Tool Execution</h4>
                                <p>Calls airport lookup, live DRCT flight search, ranking, and offer inspection tools with full step-by-step transparency.</p>
                            </div>
                            <div class="fw-cap-card">
                                <div style="color:#1E3A8A;">{icon("luggage")}</div>
                                <h4>Zero Fabrication</h4>
                                <p>Every fare, layover, flight number, and baggage allowance is grounded strictly in returned API data.</p>
                            </div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            st.caption("Try asking the agent:")
            starters = [
                (
                    "Affordable Baghdad → Zurich under €1,500 (2027-01-15)",
                    "Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500",
                ),
                (
                    "Ask without a date (multi-turn clarification)",
                    "Find me an affordable flight from Baghdad to Zurich under €1,500",
                ),
                (
                    "Fastest flight from Baghdad to Zurich (2027-01-15)",
                    "What is the fastest flight from Baghdad to Zurich on 2027-01-15?",
                ),
                (
                    "Compare flights from Dubai to London (2027-01-20)",
                    "Compare flight options from Dubai to London on 2027-01-20",
                ),
            ]
            s_cols = st.columns(2)
            for idx, (label, prompt_val) in enumerate(starters):
                with s_cols[idx % 2]:
                    if st.button(label, key=f"starter_{idx}", width="stretch"):
                        st.session_state["pending_prompt"] = prompt_val
                        st.rerun()
        else:
            top_l, top_r1, top_r2 = st.columns([3, 1, 1])
            with top_l:
                st.markdown(
                    f'<div class="fw-panel-title">{icon("sparkles")} Conversation with FlightWise AI</div>',
                    unsafe_allow_html=True,
                )
            with top_r1:
                if st.button("Check Engine", width="stretch"):
                    st.session_state["engine_status"] = agent.detect_llm_engine(timeout=2.0)
                    st.rerun()
            with top_r2:
                if st.button("New Trip", width="stretch"):
                    st.session_state["travel_state"] = TravelState()
                    st.session_state["messages"] = []
                    st.rerun()

            if state.last_error:
                render_error_banner(state.last_error)

            # Show remembered partial trip context while clarifying
            ctx_chips = []
            if state.origin_query:
                ctx_chips.append(f"From: {html.escape(state.origin_query)}")
            if state.destination_query:
                ctx_chips.append(f"To: {html.escape(state.destination_query)}")
            if state.departure_date:
                ctx_chips.append(f"Date: {html.escape(state.departure_date)}")
            if state.budget is not None:
                ctx_chips.append(f"Budget: {html.escape(format_price(state.budget, state.budget_currency))}")
            if ctx_chips:
                chips_html = "".join(f'<span class="fw-badge">{c}</span>' for c in ctx_chips)
                st.markdown(
                    f'<div class="fw-memory-bar"><span class="fw-memory-label">Remembered context:</span>{chips_html}</div>',
                    unsafe_allow_html=True,
                )

            render_conversation_thread(st.session_state["messages"], container_height=430)
            if state.last_llm_error_detail and last_used_fallback:
                with st.expander("Why is Rule-Based Fallback active? (Safe LLM diagnostics)", expanded=False):
                    st.caption(state.last_llm_error_detail)

else:
    # Active Agent Workspace: Left = Agent Conversation, Right = Agent's Live Flight Intelligence
    col_agent, col_canvas = st.columns([1.08, 1.42], gap="large")

    with col_agent:
        hdr_l, hdr_r1, hdr_r2 = st.columns([2.6, 1.1, 1.0])
        with hdr_l:
            st.markdown(
                f'<div class="fw-panel-title">{icon("sparkles")} FlightWise Agent</div>',
                unsafe_allow_html=True,
            )
        with hdr_r1:
            if st.button("Check Engine", width="stretch"):
                st.session_state["engine_status"] = agent.detect_llm_engine(timeout=2.0)
                st.rerun()
        with hdr_r2:
            if st.button("New Trip", width="stretch"):
                st.session_state["travel_state"] = TravelState()
                st.session_state["messages"] = []
                st.rerun()

        render_conversation_thread(st.session_state["messages"], container_height=540)
        if state.last_llm_error_detail and last_used_fallback:
            with st.expander("Why is Rule-Based Fallback active? (Safe LLM diagnostics)", expanded=False):
                st.caption(state.last_llm_error_detail)

        st.caption("Ask a follow-up:")
        followups = [
            ("Rank by fastest instead", "Show me the fastest option instead"),
            ("Checked baggage included?", "Does the recommended flight include checked baggage?"),
            ("Compare the top 2", "Compare the top 2 options and explain the trade-off"),
            ("Departure & layover times", "What time does the recommended flight depart and arrive?"),
        ]
        f_cols = st.columns(2)
        for idx, (label, prompt_val) in enumerate(followups):
            with f_cols[idx % 2]:
                if st.button(label, key=f"fu_{idx}", width="stretch"):
                    st.session_state["pending_prompt"] = prompt_val
                    st.rerun()

    with col_canvas:
        st.markdown(
            f'<div class="fw-panel-title" style="margin-bottom: 12px;">{icon("plane")} Live Offers Retrieved by Agent</div>',
            unsafe_allow_html=True,
        )

        if state.last_error:
            render_error_banner(state.last_error)

        ranked = state.ranked_offers
        min_price_str = (
            format_price(min(o["price"] for o in ranked), ranked[0]["currency"]) if ranked else "—"
        )
        fastest_str = (
            format_duration(min(o["duration_seconds"] for o in ranked)) if ranked else "—"
        )
        if state.budget is not None and not state.budget_currency_mismatch and ranked:
            within_cnt = sum(1 for o in ranked if o.get("within_budget") is True)
            budget_kpi = f"{within_cnt} / {len(ranked)}"
            budget_sub = f"Under {format_price(state.budget, state.budget_currency)}"
        elif state.budget is not None and state.budget_currency_mismatch:
            budget_kpi = "Currency diff"
            budget_sub = f"Budget in {state.budget_currency}"
        else:
            budget_kpi = "No limit"
            budget_sub = "Mention a budget in chat"

        st.markdown(
            clean_html_block(
                f"""
                <div class="fw-kpi-grid">
                    <div class="fw-kpi">
                        <div class="fw-kpi-label">Route &amp; Date</div>
                        <div class="fw-kpi-value">{html.escape(state.origin_code or '')} → {html.escape(state.destination_code or '')}</div>
                        <div class="fw-kpi-sub">{html.escape(state.departure_date or '')}</div>
                    </div>
                    <div class="fw-kpi">
                        <div class="fw-kpi-label">Lowest Fare</div>
                        <div class="fw-kpi-value">{html.escape(min_price_str)}</div>
                        <div class="fw-kpi-sub">{len(ranked)} matching offer(s)</div>
                    </div>
                    <div class="fw-kpi">
                        <div class="fw-kpi-label">Fastest Journey</div>
                        <div class="fw-kpi-value">{html.escape(fastest_str)}</div>
                        <div class="fw-kpi-sub">Priority: {html.escape(PRIORITY_LABELS.get(state.priority, state.priority))}</div>
                    </div>
                    <div class="fw-kpi">
                        <div class="fw-kpi-label">Budget Fit</div>
                        <div class="fw-kpi-value">{html.escape(budget_kpi)}</div>
                        <div class="fw-kpi-sub">{html.escape(budget_sub)}</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        if not ranked:
            st.warning(
                f"{len(state.offers)} real offer(s) were returned by DRCT, but none matched your active criteria "
                f"(max stops: {state.max_stops if state.max_stops is not None else 'any'}). "
                "Ask the agent in chat to relax stops or airline restrictions."
            )
            if st.button("Show all offers (clear stop filters)", type="primary"):
                st.session_state["pending_prompt"] = "Show all offers with any stops"
                st.rerun()
        else:
            if state.budget_currency_mismatch:
                st.info(
                    f"Returned offers are priced in {ranked[0]['currency']}, while your budget was given in "
                    f"{state.budget_currency}. All matching offers are shown without currency conversion."
                )

            tab_cards, tab_compare = st.tabs(["Recommended Flights", "Side-by-Side Comparison"])

            with tab_cards:
                st.caption(
                    f"Ranked by {PRIORITY_LABELS.get(state.priority, state.priority)}. "
                    "Prices and availability reflect the live DRCT sandbox response and are not a confirmed booking."
                )
                for offer in ranked:
                    render_flight_card(offer)

            with tab_compare:
                render_comparison_view(ranked)

            if state.rejected_count:
                st.caption(
                    f"Excluded {state.rejected_count} offer(s) whose connection timestamps were invalid."
                )


# =============================================================================
# PRIMARY NATURAL-LANGUAGE AGENT INPUT
# =============================================================================

user_input = st.chat_input(
    "Ask FlightWise AI anything about your trip — e.g., Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500"
)
if user_input:
    process_user_prompt(user_input)
    st.rerun()
