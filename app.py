"""VIGILANCE AI — External-Source Continuous Running-Video Security Drone Command Center."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from langgraph.checkpoint.memory import MemorySaver

from graph import (
    build_vigilance_graph,
    get_langfuse_config,
    make_run_config,
    resume_hitl_decision,
)
from indexer import (
    export_excel_bytes,
    export_json,
    filter_frames,
    frames_to_dataframe,
    generate_one_sentence_summary,
    search_events,
)
from rules import apply_human_action
from schemas import (
    FeedSpec,
    IncidentRecord,
    IndexedFrame,
    LogEntry,
    SamplingMode,
    Severity,
    VLMResult,
    ZoneNote,
    format_mmss,
)
from seed_data import (
    SUPPORTED_VIDEO_EXTS,
    build_indexed_records_for_feed,
    create_feed_from_video_path,
    get_seed_logs,
    ingest_uploaded_video,
    ingest_video_url,
)
from stream_processor import (
    MAX_INLINE_VIDEO_BYTES,
    analyze_video_stream,
    resolve_web_stream_file,
)
from vlm_adapter import get_vlm_status

# ---------------------------------------------------------------------------
# Page Setup & Styling (Full-width, NO sidebar, clean Deploy toolbar spacing)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VIGILANCE AI — Drone Security Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
:root {
    --bg-main: #0b1120;
    --bg-card: #131c2e;
    --border-subtle: #233044;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent-emerald: #10b981;
    --accent-red: #ef4444;
    --accent-amber: #f59e0b;
}

.stApp {
    background: radial-gradient(circle at 18% 0%, #111b30 0%, #0b1120 48%, #080d19 100%);
    color: var(--text-primary);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

/* Completely hide sidebar & its toggle arrow for full-width external-source layout */
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
}

/* Keep Streamlit's native header/Deploy bar cleanly separated above our top bar */
header[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.96) !important;
    border-bottom: 1px solid #182235;
    height: 2.85rem !important;
}

.block-container {
    padding-top: 3.35rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.4rem !important;
    padding-right: 1.4rem !important;
    max-width: 100% !important;
}

footer, #MainMenu { visibility: hidden; }

/* Top command bar */
.vig-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(90deg, #0f172a 0%, #131c2e 100%);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 0.55rem 0.95rem;
    margin-bottom: 0.78rem;
    gap: 0.65rem;
    flex-wrap: wrap;
}
.vig-brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-weight: 800;
    font-size: 1.15rem;
    letter-spacing: 0.05em;
    color: #f8fafc;
}
.vig-brand span.accent { color: #60a5fa; }
.vig-pills {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    flex-wrap: wrap;
}
.vig-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.28rem 0.66rem;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
}
.vig-pill-green {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
}
.vig-pill-red {
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.52);
    color: #fca5a5;
}
.vig-pill-amber {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.5);
    color: #fcd34d;
}
.vig-pill-slate {
    background: #172136;
    border: 1px solid #2b3a55;
    color: #cbd5e1;
}
.vig-pill-blue {
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.45);
    color: #93c5fd;
}
.vig-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.vig-dot-green { background: #10b981; box-shadow: 0 0 8px #10b981; }

/* Active external source metadata strip */
.vig-source-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #111a2c;
    border: 1px solid #233044;
    border-radius: 9px;
    padding: 0.48rem 0.85rem;
    gap: 0.65rem;
    flex-wrap: wrap;
}
.vig-source-title {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.82rem;
    font-weight: 700;
    color: #f1f5f9;
}
.vig-source-meta {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    font-size: 0.73rem;
    color: #94a3b8;
}
.vig-meta-chip {
    background: #172136;
    border: 1px solid #25344d;
    border-radius: 5px;
    padding: 0.18rem 0.5rem;
    color: #cbd5e1;
    font-weight: 600;
    white-space: nowrap;
}

/* External upload hero — tactical aerial command-center ingest console */
@keyframes vig-radar-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
@keyframes vig-scan-y {
    0% { top: 6%; opacity: 0; }
    15% { opacity: 0.85; }
    85% { opacity: 0.85; }
    100% { top: 92%; opacity: 0; }
}
@keyframes vig-blip-pulse {
    0%, 100% { transform: scale(1); opacity: 0.95; }
    50% { transform: scale(1.45); opacity: 0.45; }
}
@keyframes vig-glow-shift {
    0%, 100% { box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25), 0 16px 42px rgba(2, 6, 23, 0.55); }
    50% { box-shadow: 0 0 28px rgba(59, 130, 246, 0.20), 0 16px 42px rgba(2, 6, 23, 0.55); }
}

.vig-radar-shell {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    border: 1px solid #263957;
    background:
        radial-gradient(circle at 74% 48%, rgba(37, 99, 235, 0.16) 0%, rgba(15, 23, 42, 0.0) 46%),
        linear-gradient(135deg, #0d1629 0%, #101b32 55%, #0c1424 100%);
    padding: 1.55rem 1.7rem;
    min-height: 320px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    animation: vig-glow-shift 5.5s ease-in-out infinite;
}
.vig-radar-grid {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(59, 130, 246, 0.065) 1px, transparent 1px),
        linear-gradient(90deg, rgba(59, 130, 246, 0.065) 1px, transparent 1px);
    background-size: 32px 32px;
    pointer-events: none;
}
.vig-scan-line {
    position: absolute;
    left: 0;
    right: 0;
    height: 1.5px;
    background: linear-gradient(90deg, transparent 0%, rgba(56, 189, 248, 0.55) 45%, rgba(96, 165, 250, 0.85) 55%, transparent 100%);
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.55);
    animation: vig-scan-y 5.2s linear infinite;
    pointer-events: none;
}
/* Corner L-brackets */
.vig-corner {
    position: absolute;
    width: 16px;
    height: 16px;
    border-color: rgba(96, 165, 250, 0.72);
    border-style: solid;
    pointer-events: none;
}
.vig-c-tl { top: 10px; left: 10px; border-width: 2px 0 0 2px; border-radius: 3px 0 0 0; }
.vig-c-tr { top: 10px; right: 10px; border-width: 2px 2px 0 0; border-radius: 0 3px 0 0; }
.vig-c-bl { bottom: 10px; left: 10px; border-width: 0 0 2px 2px; border-radius: 0 0 0 3px; }
.vig-c-br { bottom: 10px; right: 10px; border-width: 0 2px 2px 0; border-radius: 0 0 3px 0; }

/* Radar scope graphic on right side of hero panel */
.vig-radar-wrap {
    position: absolute;
    right: 28px;
    top: 50%;
    transform: translateY(-50%);
    width: 218px;
    height: 218px;
    border-radius: 50%;
    border: 1px solid rgba(96, 165, 250, 0.34);
    background: radial-gradient(circle, rgba(14, 165, 233, 0.12) 0%, rgba(15, 23, 42, 0.25) 68%, transparent 100%);
    box-shadow: inset 0 0 32px rgba(37, 99, 235, 0.22);
    pointer-events: none;
}
.vig-radar-ring {
    position: absolute;
    border-radius: 50%;
    border: 1px dashed rgba(96, 165, 250, 0.26);
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
}
.vig-r1 { width: 72px; height: 72px; }
.vig-r2 { width: 142px; height: 142px; }
.vig-radar-cross-h {
    position: absolute;
    left: 0; right: 0; top: 50%;
    height: 1px;
    background: rgba(96, 165, 250, 0.20);
}
.vig-radar-cross-v {
    position: absolute;
    top: 0; bottom: 0; left: 50%;
    width: 1px;
    background: rgba(96, 165, 250, 0.20);
}
.vig-radar-sweep {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background: conic-gradient(from 0deg, rgba(56, 189, 248, 0.42) 0deg, rgba(56, 189, 248, 0.08) 42deg, transparent 78deg);
    animation: vig-radar-spin 4.4s linear infinite;
}
.vig-radar-core {
    position: absolute;
    left: 50%; top: 50%;
    width: 9px; height: 9px;
    margin: -4.5px 0 0 -4.5px;
    border-radius: 50%;
    background: #38bdf8;
    box-shadow: 0 0 12px #38bdf8;
}
.vig-blip {
    position: absolute;
    width: 8px; height: 8px;
    border-radius: 50%;
    animation: vig-blip-pulse 2.2s ease-in-out infinite;
}
.vig-blip-fire { top: 44px; right: 62px; background: #ef4444; box-shadow: 0 0 10px #ef4444; }
.vig-blip-truck { bottom: 52px; left: 48px; background: #f59e0b; box-shadow: 0 0 10px #f59e0b; animation-delay: 0.6s; }
.vig-blip-smoke { top: 78px; left: 66px; background: #94a3b8; box-shadow: 0 0 10px #cbd5e1; animation-delay: 1.1s; }
.vig-blip-spill { bottom: 66px; right: 44px; background: #38bdf8; box-shadow: 0 0 10px #38bdf8; animation-delay: 1.6s; }

.vig-hero-content {
    position: relative;
    z-index: 2;
    max-width: 64%;
}
.vig-hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #7dd3fc;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.85rem;
}
.vig-hero-eyebrow .dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #38bdf8; box-shadow: 0 0 8px #38bdf8;
    animation: vig-blip-pulse 1.8s ease-in-out infinite;
}
.vig-hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    line-height: 1.16;
    letter-spacing: 0.015em;
    color: #f8fafc;
    margin-bottom: 0.55rem;
}
.vig-hero-title .grad {
    background: linear-gradient(90deg, #60a5fa 0%, #38bdf8 55%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.vig-hero-sub {
    font-size: 0.88rem;
    color: #94a3b8;
    line-height: 1.55;
    margin-bottom: 1.15rem;
}
.vig-tag-row {
    position: relative;
    z-index: 2;
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
}
.vig-detect-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    padding: 0.24rem 0.6rem;
    border-radius: 6px;
    font-size: 0.71rem;
    font-weight: 700;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid #293c5c;
    color: #e2e8f0;
}
.vig-detect-chip .sw { width: 7px; height: 7px; border-radius: 2px; display: inline-block; }

/* Right-side Mission Ingest Console card header */
.vig-ingest-head {
    background: linear-gradient(135deg, #16233d 0%, #111b2f 100%);
    border: 1px solid #293e62;
    border-bottom: none;
    border-radius: 12px 12px 0 0;
    padding: 0.85rem 1rem 0.7rem 1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}
.vig-ingest-title {
    font-size: 0.85rem;
    font-weight: 800;
    letter-spacing: 0.055em;
    color: #f1f5f9;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.vig-ingest-badge {
    font-size: 0.64rem;
    font-weight: 700;
    padding: 0.16rem 0.48rem;
    border-radius: 4px;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
    letter-spacing: 0.05em;
}
.vig-fmt-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.55rem;
    margin-bottom: 0.1rem;
}
.vig-fmt-pill {
    font-size: 0.66rem;
    font-weight: 700;
    padding: 0.16rem 0.45rem;
    border-radius: 4px;
    background: #141f35;
    border: 1px solid #253654;
    color: #93c5fd;
    letter-spacing: 0.04em;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* 4-step pipeline flow bar */
.vig-pipeline-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.72rem;
    margin-top: 0.95rem;
    margin-bottom: 0.75rem;
}
.vig-step-card {
    position: relative;
    background: linear-gradient(180deg, #131d32 0%, #0f172a 100%);
    border: 1px solid #23334f;
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    overflow: hidden;
}
.vig-step-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2.5px;
    background: var(--step-accent, linear-gradient(90deg, #3b82f6, #38bdf8));
}
.vig-step-card:hover {
    transform: translateY(-2px);
    border-color: #3b82f6;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.55);
}
.vig-step-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}
.vig-step-icon {
    width: 30px; height: 30px;
    border-radius: 7px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.35);
}
.vig-step-num {
    font-size: 0.7rem;
    font-weight: 800;
    color: #475569;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.vig-step-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 0.22rem;
}
.vig-step-desc {
    font-size: 0.75rem;
    color: #94a3b8;
    line-height: 1.42;
}

/* System telemetry status strip */
.vig-sys-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.55rem;
    background: rgba(13, 21, 37, 0.82);
    border: 1px solid #1e2d45;
    border-radius: 9px;
    padding: 0.5rem 0.9rem;
    font-size: 0.72rem;
    color: #94a3b8;
}
.vig-sys-item {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
}
.vig-sys-item b { color: #e2e8f0; }

@media (max-width: 1050px) {
    .vig-radar-wrap { display: none; }
    .vig-hero-content { max-width: 100%; }
    .vig-pipeline-bar { grid-template-columns: repeat(2, 1fr); }
}

/* File uploader dark styling + seamless ingest panel container */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, #101a2e 0%, #0d1526 100%) !important;
    border: 1px solid #293e62 !important;
    border-radius: 10px !important;
    padding: 0.7rem 0.9rem 0.85rem 0.9rem !important;
}
/* Fuse the hero Mission Video Ingest header directly with its bordered container */
div[data-testid="stColumn"]:has(.vig-ingest-head) div[data-testid="stVerticalBlockBorderWrapper"] {
    border-top: none !important;
    border-radius: 0 0 12px 12px !important;
    margin-top: -0.45rem !important;
    min-height: 266px !important;
}
section[data-testid="stFileUploaderDropzone"] {
    background: radial-gradient(circle at 50% 0%, rgba(59, 130, 246, 0.14) 0%, #0d1526 70%) !important;
    border: 1.5px dashed rgba(96, 165, 250, 0.65) !important;
    border-radius: 10px !important;
    padding: 1.25rem 1rem !important;
    transition: all 0.18s ease !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #38bdf8 !important;
    background: radial-gradient(circle at 50% 0%, rgba(56, 189, 248, 0.22) 0%, #111c33 70%) !important;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.16) !important;
}

/* Event Detection Agent card */
.vig-panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.52rem 0.85rem;
    background: linear-gradient(180deg, #1a263d 0%, #141e32 100%);
    border: 1px solid #24334d;
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.055em;
    color: #e2e8f0;
    margin-top: 0.25rem;
}
.vig-agent-card {
    background: #131c2e;
    border: 1px solid #24334d;
    border-top: none;
    border-radius: 0 0 10px 10px;
    padding: 0.78rem 0.9rem 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
}
.vig-alert-banner {
    border-radius: 8px;
    padding: 0.58rem 0.76rem;
    font-size: 0.86rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.62rem;
}
.vig-alert-critical {
    background: rgba(185, 28, 28, 0.24);
    border: 1px solid rgba(239, 68, 68, 0.72);
    color: #fecaca;
}
.vig-alert-high {
    background: rgba(180, 83, 9, 0.24);
    border: 1px solid rgba(245, 158, 11, 0.65);
    color: #fde68a;
}
.vig-alert-suppressed {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #a7f3d0;
}
.vig-alert-info {
    background: rgba(30, 58, 138, 0.22);
    border: 1px solid rgba(59, 130, 246, 0.45);
    color: #bfdbfe;
}
.vig-meta-row {
    font-size: 0.8rem;
    color: #cbd5e1;
    line-height: 1.5;
    margin: 0;
}
.vig-meta-key { color: #94a3b8; font-weight: 600; }
.vig-actions-title {
    font-size: 0.78rem;
    color: #94a3b8;
    font-weight: 700;
    margin: 0.55rem 0 0.2rem 0;
}
.vig-actions-list {
    margin: 0 0 0.2rem 1.05rem;
    padding: 0;
    font-size: 0.78rem;
    color: #e2e8f0;
    line-height: 1.48;
}

/* Action buttons — ensure zero text clipping */
div[data-testid="stAppViewContainer"] div.stButton > button {
    background: #1a263c;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    padding: 0.42rem 0.5rem;
    white-space: normal;
    line-height: 1.25;
    min-height: 2.45rem;
    transition: all 0.15s ease;
}
div[data-testid="stAppViewContainer"] div.stButton > button:hover {
    background: #243656;
    border-color: #60a5fa;
    color: #ffffff;
}
div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"] {
    background: #b91c1c;
    border-color: #ef4444;
    color: #ffffff;
}
div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"]:hover {
    background: #dc2626;
    border-color: #fca5a5;
}

.vig-summary-card {
    background: linear-gradient(90deg, rgba(30, 58, 138, 0.26) 0%, rgba(19, 28, 46, 0.95) 100%);
    border: 1px solid rgba(59, 130, 246, 0.42);
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 0.7rem 0.92rem;
    font-size: 0.86rem;
    color: #e2e8f0;
    margin-bottom: 0.7rem;
}
.vig-search-pill {
    display: inline-block;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.45);
    border-radius: 6px;
    padding: 0.26rem 0.58rem;
    font-size: 0.75rem;
    color: #bfdbfe;
    margin-top: 0.25rem;
}

button[data-baseweb="tab"] {
    background: transparent !important;
    color: #94a3b8 !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #f8fafc !important;
    border-bottom: 2px solid #ef4444 !important;
}
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stSelectbox"] > div > div {
    background: #0f172a !important;
    color: #f1f5f9 !important;
    border-color: #26354d !important;
}
div[data-testid="stVerticalBlock"] > div { gap: 0.4rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Synchronized Dual-Stream HTML5 Video + Single-Decoder GPU Canvas Deck
# ---------------------------------------------------------------------------


@st.cache_data(max_entries=16, show_spinner=False)
def _image_to_b64_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _image_to_b64(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    st_info = p.stat()
    try:
        return _image_to_b64_cached(str(p), st_info.st_mtime_ns, st_info.st_size)
    except Exception:
        return base64.b64encode(p.read_bytes()).decode("ascii")


@st.cache_data(max_entries=6, show_spinner=False)
def _file_to_video_data_uri_cached(path_str: str, mtime_ns: int, size_bytes: int, mime: str) -> str:
    b64 = base64.b64encode(Path(path_str).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_inline_video_data_uri(feed: FeedSpec) -> Optional[str]:
    """Return a cached inline data:video/mp4;base64,... URI for zero-redirect iframe playback.

    On Streamlit Community Cloud, requests from inside components.html() iframes to /media/ or
    /app/static/ can hit share.streamlit.io auth redirects (HTTP 303 -> HTML login), causing
    HTML5 MEDIA_ERR_SRC_NOT_SUPPORTED. Inlining the compact H.264 proxy bypasses auth redirects,
    CORS, and MIME issues completely with instant seeking and zero network stutter.
    """
    local_video = resolve_web_stream_file(feed.feed_id, feed.video_path)
    if local_video is None or not local_video.exists():
        return None
    st_info = local_video.stat()
    if st_info.st_size <= 1024 or st_info.st_size > MAX_INLINE_VIDEO_BYTES:
        return None
    mime = "video/webm" if local_video.suffix.lower() == ".webm" else "video/mp4"
    try:
        return _file_to_video_data_uri_cached(str(local_video), st_info.st_mtime_ns, st_info.st_size, mime)
    except Exception:
        return None


def _register_media_stream_url(feed: FeedSpec) -> Optional[str]:
    """Fallback MediaFileManager URL (/media/<hash>.mp4) for oversized videos > MAX_INLINE_VIDEO_BYTES."""
    try:
        from streamlit.runtime import exists as st_runtime_exists, get_instance as st_get_runtime

        if not st_runtime_exists():
            return None
        local_video = resolve_web_stream_file(feed.feed_id, feed.video_path)
        if local_video is None or not local_video.exists():
            return None
        mime = "video/webm" if local_video.suffix.lower() == ".webm" else "video/mp4"
        mgr = st_get_runtime().media_file_mgr
        return mgr.add(
            str(local_video),
            mimetype=mime,
            coordinates=f"vigilance_stream_{feed.feed_id}",
            file_name=local_video.name,
        )
    except Exception:
        return None


def build_dual_stream_html(
    feed: FeedSpec,
    stream_data: Dict[str, Any],
    suppressed: bool = False,
    mission_query: str = "",
    stream_url_override: Optional[str] = None,
) -> str:
    """Render raw video player (MAIN SCREEN) + GPU-mirrored canvas-tracked DETECTION FRAME."""
    stream_rel_url = stream_url_override or feed.stream_url or ""
    samples_json = json.dumps(stream_data.get("samples") or [])
    feed_title = html.escape(f"{feed.display_name} • RAW VIDEO FEED")
    res_label = html.escape(f"{feed.resolution.replace('x', '×')} • {int(round(feed.fps))} FPS")
    lat_str = f"{abs(feed.lat):.4f}° {'N' if feed.lat >= 0 else 'S'}"
    lon_str = f"{abs(feed.lon):.4f}° {'E' if feed.lon >= 0 else 'W'}"
    gps_label = html.escape(f"{lat_str}, {lon_str}")
    alt_label = f"{int(round(feed.altitude_m))}m"
    supp_js = "true" if suppressed else "false"
    query_js = json.dumps(mission_query.strip().lower())
    url_js = json.dumps(stream_rel_url)
    dur_fallback = float(stream_data.get("duration_s") or feed.duration_s or 10.0)
    poster_b64 = _image_to_b64(feed.preview_image_path)
    poster_url = f"data:image/jpeg;base64,{poster_b64}" if poster_b64 else ""
    poster_js = json.dumps(poster_url)
    poster_attr = f' poster="{poster_url}"' if poster_url else ""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    color: #f1f5f9;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    overflow: hidden;
  }}
  .deck {{
    display: grid;
    grid-template-columns: 1.62fr 1fr;
    gap: 14px;
    width: 100%;
  }}
  .panel {{
    background: #131c2e;
    border: 1px solid #24334d;
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .panel-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    background: linear-gradient(180deg, #1a263d 0%, #141e32 100%);
    border-bottom: 1px solid #24334d;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.055em;
    color: #e2e8f0;
  }}
  .hdr-sub {{
    font-size: 11px;
    color: #94a3b8;
    font-weight: 600;
  }}
  .live-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 10px;
    font-weight: 700;
    background: rgba(239, 68, 68, 0.18);
    border: 1px solid rgba(239, 68, 68, 0.55);
    color: #fecaca;
  }}
  .live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 7px #ef4444;
    animation: pulse 1.3s infinite;
  }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.35; }} }}

  .stage {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #070b14;
    overflow: hidden;
  }}
  video {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    background: #070b14;
  }}
  canvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .raw-corner {{
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(10, 16, 28, 0.72);
    border: 1px solid rgba(100, 116, 139, 0.4);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 700;
    color: #f1f5f9;
    pointer-events: none;
  }}
  .raw-live {{
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(90, 18, 22, 0.80);
    border: 1px solid rgba(239, 68, 68, 0.65);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 700;
    color: #fecaca;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    pointer-events: none;
  }}
  .raw-tel {{
    position: absolute;
    bottom: 10px;
    left: 10px;
    background: rgba(10, 16, 28, 0.68);
    border: 1px solid rgba(71, 85, 105, 0.38);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 10px;
    color: #cbd5e1;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    pointer-events: none;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    background: #0f172a;
    border-top: 1px solid #1e293b;
  }}
  .btn {{
    background: #1a263c;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    flex-shrink: 0;
  }}
  .btn:hover {{ background: #263858; border-color: #60a5fa; }}
  .scrubber {{
    flex: 1;
    accent-color: #3b82f6;
    cursor: pointer;
    height: 4px;
  }}
  .timecode {{
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #cbd5e1;
    min-width: 82px;
    text-align: right;
    flex-shrink: 0;
  }}
  select.speed {{
    background: #172136;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 5px;
    font-size: 11px;
    padding: 3px 6px;
    cursor: pointer;
  }}
  .det-telemetry {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    padding: 8px 10px;
    background: #0f172a;
    border-top: 1px solid #1e293b;
    font-size: 11px;
  }}
  .dt-cell {{
    background: #131c2e;
    border: 1px solid #22304a;
    border-radius: 6px;
    padding: 5px 8px;
  }}
  .dt-k {{ font-size: 9.5px; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700; }}
  .dt-v {{ font-size: 11.5px; color: #f1f5f9; font-weight: 700; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .det-caption {{
    padding: 6px 10px 8px 10px;
    background: #0f172a;
    font-size: 11px;
    color: #94a3b8;
    line-height: 1.4;
    border-top: 1px solid rgba(30, 41, 59, 0.7);
    min-height: 44px;
  }}
  .err-banner {{
    display: none;
    position: absolute;
    inset: 0;
    align-items: center;
    justify-content: center;
    background: rgba(11, 17, 32, 0.9);
    color: #fca5a5;
    padding: 18px;
    text-align: center;
    font-size: 13px;
  }}
  @media (max-width: 900px) {{
    .deck {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="deck">
  <div class="panel">
    <div class="panel-hdr">
      <span>MAIN SCREEN - DRONE FOOTAGE</span>
      <span class="hdr-sub">{res_label}</span>
    </div>
    <div class="stage">
      <video id="rawVid" muted autoplay loop playsinline preload="auto"{poster_attr}></video>
      <div class="raw-corner">{feed_title}</div>
      <div class="raw-live"><span class="live-dot"></span>LIVE</div>
      <div class="raw-tel">ALT {alt_label} &nbsp;|&nbsp; GPS {gps_label}</div>
      <div id="rawErr" class="err-banner">Stream unavailable — check uploaded codec or file integrity.</div>
    </div>
    <div class="controls">
      <button class="btn" id="playBtn">❚❚ Pause</button>
      <input class="scrubber" id="scrubber" type="range" min="0" max="{dur_fallback}" step="0.05" value="0"/>
      <span class="timecode" id="timecode">00:00 / 00:00</span>
      <select class="speed" id="speedSel" title="Playback speed">
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="1.5">1.5×</option>
        <option value="2">2×</option>
      </select>
      <button class="btn" id="restartBtn" title="Restart stream">↺</button>
    </div>
  </div>

  <div class="panel">
    <div class="panel-hdr">
      <span>DETECTION FRAME</span>
      <span class="live-chip"><span class="live-dot"></span>CONTINUOUS STREAM</span>
    </div>
    <div class="stage" id="detStage">
      <canvas id="detCanvas"></canvas>
    </div>
    <div class="det-telemetry">
      <div class="dt-cell"><div class="dt-k">Zone</div><div class="dt-v" id="dtZone">—</div></div>
      <div class="dt-cell"><div class="dt-k">Confidence</div><div class="dt-v" id="dtConf">—</div></div>
      <div class="dt-cell"><div class="dt-k">Active Tracks</div><div class="dt-v" id="dtTracks">0</div></div>
    </div>
    <div class="det-caption" id="dtCaption">Initializing continuous OpenCV stream tracker…</div>
  </div>
</div>

<script>
(() => {{
  const REL_URL = {url_js};
  const SAMPLES = {samples_json};
  const SUPPRESSED = {supp_js};
  const QUERY = {query_js};

  let origin = "";
  try {{
    origin = window.parent && window.parent.location && window.parent.location.origin
      ? window.parent.location.origin
      : window.location.origin;
  }} catch (e) {{
    origin = window.location.origin || "";
  }}
  const isInlineData = REL_URL.startsWith("data:");
  const streamUrl = (REL_URL.startsWith("http") || isInlineData)
    ? REL_URL
    : (origin && origin !== "null" ? origin + "/" + REL_URL.replace(/^\\/+/, "") : "/" + REL_URL.replace(/^\\/+/, ""));

  const rawVid = document.getElementById("rawVid");
  const detCanvas = document.getElementById("detCanvas");
  const ctx = detCanvas.getContext("2d", {{ alpha: false }});
  const playBtn = document.getElementById("playBtn");
  const scrubber = document.getElementById("scrubber");
  const timecode = document.getElementById("timecode");
  const speedSel = document.getElementById("speedSel");
  const restartBtn = document.getElementById("restartBtn");
  const rawErr = document.getElementById("rawErr");

  const dtZone = document.getElementById("dtZone");
  const dtConf = document.getElementById("dtConf");
  const dtTracks = document.getElementById("dtTracks");
  const dtCaption = document.getElementById("dtCaption");

  const posterSrc = {poster_js};
  const posterImg = new Image();
  let posterReady = false;
  if (posterSrc) {{
    posterImg.onload = () => {{ posterReady = true; }};
    posterImg.src = posterSrc;
  }}

  if (REL_URL) {{
    rawVid.src = streamUrl;
  }} else {{
    rawErr.style.display = "flex";
    rawErr.textContent = "Web-stream proxy could not be generated for this video format.";
  }}

  rawVid.addEventListener("error", () => {{
    const code = rawVid.error ? rawVid.error.code : 0;
    const codeMap = {{
      1: "aborted",
      2: "network error",
      3: "decode error",
      4: "unsupported format or MIME type",
    }};
    const reason = codeMap[code] ? " (" + codeMap[code] + ")" : "";
    const label = isInlineData ? "inline MP4 stream" : streamUrl;
    rawErr.style.display = "flex";
    rawErr.textContent = "Unable to load stream" + reason + ": " + label;
  }});

  function fmt(sec) {{
    sec = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }}

  rawVid.addEventListener("loadedmetadata", () => {{
    if (isFinite(rawVid.duration) && rawVid.duration > 0) {{
      scrubber.max = rawVid.duration.toFixed(2);
    }}
    rawVid.play().catch(() => {{}});
  }});

  let userScrubbing = false;
  scrubber.addEventListener("input", () => {{
    userScrubbing = true;
    rawVid.currentTime = parseFloat(scrubber.value) || 0;
  }});
  scrubber.addEventListener("change", () => {{ userScrubbing = false; }});

  playBtn.addEventListener("click", () => {{
    if (rawVid.paused) {{
      rawVid.play().catch(() => {{}});
      playBtn.textContent = "❚❚ Pause";
    }} else {{
      rawVid.pause();
      playBtn.textContent = "▶ Play";
    }}
  }});

  speedSel.addEventListener("change", () => {{
    rawVid.playbackRate = parseFloat(speedSel.value) || 1.0;
  }});

  restartBtn.addEventListener("click", () => {{
    rawVid.currentTime = 0;
    if (rawVid.paused) {{
      rawVid.play().catch(() => {{}});
      playBtn.textContent = "❚❚ Pause";
    }}
  }});

  function getInterpolatedSample(t) {{
    if (!SAMPLES.length) return null;
    if (t <= SAMPLES[0].t) return SAMPLES[0];
    if (t >= SAMPLES[SAMPLES.length - 1].t) return SAMPLES[SAMPLES.length - 1];

    let lo = 0, hi = SAMPLES.length - 1;
    while (lo + 1 < hi) {{
      const mid = (lo + hi) >> 1;
      if (SAMPLES[mid].t <= t) lo = mid; else hi = mid;
    }}
    const a = SAMPLES[lo];
    const b = SAMPLES[hi];
    const span = Math.max(0.001, b.t - a.t);
    const alpha = Math.min(1, Math.max(0, (t - a.t) / span));

    const bById = {{}};
    (b.boxes || []).forEach(bx => {{ bById[bx.id] = bx; }});
    const interpBoxes = (a.boxes || []).map(ab => {{
      const bb = bById[ab.id];
      if (!bb) return ab;
      return {{
        ...ab,
        x1: ab.x1 + (bb.x1 - ab.x1) * alpha,
        y1: ab.y1 + (bb.y1 - ab.y1) * alpha,
        x2: ab.x2 + (bb.x2 - ab.x2) * alpha,
        y2: ab.y2 + (bb.y2 - ab.y2) * alpha,
        conf: ab.conf + (bb.conf - ab.conf) * alpha,
      }};
    }});

    return {{ ...(alpha < 0.5 ? a : b), boxes: interpBoxes }};
  }}

  function clamp(val, lo, hi) {{ return Math.max(lo, Math.min(hi, val)); }}

  function drawRoundedRect(x, y, w, h, r) {{
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }}

  let lastZone = "", lastConf = "", lastTracks = "", lastCaption = "";
  let cachedRectW = 0, cachedRectH = 0;

  function drawOverlay(sample) {{
    const rect = detCanvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    if (rect.width !== cachedRectW || rect.height !== cachedRectH) {{
      cachedRectW = rect.width;
      cachedRectH = rect.height;
      const dpr = Math.min(1.5, window.devicePixelRatio || 1);
      detCanvas.width = Math.round(rect.width * dpr);
      detCanvas.height = Math.round(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    const W = rect.width;
    const H = rect.height;

    if (rawVid.readyState >= 2) {{
      const vw = rawVid.videoWidth || W;
      const vh = rawVid.videoHeight || H;
      const scale = Math.max(W / vw, H / vh);
      const dw = vw * scale;
      const dh = vh * scale;
      ctx.drawImage(rawVid, (W - dw) * 0.5, (H - dh) * 0.5, dw, dh);
    }} else if (posterReady) {{
      ctx.drawImage(posterImg, 0, 0, W, H);
    }} else {{
      ctx.fillStyle = "#070b14";
      ctx.fillRect(0, 0, W, H);
    }}

    const pad = 8;
    const topTag = SUPPRESSED ? "AI STREAM • OVERRIDDEN" : "AI STREAM • LIVE TRACKING";
    ctx.font = "700 10px Inter, -apple-system, sans-serif";
    const ttW = ctx.measureText(topTag).width + 16;
    const badgeW0 = Math.min(W - pad * 2, ttW);
    const badgeH0 = 21;
    drawRoundedRect(pad, pad, badgeW0, badgeH0, 5);
    ctx.fillStyle = SUPPRESSED ? "rgba(16, 185, 129, 0.28)" : "rgba(10, 16, 28, 0.78)";
    ctx.fill();
    ctx.strokeStyle = SUPPRESSED ? "rgba(16, 185, 129, 0.8)" : "rgba(100, 116, 139, 0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = SUPPRESSED ? "#a7f3d0" : "#f1f5f9";
    ctx.fillText(topTag, pad + 8, pad + 14);

    if (!sample) return;

    const boxes = sample.boxes || [];
    let visibleCount = 0;

    // Reserve top-left pill zone so moving vehicle labels never collide with it
    boxes.forEach((b, idx) => {{
      const matchesQuery = !QUERY || (
        (b.label || "").toLowerCase().includes(QUERY) ||
        (b.cls || "").toLowerCase().includes(QUERY) ||
        (sample.zone || "").toLowerCase().includes(QUERY) ||
        (sample.detection_tag || "").toLowerCase().includes(QUERY)
      );
      if (!matchesQuery) return;
      visibleCount += 1;

      const x1 = clamp(b.x1 * W, 2, W - 2);
      const y1 = clamp(b.y1 * H, 2, H - 2);
      const x2 = clamp(b.x2 * W, x1 + 6, W - 2);
      const y2 = clamp(b.y2 * H, y1 + 6, H - 2);
      const bw = x2 - x1;
      const bh = y2 - y1;
      const col = SUPPRESSED ? "#10b981" : (b.color || "#ef4444");

      ctx.strokeStyle = col;
      ctx.lineWidth = idx === 0 ? 2.6 : 1.9;
      ctx.strokeRect(x1, y1, bw, bh);

      ctx.fillStyle = col + (idx === 0 ? "22" : "14");
      ctx.fillRect(x1, y1, bw, bh);

      const confPct = Math.round((b.conf || 0.9) * 1000) / 10;
      const lbl = `${{b.label}}  ${{confPct.toFixed(1)}}%`;
      ctx.font = idx === 0 ? "700 10.5px Inter, sans-serif" : "600 9.5px Inter, sans-serif";
      const tw = ctx.measureText(lbl).width;
      const badgeW = Math.min(W - pad * 2, tw + 12);
      const badgeH = 18;

      let bx = clamp(x1, pad, W - badgeW - pad);
      let by = y1 - badgeH - 3;
      const collidesTopBadge = (bx < pad + badgeW0 + 8) && (bx + badgeW > pad);
      const minTop = collidesTopBadge ? (pad + badgeH0 + 6) : pad;
      if (by < minTop) {{
        by = (y2 + badgeH + 3 <= H - pad) ? (y2 + 3) : clamp(y1 + 3, minTop, H - badgeH - pad);
      }}
      by = clamp(by, pad, H - badgeH - pad);

      drawRoundedRect(bx, by, badgeW, badgeH, 4);
      ctx.fillStyle = SUPPRESSED ? "rgba(6, 78, 59, 0.92)" : "rgba(15, 23, 42, 0.92)";
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(bx + 2, by, badgeW - 4, badgeH);
      ctx.clip();
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(lbl, bx + 6, by + 12.5);
      ctx.restore();
    }});

    const evPill = SUPPRESSED
      ? "SUPPRESSED • ZONE NOTE"
      : `${{(sample.detection_tag || sample.event_type || "STREAM").toUpperCase()}}`;
    ctx.font = "700 10px Inter, -apple-system, sans-serif";
    const evW = Math.min(W - pad * 2, ctx.measureText(evPill).width + 16);
    const evX = clamp(W - evW - pad, pad, W - evW - pad);
    const evY = H - 28;
    drawRoundedRect(evX, evY, evW, 20, 5);
    ctx.fillStyle = SUPPRESSED ? "rgba(6, 78, 59, 0.88)" : "rgba(153, 27, 27, 0.88)";
    ctx.fill();
    ctx.strokeStyle = SUPPRESSED ? "rgba(52, 211, 153, 0.7)" : "rgba(252, 165, 165, 0.65)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(evPill, evX + 8, evY + 13.5);

    const zTxt = sample.zone || "—";
    const cTxt = `${{(sample.confidence * 100).toFixed(1)}}%`;
    const trTxt = `${{visibleCount}} active`;
    const capTxt = sample.caption || "";
    if (zTxt !== lastZone) {{ dtZone.textContent = zTxt; lastZone = zTxt; }}
    if (cTxt !== lastConf) {{ dtConf.textContent = cTxt; lastConf = cTxt; }}
    if (trTxt !== lastTracks) {{ dtTracks.textContent = trTxt; lastTracks = trTxt; }}
    if (capTxt !== lastCaption) {{ dtCaption.textContent = capTxt; lastCaption = capTxt; }}
  }}

  let lastUiUpdate = 0;
  function tick(now) {{
    const t = rawVid.currentTime || 0;
    const dur = isFinite(rawVid.duration) && rawVid.duration > 0 ? rawVid.duration : {dur_fallback};

    if (!userScrubbing) {{
      scrubber.value = t.toFixed(2);
    }}
    if (now - lastUiUpdate > 120) {{
      timecode.textContent = `${{fmt(t)}} / ${{fmt(dur)}}`;
      lastUiUpdate = now;
    }}

    const sample = getInterpolatedSample(t);
    drawOverlay(sample);
    requestAnimationFrame(tick);
  }}

  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Session State & LangGraph Continuous Stream Orchestration
# ---------------------------------------------------------------------------


def _run_stream_graph_for_feed(
    feed: FeedSpec,
    progress_callback: Optional[Any] = None,
) -> None:
    """Analyze the externally supplied video (OpenCV or Qwen-VL) and run LangGraph orchestration."""
    use_vlm = not bool(st.session_state.demo_fallback)
    stream_data = analyze_video_stream(
        feed,
        use_vlm=use_vlm,
        progress_callback=progress_callback,
    )
    stream_windows = build_indexed_records_for_feed(feed, stream_data)

    preset_logs = [lg for lg in get_seed_logs(feed.feed_id) if lg.source.startswith("EDGE_PRESET")]
    window_frames = list(stream_windows)
    primary_win = next((w for w in window_frames if w.is_critical), None)
    if primary_win is None and window_frames:
        # Prefer highest-severity window for the Event Detection Agent panel.
        sev_rank = {Severity.CRITICAL: 4, Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1, Severity.INFO: 0}
        primary_win = max(window_frames, key=lambda w: (sev_rank.get(w.severity, 0), w.confidence))

    st.session_state.active_feed = feed
    st.session_state.stream_data = stream_data
    st.session_state.selected_feed_id = feed.feed_id
    st.session_state.indexed_frames = window_frames
    st.session_state.event_logs = list(preset_logs)
    st.session_state.incidents = []
    st.session_state.pending_interrupt = None
    st.session_state.pending_thread_id = None

    if primary_win is None:
        st.session_state.active_frame = None
        st.session_state.active_incident = None
        st.session_state.video_summary = f"No stream frames decoded for {feed.display_name}."
        st.session_state.agent_status = "MONITORING"
        return

    # Pass grounded stream window result into vlm_extract_node so arbitrary external uploads
    # always retain their actual detections and captions in fallback mode.
    grounded_vlm_seed = VLMResult(
        frame_id=primary_win.frame_id,
        timestamp_s=float(primary_win.timestamp_s),
        timestamp_str=primary_win.timestamp_str,
        zone=primary_win.zone,
        location_label=primary_win.location_label,
        event_type=primary_win.event_type,
        detection_tag=primary_win.detection_tag,
        caption=primary_win.caption,
        confidence=float(primary_win.confidence),
        detections=list(primary_win.detections),
        objects=list(primary_win.objects),
        model_name=primary_win.model_name,
        inference_ms=float(primary_win.inference_ms),
        is_fallback=(stream_data.get("engine") != "vlm"),
        image_path=feed.preview_image_path,
    ).model_dump(mode="json")

    st.session_state.run_seq = int(st.session_state.get("run_seq", 0)) + 1
    thread_id = f"{feed.feed_id}_stream_r{st.session_state.run_seq}"
    config, lf_enabled = make_run_config(
        thread_id=thread_id,
        run_name=f"vigilance_stream_{feed.feed_id.lower()}",
        extra_metadata={"feed_id": feed.feed_id, "source_file": stream_data.get("source_file", "")},
    )

    state_input = {
        "feed_id": feed.feed_id,
        "timestamp_s": float(primary_win.timestamp_s),
        "sampling_mode": st.session_state.sampling_mode,
        "fixed_interval_s": float(st.session_state.fixed_interval_s),
        "demo_fallback": bool(st.session_state.demo_fallback),
        "last_vlm_timestamp_s": None,
        "human_decision": None,
        "vlm_result": grounded_vlm_seed,
        "zone_notes": [z.model_dump(mode="json") for z in st.session_state.zone_notes],
        "indexed_frames": [f.model_dump(mode="json") for f in window_frames],
        "event_logs": [lg.model_dump(mode="json") for lg in preset_logs],
        "incidents": [],
        "applied_action_keys": list(st.session_state.applied_action_keys),
        "node_trace": [],
        "telemetry": {
            "lat": feed.lat,
            "lon": feed.lon,
            "altitude_m": feed.altitude_m,
            "resolution": feed.resolution,
            "fps": feed.fps,
            "link_type": feed.protocol,
            "wall_clock_hhmm": "18:42",
            "motion_score": 0.78,
            "frame_diff": 0.72,
            "image_path": feed.preview_image_path,
            "video_path": feed.video_path,
        },
    }

    out = st.session_state.graph.invoke(state_input, config=config)
    st.session_state.node_trace = out.get("node_trace", [])
    pdec = out.get("perception_decision") or {}
    st.session_state.last_perception_reason = pdec.get("reason", "Continuous stream active")
    st.session_state.langfuse_last_attached = lf_enabled

    if "__interrupt__" in out:
        interrupt_payload = out["__interrupt__"][0].value
        st.session_state.pending_interrupt = interrupt_payload
        st.session_state.pending_thread_id = thread_id
        st.session_state.agent_status = "AWAITING HITL"
        if out.get("indexed_frame"):
            st.session_state.active_frame = IndexedFrame.model_validate(out["indexed_frame"])
        if out.get("incident"):
            inc_obj = IncidentRecord.model_validate(out["incident"])
            st.session_state.active_incident = inc_obj
            st.session_state.incidents = [inc_obj]
        st.session_state.video_summary = generate_one_sentence_summary(
            st.session_state.indexed_frames,
            st.session_state.incidents,
            st.session_state.event_logs,
        )
        return

    if out.get("indexed_frame"):
        af = IndexedFrame.model_validate(out["indexed_frame"])
        st.session_state.active_frame = af
        st.session_state.indexed_frames = [
            af if f.frame_id == af.frame_id else f for f in st.session_state.indexed_frames
        ]
    if out.get("indexed_frames"):
        st.session_state.indexed_frames = [
            IndexedFrame.model_validate(f) for f in out["indexed_frames"]
        ]
    if out.get("incidents"):
        st.session_state.incidents = [IncidentRecord.model_validate(i) for i in out["incidents"]]
    if out.get("incident"):
        st.session_state.active_incident = IncidentRecord.model_validate(out["incident"])
    else:
        st.session_state.active_incident = None
    if out.get("event_logs"):
        st.session_state.event_logs = [LogEntry.model_validate(lg) for lg in out["event_logs"]]

    st.session_state.applied_action_keys = list(out.get("applied_action_keys") or [])
    st.session_state.video_summary = out.get("video_summary") or generate_one_sentence_summary(
        st.session_state.indexed_frames,
        st.session_state.incidents,
        st.session_state.event_logs,
    )
    st.session_state.agent_status = "MONITORING"


def _clear_active_source() -> None:
    """Reset the active external video cleanly and bump uploader nonce to avoid stale reruns."""
    st.session_state.active_feed = None
    st.session_state.stream_data = {}
    st.session_state.selected_feed_id = None
    st.session_state.active_source_key = None
    st.session_state.active_source_origin = None
    st.session_state.indexed_frames = []
    st.session_state.incidents = []
    st.session_state.active_frame = None
    st.session_state.active_incident = None
    st.session_state.pending_interrupt = None
    st.session_state.pending_thread_id = None
    st.session_state.event_logs = [
        lg for lg in get_seed_logs("EXTERNAL") if lg.source.startswith("EDGE_PRESET")
    ]
    st.session_state.video_summary = "Awaiting external video source upload."
    st.session_state.agent_status = "AWAITING SOURCE"
    st.session_state.show_replace_panel = False
    st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1


def _ingest_and_activate_upload(uploaded_file: Any) -> None:
    """Ingest an uploaded file only once per distinct file selection."""
    upload_key = f"upload::{uploaded_file.name}::{uploaded_file.size}"
    if upload_key == st.session_state.get("active_source_key"):
        return

    vlm_info = get_vlm_status()
    vlm_will_run = (not bool(st.session_state.demo_fallback)) and vlm_info["configured"]
    engine_lbl = f"Qwen/VLM ({vlm_info['model_name'].split('/')[-1]})" if vlm_will_run else "OpenCV multi-cue"

    with st.status(f"Ingesting external video `{uploaded_file.name}`…", expanded=True) as status:
        st.write("Saving video stream and optimizing codec for browser playback (if needed)…")
        feed = ingest_uploaded_video(uploaded_file.name, uploaded_file)
        st.write(f"Running continuous **{engine_lbl}** tracking across `{format_mmss(feed.duration_s)}`…")
        pbar = st.progress(0.0) if vlm_will_run else None
        _cb = (lambda frac, ts: pbar.progress(frac, text=f"VLM scanning {format_mmss(ts)}…")) if pbar else None
        _run_stream_graph_for_feed(feed, progress_callback=_cb)
        if pbar:
            pbar.progress(1.0, text="VLM tracking complete.")
        status.update(label=f"Stream ready: {feed.display_name}", state="complete", expanded=False)

    sd = st.session_state.stream_data or {}
    if vlm_will_run and sd.get("engine") != "vlm":
        st.session_state.toast_msg = (
            "warning",
            f"VLM unavailable ({sd.get('vlm_error') or 'no valid responses'}) — fell back to OpenCV tracker on `{uploaded_file.name}`.",
        )
    else:
        st.session_state.toast_msg = (
            "success",
            f"Loaded external video `{uploaded_file.name}` ({feed.resolution.replace('x', '×')} @ {int(round(feed.fps))} FPS, {format_mmss(feed.duration_s)}) via {sd.get('model_name', engine_lbl)}.",
        )
    st.session_state.active_source_key = upload_key
    st.session_state.active_source_origin = "upload"
    st.session_state.show_replace_panel = False
    st.rerun()


def _ingest_and_activate_path_or_url(raw_input: str) -> None:
    """Ingest an external video from a local disk path or direct http(s) URL."""
    target = (raw_input or "").strip().strip('"').strip("'")
    if not target:
        st.warning("Enter a valid local video file path or http(s) URL.")
        return

    is_url = target.lower().startswith(("http://", "https://"))
    source_key = f"{'url' if is_url else 'path'}::{target}"
    vlm_info = get_vlm_status()
    vlm_will_run = (not bool(st.session_state.demo_fallback)) and vlm_info["configured"]
    engine_lbl = f"VLM ({vlm_info['model_name'].split('/')[-1]})" if vlm_will_run else "OpenCV multi-cue"

    try:
        with st.status("Loading external video stream…", expanded=True) as status:
            if is_url:
                st.write("Downloading remote video stream to `assets/uploads/`…")
                feed = ingest_video_url(target)
                origin = "url"
            else:
                st.write("Reading local video metadata and publishing web stream…")
                feed = create_feed_from_video_path(target)
                origin = "local_path"
            st.write(f"Running continuous **{engine_lbl}** tracking across `{format_mmss(feed.duration_s)}`…")
            pbar = st.progress(0.0) if vlm_will_run else None
            _cb = (lambda frac, ts: pbar.progress(frac, text=f"VLM scanning {format_mmss(ts)}…")) if pbar else None
            _run_stream_graph_for_feed(feed, progress_callback=_cb)
            if pbar:
                pbar.progress(1.0, text="VLM tracking complete.")
            status.update(label=f"Stream ready: {feed.display_name}", state="complete", expanded=False)

        sd = st.session_state.stream_data or {}
        st.session_state.active_source_key = source_key
        st.session_state.active_source_origin = origin
        st.session_state.show_replace_panel = False
        st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1
        if vlm_will_run and sd.get("engine") != "vlm":
            st.session_state.toast_msg = (
                "warning",
                f"VLM unavailable ({sd.get('vlm_error') or 'no valid responses'}) — fell back to OpenCV tracker on `{feed.display_name}`.",
            )
        else:
            st.session_state.toast_msg = (
                "success",
                f"Loaded external stream `{feed.display_name}` ({feed.resolution.replace('x', '×')} @ {int(round(feed.fps))} FPS, {format_mmss(feed.duration_s)}) via {sd.get('model_name', engine_lbl)}.",
            )
        st.rerun()
    except Exception as exc:
        st.error(f"Could not load external video: {exc}")


def _render_external_source_inputs(key_prefix: str) -> None:
    """Render Upload Video File + Local Path / URL tabs consistently."""
    allowed_exts = [e.lstrip(".") for e in sorted(SUPPORTED_VIDEO_EXTS)]
    tab_up, tab_path = st.tabs(["Upload Video File", "Local File Path / Direct URL"])
    with tab_up:
        uploaded = st.file_uploader(
            "Drop or browse an external video file",
            type=allowed_exts,
            accept_multiple_files=False,
            key=f"{key_prefix}_uploader_{st.session_state.uploader_nonce}",
            help="Supports MP4, MOV, MKV, AVI, and WEBM (up to 500 MB). Large or non-H.264 files are auto-transcoded for smooth browser playback.",
        )
        if uploaded is not None:
            _ingest_and_activate_upload(uploaded)
        elif (
            key_prefix == "hero"
            and st.session_state.get("active_source_origin") == "upload"
            and st.session_state.get("active_feed") is not None
        ):
            _clear_active_source()
            st.rerun()
    with tab_path:
        with st.form(f"{key_prefix}_path_form", clear_on_submit=False):
            raw_target = st.text_input(
                "Local file path or http(s) video URL",
                placeholder=r"e.g. D:\Videos\drone_clip.mp4  or  https://example.com/feed.mp4",
            )
            if st.form_submit_button("Load External Video", type="primary"):
                _ingest_and_activate_path_or_url(raw_target)


def init_state() -> None:
    if "initialized" in st.session_state:
        return

    st.session_state.initialized = True
    st.session_state.checkpointer = MemorySaver()
    st.session_state.graph = build_vigilance_graph(checkpointer=st.session_state.checkpointer)
    st.session_state.active_feed: Optional[FeedSpec] = None
    st.session_state.stream_data: Dict[str, Any] = {}
    st.session_state.selected_feed_id: Optional[str] = None
    st.session_state.active_source_key: Optional[str] = None
    st.session_state.active_source_origin: Optional[str] = None
    st.session_state.show_replace_panel: bool = False
    st.session_state.uploader_nonce: int = 0
    st.session_state.sampling_mode = SamplingMode.ADAPTIVE.value
    st.session_state.fixed_interval_s = 10
    st.session_state.demo_fallback = True
    st.session_state.mission_search = ""
    st.session_state.zone_notes: List[ZoneNote] = []
    st.session_state.applied_action_keys: List[str] = []
    st.session_state.pending_interrupt: Optional[Dict[str, Any]] = None
    st.session_state.pending_thread_id: Optional[str] = None
    st.session_state.run_seq: int = 0
    st.session_state.indexed_frames: List[IndexedFrame] = []
    st.session_state.incidents: List[IncidentRecord] = []
    st.session_state.event_logs: List[LogEntry] = [
        lg for lg in get_seed_logs("EXTERNAL") if lg.source.startswith("EDGE_PRESET")
    ]
    st.session_state.active_frame: Optional[IndexedFrame] = None
    st.session_state.active_incident: Optional[IncidentRecord] = None
    st.session_state.node_trace: List[str] = []
    st.session_state.last_perception_reason = "Awaiting external source video"
    st.session_state.langfuse_last_attached = False
    st.session_state.video_summary = "Awaiting external video source upload."
    st.session_state.agent_status = "AWAITING SOURCE"
    st.session_state.toast_msg = None


def handle_hitl_button(action: str) -> None:
    """Resume paused LangGraph thread via Command(resume=...) or apply idempotently."""
    actor = "Command Operator"
    feed_lbl = st.session_state.selected_feed_id or "EXTERNAL"
    note = f"Executed via Event Detection Agent ({feed_lbl})"

    if st.session_state.pending_interrupt and st.session_state.pending_thread_id:
        resumed = resume_hitl_decision(
            st.session_state.graph,
            thread_id=st.session_state.pending_thread_id,
            action=action,
            actor=actor,
            note=note,
        )
        st.session_state.pending_interrupt = None
        st.session_state.pending_thread_id = None
        if resumed.get("indexed_frames"):
            st.session_state.indexed_frames = [
                IndexedFrame.model_validate(f) for f in resumed["indexed_frames"]
            ]
        if resumed.get("incidents"):
            st.session_state.incidents = [
                IncidentRecord.model_validate(i) for i in resumed["incidents"]
            ]
        if resumed.get("event_logs"):
            st.session_state.event_logs = [
                LogEntry.model_validate(lg) for lg in resumed["event_logs"]
            ]
        if resumed.get("incident"):
            st.session_state.active_incident = IncidentRecord.model_validate(resumed["incident"])
        st.session_state.applied_action_keys = list(resumed.get("applied_action_keys") or [])
        st.session_state.node_trace = resumed.get("node_trace", [])
        st.session_state.video_summary = resumed.get("video_summary") or generate_one_sentence_summary(
            st.session_state.indexed_frames,
            st.session_state.incidents,
            st.session_state.event_logs,
        )
        st.session_state.agent_status = "MONITORING"
        st.session_state.toast_msg = (
            "success",
            f"Resumed LangGraph HITL via Command(resume={action}) → status: {st.session_state.active_incident.status}.",
        )
        return

    inc = st.session_state.active_incident
    if not inc:
        st.session_state.toast_msg = ("info", "No active incident on this stream requiring operator action.")
        return

    updated_inc, updated_keys, newly_applied = apply_human_action(
        incident=inc,
        action=action,
        actor=actor,
        note=note,
        applied_action_keys=st.session_state.applied_action_keys,
    )
    st.session_state.applied_action_keys = updated_keys
    if not newly_applied:
        st.session_state.toast_msg = (
            "info",
            f"Idempotent guard: {action} was already executed for {inc.incident_id}.",
        )
        return

    st.session_state.active_incident = updated_inc
    st.session_state.incidents = [
        updated_inc if i.incident_id == updated_inc.incident_id else i
        for i in st.session_state.incidents
    ]
    st.session_state.event_logs.append(
        LogEntry(
            entry_id=f"log_hitl_{updated_inc.incident_id}_{action.lower()}",
            timestamp_str=format_mmss(0.0),
            message=f"HITL action {action} executed on {updated_inc.incident_id} by {actor}.",
            category="HITL_ACTION",
            zone=updated_inc.zone,
            severity=updated_inc.severity,
            source="HUMAN_OPERATOR",
            incident_id=updated_inc.incident_id,
        )
    )
    st.session_state.agent_status = "MONITORING"
    st.session_state.toast_msg = (
        "success",
        f"Executed {action} on {updated_inc.incident_id} (idempotent audit logged).",
    )


# ---------------------------------------------------------------------------
# Initialize
# ---------------------------------------------------------------------------

init_state()
current_feed: Optional[FeedSpec] = st.session_state.active_feed
current_stream_data: Dict[str, Any] = st.session_state.stream_data or {}
lf_cfg = get_langfuse_config()
vlm_cfg = get_vlm_status()

critical_incidents = [
    i
    for i in st.session_state.incidents
    if i.severity == Severity.CRITICAL
    and not i.suppressed
    and i.status != "SUPPRESSED_FALSE_ALARM"
]
critical_count = len(critical_incidents)

# ---------------------------------------------------------------------------
# Top Command Bar (full-width, cleanly below Streamlit Deploy toolbar)
# ---------------------------------------------------------------------------

utc_clock = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
crit_pill_cls = "vig-pill vig-pill-red" if critical_count > 0 else "vig-pill vig-pill-green"
crit_label = (
    f"⚠ {critical_count} CRITICAL INCIDENT{'S' if critical_count != 1 else ''} DETECTED"
    if critical_count > 0
    else "✓ 0 CRITICAL INCIDENTS"
)
status_str = st.session_state.agent_status
status_cls = (
    "vig-pill vig-pill-amber"
    if status_str == "AWAITING HITL"
    else "vig-pill vig-pill-blue"
    if status_str == "AWAITING SOURCE"
    else "vig-pill vig-pill-slate"
)
lf_pill_cls = "vig-pill vig-pill-green" if lf_cfg["configured"] else "vig-pill vig-pill-slate"
lf_pill_txt = "LANGFUSE: ON" if lf_cfg["configured"] else "LANGFUSE: NO-OP"

st.markdown(
    f"""
    <div class="vig-topbar">
      <div class="vig-brand">
        <svg width="26" height="26" viewBox="0 0 32 32" fill="none">
          <path d="M16 2L4 7v8c0 7.6 5.1 13.7 12 15 6.9-1.3 12-7.4 12-15V7L16 2z" fill="#172554" stroke="#60a5fa" stroke-width="2"/>
          <path d="M8.5 16c2.1-3.4 4.7-5 7.5-5s5.4 1.6 7.5 5c-2.1 3.4-4.7 5-7.5 5s-5.4-1.6-7.5-5z" stroke="#93c5fd" stroke-width="1.8" fill="none"/>
          <circle cx="16" cy="16" r="2.6" fill="#60a5fa"/>
        </svg>
        <span>VIGILANCE <span class="accent">AI</span></span>
      </div>
      <div class="vig-pills">
        <span class="vig-pill vig-pill-green"><span class="vig-dot vig-dot-green"></span>SYSTEM: ACTIVE</span>
        <span class="{crit_pill_cls}">{crit_label}</span>
        <span class="vig-pill vig-pill-slate">TIME: {utc_clock}</span>
        <span class="{lf_pill_cls}">{lf_pill_txt}</span>
        <span class="{status_cls}">AGENT STATUS: {html.escape(status_str)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.toast_msg:
    level, msg = st.session_state.toast_msg
    if level == "success":
        st.success(msg)
    elif level == "warning":
        st.warning(msg)
    else:
        st.info(msg)
    st.session_state.toast_msg = None

# ---------------------------------------------------------------------------
# Empty State: Tactical Aerial Radar Hero + Mission Ingest Console (NO sidebar)
# ---------------------------------------------------------------------------

if current_feed is None:
    hero_col, ingest_col = st.columns([1.42, 1.0], gap="medium")

    with hero_col:
        st.markdown(
            """
            <div class="vig-radar-shell">
              <div class="vig-radar-grid"></div>
              <div class="vig-scan-line"></div>
              <span class="vig-corner vig-c-tl"></span>
              <span class="vig-corner vig-c-tr"></span>
              <span class="vig-corner vig-c-bl"></span>
              <span class="vig-corner vig-c-br"></span>

              <div class="vig-radar-wrap" aria-hidden="true">
                <div class="vig-radar-ring vig-r1"></div>
                <div class="vig-radar-ring vig-r2"></div>
                <div class="vig-radar-cross-h"></div>
                <div class="vig-radar-cross-v"></div>
                <div class="vig-radar-sweep"></div>
                <div class="vig-radar-core"></div>
                <span class="vig-blip vig-blip-fire" title="Fire cue"></span>
                <span class="vig-blip vig-blip-truck" title="Truck cue"></span>
                <span class="vig-blip vig-blip-smoke" title="Smoke cue"></span>
                <span class="vig-blip vig-blip-spill" title="Spill cue"></span>
              </div>

              <div class="vig-hero-content">
                <div class="vig-hero-eyebrow"><span class="dot"></span>Autonomous Aerial Security Analyst</div>
                <div class="vig-hero-title">
                  Turn Any Drone Footage Into<br/><span class="grad">Live Tactical Intelligence</span>
                </div>
                <div class="vig-hero-sub">
                  Drop an aerial or CCTV video to launch frame-locked dual-stream playback,
                  real-time multi-cue bounding-box tracking, LangGraph HITL escalation,
                  and structured stream indexing &amp; reporting.
                </div>
              </div>

              <div class="vig-tag-row">
                <span class="vig-detect-chip"><span class="sw" style="background:#ef4444;"></span>Active Fire</span>
                <span class="vig-detect-chip"><span class="sw" style="background:#94a3b8;"></span>Smoke Plume</span>
                <span class="vig-detect-chip"><span class="sw" style="background:#f59e0b;"></span>Fire / Emergency Trucks</span>
                <span class="vig-detect-chip"><span class="sw" style="background:#38bdf8;"></span>Fluid Spills &amp; Vehicles</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ingest_col:
        st.markdown(
            """
            <div class="vig-ingest-head">
              <div class="vig-ingest-title">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#60a5fa" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                  <polyline points="17 8 12 3 7 8"/>
                  <line x1="12" y1="3" x2="12" y2="15"/>
                </svg>
                <span>MISSION VIDEO INGEST</span>
              </div>
              <span class="vig-ingest-badge">● READY</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            _render_external_source_inputs(key_prefix="hero")
            st.markdown(
                """
                <div class="vig-fmt-row">
                  <span class="vig-fmt-pill">MP4</span>
                  <span class="vig-fmt-pill">MOV</span>
                  <span class="vig-fmt-pill">MKV</span>
                  <span class="vig-fmt-pill">AVI</span>
                  <span class="vig-fmt-pill">WEBM</span>
                  <span class="vig-fmt-pill">≤ 500 MB</span>
                  <span class="vig-fmt-pill">AUTO H.264</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 4-Step Animated Mission Pipeline Strip
    st.markdown(
        """
        <div class="vig-pipeline-bar">
          <div class="vig-step-card" style="--step-accent:linear-gradient(90deg,#3b82f6,#38bdf8);">
            <div class="vig-step-top">
              <div class="vig-step-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#60a5fa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
              </div>
              <span class="vig-step-num">01</span>
            </div>
            <div class="vig-step-title">Ingest &amp; Auto-Transcode</div>
            <div class="vig-step-desc">Streams any external upload, disk path, or URL and converts oversized / MOV / MKV clips to smooth H.264 playback.</div>
          </div>

          <div class="vig-step-card" style="--step-accent:linear-gradient(90deg,#ef4444,#f59e0b);">
            <div class="vig-step-top">
              <div class="vig-step-icon" style="background:rgba(239,68,68,0.14);border-color:rgba(239,68,68,0.38);">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#f87171" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>
              </div>
              <span class="vig-step-num">02</span>
            </div>
            <div class="vig-step-title">Live Multi-Cue Tracking</div>
            <div class="vig-step-desc">Zero-lag GPU canvas mirrors the raw feed with real-time centroid-tracked boxes, confidence tags, and edge-safe labels.</div>
          </div>

          <div class="vig-step-card" style="--step-accent:linear-gradient(90deg,#f59e0b,#fbbf24);">
            <div class="vig-step-top">
              <div class="vig-step-icon" style="background:rgba(245,158,11,0.14);border-color:rgba(245,158,11,0.38);">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#fbbf24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
              </div>
              <span class="vig-step-num">03</span>
            </div>
            <div class="vig-step-title">LangGraph HITL Escalation</div>
            <div class="vig-step-desc">Checkpointed StateGraph pauses on CRITICAL alerts for idempotent Confirm, Dispatch, or Notify operator actions.</div>
          </div>

          <div class="vig-step-card" style="--step-accent:linear-gradient(90deg,#10b981,#34d399);">
            <div class="vig-step-top">
              <div class="vig-step-icon" style="background:rgba(16,185,129,0.14);border-color:rgba(16,185,129,0.38);">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#34d399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
              </div>
              <span class="vig-step-num">04</span>
            </div>
            <div class="vig-step-title">Event Indexing &amp; Export</div>
            <div class="vig-step-desc">Filter indexed stream event windows by timestamp, zone, object, or severity and export JSON or multi-sheet Excel reports.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    lf_status_txt = "Connected (" + lf_cfg["base_url"].replace("https://", "") + ")" if lf_cfg["configured"] else "Safe no-op (no keys)"
    vlm_short = vlm_cfg["model_name"].split("/")[-1]
    vlm_strip_txt = f"{vlm_short} ({vlm_cfg['provider']})" if vlm_cfg["configured"] else f"{vlm_short} (Fallback ON — add HF_TOKEN)"
    st.markdown(
        f"""
        <div class="vig-sys-strip">
          <span class="vig-sys-item"><span class="vig-dot vig-dot-green"></span>Orchestrator: <b>LangGraph StateGraph + MemorySaver</b></span>
          <span class="vig-sys-item">Detector: <b>OpenCV + Centroid Tracker</b></span>
          <span class="vig-sys-item">VLM Slot: <b>{html.escape(vlm_strip_txt)}</b></span>
          <span class="vig-sys-item">Observability: <b>Langfuse — {html.escape(lf_status_txt)}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ---------------------------------------------------------------------------
# Active External Source Strip (compact replace/clear controls)
# ---------------------------------------------------------------------------

sb_info, sb_replace, sb_clear = st.columns([4.6, 0.9, 0.65], gap="small")
with sb_info:
    avg_inf = current_stream_data.get("avg_inference_ms", 14.0)
    sample_hz = current_stream_data.get("sample_hz", 1.5)
    sample_count = current_stream_data.get("sample_count", 0)
    eng_is_vlm = current_stream_data.get("engine") == "vlm"
    eng_name = str(current_stream_data.get("model_name") or "OpenCV").split("/")[-1]
    eng_chip = f"🤖 VLM: {eng_name}" if eng_is_vlm else "⚙ OpenCV Tracker"
    st.markdown(
        f'<div class="vig-source-bar">'
        f'<div class="vig-source-title">📹 {html.escape(current_feed.display_name)}</div>'
        f'<div class="vig-source-meta">'
        f'<span class="vig-meta-chip">{html.escape(eng_chip)}</span>'
        f'<span class="vig-meta-chip">{html.escape(current_feed.resolution.replace("x", "×"))} • {int(round(current_feed.fps))} FPS</span>'
        f'<span class="vig-meta-chip">{format_mmss(current_feed.duration_s)}</span>'
        f'<span class="vig-meta-chip">{sample_count} tracks @ {sample_hz} Hz</span>'
        f'<span class="vig-meta-chip">{avg_inf} ms/chunk</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
with sb_replace:
    if st.button(
        "Close Uploader" if st.session_state.show_replace_panel else "Replace Video",
        key="btn_toggle_replace",
        width="stretch",
    ):
        st.session_state.show_replace_panel = not st.session_state.show_replace_panel
        st.rerun()
with sb_clear:
    if st.button("Clear Video", key="btn_clear_video", width="stretch"):
        _clear_active_source()
        st.rerun()

if st.session_state.show_replace_panel:
    with st.container(border=True):
        _render_external_source_inputs(key_prefix="replace")

# ---------------------------------------------------------------------------
# Continuous Synchronized Dual-Video Deck (Raw Main + Live Detection Stream)
# ---------------------------------------------------------------------------

af: Optional[IndexedFrame] = st.session_state.active_frame
is_suppressed = bool(af and af.suppressed)

inline_video_uri = _build_inline_video_data_uri(current_feed)
media_stream_url = inline_video_uri or _register_media_stream_url(current_feed)
dual_html = build_dual_stream_html(
    feed=current_feed,
    stream_data=current_stream_data,
    suppressed=is_suppressed,
    mission_query=st.session_state.mission_search,
    stream_url_override=media_stream_url,
)
components.html(dual_html, height=625, scrolling=False)

# ---------------------------------------------------------------------------
# Lower Command Strip: Stream Controls + Event Detection Agent Panel
# ---------------------------------------------------------------------------

col_ctrl, col_agent = st.columns([1.56, 1.04], gap="medium")

with col_ctrl:
    c1, c2, c3 = st.columns([1.35, 1.65, 1.05])
    with c1:
        sampling_label = st.radio(
            "Stream Sampling Mode",
            options=["Adaptive", "Fixed 5–30s"],
            index=0 if st.session_state.sampling_mode == SamplingMode.ADAPTIVE.value else 1,
            horizontal=True,
        )
        st.session_state.sampling_mode = (
            SamplingMode.ADAPTIVE.value
            if sampling_label == "Adaptive"
            else SamplingMode.FIXED_INTERVAL.value
        )
        if st.session_state.sampling_mode == SamplingMode.FIXED_INTERVAL.value:
            st.session_state.fixed_interval_s = st.slider(
                "Interval (s)", 5, 30, int(st.session_state.fixed_interval_s), key="fixed_int_slider"
            )
    with c2:
        st.session_state.mission_search = st.text_input(
            "Live Mission Search (filters live bounding boxes & logs)",
            value=st.session_state.mission_search,
            placeholder="e.g. truck, fire, smoke, spill, F150, 00:01",
        )
    with c3:
        prev_fallback = bool(st.session_state.demo_fallback)
        new_fallback = st.toggle(
            "Demo Fallback Mode",
            value=prev_fallback,
            help=(
                "ON: Fast zero-key OpenCV multi-cue tracker. "
                f"OFF: Calls {vlm_cfg['model_name']} ({vlm_cfg['provider']}) for native 2D bbox detection on any video."
            ),
        )
        if vlm_cfg["configured"]:
            st.caption(f"VLM ready: `{vlm_cfg['model_name'].split('/')[-1]}`")
        else:
            st.caption("VLM: set `HF_TOKEN` in `.env`")

        if new_fallback != prev_fallback:
            st.session_state.demo_fallback = new_fallback
            if not new_fallback and not vlm_cfg["configured"]:
                st.session_state.toast_msg = (
                    "warning",
                    "No `HF_TOKEN` or `VLM_ENDPOINT_URL` found in `.env` — staying on OpenCV tracker. Add a token in `.env` and restart to enable Qwen-VL 2D bbox detection.",
                )
            else:
                if not new_fallback:
                    with st.status(f"Running {vlm_cfg['model_name']} 2D bbox analysis…", expanded=True) as status:
                        pbar = st.progress(0.0)
                        _cb = lambda frac, ts: pbar.progress(frac, text=f"VLM scanning {format_mmss(ts)}…")
                        _run_stream_graph_for_feed(current_feed, progress_callback=_cb)
                        pbar.progress(1.0, text="VLM tracking complete.")
                        status.update(label="VLM stream analysis complete", state="complete", expanded=False)
                else:
                    _run_stream_graph_for_feed(current_feed)
                sd = st.session_state.stream_data or {}
                if not new_fallback and sd.get("engine") != "vlm":
                    st.session_state.toast_msg = (
                        "warning",
                        f"VLM call failed ({sd.get('vlm_error') or 'unknown error'}) — reverted to OpenCV tracker.",
                    )
                else:
                    eng_desc = f"VLM `{sd.get('model_name')}` ({sd.get('vlm_success_count', 0)} frames)" if sd.get("engine") == "vlm" else "OpenCV multi-cue tracker"
                    st.session_state.toast_msg = ("info", f"Switched active stream detection engine to {eng_desc}.")
            st.rerun()

    if st.session_state.mission_search.strip():
        live_hits = search_events(
            st.session_state.mission_search,
            st.session_state.indexed_frames,
            st.session_state.event_logs,
        )
        st.markdown(
            f'<div class="vig-search-pill">🔎 Live filter matched '
            f'<b>{len(live_hits["frames"])}</b> stream window(s) and '
            f'<b>{len(live_hits["logs"])}</b> log record(s) for '
            f'“{html.escape(st.session_state.mission_search)}”.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="vig-summary-card"><b>One-Sentence Video Summary:</b> '
        f'{html.escape(st.session_state.video_summary)}</div>',
        unsafe_allow_html=True,
    )

with col_agent:
    st.markdown(
        '<div class="vig-panel-header">'
        '<span>EVENT DETECTION AGENT</span>'
        '<span class="vig-pill vig-pill-green" style="padding:0.14rem 0.5rem;font-size:0.67rem;">'
        '<span class="vig-dot vig-dot-green" style="width:6px;height:6px;"></span>AI Agent</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    inc = st.session_state.active_incident
    if is_suppressed:
        banner_cls = "vig-alert-banner vig-alert-suppressed"
        banner_txt = "✓ SUPPRESSED: False-Alarm Override Active"
    elif inc and inc.severity == Severity.CRITICAL:
        banner_cls = "vig-alert-banner vig-alert-critical"
        banner_txt = f"⚠ {html.escape(inc.title)}"
    elif inc and inc.severity == Severity.HIGH:
        banner_cls = "vig-alert-banner vig-alert-high"
        banner_txt = f"▲ {html.escape(inc.title)}"
    elif af:
        banner_cls = "vig-alert-banner vig-alert-info"
        banner_txt = f"● {html.escape(af.detection_tag)}"
    else:
        banner_cls = "vig-alert-banner vig-alert-info"
        banner_txt = "● Monitoring Continuous Stream"

    loc_txt = (inc.location_label if inc else None) or (af.location_label if af else current_feed.location_label)
    type_txt = (
        (inc.event_type.value if inc else af.event_type.value).replace("_", " ").title()
        if (inc or af)
        else "Nominal Stream"
    )
    conf_val = (inc.confidence if inc else af.confidence) if (inc or af) else 0.0
    tag_txt = (inc.detection_tag if inc else af.detection_tag) if (inc or af) else "Baseline"
    actions_list = (
        inc.agent_actions
        if (inc and inc.agent_actions)
        else ["Continuous OpenCV Stream Tracking Active", "Perception Gate Monitoring"]
    )
    actions_html = "".join(f"<li>{html.escape(a)}</li>" for a in actions_list[:4])

    hitl_line = ""
    if st.session_state.pending_interrupt:
        hitl_line = (
            '<div style="margin-top:0.5rem;padding:0.4rem 0.56rem;border-radius:6px;'
            'background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.5);'
            'font-size:0.72rem;color:#fde68a;font-weight:600;">'
            '⏸ LangGraph HITL Interrupt Active — Select an action below to resume.'
            '</div>'
        )
    elif inc and inc.actions_taken:
        latest = html.escape(inc.actions_taken[-1])
        hitl_line = (
            f'<div style="margin-top:0.5rem;padding:0.36rem 0.54rem;border-radius:6px;'
            f'background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.4);'
            f'font-size:0.71rem;color:#a7f3d0;">'
            f'<b>Status: {html.escape(inc.status)}</b> — {latest}</div>'
        )

    st.markdown(
        f"""
        <div class="vig-agent-card">
          <div class="{banner_cls}">{banner_txt}</div>
          <p class="vig-meta-row"><span class="vig-meta-key">Video Feed:</span> {html.escape(current_feed.display_name)}</p>
          <p class="vig-meta-row"><span class="vig-meta-key">Location:</span> {html.escape(loc_txt)}</p>
          <p class="vig-meta-row"><span class="vig-meta-key">Type:</span> {html.escape(type_txt)}</p>
          <p class="vig-meta-row"><span class="vig-meta-key">Confidence:</span> {conf_val*100:.1f}%</p>
          <p class="vig-meta-row"><span class="vig-meta-key">Detection Tag:</span> {html.escape(tag_txt)}</p>
          <div class="vig-actions-title">Agent Actions:</div>
          <ul class="vig-actions-list">{actions_html}</ul>
          {hitl_line}
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3, gap="small")
    with b1:
        if st.button("CONFIRM INCIDENT", key="btn_confirm", width="stretch"):
            handle_hitl_button("CONFIRM_INCIDENT")
            st.rerun()
    with b2:
        if st.button("DISPATCH UNITS", key="btn_dispatch", width="stretch"):
            handle_hitl_button("DISPATCH_UNITS")
            st.rerun()
    with b3:
        if st.button("NOTIFY MANAGEMENT", key="btn_notify", width="stretch"):
            handle_hitl_button("NOTIFY_MANAGEMENT")
            st.rerun()

# ---------------------------------------------------------------------------
# Forensic Drawers: Indexed Stream Events + Export (balanced full-width tabs)
# ---------------------------------------------------------------------------

st.markdown("<hr style='border:none;border-top:1px solid #1e293b;margin:0.85rem 0 0.45rem 0;'/>", unsafe_allow_html=True)

tab_idx, tab_export = st.tabs(
    [
        "Indexed Stream Events",
        "Export (JSON / Excel)",
    ]
)

with tab_idx:
    max_dur = max(1.0, float(current_stream_data.get("duration_s") or current_feed.duration_s or 10.0))
    fc1, fc2, fc3, fc4 = st.columns([1.6, 1.0, 1.4, 1.0])
    with fc1:
        ts_range = st.slider("Timestamp Range (s)", 0.0, max_dur, (0.0, max_dur), 0.5)
    with fc2:
        zones = ["All"] + sorted({f.zone for f in st.session_state.indexed_frames})
        sel_zone = st.selectbox("Zone", zones)
    with fc3:
        obj_q = st.text_input("Object / Keyword Filter", value=st.session_state.mission_search, placeholder="truck, fire, smoke, spill")
    with fc4:
        sel_sev = st.selectbox("Severity", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"])

    filtered = filter_frames(
        st.session_state.indexed_frames,
        timestamp_range=ts_range,
        zone=None if sel_zone == "All" else sel_zone,
        object_query=obj_q,
        severity=sel_sev,
        include_suppressed=True,
    )
    st.caption(
        f"Showing **{len(filtered)}** of **{len(st.session_state.indexed_frames)}** continuous stream event window(s) for `{current_feed.display_name}`."
    )
    if filtered:
        st.dataframe(
            frames_to_dataframe(filtered)[
                ["timestamp", "feed_id", "zone", "event_type", "severity", "confidence", "detection_tag", "objects", "caption"]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No indexed stream events match the active filters.")

with tab_export:
    st.markdown("##### Export Forensic Stream Report")
    json_payload = export_json(
        st.session_state.indexed_frames,
        st.session_state.incidents,
        st.session_state.event_logs,
        st.session_state.zone_notes,
    )
    xlsx_bytes = export_excel_bytes(
        st.session_state.indexed_frames,
        st.session_state.incidents,
        st.session_state.event_logs,
        st.session_state.zone_notes,
    )
    ex1, ex2 = st.columns(2, gap="medium")
    ex1.download_button(
        label="⬇ Download Forensic Report (JSON)",
        data=json_payload,
        file_name=f"{current_feed.feed_id.lower()}_report.json",
        mime="application/json",
        width="stretch",
    )
    ex2.download_button(
        label="⬇ Download Multi-Sheet Workbook (Excel .xlsx)",
        data=xlsx_bytes,
        file_name=f"{current_feed.feed_id.lower()}_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    with st.expander("Preview JSON Payload", expanded=False):
        st.code(json_payload, language="json")
