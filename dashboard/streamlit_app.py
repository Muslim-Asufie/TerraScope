"""TerraScope standalone 6-page Botanical Field Atlas web app powered by Streamlit."""

from __future__ import annotations

import base64
import html
import json
import mimetypes
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import RESULTS_DIR, SOIL_IMAGES_DIR  # noqa: E402
from src.model_loader import get_model_manager, load_soil_information  # noqa: E402
from src.prediction import compare_models_on_image, predict_with_model_key  # noqa: E402

# Botanical Field Atlas Palette (WCAG AA verified >= 5.16:1)
IVORY = "#FAF7F0"
IVORY_ELEVATED = "#FFFDF9"
SAND = "#EAE0CC"
SAND_SOFT = "#F2EBDC"
BORDER = "#D4C5A9"
BORDER_STRONG = "#B8A583"
FOREST = "#1B3B2B"
FOREST_MID = "#244B37"
FOREST_TINT = "#E3EAE5"
ACCENT = "#8A4B1E"
ACCENT_HOVER = "#733D17"
ACCENT_TINT = "#F5E9E0"
INK = "#1E2A22"
INK_MUTED = "#4A5A4F"
INK_MUTED_SAND = "#425247"

NAV_ITEMS = [
    ("beranda", "Beranda"),
    ("klasifikasi", "Klasifikasi"),
    ("perbandingan", "Perbandingan"),
    ("ensiklopedia", "Ensiklopedia"),
    ("dataset", "Dataset"),
    ("tentang", "Tentang"),
]
VALID_PAGES = {key for key, _ in NAV_ITEMS}

LOGO_PATH = PROJECT_ROOT / "static" / "images" / "logo.svg"

st.set_page_config(
    page_title="TerraScope | Atlas Identifikasi Tanah",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def image_to_data_uri(path_str: str) -> str:
    """Convert a local image file to a base64 data URI for reliable Streamlit Cloud rendering."""
    path = Path(path_str)
    if not path.exists():
        return ""
    mime, _ = mimetypes.guess_type(str(path))
    if path.suffix.lower() == ".svg":
        mime = "image/svg+xml"
    elif not mime:
        mime = "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@st.cache_data
def load_all_results() -> dict[str, Any]:
    """Load real metrics, histories, reports, and dataset statistics from results/."""
    with (RESULTS_DIR / "experiment_summary.json").open("r", encoding="utf-8") as handle:
        experiment = json.load(handle)
    with (RESULTS_DIR / "dataset_summary.json").open("r", encoding="utf-8") as handle:
        dataset = json.load(handle)

    conclusion_paragraphs: list[str] = []
    conclusion_path = RESULTS_DIR / "conclusion.md"
    if conclusion_path.exists():
        raw = conclusion_path.read_text(encoding="utf-8").strip()
        for block in raw.split("\n\n"):
            cleaned = block.strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            single = " ".join(line.strip() for line in cleaned.splitlines()).replace("**", "")
            conclusion_paragraphs.append(single)

    return {
        "experiment": experiment,
        "dataset": dataset,
        "conclusion_paragraphs": conclusion_paragraphs,
        "comparison": pd.read_csv(RESULTS_DIR / "comparison" / "model_comparison.csv"),
        "efficiency": pd.read_csv(RESULTS_DIR / "comparison" / "computational_efficiency.csv"),
        "overfitting": pd.read_csv(RESULTS_DIR / "comparison" / "overfitting_analysis.csv"),
        "class_dist": pd.read_csv(RESULTS_DIR / "dataset" / "class_distribution.csv"),
        "split_dist": pd.read_csv(RESULTS_DIR / "dataset" / "split_distribution.csv"),
        "aug_dist": pd.read_csv(RESULTS_DIR / "dataset" / "augmentation_distribution.csv"),
        "cnn_history": pd.read_csv(RESULTS_DIR / "cnn" / "training_history.csv"),
        "mob_history": pd.read_csv(RESULTS_DIR / "mobilenetv2" / "training_history.csv"),
        "cnn_report": pd.read_csv(RESULTS_DIR / "cnn" / "classification_report.csv", index_col=0),
        "mob_report": pd.read_csv(
            RESULTS_DIR / "mobilenetv2" / "classification_report.csv", index_col=0
        ),
        "cnn_cm": pd.read_csv(RESULTS_DIR / "cnn" / "confusion_matrix.csv", index_col=0),
        "mob_cm": pd.read_csv(RESULTS_DIR / "mobilenetv2" / "confusion_matrix.csv", index_col=0),
    }


@st.cache_data
def get_enriched_soils() -> list[dict[str, Any]]:
    """Combine soil_information.json with MobileNetV2 F1 scores and dataset counts."""
    bundle = load_all_results()
    mob_report = bundle["mob_report"]
    class_dist = bundle["class_dist"].set_index("label")
    soils: list[dict[str, Any]] = []

    for item in load_soil_information():
        cls = item["class_name"]
        enriched = dict(item)
        enriched["f1_mobilenet"] = (
            round(float(mob_report.loc[cls, "f1-score"]) * 100.0, 2)
            if cls in mob_report.index
            else 0.0
        )
        if cls in class_dist.index:
            enriched["sample_total"] = int(class_dist.loc[cls, "Total"])
            enriched["sample_train"] = int(class_dist.loc[cls, "Training"])
            enriched["sample_test"] = int(class_dist.loc[cls, "Testing"])
        else:
            enriched["sample_total"] = 0
            enriched["sample_train"] = 0
            enriched["sample_test"] = 0
        img_path = SOIL_IMAGES_DIR / f"{item['slug']}.png"
        enriched["image_path"] = str(img_path)
        enriched["image_uri"] = image_to_data_uri(str(img_path))
        soils.append(enriched)
    return soils


@st.cache_resource
def get_cached_manager():
    """Cache PyTorch ModelManager across Streamlit reruns."""
    return get_model_manager()


def _fmt_int(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _plotly_layout(fig: go.Figure, title: str, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Fraunces, Georgia, serif", size=17, color=FOREST)),
        paper_bgcolor=IVORY_ELEVATED,
        plot_bgcolor=IVORY,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK, size=12),
        xaxis=dict(title=x_title, gridcolor="rgba(184, 165, 131, 0.38)"),
        yaxis=dict(title=y_title, gridcolor="rgba(184, 165, 131, 0.38)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=46, r=20, t=64, b=46),
    )
    return fig


def inject_atlas_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        /* Hide default Streamlit chrome while keeping sidebar toggle available on mobile */
        #MainMenu,
        footer,
        [data-testid="stToolbarActions"],
        [data-testid="stStatusWidget"],
        [data-testid="stDecoration"] {{
            display: none !important;
        }}

        /* Desktop: use polished custom horizontal top nav bar, hide sidebar toggle */
        @media (min-width: 769px) {{
            [data-testid="stSidebar"],
            [data-testid="collapsedControl"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stExpandSidebarButton"],
            [data-testid="stToolbar"] {{
                display: none !important;
            }}
            [data-testid="stHeader"] {{
                height: 0 !important;
                min-height: 0 !important;
                background: transparent !important;
            }}
        }}

        /* Sidebar styling (Botanical Field Atlas) */
        [data-testid="stSidebar"] {{
            background-color: {SAND} !important;
            border-right: 1px solid {BORDER_STRONG} !important;
        }}
        [data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: {FOREST} !important;
            font-weight: 600 !important;
            padding: 0.55rem 0.9rem !important;
            border-radius: 8px !important;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background-color: rgba(250, 247, 240, 0.65) !important;
            border-color: {BORDER_STRONG} !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {FOREST} !important;
            color: {IVORY} !important;
            border-color: {FOREST} !important;
            border-left: 4px solid {ACCENT} !important;
            border-bottom: 1px solid {FOREST} !important;
        }}

        .stApp {{
            background-color: {IVORY};
            color: {INK};
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .block-container {{
            max-width: 1200px !important;
            padding: 1rem 1.5rem 2.5rem 1.5rem !important;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Fraunces', Georgia, serif !important;
            color: {FOREST} !important;
            letter-spacing: -0.015em;
        }}
        p, li {{
            font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
            line-height: 1.62;
        }}
        .mono {{
            font-family: 'IBM Plex Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
        }}

        /* Pointer affordance and high-contrast focus (R-32, R-39) */
        button, a, select, input[type="checkbox"], input[type="radio"] {{
            cursor: pointer;
        }}
        button:focus-visible, a:focus-visible {{
            outline: 2px solid {ACCENT} !important;
            outline-offset: 2px !important;
        }}

        /* Buttons matching Botanical Field Atlas */
        .stButton > button {{
            min-height: 44px;
            border-radius: 8px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.92rem;
            font-weight: 600;
            border: 1.5px solid {BORDER_STRONG};
            background-color: {IVORY_ELEVATED};
            color: {FOREST};
            transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease;
        }}
        .stButton > button:hover {{
            background-color: {SAND};
            border-color: {FOREST};
            color: {FOREST};
        }}
        .stButton > button[kind="primary"] {{
            background-color: {FOREST};
            border-color: {FOREST};
            color: {IVORY};
            border-bottom: 3px solid {ACCENT};
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {FOREST_MID};
            border-color: {FOREST_MID};
            color: {IVORY};
        }}

        /* Top navigation bar shell (Desktop) */
        .st-key-atlas_topnav {{
            background-color: {IVORY_ELEVATED};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 0.65rem 1rem !important;
            margin-bottom: 1.35rem;
            box-shadow: 0 8px 22px rgba(27, 59, 43, 0.06);
        }}
        .st-key-atlas_topnav_links .stButton > button {{
            min-height: 40px;
            border-radius: 8px;
            border: 1px solid transparent;
            background-color: transparent;
            color: {INK};
            font-size: 0.89rem;
            font-weight: 600;
            padding: 0.35rem 0.5rem;
        }}
        .st-key-atlas_topnav_links .stButton > button:hover {{
            background-color: {SAND_SOFT};
            border-color: {BORDER};
            color: {FOREST};
        }}
        .st-key-atlas_topnav_links .stButton > button[kind="primary"] {{
            background-color: {FOREST};
            color: {IVORY};
            border-color: {FOREST};
            border-bottom: 3px solid {ACCENT};
        }}
        .atlas-brand {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.1rem 0;
        }}
        .atlas-brand img {{
            width: 38px;
            height: 38px;
            flex-shrink: 0;
        }}
        .atlas-brand-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.32rem;
            font-weight: 700;
            color: {FOREST};
            line-height: 1.08;
        }}
        .atlas-brand-sub {{
            font-size: 0.74rem;
            color: {INK_MUTED};
            font-weight: 500;
        }}
        .nav-divider {{
            display: none;
        }}

        /* Hero with subtle topographic contour lines (R-07 soil survey motif) */
        .atlas-hero-copy {{
            position: relative;
            padding: 1.75rem 1.75rem 1.5rem 1.75rem;
            border-radius: 14px;
            background-color: {IVORY};
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='640' height='640' viewBox='0 0 640 640'%3E%3Cg fill='none' stroke='%23C9B99B' stroke-width='1.05' opacity='0.52'%3E%3Cpath d='M-40 120C90 60 190 210 340 150C490 90 540 20 690 80'/%3E%3Cpath d='M-40 210C110 140 220 290 370 225C510 165 560 115 690 170'/%3E%3Cpath d='M-40 310C135 230 250 370 415 300C545 245 600 215 690 260'/%3E%3Cpath d='M-40 420C150 340 265 470 440 405C560 360 610 335 690 385'/%3E%3Cpath d='M-40 530C140 460 280 570 460 510C575 470 620 460 690 500'/%3E%3C/g%3E%3C/svg%3E");
            background-size: 520px 520px;
            border: 1px solid {BORDER};
            margin-bottom: 1rem;
        }}
        .atlas-hero-copy h1 {{
            font-size: clamp(2rem, 3.8vw, 3.05rem) !important;
            line-height: 1.14 !important;
            margin: 0 0 0.9rem 0 !important;
            color: {FOREST} !important;
        }}
        .atlas-hero-lead {{
            font-size: 1.04rem;
            color: {INK_MUTED};
            max-width: 54ch;
            margin: 0 0 1.1rem 0;
        }}
        .atlas-hero-foot {{
            font-size: 0.9rem;
            color: {INK_MUTED};
            padding-top: 0.85rem;
            border-top: 1px solid {BORDER};
            margin: 0;
        }}

        /* Interactive Specimen Plate */
        .specimen-plate {{
            background: {IVORY_ELEVATED};
            border: 1px solid {BORDER_STRONG};
            border-radius: 16px;
            padding: 0.9rem;
            box-shadow: 0 10px 26px rgba(27, 59, 43, 0.08);
            margin-bottom: 0.65rem;
        }}
        .specimen-plate-img {{
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            border-radius: 10px;
            border: 1px solid {BORDER};
            display: block;
            background: {SAND};
        }}
        .specimen-caption {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.75rem;
            padding: 0.8rem 0.2rem 0.2rem 0.2rem;
        }}
        .specimen-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.2rem;
            font-weight: 600;
            color: {FOREST};
            margin: 0;
        }}
        .specimen-sub {{
            font-size: 0.84rem;
            color: {INK_MUTED};
            margin: 0.15rem 0 0 0;
        }}
        .specimen-f1 {{
            text-align: right;
            flex-shrink: 0;
        }}
        .specimen-f1 strong {{
            display: block;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.1rem;
            color: {ACCENT};
        }}
        .specimen-f1 span {{
            font-size: 0.76rem;
            color: {INK_MUTED};
        }}

        /* Forest Green 4-column metrics ledger */
        .forest-ledger {{
            background: {FOREST};
            color: {IVORY};
            border-radius: 14px;
            padding: 0.4rem 0.8rem;
            margin: 1.5rem 0 2rem 0;
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            border-bottom: 4px solid {ACCENT};
        }}
        .ledger-cell {{
            padding: 1.35rem 1.15rem;
            border-right: 1px solid rgba(234, 224, 204, 0.24);
        }}
        .ledger-cell:last-child {{
            border-right: 0;
        }}
        .ledger-val {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.75rem, 2.7vw, 2.35rem);
            font-weight: 600;
            color: {SAND};
            line-height: 1.12;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.35rem;
        }}
        .ledger-lbl {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {IVORY};
            margin-bottom: 0.2rem;
        }}
        .ledger-note {{
            font-size: 0.82rem;
            color: {SAND};
            opacity: 0.92;
        }}

        /* Sand Beige editorial workflow ledger */
        .sand-band {{
            background: {SAND};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 1.75rem 1.85rem;
            margin: 1.5rem 0 2rem 0;
        }}
        .kicker {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {ACCENT};
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}
        .sand-band h2 {{
            margin: 0 0 0.45rem 0 !important;
            font-size: clamp(1.45rem, 2.5vw, 2rem) !important;
        }}
        .workflow-row {{
            display: grid;
            grid-template-columns: 64px minmax(0, 0.85fr) minmax(0, 1.45fr);
            gap: 1rem;
            padding: 1.05rem 0;
            border-top: 1px solid {BORDER_STRONG};
            align-items: start;
        }}
        .workflow-row:last-child {{
            border-bottom: 1px solid {BORDER_STRONG};
        }}
        .workflow-num {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1rem;
            font-weight: 600;
            color: {ACCENT};
        }}
        .workflow-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.15rem;
            font-weight: 600;
            color: {FOREST};
            margin: 0;
        }}
        .workflow-desc {{
            font-size: 0.94rem;
            color: {INK_MUTED_SAND};
            margin: 0;
        }}

        /* Page banner */
        .page-banner {{
            background: {SAND_SOFT};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 1.65rem 1.85rem;
            margin-bottom: 1.5rem;
        }}
        .page-banner h1 {{
            font-size: clamp(1.75rem, 3.2vw, 2.5rem) !important;
            margin: 0 0 0.45rem 0 !important;
        }}
        .page-banner p {{
            margin: 0;
            color: {INK_MUTED_SAND};
            max-width: 68ch;
            font-size: 1rem;
        }}

        /* Verdict Banner */
        .verdict-band {{
            background: {FOREST};
            color: {IVORY};
            border-radius: 14px;
            padding: 1.6rem 1.75rem;
            margin-bottom: 1.5rem;
            display: grid;
            grid-template-columns: minmax(0, 1.3fr) minmax(0, 0.7fr);
            gap: 1.5rem;
            align-items: center;
        }}
        .verdict-band h2 {{
            color: {IVORY} !important;
            margin: 0.25rem 0 0.5rem 0 !important;
        }}
        .verdict-band p {{
            color: {SAND};
            margin: 0;
            font-size: 0.95rem;
        }}
        .verdict-stats {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
        }}
        .verdict-stat {{
            background: rgba(250, 247, 240, 0.1);
            border: 1px solid rgba(234, 224, 204, 0.3);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }}
        .verdict-stat strong {{
            display: block;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.35rem;
            color: {SAND};
        }}
        .verdict-stat span {{
            font-size: 0.8rem;
            color: {IVORY};
        }}

        /* Soil Cards (uniform height & aligned titles/tags/buttons) */
        .soil-card {{
            background: {IVORY_ELEVATED};
            border: 1px solid {BORDER};
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 0.6rem;
            display: flex;
            flex-direction: column;
            height: 100%;
        }}
        .soil-card img {{
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            display: block;
            background: {SAND};
            flex-shrink: 0;
        }}
        .soil-card-body {{
            padding: 0.9rem 1rem 0.95rem 1rem;
            display: flex;
            flex-direction: column;
            flex: 1;
        }}
        .soil-card-head {{
            display: flex;
            align-items: flex-start;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
            min-height: 2.95rem;
        }}
        .soil-swatch {{
            width: 12px;
            height: 12px;
            border-radius: 3px;
            border: 1px solid rgba(30, 42, 34, 0.25);
            flex-shrink: 0;
            margin-top: 0.28rem;
        }}
        .soil-card-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.02rem;
            font-weight: 600;
            line-height: 1.28;
            color: {FOREST};
            margin: 0;
        }}
        .soil-card-meta {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.77rem;
            color: {INK_MUTED};
            margin-bottom: 0.55rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .soil-card-summary {{
            font-size: 0.89rem;
            color: {INK_MUTED};
            margin-bottom: 0.65rem;
            flex: 1;
        }}
        .tag-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: auto;
        }}
        .soil-card .atlas-tag {{
            white-space: nowrap;
            font-size: 0.74rem;
            padding: 0.16rem 0.44rem;
        }}

        /* Uniform 4:3 thumbnail tiles for Klasifikasi specimen picker */
        .picker-thumb-wrap {{
            width: 100%;
            aspect-ratio: 4 / 3;
            overflow: hidden;
            border-radius: 8px;
            border: 2px solid {BORDER};
            background: {SAND};
            margin-bottom: 0.4rem;
            transition: border-color 0.16s ease, box-shadow 0.16s ease;
        }}
        .picker-thumb-wrap.is-active {{
            border-color: {ACCENT};
            box-shadow: 0 0 0 2px rgba(138, 75, 30, 0.22);
        }}
        .picker-thumb {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }}
        .atlas-tag {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.18rem 0.52rem;
            border-radius: 4px;
            background: {SAND_SOFT};
            color: {FOREST};
            border: 1px solid {BORDER};
        }}
        .atlas-tag-forest {{
            background: {FOREST_TINT};
            color: {FOREST};
            border-color: #B4C8BB;
        }}
        .atlas-tag-accent {{
            background: {ACCENT_TINT};
            color: {ACCENT};
            border-color: #D7B49A;
        }}

        /* KPI cards (Dataset / Classification) */
        .kpi-card {{
            background: {SAND_SOFT};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1rem 1.1rem;
            height: 100%;
        }}
        .kpi-card.is-primary {{
            background: {FOREST};
            border-color: {FOREST};
            color: {IVORY};
        }}
        .kpi-val {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.75rem;
            font-weight: 600;
            color: {FOREST};
            line-height: 1.15;
        }}
        .kpi-card.is-primary .kpi-val {{
            color: {SAND};
        }}
        .kpi-lbl {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {INK};
            margin-top: 0.25rem;
        }}
        .kpi-card.is-primary .kpi-lbl {{
            color: {IVORY};
        }}
        .kpi-note {{
            font-size: 0.8rem;
            color: {INK_MUTED};
            margin-top: 0.15rem;
        }}
        .kpi-card.is-primary .kpi-note {{
            color: {SAND};
        }}

        /* Delta List */
        .delta-list {{
            border-top: 1px solid {BORDER};
            margin: 0.85rem 0 1.25rem 0;
        }}
        .delta-row {{
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.68rem 0;
            border-bottom: 1px solid {BORDER};
            font-size: 0.93rem;
        }}
        .delta-row strong {{
            font-family: 'IBM Plex Mono', monospace;
            color: {FOREST};
        }}

        /* Empty state box */
        .empty-state {{
            background: {SAND_SOFT};
            border: 1.5px dashed {BORDER_STRONG};
            border-radius: 12px;
            padding: 2rem 1.5rem;
            text-align: center;
        }}
        .empty-state h3 {{
            font-size: 1.18rem !important;
            margin: 0 0 0.45rem 0 !important;
        }}
        .empty-state p {{
            color: {INK_MUTED_SAND};
            max-width: 48ch;
            margin: 0 auto;
            font-size: 0.94rem;
        }}

        /* Agronomic guide box */
        .agro-box {{
            background: {SAND_SOFT};
            border: 1px solid {BORDER_STRONG};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-top: 1rem;
        }}
        .agro-box h3 {{
            margin: 0 0 0.4rem 0 !important;
            font-size: 1.18rem !important;
        }}
        .agro-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.6rem;
            margin: 0.75rem 0 0.85rem 0;
        }}
        .agro-cell {{
            background: {IVORY_ELEVATED};
            border: 1px solid {BORDER};
            border-radius: 6px;
            padding: 0.55rem 0.7rem;
        }}
        .agro-cell span {{
            display: block;
            font-size: 0.75rem;
            color: {INK_MUTED};
        }}
        .agro-cell strong {{
            font-size: 0.9rem;
            color: {FOREST};
        }}

        /* Editorial Footer */
        .atlas-footer {{
            margin-top: 3rem;
            background: {FOREST};
            color: {SAND};
            border-radius: 14px;
            padding: 1.75rem 2rem;
            border-top: 4px solid {ACCENT};
        }}
        .footer-grid {{
            display: grid;
            grid-template-columns: minmax(0, 1.4fr) minmax(0, 0.6fr);
            gap: 1.5rem;
            padding-bottom: 1.15rem;
            border-bottom: 1px solid rgba(234, 224, 204, 0.22);
        }}
        .footer-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: {IVORY};
            margin-bottom: 0.4rem;
        }}
        .footer-bottom {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
            padding-top: 0.95rem;
            font-size: 0.84rem;
            color: {SAND};
        }}

        /* Responsive reflow (Tablet & Phone) */
        @media (max-width: 1024px) {{
            .forest-ledger {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .ledger-cell:nth-child(2) {{
                border-right: 0;
            }}
            .ledger-cell:nth-child(1),
            .ledger-cell:nth-child(2) {{
                border-bottom: 1px solid rgba(234, 224, 204, 0.24);
            }}
            .verdict-band {{
                grid-template-columns: 1fr;
            }}
        }}
        @media (max-width: 768px) {{
            /* Transparent click-through header layer holding only the sidebar toggle on the right */
            [data-testid="stHeader"] {{
                position: fixed !important;
                top: 0 !important;
                left: 0 !important;
                right: 0 !important;
                height: 4.25rem !important;
                min-height: 4.25rem !important;
                background: transparent !important;
                border: 0 !important;
                z-index: 1000004 !important;
                pointer-events: none !important;
            }}
            [data-testid="stToolbar"] {{
                background: transparent !important;
                padding: 0 !important;
                height: 4.25rem !important;
                pointer-events: none !important;
            }}
            [data-testid="collapsedControl"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stExpandSidebarButton"] {{
                pointer-events: auto !important;
                position: fixed !important;
                top: 0.8rem !important;
                right: 0.9rem !important;
                left: auto !important;
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                background-color: {SAND} !important;
                color: {FOREST} !important;
                border: 1.5px solid {BORDER_STRONG} !important;
                border-radius: 8px !important;
                min-width: 42px !important;
                min-height: 42px !important;
                z-index: 1000005 !important;
                box-shadow: 0 2px 8px rgba(27, 59, 43, 0.08) !important;
            }}
            /* Fixed TerraScope brand header always stays on top */
            .st-key-atlas_topnav {{
                position: fixed !important;
                top: 0 !important;
                left: 0 !important;
                right: 0 !important;
                height: 4.25rem !important;
                margin: 0 !important;
                padding: 0.5rem 4.25rem 0.5rem 0.95rem !important;
                border-radius: 0 !important;
                border-top: 0 !important;
                border-left: 0 !important;
                border-right: 0 !important;
                border-bottom: 1px solid {BORDER} !important;
                background-color: {IVORY_ELEVATED} !important;
                box-shadow: 0 2px 10px rgba(27, 59, 43, 0.08) !important;
                z-index: 1000003 !important;
                display: flex !important;
                align-items: center !important;
            }}
            .st-key-atlas_topnav_links {{
                display: none !important;
            }}
            /* Sidebar opens strictly BELOW the fixed TerraScope header */
            [data-testid="stSidebar"] {{
                top: 4.25rem !important;
                height: calc(100vh - 4.25rem) !important;
                height: calc(100dvh - 4.25rem) !important;
                max-height: calc(100dvh - 4.25rem) !important;
                z-index: 1000002 !important;
                width: min(290px, 82vw) !important;
                box-shadow: 4px 12px 28px rgba(27, 59, 43, 0.18) !important;
            }}
            [data-testid="stSidebar"] .atlas-brand {{
                display: none !important;
            }}
            [data-testid="stSidebarUserContent"] {{
                padding-top: 0.75rem !important;
            }}
            .block-container {{
                padding: 5.1rem 0.95rem 2rem 0.95rem !important;
            }}
        }}
        @media (max-width: 680px) {{
            .block-container {{
                padding: 5.1rem 0.85rem 2rem 0.85rem !important;
            }}
            .forest-ledger,
            .workflow-row,
            .agro-grid,
            .footer-grid,
            .verdict-stats {{
                grid-template-columns: 1fr;
            }}
            .ledger-cell {{
                border-right: 0;
                border-bottom: 1px solid rgba(234, 224, 204, 0.24);
                padding: 1rem;
            }}
            .ledger-cell:last-child {{
                border-bottom: 0;
            }}
            .atlas-hero-copy,
            .sand-band,
            .page-banner,
            .atlas-footer {{
                padding: 1.2rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_navigation_state() -> str:
    if "active_page" not in st.session_state:
        qp_page = st.query_params.get("page", "beranda")
        if isinstance(qp_page, list):
            qp_page = qp_page[0]
        qp_page = str(qp_page).strip().lower()
        st.session_state["active_page"] = qp_page if qp_page in VALID_PAGES else "beranda"

    if "selected_sample_slug" not in st.session_state:
        qp_sample = st.query_params.get("sample", "alluvial-soil")
        if isinstance(qp_sample, list):
            qp_sample = qp_sample[0]
        st.session_state["selected_sample_slug"] = str(qp_sample).strip().lower()

    if "hero_slug" not in st.session_state:
        st.session_state["hero_slug"] = "alluvial-soil"

    return str(st.session_state["active_page"])


def navigate_to(page: str, sample_slug: str | None = None) -> None:
    st.session_state["active_page"] = page
    st.query_params["page"] = page
    if sample_slug:
        st.session_state["selected_sample_slug"] = sample_slug
        st.session_state["clf_source_mode"] = "Pilih Spesimen Dataset"
        st.query_params["sample"] = sample_slug
    st.rerun()


def render_sidebar_nav(active_page: str) -> None:
    """Collapsible navigation drawer used on mobile screens."""
    logo_uri = image_to_data_uri(str(LOGO_PATH))
    with st.sidebar:
        img_tag = f'<img src="{logo_uri}" alt="Logo TerraScope">' if logo_uri else ""
        st.markdown(
            f'<div class="atlas-brand" style="margin-bottom:0.85rem;">{img_tag}'
            '<div><div class="atlas-brand-title">TerraScope</div>'
            '<div class="atlas-brand-sub">Atlas Identifikasi Tanah</div></div></div>',
            unsafe_allow_html=True,
        )
        st.caption("NAVIGASI")
        for key, label in NAV_ITEMS:
            is_active = active_page == key
            if st.button(
                label,
                key=f"sb_nav_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                navigate_to(key)
        st.divider()
        st.caption("Model utama: MobileNetV2 (95.14% Test Accuracy)")
        st.caption("Dataset: Soil Data V3 (8 kelas)")


def render_top_nav(active_page: str) -> None:
    """Polished desktop header bar (links collapse into sidebar on mobile)."""
    logo_uri = image_to_data_uri(str(LOGO_PATH))
    with st.container(key="atlas_topnav"):
        brand_col, nav_col = st.columns([0.29, 0.71], vertical_alignment="center")
        with brand_col:
            img_tag = f'<img src="{logo_uri}" alt="Logo TerraScope">' if logo_uri else ""
            st.markdown(
                f'<div class="atlas-brand">{img_tag}'
                '<div><div class="atlas-brand-title">TerraScope</div>'
                '<div class="atlas-brand-sub">Atlas Identifikasi Tanah</div></div></div>',
                unsafe_allow_html=True,
            )
        with nav_col:
            with st.container(key="atlas_topnav_links"):
                btn_cols = st.columns(len(NAV_ITEMS), gap="small")
                for col, (key, label) in zip(btn_cols, NAV_ITEMS):
                    with col:
                        is_active = active_page == key
                        if st.button(
                            label,
                            key=f"nav_{key}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                        ):
                            navigate_to(key)


def render_kpi_html(value: str, label: str, note: str, primary: bool = False) -> str:
    cls = "kpi-card is-primary" if primary else "kpi-card"
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-val">{_esc(value)}</div>'
        f'<div class="kpi-lbl">{_esc(label)}</div>'
        f'<div class="kpi-note">{_esc(note)}</div>'
        "</div>"
    )


def render_footer(bundle: dict[str, Any]) -> None:
    ds = bundle["dataset"]
    st.markdown(
        f"""
        <footer class="atlas-footer">
          <div class="footer-grid">
            <div>
              <div class="footer-title">TerraScope</div>
              <p style="margin:0; font-size:0.92rem; color:{SAND}; max-width:58ch;">
                Aplikasi web interaktif berbasis PyTorch dan Streamlit untuk klasifikasi delapan jenis tanah
                dari dataset Soil Data V3 menggunakan Custom CNN dan MobileNetV2 dengan interpretasi Grad-CAM.
              </p>
            </div>
            <div>
              <div style="font-weight:700; color:{IVORY}; margin-bottom:0.35rem; font-size:0.9rem;">Sumber &amp; Model</div>
              <p style="margin:0; font-size:0.86rem; color:{SAND};">
                Model utama: MobileNetV2 (95.14% Test Accuracy)<br>
                Baseline: Custom CNN (77.77% Test Accuracy)<br>
                Dataset: Soil Data V3 ({ds['num_classes']} kelas, {_fmt_int(ds['final_total_images'])} citra)
              </p>
            </div>
          </div>
          <div class="footer-bottom">
            <span>Disusun oleh Muslim Asufie (Pembelajaran Mesin, UAP).</span>
            <span>Botanical Field Atlas | Forest Green, Ivory, Sand Beige.</span>
          </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def render_home(bundle: dict[str, Any], soils: list[dict[str, Any]]) -> None:
    ds = bundle["dataset"]
    exp = bundle["experiment"]
    mob = exp["mobilenetv2"]
    cnn = exp["custom_cnn"]
    acc_gap = (mob["test_accuracy"] - cnn["test_accuracy"]) * 100.0

    soil_by_slug = {s["slug"]: s for s in soils}
    active_slug = st.session_state.get("hero_slug", soils[0]["slug"])
    if active_slug not in soil_by_slug:
        active_slug = soils[0]["slug"]
    featured = soil_by_slug[active_slug]

    # Asymmetric Hero
    hero_left, hero_right = st.columns([1.12, 0.88], gap="large", vertical_alignment="center")
    with hero_left:
        st.markdown(
            f"""
            <div class="atlas-hero-copy">
              <h1>Kenali karakter delapan jenis tanah dari satu foto permukaan.</h1>
              <p class="atlas-hero-lead">
                TerraScope membandingkan arsitektur Custom CNN dan MobileNetV2 hasil pelatihan pada dataset
                Soil Data V3, dilengkapi peta fokus Grad-CAM serta panduan agronomi praktis untuk setiap kelas.
              </p>
              <p class="atlas-hero-foot">
                Model utama saat ini adalah <strong>MobileNetV2</strong> dengan akurasi uji
                <span class="mono">{mob['test_accuracy'] * 100:.2f}%</span> dan macro F1-score
                <span class="mono">{mob['f1_macro'] * 100:.2f}%</span> pada
                {_fmt_int(ds['testing_images'])} citra uji independen.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Mulai Klasifikasi Tanah", type="primary", use_container_width=True, key="hero_cta_clf"):
                navigate_to("klasifikasi")
        with c2:
            if st.button("Bandingkan Model", use_container_width=True, key="hero_cta_cmp"):
                navigate_to("perbandingan")

    with hero_right:
        st.markdown(
            f"""
            <div class="specimen-plate">
              <img class="specimen-plate-img" src="{featured['image_uri']}" alt="Foto {_esc(featured['display_name'])}">
              <div class="specimen-caption">
                <div>
                  <p class="specimen-title">{_esc(featured['display_name'])}</p>
                  <p class="specimen-sub">Kelas dataset: {_esc(featured['class_name'])} | pH {_esc(featured['ph_range'])}</p>
                </div>
                <div class="specimen-f1">
                  <strong>{featured['f1_mobilenet']:.2f}%</strong>
                  <span>F1 MobileNetV2</span>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for row_start in (0, 4):
            row_cols = st.columns(4, gap="small")
            for col, soil in zip(row_cols, soils[row_start : row_start + 4]):
                with col:
                    short_name = soil["class_name"].replace(" soil", "")
                    is_selected = soil["slug"] == active_slug
                    if st.button(
                        short_name,
                        key=f"hero_pick_{soil['slug']}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["hero_slug"] = soil["slug"]
                        st.rerun()

    # Forest Green 4-column metrics ledger
    st.markdown(
        f"""
        <div class="forest-ledger">
          <div class="ledger-cell">
            <div class="ledger-val">{mob['test_accuracy'] * 100:.2f}%</div>
            <div class="ledger-lbl">Testing Accuracy MobileNetV2</div>
            <div class="ledger-note">Macro F1 {mob['f1_macro'] * 100:.2f}% (epoch terbaik {mob['best_epoch']})</div>
          </div>
          <div class="ledger-cell">
            <div class="ledger-val">{cnn['test_accuracy'] * 100:.2f}%</div>
            <div class="ledger-lbl">Testing Accuracy Custom CNN</div>
            <div class="ledger-note">Macro F1 {cnn['f1_macro'] * 100:.2f}% (epoch terbaik {cnn['best_epoch']})</div>
          </div>
          <div class="ledger-cell">
            <div class="ledger-val">+{acc_gap:.2f}</div>
            <div class="ledger-lbl">Selisih Poin Persentase</div>
            <div class="ledger-note">Keunggulan akurasi uji MobileNetV2 dibanding Custom CNN</div>
          </div>
          <div class="ledger-cell">
            <div class="ledger-val">{_fmt_int(ds['final_total_images'])}</div>
            <div class="ledger-lbl">Total Citra Akhir Dataset</div>
            <div class="ledger-note">{ds['num_classes']} kelas seimbang setelah hapus {ds['duplicate_images_removed']} duplikat</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sand Beige editorial workflow ledger
    st.markdown(
        f"""
        <section class="sand-band">
          <div class="kicker">Alur Kerja Eksperimen</div>
          <h2>Dari pembersihan citra hingga inferensi yang dapat dijelaskan</h2>
          <p style="color:{INK_MUTED_SAND}; max-width:66ch; margin:0 0 1.25rem 0;">
            Setiap angka di aplikasi ini dibaca langsung dari hasil pelatihan dan evaluasi notebook TerraScope
            pada pembagian data latih, validasi, dan uji yang sama.
          </p>
          <div class="workflow-row">
            <div class="workflow-num">01</div>
            <h3 class="workflow-title">Kurasi &amp; Deduplikasi</h3>
            <p class="workflow-desc">
              Dari {_fmt_int(ds['original_total_images'])} citra awal Soil Data V3, sebanyak
              {ds['duplicate_images_removed']} citra duplikat dihapus menggunakan hash SHA-256
              sehingga menyisakan {_fmt_int(ds['clean_total_images'])} citra bersih tanpa berkas korup.
            </p>
          </div>
          <div class="workflow-row">
            <div class="workflow-num">02</div>
            <h3 class="workflow-title">Penyeimbangan Kelas</h3>
            <p class="workflow-desc">
              Data latih diseimbangkan melalui augmentasi offline menjadi {ds['target_per_class']} citra per kelas
              ({_fmt_int(ds['final_training_images'])} citra latih), dengan {ds['validation_images']} citra validasi
              dan {_fmt_int(ds['testing_images'])} citra uji murni.
            </p>
          </div>
          <div class="workflow-row">
            <div class="workflow-num">03</div>
            <h3 class="workflow-title">Pelatihan Dua Arsitektur</h3>
            <p class="workflow-desc">
              Custom CNN (423.304 parameter, 1,63 MB) dilatih dari nol, sedangkan MobileNetV2 (2.234.120 parameter, 8,76 MB)
              menggunakan transfer learning dua tahap: Feature Extraction lalu Fine-Tuning dengan optimizer AdamW.
            </p>
          </div>
          <div class="workflow-row">
            <div class="workflow-num">04</div>
            <h3 class="workflow-title">Interpretasi Grad-CAM</h3>
            <p class="workflow-desc">
              Aktivasi lapisan konvolusi terakhir diubah menjadi peta panas (heatmap) untuk menunjukkan tekstur
              dan warna permukaan tanah yang paling memengaruhi keputusan prediksi kedua model.
            </p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # Grad-CAM Spotlight
    sp_left, sp_right = st.columns([1.22, 0.78], gap="large", vertical_alignment="center")
    with sp_left:
        gradcam_fig = RESULTS_DIR / "gradcam" / "gradcam_comparison.png"
        if gradcam_fig.exists():
            st.image(
                str(gradcam_fig),
                caption="Keluaran asli eksperimen: perbandingan overlay Grad-CAM Custom CNN dan MobileNetV2.",
                use_container_width=True,
            )
    with sp_right:
        st.markdown(
            f"""
            <div class="kicker">Perbandingan Kinerja</div>
            <h2 style="margin:0 0 0.5rem 0;">Akurasi vs efisiensi komputasi</h2>
            <p style="color:{INK_MUTED}; margin:0;">
              MobileNetV2 unggul jauh pada kualitas klasifikasi, sementara Custom CNN lebih ringan dan cepat
              dalam pengujian batch. Kedua model tersedia untuk diuji langsung.
            </p>
            <div class="delta-list">
              <div class="delta-row"><span>Ukuran berkas MobileNetV2</span><strong>{mob['model_size_mb']:.2f} MB</strong></div>
              <div class="delta-row"><span>Ukuran berkas Custom CNN</span><strong>{cnn['model_size_mb']:.2f} MB</strong></div>
              <div class="delta-row"><span>Inferensi batch MobileNetV2</span><strong>{mob['inference_time_ms']:.2f} ms</strong></div>
              <div class="delta-row"><span>Inferensi batch Custom CNN</span><strong>{cnn['inference_time_ms']:.2f} ms</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Evaluasi Lengkap", type="primary", use_container_width=True, key="spot_cmp"):
                navigate_to("perbandingan")
        with c2:
            if st.button("Eksplorasi Dataset", use_container_width=True, key="spot_ds"):
                navigate_to("dataset")

    # 8-Soil Preview Grid
    st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
    hdr_l, hdr_r = st.columns([0.75, 0.25], vertical_alignment="bottom")
    with hdr_l:
        st.markdown(
            '<div class="kicker">Katalog Kelas</div>'
            '<h2 style="margin:0 0 0.35rem 0;">Delapan jenis tanah yang dikenali</h2>',
            unsafe_allow_html=True,
        )
    with hdr_r:
        if st.button("Buka Ensiklopedia", use_container_width=True, key="home_to_enc"):
            navigate_to("ensiklopedia")

    for row_start in (0, 4):
        cols = st.columns(4, gap="medium")
        for col, soil in zip(cols, soils[row_start : row_start + 4]):
            with col:
                st.markdown(
                    f"""
                    <div class="soil-card">
                      <img src="{soil['image_uri']}" alt="Foto {_esc(soil['display_name'])}">
                      <div class="soil-card-body">
                        <div class="soil-card-head">
                          <span class="soil-swatch" style="background:{_esc(soil['earth_tone'])};"></span>
                          <p class="soil-card-title">{_esc(soil['display_name'])}</p>
                        </div>
                        <div class="soil-card-meta">{_esc(soil['class_name'])} | {soil['sample_total']} citra</div>
                        <div class="tag-row">
                          <span class="atlas-tag">pH {_esc(soil['ph_range'])}</span>
                          <span class="atlas-tag atlas-tag-forest">F1 {soil['f1_mobilenet']:.1f}%</span>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Uji Sampel Ini", key=f"home_soil_{soil['slug']}", use_container_width=True):
                    navigate_to("klasifikasi", sample_slug=soil["slug"])


def render_classification(soils: list[dict[str, Any]]) -> None:
    st.markdown(
        """
        <section class="page-banner">
          <h1>Studio Klasifikasi Tanah</h1>
          <p>
            Unggah foto permukaan tanah atau pilih salah satu spesimen bawaan dari dataset.
            Jalankan MobileNetV2, Custom CNN, atau bandingkan keduanya beserta peta panas Grad-CAM.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    soil_by_slug = {s["slug"]: s for s in soils}
    default_slug = st.session_state.get("selected_sample_slug", soils[0]["slug"])
    if default_slug not in soil_by_slug:
        default_slug = soils[0]["slug"]

    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Input Citra & Pengaturan Model")
            source_mode = st.radio(
                "Sumber citra",
                options=["Pilih Spesimen Dataset", "Unggah Foto Baru", "Ambil Foto Kamera"],
                horizontal=True,
                key="clf_source_mode",
            )

            image_source: Any = None
            source_label = ""
            if source_mode == "Unggah Foto Baru":
                uploaded = st.file_uploader(
                    "Unggah foto permukaan tanah (PNG, JPG, JPEG, WEBP, BMP, maks. 10 MB)",
                    type=["png", "jpg", "jpeg", "webp", "bmp"],
                )
                if uploaded is not None:
                    image_source = uploaded.getvalue()
                    source_label = uploaded.name
                    st.image(image_source, caption=f"Berkas dipilih: {source_label}", use_container_width=True)
            elif source_mode == "Ambil Foto Kamera":
                st.caption("Arahkan kamera dekat ke permukaan tanah dengan pencahayaan merata, lalu tekan tombol potret.")
                camera_photo = st.camera_input("Ambil foto permukaan tanah dengan kamera")
                if camera_photo is not None:
                    image_source = camera_photo.getvalue()
                    source_label = "Foto Kamera"
                    st.image(image_source, caption="Foto kamera siap dianalisis", use_container_width=True)
            else:
                st.caption("Klik salah satu spesimen dataset untuk memilih:")
                for row_start in (0, 4):
                    scols = st.columns(4, gap="small")
                    for scol, soil in zip(scols, soils[row_start : row_start + 4]):
                        with scol:
                            is_picked = soil["slug"] == default_slug
                            wrap_cls = "picker-thumb-wrap is-active" if is_picked else "picker-thumb-wrap"
                            st.markdown(
                                f'<div class="{wrap_cls}">'
                                f'<img class="picker-thumb" src="{soil["image_uri"]}" alt="Spesimen {_esc(soil["display_name"])}">'
                                "</div>",
                                unsafe_allow_html=True,
                            )
                            short_label = soil["class_name"].replace(" soil", "")
                            if st.button(
                                short_label,
                                key=f"clf_pick_{soil['slug']}",
                                type="primary" if is_picked else "secondary",
                                use_container_width=True,
                            ):
                                st.session_state["selected_sample_slug"] = soil["slug"]
                                st.rerun()

                picked = soil_by_slug[default_slug]
                image_source = Path(picked["image_path"])
                source_label = f"{picked['display_name']} ({picked['class_name']})"
                st.image(str(image_source), caption=f"Spesimen terpilih: {source_label}", use_container_width=True)

            model_choice = st.radio(
                "Pilihan model inferensi",
                options=["MobileNetV2 (Utama)", "Custom CNN", "Bandingkan Keduanya"],
                horizontal=False,
            )
            include_cam = st.checkbox("Sertakan peta fokus Grad-CAM untuk menjelaskan area prediksi", value=True)
            enable_soil_check = st.checkbox("Aktifkan validasi citra tanah (tolak gambar non-tanah)", value=True)
            sensitivity_label = "Seimbang (Disarankan)"
            if enable_soil_check:
                sensitivity_label = st.radio(
                    "Sensitivitas filter OOD",
                    options=["Longgar", "Seimbang (Disarankan)", "Ketat"],
                    index=1,
                    horizontal=True,
                )
            sensitivity_map = {
                "Longgar": "loose",
                "Seimbang (Disarankan)": "balanced",
                "Ketat": "strict",
            }
            ood_sensitivity = sensitivity_map[sensitivity_label]
            run_btn = st.button("Analisis Citra Tanah", type="primary", use_container_width=True)

    with right:
        with st.container(border=True):
            if not run_btn:
                st.markdown(
                    """
                    <div class="empty-state">
                      <h3>Menunggu Citra Tanah</h3>
                      <p>
                        Pilih foto dari perangkat, ambil foto langsung lewat kamera, atau klik salah satu spesimen di sebelah kiri,
                        lalu tekan tombol <strong>Analisis Citra Tanah</strong> untuk melihat prediksi,
                        distribusi probabilitas 8 kelas, dan peta Grad-CAM.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                return

            if image_source is None:
                st.error("Belum ada citra yang dipilih. Unggah foto tanah atau pilih spesimen dataset terlebih dahulu.")
                return

            try:
                get_cached_manager()
                with st.spinner("Menjalankan validasi citra tanah, inferensi PyTorch, dan Grad-CAM..."):
                    if model_choice == "Bandingkan Keduanya":
                        payload = compare_models_on_image(
                            image_source=image_source,
                            include_gradcam=include_cam,
                            include_pil=True,
                            validate_soil=enable_soil_check,
                            ood_sensitivity=ood_sensitivity,
                        )
                    elif model_choice == "Custom CNN":
                        single = predict_with_model_key(
                            "custom_cnn",
                            image_source=image_source,
                            include_gradcam=include_cam,
                            include_pil=True,
                            validate_soil=enable_soil_check,
                            ood_sensitivity=ood_sensitivity,
                        )
                        payload = (
                            single
                            if single.get("mode") == "rejected"
                            else {"mode": "single", "is_soil": single.get("is_soil", True), "validation": single.get("validation"), "recommendation": single, "results": {"custom_cnn": single}}
                        )
                    else:
                        single = predict_with_model_key(
                            "mobilenetv2",
                            image_source=image_source,
                            include_gradcam=include_cam,
                            include_pil=True,
                            validate_soil=enable_soil_check,
                            ood_sensitivity=ood_sensitivity,
                        )
                        payload = (
                            single
                            if single.get("mode") == "rejected"
                            else {"mode": "single", "is_soil": single.get("is_soil", True), "validation": single.get("validation"), "recommendation": single, "results": {"mobilenetv2": single}}
                        )
            except Exception as exc:
                st.error(f"Gagal memproses citra: {exc}. Pastikan file gambar valid dan tidak rusak.")
                return

            if payload.get("mode") == "rejected" or payload.get("is_soil") is False:
                val = payload.get("validation") or {}
                reasons_html = "".join(f"<li>{_esc(r)}</li>" for r in val.get("reasons", []))
                st.markdown(
                    f"""
                    <div class="agro-box" style="border-color:{ACCENT}; background:#FAF0EC; margin-top:0;">
                      <span class="atlas-tag atlas-tag-accent">Validasi Ditolak</span>
                      <h3 style="color:#7A2E12 !important; margin-top:0.5rem;">Citra Ditolak: Bukan Foto Tanah</h3>
                      <p style="margin:0 0 0.65rem 0; color:{INK};">{_esc(val.get("message", "Citra tidak menyerupai foto permukaan tanah."))}</p>
                      <p style="font-size:0.86rem; font-weight:700; color:#7A2E12; margin:0 0 0.25rem 0;">Alasan Penolakan</p>
                      <ul style="margin:0 0 0.75rem 0; padding-left:1.2rem; font-size:0.91rem;">{reasons_html}</ul>
                      <p style="font-size:0.86rem; color:{INK_MUTED}; margin:0;">
                        Tips: unggah foto permukaan tanah jarak dekat tanpa dominasi langit, daun hijau pekat, grafik, atau objek buatan manusia.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                metrics = val.get("metrics") or {}
                thresholds = val.get("thresholds") or {}
                if metrics and thresholds:
                    with st.expander("Lihat Diagnostik Skor OOD"):
                        diag_df = pd.DataFrame(
                            [
                                {"Sinyal": "Cosine Similarity", "Nilai Citra": f"{metrics['cosine_similarity']:.4f}", "Batas Valid": f"keras >= {thresholds['hard_min_cosine']:.2f} | lunak >= {thresholds['soft_min_cosine']:.2f}"},
                                {"Sinyal": "Energy Score", "Nilai Citra": f"{metrics['energy_score']:.4f}", "Batas Valid": f"lunak <= {thresholds['soft_max_energy']:.2f}"},
                                {"Sinyal": "Confidence Maksimum", "Nilai Citra": f"{metrics['max_confidence'] * 100:.1f}%", "Batas Valid": f"lunak >= {thresholds['soft_min_confidence'] * 100:.0f}%"},
                                {"Sinyal": "Entropi Normalisasi", "Nilai Citra": f"{metrics['normalized_entropy']:.4f}", "Batas Valid": f"lunak <= {thresholds['soft_max_entropy']:.2f}"},
                                {"Sinyal": "Rasio Warna Non-Tanah", "Nilai Citra": f"{metrics['non_earth_ratio'] * 100:.1f}%", "Batas Valid": f"keras <= {thresholds['max_non_earth_ratio'] * 100:.0f}% | lunak <= {thresholds['soft_max_non_earth'] * 100:.0f}%"},
                                {"Sinyal": "Tekstur Permukaan (std)", "Nilai Citra": f"{metrics['texture_std']:.4f}", "Batas Valid": f"keras >= {thresholds['min_texture_std']:.3f}"},
                            ]
                        )
                        st.dataframe(diag_df, use_container_width=True, hide_index=True)
                return

            rec = payload["recommendation"]
            info = rec.get("soil_info")
            if payload["mode"] == "both":
                m = payload["results"]["mobilenetv2"]
                c = payload["results"]["custom_cnn"]
                if payload["models_agree"]:
                    st.success(f"Kedua model sepakat pada kelas **{m['predicted_label']}** (selisih keyakinan {payload['confidence_gap_percent']:.2f} pp).")
                else:
                    st.warning(
                        f"Prediksi berbeda: MobileNetV2 memilih **{m['predicted_label']}**, "
                        f"Custom CNN memilih **{c['predicted_label']}**. Rekomendasi utama mengikuti MobileNetV2."
                    )
                k1, k2 = st.columns(2)
                with k1:
                    st.markdown(
                        render_kpi_html(
                            m["predicted_label"],
                            "MobileNetV2 (Model Utama)",
                            f"Keyakinan {m['confidence_percent']:.2f}% | {m['inference_time_ms']:.2f} ms",
                            primary=True,
                        ),
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        render_kpi_html(
                            c["predicted_label"],
                            "Custom CNN (Baseline)",
                            f"Keyakinan {c['confidence_percent']:.2f}% | {c['inference_time_ms']:.2f} ms",
                        ),
                        unsafe_allow_html=True,
                    )
            else:
                display_title = info["display_name"] if info else rec["predicted_label"]
                st.markdown(
                    render_kpi_html(
                        display_title,
                        f"{rec['model_name']} | Keyakinan {rec['confidence_percent']:.2f}%",
                        f"Label dataset: {rec['predicted_label']} | Latensi {rec['inference_time_ms']:.2f} ms | Sumber: {source_label}",
                        primary=True,
                    ),
                    unsafe_allow_html=True,
                )

            val_ok = payload.get("validation")
            if val_ok and val_ok.get("is_soil"):
                vm = val_ok["metrics"]
                st.caption(
                    f"Lolos validasi citra tanah | Cosine Similarity {vm['cosine_similarity']:.3f} | "
                    f"Energy {vm['energy_score']:.2f} | Warna Non-Tanah {vm['non_earth_ratio'] * 100:.1f}%"
                )

            st.write("")
            prob_df = pd.DataFrame(rec["probabilities"]).iloc[::-1]
            fig_prob = px.bar(
                prob_df,
                x="percentage",
                y="label",
                orientation="h",
                text_auto=".2f",
            )
            fig_prob.update_traces(
                marker_color=[ACCENT if lbl == rec["predicted_label"] else FOREST for lbl in prob_df["label"]]
            )
            fig_prob.update_xaxes(range=[0, 108])
            st.plotly_chart(
                _plotly_layout(fig_prob, f"Probabilitas 8 Kelas ({rec['model_name']})", "", "Probabilitas (%)"),
                use_container_width=True,
            )

            if include_cam:
                for model_res in payload["results"].values():
                    cam = model_res.get("gradcam")
                    if not cam:
                        continue
                    st.subheader(f"Grad-CAM ({model_res['model_name']})")
                    t_all, t_orig, t_heat, t_over = st.tabs(
                        ["Semua (3 Panel)", "Citra Asli", "Heatmap", "Overlay"]
                    )
                    with t_all:
                        g1, g2, g3 = st.columns(3)
                        g1.image(cam["original_pil"], caption="Citra Asli (224x224)", use_container_width=True)
                        g2.image(cam["heatmap_pil"], caption="Heatmap Grad-CAM", use_container_width=True)
                        g3.image(cam["overlay_pil"], caption="Overlay Fokus Model", use_container_width=True)
                    with t_orig:
                        st.image(cam["original_pil"], caption="Citra Asli (224x224)", width=360)
                    with t_heat:
                        st.image(cam["heatmap_pil"], caption=f"Heatmap Kelas {cam['target_label']}", width=360)
                    with t_over:
                        st.image(cam["overlay_pil"], caption="Overlay Fokus Model", width=360)

            if info:
                crops_html = "".join(
                    f'<span class="atlas-tag atlas-tag-forest">{_esc(crop)}</span>'
                    for crop in info["suitable_crops"]
                )
                tips_html = "".join(f"<li>{_esc(tip)}</li>" for tip in info["management_tips"])
                st.markdown(
                    f"""
                    <div class="agro-box">
                      <h3>Panduan Agronomi: {_esc(info['display_name'])}</h3>
                      <p style="font-size:0.93rem; color:{INK_MUTED_SAND}; margin:0;">{_esc(info['summary'])}</p>
                      <div class="agro-grid">
                        <div class="agro-cell"><span>Rentang pH</span><strong>{_esc(info['ph_range'])}</strong></div>
                        <div class="agro-cell"><span>Kesuburan</span><strong>{_esc(info['fertility'])}</strong></div>
                        <div class="agro-cell"><span>Drainase</span><strong>{_esc(info['drainage'])}</strong></div>
                      </div>
                      <p style="font-size:0.86rem; font-weight:700; color:{FOREST}; margin:0 0 0.35rem 0;">Tanaman yang Direkomendasikan</p>
                      <div class="tag-row" style="margin-bottom:0.75rem;">{crops_html}</div>
                      <p style="font-size:0.86rem; font-weight:700; color:{FOREST}; margin:0 0 0.25rem 0;">Langkah Pengelolaan</p>
                      <ul style="margin:0; padding-left:1.2rem; font-size:0.91rem;">{tips_html}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_comparison(bundle: dict[str, Any]) -> None:
    ds = bundle["dataset"]
    mob = bundle["experiment"]["mobilenetv2"]
    cnn = bundle["experiment"]["custom_cnn"]
    acc_gap = (mob["test_accuracy"] - cnn["test_accuracy"]) * 100.0
    f1_gap = (mob["f1_macro"] - cnn["f1_macro"]) * 100.0

    st.markdown(
        f"""
        <section class="page-banner">
          <h1>Perbandingan Custom CNN &amp; MobileNetV2</h1>
          <p>
            Evaluasi menyeluruh kedua model pada pembagian dataset Soil Data V3 yang identik:
            {_fmt_int(ds['final_training_images'])} citra latih, {ds['validation_images']} citra validasi,
            dan {_fmt_int(ds['testing_images'])} citra uji murni.
          </p>
        </section>
        <div class="verdict-band">
          <div>
            <div class="kicker" style="color:{SAND};">Model Utama Terpilih</div>
            <h2>MobileNetV2 (Fine-Tuning)</h2>
            <p>
              Dipilih berdasarkan validation loss terendah (<span class="mono">{mob['val_loss']:.4f}</span>
              dibanding <span class="mono">{cnn['val_loss']:.4f}</span> pada Custom CNN).
              Transfer learning mengekstraksi tekstur butir tanah lebih tajam dengan jumlah epoch lebih sedikit.
            </p>
          </div>
          <div class="verdict-stats">
            <div class="verdict-stat"><strong>{mob['test_accuracy'] * 100:.2f}%</strong><span>Testing Accuracy</span></div>
            <div class="verdict-stat"><strong>{mob['f1_macro'] * 100:.2f}%</strong><span>Macro F1-Score</span></div>
            <div class="verdict-stat"><strong>+{acc_gap:.2f}</strong><span>Unggul Accuracy (pp)</span></div>
            <div class="verdict-stat"><strong>+{f1_gap:.2f}</strong><span>Unggul F1 (pp)</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_model = st.radio(
        "Pilih model untuk kurva pelatihan dan confusion matrix",
        options=["MobileNetV2", "Custom CNN"],
        horizontal=True,
    )
    history = bundle["mob_history"] if selected_model == "MobileNetV2" else bundle["cnn_history"]
    cm_df = bundle["mob_cm"] if selected_model == "MobileNetV2" else bundle["cnn_cm"]
    report_df = bundle["mob_report"] if selected_model == "MobileNetV2" else bundle["cnn_report"]

    c1, c2 = st.columns(2)
    with c1:
        fig_acc = go.Figure()
        fig_acc.add_trace(
            go.Scatter(x=history["epoch"], y=history["train_accuracy"] * 100, mode="lines+markers", name="Training Accuracy", line=dict(color=FOREST, width=2.4))
        )
        fig_acc.add_trace(
            go.Scatter(x=history["epoch"], y=history["val_accuracy"] * 100, mode="lines+markers", name="Validation Accuracy", line=dict(color=ACCENT, width=2.4))
        )
        st.plotly_chart(_plotly_layout(fig_acc, f"Akurasi Latih vs Validasi ({selected_model})", "Accuracy (%)", "Epoch"), use_container_width=True)
    with c2:
        fig_loss = go.Figure()
        fig_loss.add_trace(
            go.Scatter(x=history["epoch"], y=history["train_loss"], mode="lines+markers", name="Training Loss", line=dict(color=FOREST, width=2.4))
        )
        fig_loss.add_trace(
            go.Scatter(x=history["epoch"], y=history["val_loss"], mode="lines+markers", name="Validation Loss", line=dict(color=ACCENT, width=2.4))
        )
        st.plotly_chart(_plotly_layout(fig_loss, f"Loss Latih vs Validasi ({selected_model})", "Cross-Entropy Loss", "Epoch"), use_container_width=True)

    # Per-class F1 chart
    class_names = ds["class_names"]
    f1_df = pd.DataFrame(
        {
            "Kelas": class_names,
            "MobileNetV2": [round(float(bundle["mob_report"].loc[c, "f1-score"]) * 100, 2) for c in class_names],
            "Custom CNN": [round(float(bundle["cnn_report"].loc[c, "f1-score"]) * 100, 2) for c in class_names],
        }
    )
    f1_melt = f1_df.melt(id_vars="Kelas", var_name="Model", value_name="F1 (%)")
    fig_f1 = px.bar(
        f1_melt,
        x="Kelas",
        y="F1 (%)",
        color="Model",
        barmode="group",
        text_auto=".1f",
        color_discrete_map={"MobileNetV2": FOREST, "Custom CNN": ACCENT},
    )
    fig_f1.update_yaxes(range=[40, 102])
    st.plotly_chart(_plotly_layout(fig_f1, "Perbandingan F1-Score per Kelas Tanah (%)", "F1-Score (%)"), use_container_width=True)

    # Confusion Matrix
    fig_cm = px.imshow(
        cm_df.values,
        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
        x=list(cm_df.columns),
        y=list(cm_df.index),
        text_auto=True,
        color_continuous_scale=[[0.0, IVORY], [0.45, "#A7BBAE"], [1.0, FOREST]],
        aspect="auto",
    )
    st.plotly_chart(_plotly_layout(fig_cm, f"Confusion Matrix Data Uji ({selected_model})"), use_container_width=True)

    # Summary Tables
    st.subheader("Ringkasan Efisiensi & Generalisasi")
    comp = bundle["comparison"].copy()
    for col in ["train_accuracy", "val_accuracy", "test_accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        comp[col] = (comp[col] * 100).round(2)
    comp["training_time_seconds"] = (comp["training_time_seconds"] / 60).round(2)
    comp["inference_time_ms"] = comp["inference_time_ms"].round(2)
    comp["model_size_mb"] = comp["model_size_mb"].round(2)
    st.dataframe(comp, use_container_width=True, hide_index=True)

    ov_col, eff_col = st.columns(2)
    with eff_col:
        st.subheader("Efisiensi Komputasi")
        st.dataframe(bundle["efficiency"], use_container_width=True, hide_index=True)
    with ov_col:
        st.subheader("Analisis Overfitting")
        ov = bundle["overfitting"].copy()
        for col in ["Training Accuracy", "Validation Accuracy", "Generalization Gap"]:
            ov[col] = (ov[col] * 100).round(2)
        st.dataframe(ov, use_container_width=True, hide_index=True)

    with st.expander(f"Laporan Klasifikasi Lengkap ({selected_model})"):
        st.dataframe(report_df.round(4), use_container_width=True)

    st.subheader("Galeri Figur Eksperimen")
    figures = [
        ("Perbandingan Metrik Evaluasi", RESULTS_DIR / "comparison" / "performance_comparison.png"),
        ("Kurva Pelatihan Gabungan", RESULTS_DIR / "comparison" / "training_comparison.png"),
        ("Efisiensi Komputasi", RESULTS_DIR / "comparison" / "computational_efficiency.png"),
        ("Perbandingan Visualisasi Grad-CAM", RESULTS_DIR / "gradcam" / "gradcam_comparison.png"),
    ]
    for idx in range(0, len(figures), 2):
        gcols = st.columns(2)
        for gcol, (caption, path) in zip(gcols, figures[idx : idx + 2]):
            if path.exists():
                gcol.image(str(path), caption=caption, use_container_width=True)


def _reset_encyclopedia_filters() -> None:
    st.session_state["enc_q"] = ""
    st.session_state["enc_fert"] = "Semua"
    st.session_state["enc_drain"] = "Semua"


def render_encyclopedia(soils: list[dict[str, Any]]) -> None:
    st.markdown(
        """
        <section class="page-banner">
          <h1>Ensiklopedia Delapan Jenis Tanah</h1>
          <p>
            Panduan referensi agronomis yang terhubung dengan delapan kelas dataset Soil Data V3:
            tekstur, kisaran pH, kesuburan, rekomendasi tanaman, dan langkah pengelolaan lahan.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([1.6, 0.85, 0.85, 0.55], vertical_alignment="bottom")
    with f1:
        query = st.text_input("Cari nama tanah, ciri, atau tanaman", key="enc_q", placeholder="Contoh: padi, kapur, aluvial")
    with f2:
        fert = st.selectbox("Tingkat Kesuburan", ["Semua", "Tinggi", "Sedang", "Rendah"], key="enc_fert")
    with f3:
        drain = st.selectbox("Tingkat Drainase", ["Semua", "Tinggi", "Sedang", "Rendah"], key="enc_drain")
    with f4:
        st.button("Reset", use_container_width=True, key="enc_reset", on_click=_reset_encyclopedia_filters)

    filtered = []
    q = query.strip().lower()
    for soil in soils:
        if fert != "Semua" and soil["fertility"] != fert:
            continue
        if drain != "Semua" and soil["drainage"] != drain:
            continue
        if q:
            hay = " ".join([soil["display_name"], soil["class_name"], soil["summary"], " ".join(soil["suitable_crops"])]).lower()
            if q not in hay:
                continue
        filtered.append(soil)

    if not filtered:
        st.markdown(
            """
            <div class="empty-state">
              <h3>Tidak ada jenis tanah yang cocok</h3>
              <p>Ubah kata kunci pencarian atau tekan <strong>Reset</strong> untuk menampilkan kedelapan kelas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for idx in range(0, len(filtered), 2):
        cols = st.columns(2, gap="medium")
        for col, soil in zip(cols, filtered[idx : idx + 2]):
            with col:
                st.markdown(
                    f"""
                    <div class="soil-card">
                      <img src="{soil['image_uri']}" alt="Foto {_esc(soil['display_name'])}">
                      <div class="soil-card-body">
                        <div class="soil-card-head">
                          <span class="soil-swatch" style="background:{_esc(soil['earth_tone'])};"></span>
                          <p class="soil-card-title">{_esc(soil['display_name'])}</p>
                        </div>
                        <div class="soil-card-meta">Label dataset: {_esc(soil['class_name'])} | {soil['sample_total']} citra | F1 {soil['f1_mobilenet']:.2f}%</div>
                        <p class="soil-card-summary">{_esc(soil['summary'])}</p>
                        <div class="tag-row">
                          <span class="atlas-tag">Subur: {_esc(soil['fertility'])}</span>
                          <span class="atlas-tag">Drainase: {_esc(soil['drainage'])}</span>
                          <span class="atlas-tag atlas-tag-forest">pH {_esc(soil['ph_range'])}</span>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"Lihat Detail & Pengelolaan ({soil['display_name']})"):
                    st.write(f"**Tekstur:** {soil['texture']}")
                    st.write(f"**Profil warna:** {soil['color_profile']}")
                    st.write(f"**Retensi air:** {soil['water_retention']} | **Bahan organik:** {soil['organic_matter']}")
                    st.write(f"**Sebaran umum:** {soil['distribution']}")
                    st.write("**Rekomendasi tanaman:** " + ", ".join(soil["suitable_crops"]))
                    st.write("**Langkah pengelolaan:**")
                    for tip in soil["management_tips"]:
                        st.write(f"- {tip}")
                if st.button(f"Uji Foto {soil['class_name'].replace(' soil', '')}", key=f"enc_test_{soil['slug']}", use_container_width=True):
                    navigate_to("klasifikasi", sample_slug=soil["slug"])


def render_dataset(bundle: dict[str, Any]) -> None:
    ds = bundle["dataset"]
    st.markdown(
        """
        <section class="page-banner">
          <h1>Eksplorasi Dataset Soil Data V3</h1>
          <p>
            Distribusi kelas sebelum dan sesudah pembersihan duplikat, pembagian data latih/validasi/uji,
            serta dampak penyeimbangan melalui augmentasi offline.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi_html(_fmt_int(ds["original_total_images"]), "Citra Awal", "Sebelum deduplikasi"), unsafe_allow_html=True)
    k2.markdown(render_kpi_html(_fmt_int(ds["clean_total_images"]), "Citra Bersih", f"{ds['duplicate_images_removed']} duplikat dihapus"), unsafe_allow_html=True)
    k3.markdown(render_kpi_html(_fmt_int(ds["final_training_images"]), "Training Akhir", f"{ds['target_per_class']} citra/kelas", primary=True), unsafe_allow_html=True)
    k4.markdown(render_kpi_html(_fmt_int(ds["testing_images"]), "Testing Murni", "Tanpa augmentasi offline"), unsafe_allow_html=True)

    st.write("")
    t1, t2, t3 = st.tabs(["Distribusi & Split", "Dampak Augmentasi", "Dokumentasi Gambar Dataset"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(bundle["class_dist"], x="label", y="Total", text="Total", color_discrete_sequence=[FOREST])
            st.plotly_chart(_plotly_layout(fig, "Jumlah Citra Bersih per Kelas", "Jumlah Citra", "Kelas"), use_container_width=True)
        with c2:
            split_melt = bundle["split_dist"].melt(
                id_vars="label",
                value_vars=["Training", "Validation", "Testing"],
                var_name="Subset",
                value_name="Jumlah",
            )
            fig2 = px.bar(
                split_melt,
                x="label",
                y="Jumlah",
                color="Subset",
                barmode="stack",
                color_discrete_map={"Training": FOREST, "Validation": ACCENT, "Testing": "#8C7D65"},
            )
            st.plotly_chart(_plotly_layout(fig2, "Komposisi Train, Validation, dan Test", "Jumlah", "Kelas"), use_container_width=True)
        st.dataframe(bundle["split_dist"], use_container_width=True, hide_index=True)

    with t2:
        aug_melt = bundle["aug_dist"].melt(
            id_vars="label",
            value_vars=["Before Augmentation", "After Augmentation"],
            var_name="Tahap",
            value_name="Jumlah",
        )
        fig3 = px.bar(
            aug_melt,
            x="label",
            y="Jumlah",
            color="Tahap",
            barmode="group",
            color_discrete_map={"Before Augmentation": "#8C7D65", "After Augmentation": FOREST},
        )
        st.plotly_chart(_plotly_layout(fig3, "Penyeimbangan Kelas Latih Sebelum vs Sesudah Augmentasi", "Jumlah Citra", "Kelas"), use_container_width=True)
        st.dataframe(bundle["aug_dist"], use_container_width=True, hide_index=True)

    with t3:
        gallery = [
            ("Sampel Citra Dataset", RESULTS_DIR / "dataset" / "sample_images.png"),
            ("Perbandingan Augmentasi", RESULTS_DIR / "dataset" / "augmentation_comparison.png"),
            ("Distribusi Resolusi Citra", RESULTS_DIR / "dataset" / "image_resolution.png"),
        ]
        for caption, path in gallery:
            if path.exists():
                st.image(str(path), caption=caption, use_container_width=True)


def render_about(bundle: dict[str, Any]) -> None:
    ds = bundle["dataset"]
    exp = bundle["experiment"]
    mob = exp["mobilenetv2"]
    cnn = exp["custom_cnn"]

    st.markdown(
        """
        <section class="page-banner">
          <h1>Tentang TerraScope</h1>
          <p>
            Sistem identifikasi jenis tanah berdasarkan citra digital menggunakan Deep Learning.
            Dikembangkan untuk tugas UAP Pembelajaran Mesin dengan deployment mandiri di Streamlit Community Cloud.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.18, 0.82], gap="large")
    with left:
        st.subheader("Kesimpulan Eksperimen")
        for para in bundle["conclusion_paragraphs"]:
            st.write(para)

        st.subheader("Alur Data Soil Data V3")
        pipeline_df = pd.DataFrame(
            [
                {"Tahap Pemrosesan": "Dataset asli (sebelum pembersihan)", "Jumlah Citra": _fmt_int(ds["original_total_images"])},
                {"Tahap Pemrosesan": "Duplikat yang dihapus (SHA-256)", "Jumlah Citra": _fmt_int(ds["duplicate_images_removed"])},
                {"Tahap Pemrosesan": f"Citra bersih (korup: {ds['corrupted_images']})", "Jumlah Citra": _fmt_int(ds["clean_total_images"])},
                {"Tahap Pemrosesan": "Citra latih sebelum augmentasi", "Jumlah Citra": _fmt_int(ds["original_training_images_after_split"])},
                {"Tahap Pemrosesan": "Citra augmentasi offline ditambahkan", "Jumlah Citra": _fmt_int(ds["augmented_images"])},
                {"Tahap Pemrosesan": f"Final Training Set ({ds['target_per_class']}/kelas)", "Jumlah Citra": _fmt_int(ds["final_training_images"])},
                {"Tahap Pemrosesan": "Validation Set", "Jumlah Citra": _fmt_int(ds["validation_images"])},
                {"Tahap Pemrosesan": "Testing Set (murni, tanpa augmentasi)", "Jumlah Citra": _fmt_int(ds["testing_images"])},
            ]
        )
        st.dataframe(pipeline_df, use_container_width=True, hide_index=True)

    with right:
        with st.container(border=True):
            st.subheader("Informasi Teknis")
            st.markdown(
                f"""
                <div class="delta-list">
                  <div class="delta-row"><span>Penyusun</span><strong style="font-family:'Plus Jakarta Sans',sans-serif;">Muslim Asufie</strong></div>
                  <div class="delta-row"><span>Framework ML</span><strong>PyTorch</strong></div>
                  <div class="delta-row"><span>Antarmuka Cloud</span><strong>Streamlit + Plotly</strong></div>
                  <div class="delta-row"><span>Web Alternatif Lokal</span><strong>Flask (app.py)</strong></div>
                  <div class="delta-row"><span>Ukuran Input</span><strong>224 x 224 RGB</strong></div>
                  <div class="delta-row"><span>Optimizer</span><strong>AdamW</strong></div>
                  <div class="delta-row"><span>Seed Reproduksibilitas</span><strong>{exp['training_configuration']['seed']}</strong></div>
                </div>
                <p style="font-size:0.9rem; color:{INK_MUTED}; margin:0;">
                  Sumber dataset: <a href="{_esc(ds['dataset_source'])}" target="_blank" rel="noopener noreferrer">Soil Data V3 di Kaggle</a>.
                </p>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
    st.subheader("Arsitektur Model")
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        with st.container(border=True):
            st.markdown("### MobileNetV2 (Model Utama)")
            st.write(
                "Backbone pretrained ImageNet dengan blok inverted residual dan depthwise separable convolution. "
                "Classifier diganti dengan `Dropout(0.3)` dan `Linear(1280, 8)`, dilatih dua tahap "
                "(Feature Extraction dan Fine-Tuning)."
            )
            st.markdown(
                f"""
                <div class="delta-list">
                  <div class="delta-row"><span>Total Parameter</span><strong>{_fmt_int(mob['total_parameters'])}</strong></div>
                  <div class="delta-row"><span>Ukuran Berkas Model</span><strong>{mob['model_size_mb']:.2f} MB</strong></div>
                  <div class="delta-row"><span>Target Layer Grad-CAM</span><strong>features[-1][0]</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with a2:
        with st.container(border=True):
            st.markdown("### Custom CNN (Baseline)")
            st.write(
                "Jaringan konvolusi empat blok buatan sendiri (32, 64, 128, 256 filter), masing-masing berisi "
                "Conv2d 3x3, BatchNorm2d, ReLU, dan MaxPool2d. Diakhiri AdaptiveAvgPool2d serta classifier "
                "`Linear(256, 128)` ke `Linear(128, 8)` dengan Dropout 0.3."
            )
            st.markdown(
                f"""
                <div class="delta-list">
                  <div class="delta-row"><span>Total Parameter</span><strong>{_fmt_int(cnn['total_parameters'])}</strong></div>
                  <div class="delta-row"><span>Ukuran Berkas Model</span><strong>{cnn['model_size_mb']:.2f} MB</strong></div>
                  <div class="delta-row"><span>Target Layer Grad-CAM</span><strong>features[12]</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    inject_atlas_theme()
    active_page = init_navigation_state()
    bundle = load_all_results()
    soils = get_enriched_soils()

    render_sidebar_nav(active_page)
    render_top_nav(active_page)

    if active_page == "beranda":
        render_home(bundle, soils)
    elif active_page == "klasifikasi":
        render_classification(soils)
    elif active_page == "perbandingan":
        render_comparison(bundle)
    elif active_page == "ensiklopedia":
        render_encyclopedia(soils)
    elif active_page == "dataset":
        render_dataset(bundle)
    else:
        render_about(bundle)

    render_footer(bundle)


if __name__ == "__main__":
    main()
