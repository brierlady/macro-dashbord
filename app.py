"""
Module 4: UI 구성 (Streamlit App)
=====================================
Macro Market Regime Dashboard
- 글로벌 금융시장 상태를 실시간으로 파악하는 판단 도구
- 실행: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import time

# 내부 모듈
from data_loader import (
    fetch_data, get_close_series, get_current_values,
    PERIOD_MAP, TICKER_LABELS
)
from regime_engine import (
    compute_regimes, get_current_regime_summary, REGIMES, REGIME_SCORE
)
from visualizer import build_main_chart, build_indicator_charts


# ─── 페이지 설정 ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Macro Market Regime Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── 커스텀 CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

/* 전체 배경 */
.stApp {
    background-color: #0d1117;
    color: #e2e8f0;
    font-family: 'Space Grotesk', sans-serif;
}

/* 메인 헤더 */
.dashboard-header {
    display: flex;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 4px;
}

.dashboard-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 700;
    color: #60a5fa;
    letter-spacing: -0.5px;
}

.dashboard-subtitle {
    font-size: 12px;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
}

/* 레짐 카드 (현재 상태 패널) */
.regime-card {
    background: linear-gradient(135deg, #111827 0%, #1e2533 100%);
    border-radius: 12px;
    padding: 20px 24px;
    border: 1px solid #2d3748;
    position: relative;
    overflow: hidden;
}

.regime-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--regime-color, #60a5fa);
}

.regime-name {
    font-family: 'JetBrains Mono', monospace;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 4px;
}

.regime-interpretation {
    font-size: 12px;
    color: #94a3b8;
    margin-bottom: 16px;
    line-height: 1.5;
}

.indicator-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
}

.indicator-pill {
    background: #0d1117;
    border-radius: 8px;
    padding: 8px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: 1px solid #2d3748;
}

.indicator-label {
    font-size: 11px;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
}

.indicator-value {
    font-size: 14px;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

.up-color   { color: #4ade80; }
.down-color { color: #f87171; }

/* 지표 메트릭 카드 */
.metric-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 16px;
}

.metric-card {
    background: #111827;
    border-radius: 10px;
    padding: 14px 16px;
    border: 1px solid #1e2533;
}

.metric-ticker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #64748b;
    margin-bottom: 4px;
}

.metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 18px;
    font-weight: 700;
    color: #e2e8f0;
}

.metric-chg-pos { color: #4ade80; font-size: 12px; }
.metric-chg-neg { color: #f87171; font-size: 12px; }

/* 기간 선택 버튼 */
.stButton > button {
    background: #1e2533 !important;
    color: #94a3b8 !important;
    border: 1px solid #2d3748 !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    padding: 4px 12px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    background: #2d3748 !important;
    color: #e2e8f0 !important;
    border-color: #4a5568 !important;
}

/* 선택된 기간 버튼 */
.selected-period button {
    background: #1e40af !important;
    color: #bfdbfe !important;
    border-color: #3b82f6 !important;
}

/* 레짐 범례 */
.legend-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    background: #111827;
    border-radius: 6px;
    border: 1px solid #1e2533;
}

.legend-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}

.legend-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #94a3b8;
}

/* 섹션 제목 */
.section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #4a5568;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid #1e2533;
}

/* 업데이트 시각 */
.update-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #4a5568;
    background: #111827;
    border: 1px solid #1e2533;
    border-radius: 4px;
    padding: 2px 8px;
    display: inline-block;
}

/* Streamlit 기본 요소 숨김 */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; }

/* Plotly 차트 배경 */
.js-plotly-plot { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── 세션 상태 초기화 ─────────────────────────────────────────────────────────

if "period" not in st.session_state:
    st.session_state.period = "6M"
if "smoothing" not in st.session_state:
    st.session_state.smoothing = 4
if "min_persist" not in st.session_state:
    st.session_state.min_persist = 3
if "last_fetch" not in st.session_state:
    st.session_state.last_fetch = None
if "cached_df" not in st.session_state:
    st.session_state.cached_df = None
if "cached_metadata" not in st.session_state:
    st.session_state.cached_metadata = {}


# ─── 데이터 로딩 (캐시) ───────────────────────────────────────────────────────

@st.cache_data(ttl=300)  # 5분 캐시
def load_and_process(period: str, smoothing: int, min_persist: int):
    """데이터 수집 + 레짐 계산을 캐싱하여 실행합니다."""
    raw_data, metadata = fetch_data(period=PERIOD_MAP.get(period, "6mo"))
    close_df = get_close_series(raw_data)
    if close_df.empty:
        return pd.DataFrame(), {}, {}
    regime_df = compute_regimes(close_df, smoothing_days=smoothing, min_persist=min_persist)
    current_vals = get_current_values(close_df)
    return regime_df, metadata, current_vals


# ─── 헬퍼 함수 ───────────────────────────────────────────────────────────────

def regime_score_bar(score: float, color: str) -> str:
    """레짐 점수를 시각적 바로 표현합니다."""
    filled = int(score * 10)
    empty  = 10 - filled
    bar = "█" * filled + "░" * empty
    return f'<span style="color:{color};font-family:\'JetBrains Mono\',monospace;font-size:13px">{bar}</span>'


def format_value(name: str, value: float) -> str:
    """지표별 포맷 적용."""
    if name == "US10Y":
        return f"{value:.2f}%"
    elif name == "VIX":
        return f"{value:.1f}"
    elif name == "DXY":
        return f"{value:.2f}"
    elif name == "SPX":
        return f"{value:,.0f}"
    return f"{value:.2f}"


# ─── 메인 UI ──────────────────────────────────────────────────────────────────

def main():
    # ── 헤더
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.markdown("""
        <div class="dashboard-header">
            <span class="dashboard-title">📊 Macro Market Regime Dashboard</span>
            <span class="dashboard-subtitle">v1.0 · powered by yfinance</span>
        </div>
        <p style="font-size:12px;color:#4a5568;margin:0 0 16px 0;font-family:'JetBrains Mono',monospace">
            4개 핵심 지표 기반 시장 상태 자동 분류 · 3초 안에 현재 레짐 파악
        </p>
        """, unsafe_allow_html=True)

    # ── 기간 선택 + 새로고침
    ctrl_cols = st.columns([1, 1, 1, 1, 1, 2, 1])
    period_options = ["1M", "3M", "6M", "1Y", "2Y"]
    for i, p in enumerate(period_options):
        with ctrl_cols[i]:
            if st.button(p, key=f"btn_{p}", use_container_width=True):
                st.session_state.period = p
                st.cache_data.clear()

    with ctrl_cols[6]:
        if st.button("🔄 새로고침", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    st.markdown(f"""
    <p style="font-size:10px;color:#2d3748;text-align:right;margin:-8px 0 8px 0;font-family:'JetBrains Mono',monospace">
        선택 기간: <span style="color:#60a5fa">{st.session_state.period}</span>
        &nbsp;·&nbsp; 자동 갱신: 5분
    </p>
    """, unsafe_allow_html=True)

    # ── 사이드바: 파라미터 설정
    with st.sidebar:
        st.markdown("### ⚙️ 레짐 계산 파라미터")
        st.session_state.smoothing   = st.slider("스무딩 일수 (이동평균)", 2, 10, 4)
        st.session_state.min_persist = st.slider("최소 레짐 유지 일수",    2,  7, 3)
        st.markdown("---")
        st.markdown("""
        **레짐 분류 기준**
        
        각 지표의 방향성은 N일 이동평균의 기울기로 판단합니다.
        
        - `금리↓ VIX↓ 주가↑` → **Goldilocks** 🚀
        - `달러↓ VIX↓ 주가↑` → **Risk-on** 🟢  
        - `금리↓ 달러↓ 주가↑` → **Liquidity Rally** 💧
        - `금리↓ VIX↓` → **Disinflation** 📉
        - `주가↑ VIX↑` → **Fragile Rally** ⚠️
        - `금리↑ 달러↑ VIX↑ 주가↓` → **Tightening Shock** ⚡
        - `금리↑ 달러↑ 주가↓` → **Stagflation** 🔴
        """)

    # ── 데이터 로딩
    with st.spinner("시장 데이터 수집 중..."):
        regime_df, metadata, current_vals = load_and_process(
            st.session_state.period,
            st.session_state.smoothing,
            st.session_state.min_persist,
        )

    if regime_df.empty:
        st.error("⚠️ 데이터를 불러올 수 없습니다. 잠시 후 새로고침 해주세요.")
        return

    # ── 현재 레짐 요약
    summary = get_current_regime_summary(regime_df)

    # ── 레이아웃: 좌(현재 상태 패널) + 우(메인 차트)
    left, right = st.columns([1, 3])

    # ─────────────────────────────────────────
    # 왼쪽: 현재 레짐 + 지표 방향성
    # ─────────────────────────────────────────
    with left:
        regime_name  = summary.get("regime", "Unknown")
        regime_color = summary.get("color", "#888")
        regime_icon  = summary.get("icon", "")
        interp       = summary.get("interpretation", "")
        score        = summary.get("score", 0.5)

        # 방향 색상
        def dir_color(d):
            return "#4ade80" if d == "↑" else "#f87171"

        rate_d = summary.get("rate_dir", "?")
        dxy_d  = summary.get("dxy_dir",  "?")
        vix_d  = summary.get("vix_dir",  "?")
        spx_d  = summary.get("spx_dir",  "?")

        st.markdown(f"""
        <div class="regime-card" style="--regime-color:{regime_color}">
            <div style="font-size:11px;color:#4a5568;font-family:'JetBrains Mono',monospace;margin-bottom:4px">
                CURRENT REGIME · {summary.get('date','')}
            </div>
            <div class="regime-name" style="color:{regime_color}">
                {regime_icon} {regime_name}
            </div>
            <div class="regime-interpretation">{interp}</div>
            
            <div style="margin-bottom:10px">
                {regime_score_bar(score, regime_color)}
                <span style="font-size:10px;color:#4a5568;font-family:'JetBrains Mono',monospace;margin-left:6px">
                    신호 강도 {int(score*100)}%
                </span>
            </div>
            
            <div class="indicator-grid">
                <div class="indicator-pill">
                    <span class="indicator-label">금리</span>
                    <span class="indicator-value" style="color:{dir_color(rate_d)}">{rate_d}</span>
                </div>
                <div class="indicator-pill">
                    <span class="indicator-label">달러</span>
                    <span class="indicator-value" style="color:{dir_color(dxy_d)}">{dxy_d}</span>
                </div>
                <div class="indicator-pill">
                    <span class="indicator-label">VIX</span>
                    <span class="indicator-value" style="color:{"#f87171" if vix_d=="↑" else "#4ade80"}">{vix_d}</span>
                </div>
                <div class="indicator-pill">
                    <span class="indicator-label">S&P</span>
                    <span class="indicator-value" style="color:{dir_color(spx_d)}">{spx_d}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── 지표 현재값 카드
        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">LIVE VALUES</div>', unsafe_allow_html=True)

        for name, info in [
            ("US10Y", ("금리", "#f87171")),
            ("DXY",   ("달러", "#fbbf24")),
            ("VIX",   ("VIX",  "#c084fc")),
            ("SPX",   ("SPX",  "#60a5fa")),
        ]:
            val_info = current_vals.get(name, {})
            val      = val_info.get("value", 0)
            pct      = val_info.get("pct_change", 0)
            label, color = info
            chg_color = "#4ade80" if pct >= 0 else "#f87171"
            chg_sign  = "+" if pct >= 0 else ""
            last_upd  = metadata.get(name, {}).get("last_update", "N/A")

            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:6px;border-left:3px solid {color}">
                <div style="display:flex;justify-content:space-between;align-items:center">
                    <div>
                        <div class="metric-ticker">{label} · {last_upd}</div>
                        <div class="metric-val">{format_value(name, val)}</div>
                    </div>
                    <div style="text-align:right">
                        <div style="color:{chg_color};font-family:'JetBrains Mono',monospace;font-size:13px;font-weight:600">
                            {chg_sign}{pct:.2f}%
                        </div>
                        <div style="font-size:9px;color:#2d3748;font-family:'JetBrains Mono',monospace">
                            전일 대비
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── 레짐 히스토리 (최근 10일)
        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">RECENT REGIMES (10D)</div>', unsafe_allow_html=True)
        recent = regime_df[["regime", "regime_color"]].tail(10)
        for idx, row in recent.iloc[::-1].iterrows():
            r     = row["regime"]
            c     = row["regime_color"]
            info  = REGIMES.get(r, {})
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:8px;padding:3px 0">
                <span style="width:8px;height:8px;background:{c};border-radius:50%;display:inline-block;flex-shrink:0"></span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#64748b">{idx.strftime('%m/%d')}</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:10px;color:{c}">{info.get('icon','')} {r}</span>
            </div>
            """, unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # 오른쪽: 메인 차트 + 히트맵
    # ─────────────────────────────────────────
    with right:
        # 메인 차트 (S&P500 + 히트맵)
        st.markdown('<div class="section-title">S&P 500 · REGIME HEATMAP</div>', unsafe_allow_html=True)
        main_fig = build_main_chart(regime_df)
        st.plotly_chart(main_fig, use_container_width=True, config={
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
            "displaylogo": False,
        })

        # 4개 지표 미니 차트
        st.markdown('<div class="section-title">INDICATOR CHARTS (4MA LINE)</div>', unsafe_allow_html=True)
        ind_fig = build_indicator_charts(regime_df)
        st.plotly_chart(ind_fig, use_container_width=True, config={
            "displayModeBar": False,
        })

    # ── 레짐 범례 (하단)
    st.markdown("---")
    st.markdown('<div class="section-title">REGIME LEGEND</div>', unsafe_allow_html=True)

    legend_cols = st.columns(7)
    for i, (name, info) in enumerate(REGIMES.items()):
        with legend_cols[i]:
            score = REGIME_SCORE[name]
            st.markdown(f"""
            <div style="
                background:#111827;
                border:1px solid #1e2533;
                border-top:3px solid {info['color']};
                border-radius:8px;
                padding:10px 12px;
                text-align:center;
            ">
                <div style="font-size:18px;margin-bottom:4px">{info['icon']}</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:{info['color']};font-weight:600">
                    {name}
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#4a5568;margin-top:3px">
                    점수 {int(score*100)}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── 푸터
    st.markdown(f"""
    <div style="margin-top:20px;padding:12px;background:#0a0e15;border-radius:8px;border:1px solid #1e2533">
        <div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#2d3748;text-align:center">
            📡 데이터 소스: Yahoo Finance (yfinance) · 캐시: 5분 · 
            레짐 스무딩: {st.session_state.smoothing}일 이동평균 · 
            최소 유지: {st.session_state.min_persist}일 ·
            마지막 로드: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#1e2533;text-align:center;margin-top:4px">
            ⚠️ 투자 판단 참고용입니다. 실제 투자 결정은 전문가와 상의하세요.
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
