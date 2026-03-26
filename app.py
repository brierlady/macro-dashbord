"""
Module 4: UI 구성 (Streamlit App)
=====================================
Macro Market Regime Dashboard
- 실행: streamlit run app.py

수정 내역:
  v1.1 - HTML 클래스 의존 제거 → 전체 인라인 스타일로 전환 (Streamlit Cloud 호환)
       - 하단 지표 차트 S&P500 → KOSPI 교체
"""

import streamlit as st
import pandas as pd
from datetime import datetime

from data_loader import (
    fetch_data, get_close_series, get_current_values,
    PERIOD_MAP,
)
from regime_engine import (
    compute_regimes, get_current_regime_summary, REGIMES, REGIME_SCORE
)
from visualizer import build_main_chart, build_indicator_charts

# ── 공통 스타일 상수 (인라인용)
C = {
    "bg":      "#0d1117",
    "bg2":     "#111827",
    "bg3":     "#1e2533",
    "border":  "#2d3748",
    "border2": "#1e2533",
    "text":    "#e2e8f0",
    "muted":   "#64748b",
    "muted2":  "#4a5568",
    "blue":    "#60a5fa",
    "green":   "#4ade80",
    "red":     "#f87171",
    "mono":    "font-family:'Courier New',monospace;",
}

# ─── 페이지 설정 ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Macro Market Regime Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 배경색·버튼·Streamlit 기본 UI만 전역 CSS로 처리
st.markdown("""
<style>
.stApp { background-color: #0d1117 !important; color: #e2e8f0; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.2rem !important; padding-bottom: 0.5rem !important; }
.stButton > button {
    background: #1e2533 !important; color: #94a3b8 !important;
    border: 1px solid #2d3748 !important; border-radius: 6px !important;
    font-family: 'Courier New', monospace !important; font-size: 12px !important;
}
.stButton > button:hover {
    background: #2d3748 !important; color: #e2e8f0 !important;
}
</style>
""", unsafe_allow_html=True)

# ─── 세션 상태 초기화 ─────────────────────────────────────────────────────────

if "period"      not in st.session_state: st.session_state.period      = "6M"
if "smoothing"   not in st.session_state: st.session_state.smoothing   = 4
if "min_persist" not in st.session_state: st.session_state.min_persist = 3


# ─── 데이터 로딩 ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_and_process(period, smoothing, min_persist):
    raw_data, metadata = fetch_data(period=PERIOD_MAP.get(period, "6mo"))
    close_df = get_close_series(raw_data)
    if close_df.empty:
        return pd.DataFrame(), {}, {}
    regime_df    = compute_regimes(close_df, smoothing_days=smoothing, min_persist=min_persist)
    current_vals = get_current_values(close_df)
    return regime_df, metadata, current_vals


@st.cache_data(ttl=300)
def load_kospi(period):
    """KOSPI 데이터를 별도로 로드합니다. (^KS11)"""
    import yfinance as yf
    try:
        raw = yf.download(
            "^KS11",
            period=PERIOD_MAP.get(period, "6mo"),
            interval="1d",
            progress=False,
            auto_adjust=True,
        )
        if raw.empty:
            return pd.Series(dtype=float)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index)
        return raw["Close"].sort_index()
    except Exception as e:
        print(f"KOSPI 로드 실패: {e}")
        return pd.Series(dtype=float)


# ─── 헬퍼 ────────────────────────────────────────────────────────────────────

def regime_score_bar(score, color):
    filled = int(score * 10)
    bar = "█" * filled + "░" * (10 - filled)
    return f'<span style="color:{color};{C["mono"]}font-size:13px">{bar}</span>'


def format_value(name, value):
    if name == "US10Y": return f"{value:.2f}%"
    if name == "VIX":   return f"{value:.1f}"
    if name == "DXY":   return f"{value:.2f}"
    return f"{value:,.0f}"


# ─── 메인 UI ──────────────────────────────────────────────────────────────────

def main():

    # ── 헤더
    st.markdown(f"""
<div style="margin-bottom:2px">
  <span style="color:{C['blue']};font-size:20px;font-weight:700;{C['mono']}">
    📊 Macro Market Regime Dashboard
  </span>
  <span style="color:{C['muted']};font-size:11px;{C['mono']}margin-left:10px">
    v1.1 · powered by yfinance
  </span>
</div>
<div style="font-size:11px;color:{C['muted2']};{C['mono']}margin-bottom:12px">
  4개 핵심 지표 기반 시장 상태 자동 분류 · 3초 안에 현재 레짐 파악
</div>
""", unsafe_allow_html=True)

    # ── 기간 선택 버튼
    ctrl_cols = st.columns([1, 1, 1, 1, 1, 2, 1])
    for i, p in enumerate(["1M", "3M", "6M", "1Y", "2Y"]):
        with ctrl_cols[i]:
            if st.button(p, key=f"btn_{p}", use_container_width=True):
                st.session_state.period = p
                st.cache_data.clear()
    with ctrl_cols[6]:
        if st.button("🔄 새로고침", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};text-align:right;{C['mono']}margin:-4px 0 10px 0">
  선택 기간: <span style="color:{C['blue']}">{st.session_state.period}</span>　·　자동 갱신: 5분
</div>
""", unsafe_allow_html=True)

    # ── 사이드바
    with st.sidebar:
        st.markdown("### ⚙️ 레짐 계산 파라미터")
        st.session_state.smoothing   = st.slider("스무딩 일수 (이동평균)", 2, 10, 4)
        st.session_state.min_persist = st.slider("최소 레짐 유지 일수",    2,  7, 3)
        st.markdown("---")
        st.markdown("""
**레짐 분류 기준**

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
        kospi_series = load_kospi(st.session_state.period)

    if regime_df.empty:
        st.error("⚠️ 데이터를 불러올 수 없습니다. 잠시 후 새로고침 해주세요.")
        return

    summary = get_current_regime_summary(regime_df)

    # ── 2열 레이아웃
    left, right = st.columns([1, 3])

    # ─────────────────────────────────────────
    # 왼쪽 패널 (완전 인라인 스타일)
    # ─────────────────────────────────────────
    with left:
        regime_name  = summary.get("regime", "Unknown")
        regime_color = summary.get("color",  "#888")
        regime_icon  = summary.get("icon",   "")
        interp       = summary.get("interpretation", "")
        score        = summary.get("score",  0.5)

        def dir_color(d):
            return C["green"] if d == "↑" else C["red"]

        rate_d = summary.get("rate_dir", "?")
        dxy_d  = summary.get("dxy_dir",  "?")
        vix_d  = summary.get("vix_dir",  "?")
        spx_d  = summary.get("spx_dir",  "?")

        pill = (
            f"background:{C['bg']};border-radius:8px;padding:8px 12px;"
            f"display:flex;justify-content:space-between;align-items:center;"
            f"border:1px solid {C['border']};"
        )

        # 레짐 카드
        st.markdown(f"""
<div style="background:linear-gradient(135deg,{C['bg2']} 0%,{C['bg3']} 100%);
            border-radius:12px;padding:18px 20px;
            border:1px solid {C['border']};border-top:3px solid {regime_color};
            margin-bottom:10px">

  <div style="font-size:10px;color:{C['muted2']};{C['mono']}margin-bottom:4px">
    CURRENT REGIME · {summary.get('date','')}
  </div>

  <div style="color:{regime_color};font-size:18px;font-weight:700;{C['mono']}margin-bottom:4px">
    {regime_icon} {regime_name}
  </div>

  <div style="font-size:11px;color:#94a3b8;margin-bottom:14px;line-height:1.5">
    {interp}
  </div>

  <div style="margin-bottom:12px">
    {regime_score_bar(score, regime_color)}
    <span style="font-size:10px;color:{C['muted2']};{C['mono']}margin-left:6px">
      신호 강도 {int(score*100)}%
    </span>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
    <div style="{pill}">
      <span style="font-size:11px;color:{C['muted']};{C['mono']}">금리</span>
      <span style="font-size:14px;font-weight:600;color:{dir_color(rate_d)};{C['mono']}">{rate_d}</span>
    </div>
    <div style="{pill}">
      <span style="font-size:11px;color:{C['muted']};{C['mono']}">달러</span>
      <span style="font-size:14px;font-weight:600;color:{dir_color(dxy_d)};{C['mono']}">{dxy_d}</span>
    </div>
    <div style="{pill}">
      <span style="font-size:11px;color:{C['muted']};{C['mono']}">VIX</span>
      <span style="font-size:14px;font-weight:600;color:{C['red'] if vix_d=='↑' else C['green']};{C['mono']}">{vix_d}</span>
    </div>
    <div style="{pill}">
      <span style="font-size:11px;color:{C['muted']};{C['mono']}">S&P</span>
      <span style="font-size:14px;font-weight:600;color:{dir_color(spx_d)};{C['mono']}">{spx_d}</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

        # LIVE VALUES 섹션 타이틀
        st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};{C['mono']}text-transform:uppercase;
            letter-spacing:1.5px;border-bottom:1px solid {C['border2']};
            padding-bottom:4px;margin-bottom:8px">
  LIVE VALUES
</div>
""", unsafe_allow_html=True)

        for name, label, color in [
            ("US10Y", "금리",  "#f87171"),
            ("DXY",   "달러",  "#fbbf24"),
            ("VIX",   "VIX",   "#c084fc"),
            ("SPX",   "S&P",   "#60a5fa"),
        ]:
            val_info  = current_vals.get(name, {})
            val       = val_info.get("value", 0)
            pct       = val_info.get("pct_change", 0)
            chg_color = C["green"] if pct >= 0 else C["red"]
            sign      = "+" if pct >= 0 else ""
            last_upd  = metadata.get(name, {}).get("last_update", "N/A")

            st.markdown(f"""
<div style="background:{C['bg2']};border-radius:8px;padding:10px 14px;
            margin-bottom:5px;border-left:3px solid {color}">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>
      <div style="font-size:10px;color:{C['muted']};{C['mono']}">{label} · {last_upd}</div>
      <div style="font-size:17px;font-weight:700;color:{C['text']};{C['mono']}">{format_value(name, val)}</div>
    </div>
    <div style="text-align:right">
      <div style="color:{chg_color};{C['mono']}font-size:13px;font-weight:600">{sign}{pct:.2f}%</div>
      <div style="font-size:9px;color:{C['muted2']};{C['mono']}">전일 대비</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

        # RECENT REGIMES
        st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};{C['mono']}text-transform:uppercase;
            letter-spacing:1.5px;border-bottom:1px solid {C['border2']};
            padding-bottom:4px;margin:10px 0 8px 0">
  RECENT REGIMES (10D)
</div>
""", unsafe_allow_html=True)

        recent = regime_df[["regime", "regime_color"]].tail(10)
        rows_html = ""
        for idx, row in recent.iloc[::-1].iterrows():
            r    = row["regime"]
            c    = row["regime_color"]
            icon = REGIMES.get(r, {}).get("icon", "")
            rows_html += f"""
<div style="display:flex;align-items:center;gap:8px;padding:3px 0">
  <span style="width:8px;height:8px;background:{c};border-radius:50%;
               display:inline-block;flex-shrink:0"></span>
  <span style="font-size:10px;color:{C['muted']};{C['mono']}">{idx.strftime('%m/%d')}</span>
  <span style="font-size:10px;color:{c};{C['mono']}">{icon} {r}</span>
</div>"""
        st.markdown(rows_html, unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # 오른쪽: 차트 영역
    # ─────────────────────────────────────────
    with right:
        st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};{C['mono']}text-transform:uppercase;
            letter-spacing:1.5px;border-bottom:1px solid {C['border2']};
            padding-bottom:4px;margin-bottom:6px">
  S&P 500 · REGIME HEATMAP
</div>
""", unsafe_allow_html=True)
        main_fig = build_main_chart(regime_df)
        st.plotly_chart(main_fig, use_container_width=True, config={
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
            "displaylogo": False,
        })

        st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};{C['mono']}text-transform:uppercase;
            letter-spacing:1.5px;border-bottom:1px solid {C['border2']};
            padding-bottom:4px;margin-bottom:6px">
  INDICATOR CHARTS (4MA LINE) · 우하단: KOSPI
</div>
""", unsafe_allow_html=True)
        ind_fig = build_indicator_charts(regime_df, kospi_series=kospi_series)
        st.plotly_chart(ind_fig, use_container_width=True, config={"displayModeBar": False})

    # ── 레짐 범례
    st.markdown(f'<hr style="border-color:{C["border2"]};margin:8px 0">', unsafe_allow_html=True)
    st.markdown(f"""
<div style="font-size:10px;color:{C['muted2']};{C['mono']}text-transform:uppercase;
            letter-spacing:1.5px;border-bottom:1px solid {C['border2']};
            padding-bottom:4px;margin-bottom:8px">
  REGIME LEGEND
</div>
""", unsafe_allow_html=True)

    legend_cols = st.columns(7)
    for i, (name, info) in enumerate(REGIMES.items()):
        with legend_cols[i]:
            s = REGIME_SCORE[name]
            st.markdown(f"""
<div style="background:{C['bg2']};border:1px solid {C['border2']};
            border-top:3px solid {info['color']};border-radius:8px;
            padding:10px 8px;text-align:center">
  <div style="font-size:16px;margin-bottom:3px">{info['icon']}</div>
  <div style="font-size:9px;color:{info['color']};font-weight:600;{C['mono']}">{name}</div>
  <div style="font-size:9px;color:{C['muted2']};{C['mono']}margin-top:2px">점수 {int(s*100)}</div>
</div>
""", unsafe_allow_html=True)

    # ── 푸터
    st.markdown(f"""
<div style="margin-top:14px;padding:10px 16px;background:#0a0e15;
            border-radius:8px;border:1px solid {C['border2']}">
  <div style="font-size:10px;color:{C['muted2']};text-align:center;{C['mono']}">
    📡 데이터: Yahoo Finance (yfinance) · 캐시 5분 ·
    스무딩 {st.session_state.smoothing}일 · 최소유지 {st.session_state.min_persist}일 ·
    로드: {datetime.now().strftime('%Y-%m-%d %H:%M')}
  </div>
  <div style="font-size:9px;color:{C['muted2']};text-align:center;{C['mono']}margin-top:3px;opacity:0.5">
    ⚠️ 투자 판단 참고용입니다. 실제 투자 결정은 전문가와 상의하세요.
  </div>
</div>
""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
