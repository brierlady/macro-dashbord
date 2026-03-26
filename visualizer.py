"""
Module 3: 시각화 (Visualization)

Plotly를 사용하여 다음 두 가지 차트를 생성합니다:
  A. 메인 라인 차트: S&P500 가격
  B. 하단 히트맵: 레짐 상태 색상 표시 + 텍스트 라벨
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from regime_engine import REGIMES, REGIME_SCORE


# ─── 색상 팔레트 ──────────────────────────────────────────────────────────────

BG_COLOR      = "#0d1117"   # 다크 배경
GRID_COLOR    = "#1e2533"   # 그리드
TEXT_COLOR    = "#e2e8f0"   # 기본 텍스트
LINE_COLOR    = "#60a5fa"   # S&P500 라인 (파란 계열)
ACCENT_COLOR  = "#93c5fd"


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """hex 색상을 rgba 문자열로 변환합니다."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _interpolate_color(hex_color: str, score: float) -> str:
    """
    레짐 점수(0~1)에 따라 색상의 투명도를 조절합니다.
    score가 높을수록 더 선명(긍정), 낮을수록 더 어두움(위험).
    """
    alpha = 0.4 + score * 0.5  # 0.4 ~ 0.9 범위
    return _hex_to_rgba(hex_color, alpha)


def build_main_chart(df: pd.DataFrame) -> go.Figure:
    """
    S&P500 메인 차트 + 하단 레짐 히트맵을 통합한 Figure를 반환합니다.
    
    레이아웃:
        - 상단 75%: S&P500 라인 차트 (레짐 배경 포함)
        - 하단 25%: 레짐 히트맵 바
    """
    if df.empty or "SPX" not in df.columns:
        return go.Figure()

    # ── subplot 생성: 2행 (메인 차트 / 히트맵)
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.78, 0.22],
        shared_xaxes=True,
        vertical_spacing=0.02,
    )

    dates   = df.index
    spx     = df["SPX"]
    regimes = df["regime"]
    colors  = df["regime_color"]
    scores  = df["regime_score"]

    # ── A. 레짐 배경 (상단 차트 vrect 방식)
    _add_regime_backgrounds(fig, df, row=1)

    # ── B. S&P500 라인
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=spx,
            mode="lines",
            name="S&P 500",
            line=dict(color=LINE_COLOR, width=2.0),
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "S&P500: <b>%{y:,.0f}</b><br>"
                "<extra></extra>"
            ),
        ),
        row=1, col=1,
    )

    # ── C. 히트맵 바 (하단)
    _add_heatmap_bar(fig, df, row=2)

    # ── D. 히트맵 위 레짐 라벨
    _add_regime_labels(fig, df, row=2)

    # ── 레이아웃 설정
    fig.update_layout(
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR, family="'JetBrains Mono', 'Courier New', monospace"),
        margin=dict(l=60, r=20, t=20, b=40),
        height=580,
        showlegend=False,
        hovermode="x unified",
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=0.5,
            zeroline=False,
            tickfont=dict(size=11),
            showspikes=True,
            spikecolor=ACCENT_COLOR,
            spikethickness=1,
            spikedash="dot",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=0.5,
            zeroline=False,
            tickformat=",",
            tickfont=dict(size=11),
            title=dict(text="S&P 500", font=dict(size=11, color=TEXT_COLOR)),
        ),
        xaxis2=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=True,
            tickfont=dict(size=10),
        ),
        yaxis2=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[0, 1],
        ),
    )

    return fig


def _add_regime_backgrounds(fig: go.Figure, df: pd.DataFrame, row: int = 1):
    """
    레짐별 구간을 반투명 vrect으로 메인 차트 배경에 추가합니다.
    """
    dates   = df.index
    regimes = df["regime"]
    colors  = df["regime_color"]
    scores  = df["regime_score"]

    # 연속 구간 찾기
    segments = []
    start_idx = 0
    for i in range(1, len(dates)):
        if regimes.iloc[i] != regimes.iloc[start_idx]:
            segments.append((start_idx, i - 1))
            start_idx = i
    segments.append((start_idx, len(dates) - 1))

    for s, e in segments:
        regime = regimes.iloc[s]
        color  = colors.iloc[s]
        score  = scores.iloc[s]
        alpha  = 0.08 + score * 0.10  # 배경은 매우 연하게

        fig.add_vrect(
            x0=dates[s],
            x1=dates[e],
            fillcolor=_hex_to_rgba(color, alpha),
            line_width=0,
            row=row, col=1,
        )


def _add_heatmap_bar(fig: go.Figure, df: pd.DataFrame, row: int = 2):
    """
    하단에 연속된 Scatter bar (히트맵 역할)를 추가합니다.
    각 날짜의 레짐 색상으로 채웁니다.
    """
    dates   = df.index
    regimes = df["regime"]
    colors  = df["regime_color"]
    scores  = df["regime_score"]

    # 연속 구간별로 bar 추가
    segments = []
    start_idx = 0
    for i in range(1, len(dates)):
        if regimes.iloc[i] != regimes.iloc[start_idx]:
            segments.append((start_idx, i - 1))
            start_idx = i
    segments.append((start_idx, len(dates) - 1))

    for s, e in segments:
        regime = regimes.iloc[s]
        color  = colors.iloc[s]
        score  = scores.iloc[s]

        seg_dates = dates[s:e+1]
        info = REGIMES.get(regime, {})

        # 구간 내 각 날짜의 US10Y, DXY, VIX, SPX 방향
        hover_texts = []
        for idx in range(s, min(e+1, len(df))):
            row_data = df.iloc[idx]
            def d(col):
                v = row_data.get(col, "?")
                return "↑" if v == "up" else "↓"
            hover_texts.append(
                f"<b>{df.index[idx].strftime('%Y-%m-%d')}</b><br>"
                f"<b>{regime}</b><br>"
                f"금리: {d('US10Y_dir')}  달러: {d('DXY_dir')}  "
                f"VIX: {d('VIX_dir')}  SPX: {d('SPX_dir')}"
            )

        fig.add_trace(
            go.Bar(
                x=seg_dates,
                y=[1] * len(seg_dates),
                marker_color=_hex_to_rgba(color, 0.85),
                marker_line_width=0,
                hovertext=hover_texts,
                hovertemplate="%{hovertext}<extra></extra>",
                showlegend=False,
                name=regime,
            ),
            row=row, col=1,
        )

    fig.update_layout(barmode="stack")


def _add_regime_labels(fig: go.Figure, df: pd.DataFrame, row: int = 2):
    """
    각 레짐 구간의 중앙에 텍스트 라벨 + 아이콘을 추가합니다.
    짧은 구간은 라벨 생략합니다.
    """
    dates   = df.index
    regimes = df["regime"]

    segments = []
    start_idx = 0
    for i in range(1, len(dates)):
        if regimes.iloc[i] != regimes.iloc[start_idx]:
            segments.append((start_idx, i - 1))
            start_idx = i
    segments.append((start_idx, len(dates) - 1))

    for s, e in segments:
        duration = e - s + 1
        if duration < 3:
            continue  # 너무 짧은 구간 라벨 생략

        regime = regimes.iloc[s]
        info   = REGIMES.get(regime, {})
        mid_idx = (s + e) // 2
        mid_date = dates[mid_idx]

        label = f"{info.get('icon', '')} {info.get('short', regime)}"

        fig.add_annotation(
            x=mid_date,
            y=0.5,
            text=label,
            font=dict(
                size=10,
                color=TEXT_COLOR,
                family="'JetBrains Mono', monospace",
            ),
            showarrow=False,
            xref="x2",
            yref="y2",
            yanchor="middle",
            xanchor="center",
            bgcolor="rgba(0,0,0,0.35)",
            borderpad=3,
        )


def build_indicator_charts(df: pd.DataFrame, kospi_series: pd.Series = None) -> go.Figure:
    """
    4개 지표의 미니 라인 차트를 2x2 그리드로 생성합니다.
    우하단은 S&P500 대신 KOSPI로 교체 (kospi_series가 제공된 경우).
    """
    # 우하단: KOSPI가 있으면 KOSPI, 없으면 S&P500 fallback
    has_kospi = kospi_series is not None and not kospi_series.empty

    cols = [("US10Y", "금리 (US10Y)", "#f87171"),
            ("DXY",   "달러 (DXY)",   "#fbbf24"),
            ("VIX",   "VIX",          "#c084fc"),
            ("KOSPI" if has_kospi else "SPX",
             "KOSPI" if has_kospi else "S&P 500",
             "#34d399")]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[c[1] for c in cols],
        vertical_spacing=0.15,
        horizontal_spacing=0.08,
    )

    positions = [(1,1),(1,2),(2,1),(2,2)]

    for (name, label, color), (r, c) in zip(cols, positions):
        # KOSPI는 별도 series 사용
        if name == "KOSPI":
            if kospi_series is None or kospi_series.empty:
                continue
            series = kospi_series
        elif name not in df.columns:
            continue
        else:
            series = df[name]

        ma = series.rolling(4).mean()

        # 실제 값
        fig.add_trace(
            go.Scatter(
                x=df.index, y=series,
                mode="lines",
                line=dict(color=_hex_to_rgba(color, 0.4), width=1),
                showlegend=False,
                hovertemplate=f"<b>%{{x|%Y-%m-%d}}</b><br>{label}: %{{y:.2f}}<extra></extra>",
            ),
            row=r, col=c,
        )
        # 이동평균
        fig.add_trace(
            go.Scatter(
                x=df.index, y=ma,
                mode="lines",
                line=dict(color=color, width=2),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=r, col=c,
        )

    fig.update_layout(
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR, family="'JetBrains Mono', monospace", size=10),
        height=340,
        margin=dict(l=40, r=20, t=40, b=30),
    )

    for axis in fig.layout:
        if axis.startswith("xaxis") or axis.startswith("yaxis"):
            fig.layout[axis].update(
                gridcolor=GRID_COLOR,
                gridwidth=0.5,
                zeroline=False,
                showgrid=True,
            )

    # subplot 타이틀 색상
    for ann in fig.layout.annotations:
        ann.font.color = TEXT_COLOR
        ann.font.size  = 11

    return fig
