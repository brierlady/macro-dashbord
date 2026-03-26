"""
Module 2: 레짐 계산 로직 (Regime Classification)

각 지표의 방향성을 이동평균 기반으로 판단하고,
7가지 시장 레짐으로 자동 분류합니다.

레짐 분류 기준:
  각 지표의 방향성은 단순 전일 대비가 아닌
  N일 이동평균선의 기울기 또는 최근 N일 변화율로 판단합니다.
  레짐 전환은 최소 3일 유지 조건을 적용합니다.
"""

import pandas as pd
import numpy as np


# ─── 레짐 정의 ────────────────────────────────────────────────────────────────

REGIMES = {
    "Goldilocks":           {"color": "#22c55e", "icon": "🚀", "short": "Goldilocks"},
    "Risk-on":              {"color": "#4ade80", "icon": "🟢", "short": "Risk-on"},
    "Liquidity Rally":      {"color": "#86efac", "icon": "💧", "short": "Liquidity"},
    "Disinflation":         {"color": "#fbbf24", "icon": "📉", "short": "Disinfla."},
    "Fragile Rally":        {"color": "#f97316", "icon": "⚠️",  "short": "Fragile"},
    "Tightening Shock":     {"color": "#ef4444", "icon": "⚡", "short": "Shock"},
    "Stagflation Pressure": {"color": "#991b1b", "icon": "🔴", "short": "Stagflat."},
}

# 레짐 긍정도 점수 (색상 강도 계산용, 0~1)
REGIME_SCORE = {
    "Goldilocks":           1.0,
    "Risk-on":              0.85,
    "Liquidity Rally":      0.65,
    "Disinflation":         0.50,
    "Fragile Rally":        0.30,
    "Tightening Shock":     0.15,
    "Stagflation Pressure": 0.0,
}


# ─── 방향성 계산 ──────────────────────────────────────────────────────────────

def compute_direction(series: pd.Series, smoothing_days: int = 4) -> pd.Series:
    """
    이동평균 기울기를 이용해 방향성을 결정합니다.
    
    - smoothing_days일 이동평균의 최근 변화율을 계산
    - +0 이상 → 'up', 미만 → 'down'
    
    Returns:
        pd.Series: 'up' / 'down' 값
    """
    ma = series.rolling(window=smoothing_days, min_periods=1).mean()
    # N일 이동평균의 변화율
    slope = ma.pct_change(periods=2)
    direction = slope.apply(lambda x: "up" if x >= 0 else "down")
    return direction


def compute_all_directions(close_df: pd.DataFrame, smoothing_days: int = 4) -> pd.DataFrame:
    """
    4개 지표 모두의 방향성을 계산합니다.
    
    Returns:
        pd.DataFrame: 컬럼 = [US10Y_dir, DXY_dir, VIX_dir, SPX_dir]
    """
    dirs = pd.DataFrame(index=close_df.index)
    for col in ["US10Y", "DXY", "VIX", "SPX"]:
        if col in close_df.columns:
            dirs[f"{col}_dir"] = compute_direction(close_df[col], smoothing_days)
        else:
            dirs[f"{col}_dir"] = "unknown"
    return dirs


# ─── 레짐 분류 규칙 ───────────────────────────────────────────────────────────

def classify_regime(rate: str, dxy: str, vix: str, spx: str) -> str:
    """
    4개 지표의 방향성 조합으로 시장 레짐을 결정합니다.
    
    분류 우선순위 (상위 조건 우선):
    
    1. Goldilocks:
       금리↓, 달러↓/중립, VIX↓, 주가↑
       → 가장 이상적인 환경. 인플레 없이 성장.

    2. Risk-on:
       금리↑(완만), 달러↓, VIX↓, 주가↑
       → 위험자산 선호. 경기 확장 국면.

    3. Liquidity Rally:
       금리↓, 달러↓, VIX↓, 주가↑
       → 유동성 공급 기반 랠리. 펀더멘털보다 유동성.

    4. Disinflation:
       금리↓, 달러↑/중립, VIX↓/중립, 주가↑/횡보
       → 인플레 둔화, 연착륙 기대.

    5. Fragile Rally:
       VIX↑이지만 주가↑ 또는 혼재된 신호
       → 불안한 상승. 오버행 위험.

    6. Tightening Shock:
       금리↑, 달러↑, VIX↑, 주가↓
       → 긴축 쇼크. 위험자산 전면 하락.

    7. Stagflation Pressure:
       금리↑, 달러↑, 주가↓
       → 스태그플레이션 우려. 최악의 환경.
    """

    # ── Tightening Shock (최우선: 가장 명확한 위험 신호)
    if rate == "up" and dxy == "up" and vix == "up" and spx == "down":
        return "Tightening Shock"

    # ── Stagflation Pressure
    if rate == "up" and dxy == "up" and spx == "down":
        return "Stagflation Pressure"

    # ── Goldilocks
    if rate == "down" and vix == "down" and spx == "up":
        return "Goldilocks"

    # ── Liquidity Rally (금리↓ + 달러↓ + 주가↑)
    if rate == "down" and dxy == "down" and spx == "up":
        return "Liquidity Rally"

    # ── Risk-on (달러↓ + VIX↓ + 주가↑)
    if dxy == "down" and vix == "down" and spx == "up":
        return "Risk-on"

    # ── Disinflation (금리↓ + VIX 안정 + 주가 긍정/중립)
    if rate == "down" and vix == "down":
        return "Disinflation"

    # ── Fragile Rally (주가 오르지만 VIX도 오름)
    if spx == "up" and vix == "up":
        return "Fragile Rally"

    # ── 기본값: 가장 많은 신호 반영
    negative_signals = sum([
        rate == "up",
        dxy == "up",
        vix == "up",
        spx == "down",
    ])
    if negative_signals >= 3:
        return "Tightening Shock"
    elif negative_signals >= 2:
        return "Fragile Rally"
    else:
        return "Risk-on"


def apply_minimum_persistence(regime_series: pd.Series, min_days: int = 3) -> pd.Series:
    """
    레짐 전환 노이즈 제거: 최소 min_days일 유지되지 않으면
    이전 레짐을 유지합니다.
    
    Args:
        regime_series: 날짜별 레짐 이름 Series
        min_days: 최소 유지 일수 (기본 3일)
    
    Returns:
        pd.Series: 스무딩된 레짐 Series
    """
    result = regime_series.copy()
    values = regime_series.values
    n = len(values)

    # 연속 구간 추적
    i = 0
    while i < n:
        j = i
        # 같은 레짐이 연속되는 구간 찾기
        while j < n and values[j] == values[i]:
            j += 1
        duration = j - i
        # min_days 미만이면 이전 레짐으로 덮어쓰기
        if duration < min_days and i > 0:
            result.iloc[i:j] = result.iloc[i - 1]
        i = j

    return result


def compute_regimes(close_df: pd.DataFrame, smoothing_days: int = 4, min_persist: int = 3) -> pd.DataFrame:
    """
    전체 레짐 계산 파이프라인을 실행합니다.
    
    Returns:
        pd.DataFrame: 원본 + 방향성 컬럼 + regime 컬럼 + regime_score 컬럼
    """
    df = close_df.copy()

    # 1. 방향성 계산
    dirs = compute_all_directions(df, smoothing_days)
    df = pd.concat([df, dirs], axis=1)

    # 2. 레짐 분류
    raw_regime = df.apply(
        lambda row: classify_regime(
            row.get("US10Y_dir", "unknown"),
            row.get("DXY_dir",   "unknown"),
            row.get("VIX_dir",   "unknown"),
            row.get("SPX_dir",   "unknown"),
        ),
        axis=1,
    )

    # 3. 최소 지속 조건 적용
    df["regime"] = apply_minimum_persistence(raw_regime, min_persist)

    # 4. 레짐 점수 (색상 강도용)
    df["regime_score"] = df["regime"].map(REGIME_SCORE)

    # 5. 색상 컬럼
    df["regime_color"] = df["regime"].map(lambda r: REGIMES.get(r, {}).get("color", "#888888"))

    return df


def get_current_regime_summary(df: pd.DataFrame) -> dict:
    """
    가장 최신 날짜의 레짐 및 지표 방향성 요약을 반환합니다.
    """
    if df.empty:
        return {}

    last = df.iloc[-1]
    regime = last.get("regime", "Unknown")
    info = REGIMES.get(regime, {})

    # 방향 화살표
    def arrow(d):
        return "↑" if d == "up" else "↓"

    # 해석 텍스트 생성
    interpretations = {
        "Goldilocks":           "금리 하락 + 변동성 안정 → 이상적 성장 환경 🟢",
        "Risk-on":              "달러 약세 + VIX 안정 → 위험자산 선호 국면",
        "Liquidity Rally":      "금리↓ + 달러↓ → 유동성 기반 랠리, 펀더멘털 주의",
        "Disinflation":         "금리↓ + VIX 안정 → 인플레 둔화, 연착륙 기대",
        "Fragile Rally":        "주가↑이지만 VIX↑ → 불안한 상승, 오버행 주의 ⚠️",
        "Tightening Shock":     "금리↑ + 달러↑ + VIX↑ → 긴축 쇼크, 전면 하락 ⚡",
        "Stagflation Pressure": "금리↑ + 달러↑ + 주가↓ → 스태그플레이션 우려 🔴",
    }

    return {
        "regime":          regime,
        "icon":            info.get("icon", ""),
        "color":           info.get("color", "#888"),
        "score":           REGIME_SCORE.get(regime, 0.5),
        "rate_dir":        arrow(last.get("US10Y_dir", "?")),
        "dxy_dir":         arrow(last.get("DXY_dir", "?")),
        "vix_dir":         arrow(last.get("VIX_dir", "?")),
        "spx_dir":         arrow(last.get("SPX_dir", "?")),
        "interpretation":  interpretations.get(regime, ""),
        "date":            df.index[-1].strftime("%Y-%m-%d"),
    }
