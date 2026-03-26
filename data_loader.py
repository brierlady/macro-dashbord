"""
Module 1: 데이터 수집 (Data Collection)
yfinance를 통해 핵심 거시경제 지표 데이터를 가져옵니다.
- US10Y: 미국 10년물 국채금리
- DXY: 달러 인덱스
- VIX: 변동성 지수
- SPX: S&P500 지수
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# 각 지표의 yfinance 티커 매핑
TICKERS = {
    "US10Y": "^TNX",      # 미국 10년물 국채금리
    "DXY":   "DX-Y.NYB",  # 달러 인덱스
    "VIX":   "^VIX",      # 변동성 지수
    "SPX":   "^GSPC",     # S&P500
}

# 표시용 라벨
TICKER_LABELS = {
    "US10Y": "미국 10년 국채금리",
    "DXY":   "달러 인덱스 (DXY)",
    "VIX":   "VIX 공포지수",
    "SPX":   "S&P 500",
}

# 기간 매핑 (버튼 라벨 → yfinance period)
PERIOD_MAP = {
    "1M":  "1mo",
    "3M":  "3mo",
    "6M":  "6mo",
    "1Y":  "1y",
    "2Y":  "2y",
}


def fetch_data(period: str = "6mo") -> dict[str, pd.DataFrame]:
    """
    주요 4개 지표 데이터를 yfinance에서 일간 데이터로 수집합니다.
    
    Returns:
        dict: {티커명: OHLCV DataFrame}
    """
    data = {}
    metadata = {}

    for name, ticker in TICKERS.items():
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=True,
            )
            if raw.empty:
                print(f"[Warning] {name}({ticker}) 데이터 없음")
                data[name] = pd.DataFrame()
                metadata[name] = {"last_update": "N/A", "rows": 0}
            else:
                # 멀티인덱스 컬럼이 있을 경우 평탄화
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                data[name] = raw
                metadata[name] = {
                    "last_update": raw.index[-1].strftime("%Y-%m-%d"),
                    "rows": len(raw),
                }
        except Exception as e:
            print(f"[Error] {name} 로딩 실패: {e}")
            data[name] = pd.DataFrame()
            metadata[name] = {"last_update": "Error", "rows": 0}

    return data, metadata


def get_close_series(data: dict) -> pd.DataFrame:
    """
    각 지표의 'Close' 가격만 추출하여 하나의 DataFrame으로 병합합니다.
    
    Returns:
        pd.DataFrame: 날짜 인덱스, 컬럼 = [US10Y, DXY, VIX, SPX]
    """
    series = {}
    for name, df in data.items():
        if df.empty:
            continue
        if "Close" in df.columns:
            series[name] = df["Close"]
        elif "Adj Close" in df.columns:
            series[name] = df["Adj Close"]

    if not series:
        return pd.DataFrame()

    merged = pd.DataFrame(series)
    merged.index = pd.to_datetime(merged.index)
    merged = merged.sort_index()
    merged = merged.ffill().dropna()  # 결측치 forward fill 후 NaN 제거

    return merged


def get_current_values(close_df: pd.DataFrame) -> dict:
    """
    각 지표의 가장 최근 값과 전일 대비 변화율을 반환합니다.
    """
    if close_df.empty:
        return {}

    result = {}
    latest = close_df.iloc[-1]
    prev = close_df.iloc[-2] if len(close_df) >= 2 else close_df.iloc[-1]

    for col in close_df.columns:
        val = latest[col]
        pct_chg = ((val - prev[col]) / prev[col]) * 100 if prev[col] != 0 else 0
        result[col] = {
            "value": round(val, 2),
            "pct_change": round(pct_chg, 2),
        }

    return result
