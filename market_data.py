"""
한국 종목 시장 데이터 불러오기
- 종목 찾기: 종목명 또는 6자리 코드 → (코드, 이름, 시장)
- 현재 주가 / 역사적 변동성: FinanceDataReader (실패 시 yfinance)
- 배당수익률: 최근 1년 주당배당금 합계 ÷ 현재가 (yfinance 배당 기록)
- 무위험이자율: 한국은행 ECOS 국고채 3년 (API 키가 없으면 'sample' 키로 시도)

네트워크가 필요한 함수(fetch_*)와 계산만 하는 함수(compute_*)를 나눠 두었다.
계산 함수는 test_market_data.py 에서 가짜 데이터로 검증한다.
"""

from __future__ import annotations

import datetime as dt
import math
import re

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# 종목 목록을 못 받아올 때 쓰는 대표 종목 (코드, 시장)
FALLBACK_STOCKS = {
    "삼성전자": ("005930", "KOSPI"), "SK하이닉스": ("000660", "KOSPI"),
    "LG에너지솔루션": ("373220", "KOSPI"), "삼성바이오로직스": ("207940", "KOSPI"),
    "현대차": ("005380", "KOSPI"), "기아": ("000270", "KOSPI"), "셀트리온": ("068270", "KOSPI"),
    "NAVER": ("035420", "KOSPI"), "카카오": ("035720", "KOSPI"), "KB금융": ("105560", "KOSPI"),
    "신한지주": ("055550", "KOSPI"), "하나금융지주": ("086790", "KOSPI"), "POSCO홀딩스": ("005490", "KOSPI"),
    "LG화학": ("051910", "KOSPI"), "삼성SDI": ("006400", "KOSPI"), "현대모비스": ("012330", "KOSPI"),
    "삼성물산": ("028260", "KOSPI"), "LG전자": ("066570", "KOSPI"), "SK이노베이션": ("096770", "KOSPI"),
    "한국전력": ("015760", "KOSPI"), "삼성생명": ("032830", "KOSPI"), "삼성화재": ("000810", "KOSPI"),
    "KT&G": ("033780", "KOSPI"), "고려아연": ("010130", "KOSPI"), "HD현대중공업": ("329180", "KOSPI"),
    "한화에어로스페이스": ("012450", "KOSPI"), "크래프톤": ("259960", "KOSPI"), "SK텔레콤": ("017670", "KOSPI"),
    "KT": ("030200", "KOSPI"), "삼성전기": ("009150", "KOSPI"), "두산에너빌리티": ("034020", "KOSPI"),
    "LS ELECTRIC": ("010120", "KOSPI"), "기업은행": ("024110", "KOSPI"), "S-Oil": ("010950", "KOSPI"),
    "대한항공": ("003490", "KOSPI"), "아모레퍼시픽": ("090430", "KOSPI"),
    "에코프로비엠": ("247540", "KOSDAQ"), "알테오젠": ("196170", "KOSDAQ"), "HLB": ("028300", "KOSDAQ"),
}

# ECOS: 시장금리(일별) 통계표 / 국고채(3년) 항목
ECOS_TABLE, ECOS_ITEM = "817Y002", "010200000"


# ---------------------------------------------------------------
# 계산 (네트워크 없이 검증 가능)
# ---------------------------------------------------------------
def normalize(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def find_in_listing(query: str, listing: pd.DataFrame) -> pd.DataFrame:
    """종목 목록(Code, Name, Market 열)에서 코드 일치 또는 이름 포함 검색. 정확히 일치하는 이름을 맨 앞에."""
    q = normalize(query)
    if not q:
        return listing.iloc[0:0]
    codes = listing["Code"].astype(str).str.zfill(6)
    names = listing["Name"].astype(str).map(normalize)
    hit = listing[(codes == q.zfill(6)) | names.str.contains(re.escape(q), regex=True)].copy()
    hit["_exact"] = names.loc[hit.index] == q
    hit["_len"] = hit["Name"].astype(str).str.len()
    return hit.sort_values(["_exact", "_len"], ascending=[False, True]).drop(columns=["_exact", "_len"])


def fallback_listing() -> pd.DataFrame:
    return pd.DataFrame(
        [(c, n, m) for n, (c, m) in FALLBACK_STOCKS.items()], columns=["Code", "Name", "Market"]
    )


def compute_hist_vol(close: pd.Series, window: int = TRADING_DAYS) -> float:
    """최근 window 거래일의 일별 로그수익률 표준편차 × √252 (연율화)"""
    close = close.dropna()
    r = np.log(close / close.shift(1)).dropna().iloc[-window:]
    if len(r) < 10:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))


def compute_vol_table(close: pd.Series) -> pd.DataFrame:
    """기간별 역사적 변동성 비교 (같은 종목이라도 기간에 따라 σ가 달라진다는 걸 보여주기)"""
    rows = []
    for label, w in [("1개월 (20일)", 20), ("3개월 (60일)", 60), ("6개월 (120일)", 120), ("1년 (252일)", 252)]:
        v = compute_hist_vol(close, w)
        if not math.isnan(v):
            rows.append({"추정 기간": label, "연 변동성 σ": f"{v * 100:.1f}%"})
    return pd.DataFrame(rows)


def compute_dividend_yield(dividends: pd.Series, price: float, asof: dt.date) -> float:
    """최근 1년(asof 기준 365일) 동안 지급된 주당배당금 합계 ÷ 현재가"""
    if dividends is None or len(dividends) == 0 or not price:
        return 0.0
    idx = pd.to_datetime(dividends.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(dividends.values, index=idx)
    start = pd.Timestamp(asof) - pd.Timedelta(days=365)
    return float(s[s.index > start].sum() / price)


def parse_ecos(payload: dict) -> tuple[float, str]:
    """ECOS StatisticSearch 응답 → (가장 최근 금리 %, 날짜 YYYYMMDD)"""
    if "StatisticSearch" not in payload:
        msg = payload.get("RESULT", {}).get("MESSAGE", "알 수 없는 응답")
        raise ValueError(f"ECOS 오류: {msg}")
    rows = payload["StatisticSearch"]["row"]
    rows = sorted((r for r in rows if r.get("DATA_VALUE") not in (None, "")), key=lambda r: r["TIME"])
    if not rows:
        raise ValueError("ECOS 응답에 금리 값이 없습니다")
    last = rows[-1]
    return float(last["DATA_VALUE"]), last["TIME"]


def round_strike(price: float) -> float:
    """현재가 근처의 깔끔한 행사가격 (등가격 옵션 기본값)"""
    if price <= 0:
        return price
    step = 10 ** max(math.floor(math.log10(price)) - 1, 0)
    return float(round(price / step) * step)


# ---------------------------------------------------------------
# 네트워크
# ---------------------------------------------------------------
def fetch_listing() -> tuple[pd.DataFrame, str]:
    """KRX 전체 종목 목록. 실패하면 대표 종목 목록으로 대체."""
    try:
        import FinanceDataReader as fdr
        df = fdr.StockListing("KRX")
        df = df.rename(columns={"Symbol": "Code"})
        if {"Code", "Name"} <= set(df.columns) and len(df) > 100:
            if "Market" not in df.columns:
                df["Market"] = "KOSPI"
            return df[["Code", "Name", "Market"]].astype(str), "KRX 전체 종목"
    except Exception:
        pass
    return fallback_listing(), "대표 종목 목록 (전체 목록을 못 불러와 일부만 검색됩니다)"


def _yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.KQ" if "KOSDAQ" in str(market).upper() else f"{code}.KS"


def fetch_prices(code: str, market: str, days: int = 400) -> tuple[pd.Series, str]:
    """일별 종가. FinanceDataReader → yfinance 순서로 시도."""
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    errors = []
    try:
        import FinanceDataReader as fdr
        df = fdr.DataReader(code, start)
        if len(df) > 20 and "Close" in df:
            return df["Close"].astype(float), "FinanceDataReader"
        errors.append("FinanceDataReader: 데이터 없음")
    except Exception as e:  # noqa: BLE001
        errors.append(f"FinanceDataReader: {e}")
    try:
        import yfinance as yf
        df = yf.Ticker(_yahoo_symbol(code, market)).history(start=start, auto_adjust=False)
        if len(df) > 20:
            s = df["Close"].astype(float)
            s.index = s.index.tz_localize(None) if s.index.tz is not None else s.index
            return s, "Yahoo Finance"
        errors.append("yfinance: 데이터 없음")
    except Exception as e:  # noqa: BLE001
        errors.append(f"yfinance: {e}")
    raise RuntimeError(" / ".join(errors))


def fetch_dividends(code: str, market: str) -> pd.Series:
    import yfinance as yf
    return yf.Ticker(_yahoo_symbol(code, market)).dividends


def fetch_risk_free(api_key: str | None = None) -> tuple[float, str]:
    """한국은행 ECOS 국고채 3년 금리 (%). 키가 없으면 ECOS 공개 'sample' 키로 시도."""
    import requests
    key = (api_key or "").strip() or "sample"
    end = dt.date.today()
    start = end - dt.timedelta(days=14)
    url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/10/"
           f"{ECOS_TABLE}/D/{start:%Y%m%d}/{end:%Y%m%d}/{ECOS_ITEM}")
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return parse_ecos(resp.json())


def load_stock(code: str, name: str, market: str, ecos_key: str | None = None) -> dict:
    """화면에 채울 값을 한 번에 모은다. 항목별로 실패해도 나머지는 채운다."""
    out = {"code": code, "name": name, "market": market, "warnings": []}

    close, src = fetch_prices(code, market)          # 주가가 없으면 진행 불가 → 예외 그대로
    out["close"] = close
    out["price"] = float(close.iloc[-1])
    out["asof"] = pd.Timestamp(close.index[-1]).date()
    out["price_source"] = src
    out["sigma"] = compute_hist_vol(close, TRADING_DAYS)
    out["vol_table"] = compute_vol_table(close)

    try:
        out["q"] = compute_dividend_yield(fetch_dividends(code, market), out["price"], out["asof"])
        out["q_source"] = "Yahoo Finance 배당 기록"
    except Exception as e:  # noqa: BLE001
        out["q"] = None
        out["warnings"].append(f"배당 정보를 못 가져왔습니다 ({e}). 직접 입력하세요.")

    try:
        out["r"], out["r_date"] = fetch_risk_free(ecos_key)
        out["r_source"] = "한국은행 ECOS 국고채 3년"
    except Exception as e:  # noqa: BLE001
        out["r"] = None
        out["warnings"].append(f"무위험이자율을 못 가져왔습니다 ({e}). 직접 입력하세요.")
    return out
