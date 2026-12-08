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

# 코스피200 지수: 종목처럼 검색되게 목록 맨 앞에 넣는다
INDEX_CODE, INDEX_NAME, INDEX_MARKET = "KPI200", "코스피200", "INDEX"
INDEX_ALIASES = {"코스피200", "KOSPI200", "KOSPI", "코스피", "KS200", "K200", "KPI200", "코스피지수200"}


def is_index(market: str) -> bool:
    """코스피200 지수"""
    return str(market).upper() == INDEX_MARKET


# 미국: 개별 종목은 'US', S&P 500 지수는 'US_INDEX'
US_INDEX_CODE, US_INDEX_NAME = "^SPX", "S&P 500"
US_INDEX_ALIASES = {"S&P500", "SP500", "SPX", "S&P", "에스앤피500", "에스엔피500", "S&P500지수"}
US_TICKER_RE = re.compile(r"^[A-Z][A-Z.\-]{0,5}$")


def is_us(market: str) -> bool:
    return str(market).upper() in ("US", "US_INDEX")


# 코인: Deribit 비트코인·이더리움
CRYPTO_ALIASES = {"BTC": "BTC", "XBT": "BTC", "BITCOIN": "BTC", "비트코인": "BTC", "비트": "BTC",
                  "ETH": "ETH", "ETHEREUM": "ETH", "이더리움": "ETH", "이더": "ETH"}
CRYPTO_NAMES = {"BTC": "비트코인 (BTC)", "ETH": "이더리움 (ETH)"}


def is_crypto(market: str) -> bool:
    return str(market).upper() == "CRYPTO"


def is_any_index(market: str) -> bool:
    return is_index(market) or str(market).upper() == "US_INDEX"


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
    if q in CRYPTO_ALIASES:
        cur = CRYPTO_ALIASES[q]
        crypto = pd.DataFrame([(cur, CRYPTO_NAMES[cur], "CRYPTO")], columns=["Code", "Name", "Market"])
        if US_TICKER_RE.match(q):           # 'BTC' 같은 미국 티커 후보도 뒤에 함께
            crypto = pd.concat([crypto, pd.DataFrame([(q, q, "US")], columns=["Code", "Name", "Market"])],
                               ignore_index=True)
        return crypto
    if q in INDEX_ALIASES or q.replace("지수", "") in INDEX_ALIASES:
        return listing[listing["Code"] == INDEX_CODE]
    if q in US_INDEX_ALIASES or q.replace("지수", "") in US_INDEX_ALIASES:
        return pd.DataFrame([(US_INDEX_CODE, US_INDEX_NAME, "US_INDEX")], columns=["Code", "Name", "Market"])
    codes = listing["Code"].astype(str).str.zfill(6)
    names = listing["Name"].astype(str).map(normalize)
    hit = listing[(codes == q.zfill(6)) | names.str.contains(re.escape(q), regex=True)].copy()
    hit["_exact"] = names.loc[hit.index] == q
    hit["_len"] = hit["Name"].astype(str).str.len()
    hit = hit.sort_values(["_exact", "_len"], ascending=[False, True]).drop(columns=["_exact", "_len"])
    # 영문 티커처럼 생긴 검색어면 미국 종목 후보도 함께 (한국 종목에 정확히 같은 이름이 없으면 맨 앞)
    if US_TICKER_RE.match(q):
        us = pd.DataFrame([(q, q, "US")], columns=["Code", "Name", "Market"])
        exact_kr = (hit["Name"].astype(str).map(normalize) == q).any()
        hit = pd.concat([hit, us] if exact_kr else [us, hit], ignore_index=True)
    return hit


def with_index(df: pd.DataFrame) -> pd.DataFrame:
    """목록 맨 앞에 코스피200 지수 행을 넣는다"""
    head = pd.DataFrame([(INDEX_CODE, INDEX_NAME, INDEX_MARKET)], columns=["Code", "Name", "Market"])
    return pd.concat([head, df[df["Code"] != INDEX_CODE]], ignore_index=True)


def fallback_listing() -> pd.DataFrame:
    return with_index(pd.DataFrame(
        [(c, n, m) for n, (c, m) in FALLBACK_STOCKS.items()], columns=["Code", "Name", "Market"]
    ))


def compute_hist_vol(close: pd.Series, window: int = TRADING_DAYS, periods: int = TRADING_DAYS) -> float:
    """최근 window 거래일의 일별 로그수익률 표준편차 × √(연간 거래일 수). 주식 252일, 코인 365일"""
    close = close.dropna()
    r = np.log(close / close.shift(1)).dropna().iloc[-window:]
    if len(r) < 10:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(periods))


def compute_vol_table(close: pd.Series, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """기간별 역사적 변동성 비교 (같은 종목이라도 기간에 따라 σ가 달라진다는 걸 보여주기)"""
    rows = []
    windows = ([("1개월 (30일)", 30), ("3개월 (90일)", 90), ("6개월 (180일)", 180), ("1년 (365일)", 365)]
               if periods == 365 else
               [("1개월 (20일)", 20), ("3개월 (60일)", 60), ("6개월 (120일)", 120), ("1년 (252일)", 252)])
    for label, w in windows:
        v = compute_hist_vol(close, w, periods)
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
            return with_index(df[["Code", "Name", "Market"]].astype(str)), "KRX 전체 종목 + 코스피200 지수"
    except Exception:
        pass
    return fallback_listing(), "대표 종목 목록 (전체 목록을 못 불러와 일부만 검색됩니다)"


def _yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.KQ" if "KOSDAQ" in str(market).upper() else f"{code}.KS"


def fetch_prices(code: str, market: str, days: int = 400) -> tuple[pd.Series, str]:
    """일별 종가. FinanceDataReader → yfinance 순서로 시도."""
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    errors = []
    if is_us(market):
        fdr_code, yahoo = None, code
    elif is_index(market):
        fdr_code, yahoo = "KS200", "^KS200"
    else:
        fdr_code, yahoo = code, _yahoo_symbol(code, market)
    if fdr_code:
        try:
            import FinanceDataReader as fdr
            df = fdr.DataReader(fdr_code, start)
            if len(df) > 20 and "Close" in df:
                return df["Close"].astype(float), "FinanceDataReader"
            errors.append("FinanceDataReader: 데이터 없음")
        except Exception as e:  # noqa: BLE001
            errors.append(f"FinanceDataReader: {e}")
    try:
        import yfinance as yf
        df = yf.Ticker(yahoo).history(start=start, auto_adjust=False)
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
    return yf.Ticker(code if is_us(market) else _yahoo_symbol(code, market)).dividends


def fetch_us_risk_free() -> tuple[float, str]:
    """미국 3개월 국채 금리(%) — Yahoo Finance ^IRX"""
    import yfinance as yf
    h = yf.Ticker("^IRX").history(period="15d")["Close"].dropna()
    if h.empty:
        raise RuntimeError("^IRX 데이터 없음")
    return float(h.iloc[-1]), f"{pd.Timestamp(h.index[-1]):%Y%m%d}"


def fetch_us_name(code: str) -> str:
    try:
        import yfinance as yf
        info = yf.Ticker(code).info
        return info.get("shortName") or info.get("longName") or code
    except Exception:  # noqa: BLE001
        return code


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
    if is_crypto(market):
        return _load_crypto(out)
    if str(market).upper() == "US" and name == code:
        out["name"] = fetch_us_name(code)

    # 과거 1년 일별 종가: 변동성 추정과 차트에만 사용
    close, src = fetch_prices(code, market)          # 없으면 σ를 못 구하므로 예외 그대로
    out["close"] = close
    out["history_source"] = src
    out["sigma"] = compute_hist_vol(close, TRADING_DAYS)
    out["vol_table"] = compute_vol_table(close)

    # 현재 주가: 네이버 금융 실시간 시세
    try:
        quote = fetch_live_quote(code, market)
        out["price"] = quote["price"]
        out["price_time"] = quote.get("time")
        out["asof"] = quote["time"].date() if quote.get("time") else dt.date.today()
        out["price_source"] = quote["source"]
        out["market_status"] = quote.get("status", "")
    except Exception as e:  # noqa: BLE001
        out["price"] = float(close.iloc[-1])
        out["price_time"] = None
        out["asof"] = pd.Timestamp(close.index[-1]).date()
        out["price_source"] = f"{src} 마지막 종가"
        out["market_status"] = ""
        out["warnings"].append(f"네이버 실시간 시세를 못 받아 마지막 종가를 썼습니다 ({e}).")

    if is_any_index(market):
        out["q"] = None
        out["warnings"].append(f"지수 배당수익률은 자동으로 받지 않습니다. {out['name']} 배당수익률을 직접 입력하세요.")
    else:
        try:
            out["q"] = compute_dividend_yield(fetch_dividends(code, market), out["price"], out["asof"])
            out["q_source"] = "Yahoo Finance 배당 기록"
        except Exception as e:  # noqa: BLE001
            out["q"] = None
            out["warnings"].append(f"배당 정보를 못 가져왔습니다 ({e}). 직접 입력하세요.")

    try:
        if is_us(market):
            out["r"], out["r_date"] = fetch_us_risk_free()
            out["r_source"] = "미국 3개월 국채 (^IRX)"
        else:
            out["r"], out["r_date"] = fetch_risk_free(ecos_key)
            out["r_source"] = "한국은행 ECOS 국고채 3년"
    except Exception as e:  # noqa: BLE001
        out["r"] = None
        out["warnings"].append(f"무위험이자율을 못 가져왔습니다 ({e}). 직접 입력하세요.")
    return out


# ---------------------------------------------------------------
# 실시간 시세
# ---------------------------------------------------------------
NAVER_REALTIME = "https://polling.finance.naver.com/api/realtime/domestic/stock/{code}"
NAVER_REALTIME_INDEX = "https://polling.finance.naver.com/api/realtime/domestic/index/{code}"
NAVER_REALTIME_INDEX_OLD = "https://polling.finance.naver.com/api/realtime?query=SERVICE_INDEX:{code}"


def _num(x) -> float:
    return float(str(x).replace(",", "").strip())


def parse_naver_quote(payload: dict) -> dict:
    """
    네이버 금융 실시간 시세 응답 → {price, status, time, change_pct}
    응답 예: {"datas": [{"closePrice": "71,300", "marketStatus": "OPEN",
                         "localTradedAt": "2026-12-07T11:05:12+09:00", "fluctuationsRatio": "0.85", ...}]}
    """
    datas = payload.get("datas") or []
    if not datas:
        # 예전 형식: {"result": {"areas": [{"datas": [{"nv": 102345, "ms": "OPEN", "cr": 0.85}]}]}} (지수는 ×100)
        try:
            old = payload["result"]["areas"][0]["datas"][0]
            return {"price": float(old["nv"]) / 100.0, "status": str(old.get("ms", "")).upper(), "time": None,
                    "change_pct": float(old["cr"]) if old.get("cr") is not None else None}
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        raise ValueError("네이버 시세 응답에 데이터가 없습니다")
    d = datas[0]
    out = {"price": _num(d["closePrice"]), "status": str(d.get("marketStatus", "")).upper(), "time": None,
           "change_pct": None}
    if d.get("localTradedAt"):
        try:
            out["time"] = dt.datetime.fromisoformat(str(d["localTradedAt"]))
        except ValueError:
            pass
    try:
        out["change_pct"] = _num(d.get("fluctuationsRatio"))
    except (TypeError, ValueError):
        pass
    return out


def fetch_live_quote(code: str, market: str = "") -> dict:
    """
    현재가: 네이버 금융 실시간 시세만 사용한다 (주가는 실시간 변동이 중요하므로 한 출처로 통일).
    반환: {price, status("OPEN"/"CLOSE"), time, change_pct, source}
    실패하면 예외를 그대로 올려서, 화면에서 마지막 값을 유지하도록 한다.
    """
    if is_crypto(market):
        return fetch_crypto_quote(code)
    if is_us(market):
        import yfinance as yf
        fi = yf.Ticker(code).fast_info
        price = float(fi["last_price"])
        try:
            prev = fi["previous_close"]
        except Exception:  # noqa: BLE001
            prev = None
        chg = (price / float(prev) - 1) * 100 if prev else None
        return {"price": price, "status": "", "time": None, "change_pct": chg, "source": "Yahoo Finance (약 15분 지연)"}
    import requests
    urls = ([NAVER_REALTIME_INDEX, NAVER_REALTIME_INDEX_OLD] if is_index(market) else [NAVER_REALTIME])
    errors = []
    for url in urls:
        try:
            resp = requests.get(url.format(code=code), timeout=5, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            q = parse_naver_quote(resp.json())
            q["source"] = "네이버 금융 실시간"
            return q
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
    raise RuntimeError(" / ".join(errors))


# ---------------------------------------------------------------
# 시장 옵션 가격 붙여넣기
# ---------------------------------------------------------------
def parse_market_quotes(text: str) -> pd.DataFrame:
    """
    한 줄에 '행사가격 시장가격' (공백·탭·세미콜론·| 로 구분, 엑셀 두 열 복사 붙여넣기 가능).
    구분자가 쉼표 하나뿐인 줄('92000,4500')도 허용. 숫자의 천 단위 쉼표는 공백·탭 구분일 때 허용.
    반환: K, 시장가격 열 (행사가격 순 정렬, 중복은 마지막 값)
    """
    rows = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[\s;|]+", line) if p]
        if len(parts) == 1:
            parts = [p for p in line.split(",") if p.strip()]
        try:
            nums = [float(p.replace(",", "")) for p in parts[:2]]
        except ValueError:
            continue                      # 머리글 같은 숫자가 아닌 줄은 건너뜀
        if len(nums) == 2 and nums[0] > 0 and nums[1] >= 0:
            rows.append(nums)
    df = pd.DataFrame(rows, columns=["K", "시장가격"])
    return df.drop_duplicates("K", keep="last").sort_values("K").reset_index(drop=True)


# ---------------------------------------------------------------
# KRX Open API: 옵션 일별매매정보 (전 영업일 종가 기준, 무료 인증키 필요)
#   GET https://data-dbg.krx.co.kr/svc/apis/drv/{서비스}?basDd=YYYYMMDD,  헤더 AUTH_KEY
#   응답: {"OutBlock_1": [{"ISU_NM": "코스피200 C 202612 1,000.0", "TDD_CLSPRC": "12.35",
#                          "ACC_TRDVOL": "1,234", "ACC_OPNINT_QTY": "5,678", "IMP_VOLT": "18.52", ...}]}
# ---------------------------------------------------------------
KRX_DRV_URL = "https://data-dbg.krx.co.kr/svc/apis/drv/{svc}"
KRX_OPTION_SERVICES = {
    "INDEX": ["opt_bydd_trd"],                       # 코스피200 옵션 등 (주식옵션 외)
    "KOSPI": ["eqsop_bydd_trd", "opt_bydd_trd"],     # 유가증권 주식옵션
    "KOSDAQ": ["eqkop_bydd_trd", "opt_bydd_trd"],    # 코스닥 주식옵션
}
OPT_NAME_RE = re.compile(r"^(?P<und>.+?)\s+(?P<cp>[CP])\s+(?P<ym>\d{6})\s+(?P<k>[\d,]+(?:\.\d+)?)\s*$")


def second_thursday(year: int, month: int) -> dt.date:
    """국내 월물 옵션의 최종거래일: 그 달의 두 번째 목요일 (휴장일이면 앞당겨지는 경우는 무시)"""
    d = dt.date(year, month, 1)
    first_thu = d + dt.timedelta(days=(3 - d.weekday()) % 7)
    return first_thu + dt.timedelta(days=7)


def _f(x) -> float:
    s = str(x).replace(",", "").strip() if x is not None else ""
    if s in ("", "-", "None", "nan"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_krx_options(payload: dict, underlying_name: str) -> pd.DataFrame:
    """
    KRX 옵션 일별매매정보 → 기초자산 이름이 같은 월물 옵션만 골라 표로 정리.
    종목명 예: '코스피200 C 202612 1,000.0', '삼성전자 P 202612 95,000' (위클리 등 다른 형식은 건너뜀)
    """
    rows = payload.get("OutBlock_1")
    if rows is None:
        raise ValueError(f"KRX 응답 형식이 예상과 다릅니다: {str(payload)[:200]}")
    if rows and "ISU_NM" not in rows[0]:
        raise ValueError(f"KRX 응답에 종목명(ISU_NM)이 없습니다. 받은 열: {list(rows[0].keys())[:15]}")
    target = normalize(underlying_name)
    out = []
    for row in rows:
        mt = OPT_NAME_RE.match(str(row.get("ISU_NM", "")).strip())
        if not mt or normalize(mt["und"]) != target:
            continue
        ym = mt["ym"]
        iv = _f(row.get("IMP_VOLT"))
        out.append({
            "종목명": row["ISU_NM"],
            "권리": "call" if mt["cp"] == "C" else "put",
            "만기월": ym,
            "만기일": second_thursday(int(ym[:4]), int(ym[4:])),
            "K": _f(mt["k"]),
            "종가": _f(row.get("TDD_CLSPRC")),
            "거래량": _f(row.get("ACC_TRDVOL")),
            "미결제": _f(row.get("ACC_OPNINT_QTY")),
            "제공 내재변동성": iv / 100 if iv == iv else iv,
        })
    cols = ["종목명", "권리", "만기월", "만기일", "K", "종가", "거래량", "미결제", "제공 내재변동성"]
    return pd.DataFrame(out, columns=cols).sort_values(["만기월", "권리", "K"]).reset_index(drop=True)


def fetch_krx_options(api_key: str, underlying_name: str, market: str, max_back: int = 10):
    """
    오늘부터 거꾸로 영업일을 찾아가며 옵션 시세를 받는다.
    반환: (표, 기준일 date, 사용한 서비스 이름)
    """
    import requests
    key = (api_key or "").strip()
    if not key:
        raise ValueError("KRX Open API 인증키가 필요합니다")
    services = KRX_OPTION_SERVICES.get("INDEX" if is_index(market) else str(market).upper(), ["opt_bydd_trd"])
    errors, day = [], dt.date.today()
    for _ in range(max_back):
        if day.weekday() < 5:
            for svc in services:
                try:
                    resp = requests.get(KRX_DRV_URL.format(svc=svc), params={"basDd": f"{day:%Y%m%d}"},
                                        headers={"AUTH_KEY": key}, timeout=15)
                    if resp.status_code in (401, 403):
                        raise RuntimeError(f"인증 실패({resp.status_code}): 인증키와 '{svc}' 서비스 이용신청 승인 여부를 확인하세요")
                    resp.raise_for_status()
                    df = parse_krx_options(resp.json(), underlying_name)
                    if not df.empty:
                        return df, day, svc
                except RuntimeError:
                    raise
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{day:%m/%d} {svc}: {e}")
        day -= dt.timedelta(days=1)
    detail = f" (마지막 오류: {errors[-1]})" if errors else ""
    raise RuntimeError(f"최근 {max_back}일 안에 '{underlying_name}' 옵션 시세를 찾지 못했습니다{detail}")


def close_on(close: pd.Series, day: dt.date) -> tuple[float, dt.date]:
    """day 당일(없으면 그 직전 거래일) 종가"""
    s = close.dropna()
    s = s[pd.to_datetime(s.index).date <= day]
    if s.empty:
        raise ValueError(f"{day} 이전 종가가 없습니다")
    return float(s.iloc[-1]), pd.Timestamp(s.index[-1]).date()



# ---------------------------------------------------------------
# 미국 옵션 체인 (Yahoo Finance, 인증키 없음, 약 15분 지연)
# ---------------------------------------------------------------
def fetch_us_expiries(code: str) -> list[str]:
    import yfinance as yf
    exps = list(yf.Ticker(code).options)
    if not exps:
        raise RuntimeError(f"{code}: 상장된 옵션이 없거나 Yahoo Finance에서 받지 못했습니다")
    return exps


def normalize_us_chain(calls: pd.DataFrame, puts: pd.DataFrame, expiry: str) -> pd.DataFrame:
    """
    yfinance option_chain 결과 → KRX 표와 같은 열 구조.
    가격은 매수·매도 호가가 모두 있으면 중간값(mid), 없으면 마지막 체결가를 쓴다.
    """
    exp_date = dt.date.fromisoformat(expiry)
    frames = []
    for right, df in (("call", calls), ("put", puts)):
        if df is None or df.empty:
            continue
        bid = pd.to_numeric(df.get("bid"), errors="coerce")
        ask = pd.to_numeric(df.get("ask"), errors="coerce")
        last = pd.to_numeric(df.get("lastPrice"), errors="coerce")
        has_q = (bid > 0) & (ask > 0) & (ask >= bid)
        price = np.where(has_q, (bid + ask) / 2, last)
        frames.append(pd.DataFrame({
            "종목명": df.get("contractSymbol", pd.Series([""] * len(df))).astype(str).values,
            "권리": right,
            "만기월": expiry,
            "만기일": exp_date,
            "K": pd.to_numeric(df["strike"], errors="coerce").values,
            "종가": np.where(price > 0, price, np.nan),
            "가격 기준": np.where(has_q, "중간호가", "마지막 체결가"),
            "매수호가": bid.values, "매도호가": ask.values,
            "거래량": pd.to_numeric(df.get("volume"), errors="coerce").fillna(0).values,
            "미결제": pd.to_numeric(df.get("openInterest"), errors="coerce").fillna(0).values,
            "제공 내재변동성": pd.to_numeric(df.get("impliedVolatility"), errors="coerce").values,
        }))
    if not frames:
        return pd.DataFrame(columns=["종목명", "권리", "만기월", "만기일", "K", "종가", "거래량", "미결제", "제공 내재변동성"])
    return pd.concat(frames, ignore_index=True).sort_values(["권리", "K"]).reset_index(drop=True)


def fetch_us_chain(code: str, expiry: str) -> pd.DataFrame:
    import yfinance as yf
    ch = yf.Ticker(code).option_chain(expiry)
    return normalize_us_chain(ch.calls, ch.puts, expiry)



# ---------------------------------------------------------------
# 코인 옵션: Deribit 공개 API (인증키 없음, 실시간)
#   코인 프리미엄은 현물 지수로 USD 환산하며, 만기 선도가격은 IV 계산에 사용한다.
# ---------------------------------------------------------------
DERIBIT_URL = "https://www.deribit.com/api/v2/public/{method}"
DERIBIT_NAME_RE = re.compile(r"^(?P<cur>[A-Z]+)-(?P<d>\d{1,2})(?P<mon>[A-Z]{3})(?P<y>\d{2})-(?P<k>\d+(?:[.d]\d+)?)-(?P<cp>[CP])$")
_MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _deribit(method: str, **params):
    import requests
    resp = requests.get(DERIBIT_URL.format(method=method), params=params, timeout=15)
    if resp.status_code == 403:
        raise RuntimeError("Deribit이 이 서버의 요청을 거절했습니다 (HTTP 403).")
    resp.raise_for_status()
    j = resp.json()
    if "error" in j:
        raise RuntimeError(f"Deribit 오류: {j['error']}")
    return j["result"]


def parse_deribit_name(name: str):
    """'BTC-27DEC26-100000-C' → (통화, 만기시각 UTC 08:00, 행사가격, 'call'/'put'). 형식이 다르면 None"""
    mt = DERIBIT_NAME_RE.match(str(name))
    if not mt or mt["mon"] not in _MONTHS:
        return None
    try:
        expiry = dt.datetime(2000 + int(mt["y"]), _MONTHS[mt["mon"]], int(mt["d"]), 8, 0, tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    strike = float(mt["k"].replace("d", "."))
    if not math.isfinite(strike) or strike <= 0:
        return None          # 소수 행사가격은 'd'로 표기 (예: 0d5)
    return mt["cur"], expiry, strike, ("call" if mt["cp"] == "C" else "put")


def parse_deribit_options(rows: list, index_price: float, now: dt.datetime | None = None) -> pd.DataFrame:
    """get_book_summary_by_currency(kind=option) 결과 → 공통 옵션 표 (가격은 달러로 환산)"""
    now = now or dt.datetime.now(dt.timezone.utc)
    if not math.isfinite(index_price) or index_price <= 0:
        raise ValueError("Deribit 지수가격이 유효하지 않습니다.")
    out = []
    for r in rows:
        p = parse_deribit_name(r.get("instrument_name", ""))
        if not p:
            continue
        cur, expiry, k, right = p
        if expiry <= now:
            continue
        F = _f(r.get("underlying_price"))
        bid, ask, mark = _f(r.get("bid_price")), _f(r.get("ask_price")), _f(r.get("mark_price"))
        has_q = bid > 0 and ask > 0 and ask >= bid
        coin_px = (bid + ask) / 2 if has_q else mark
        iv = _f(r.get("mark_iv"))
        out.append({
            "종목명": r["instrument_name"], "권리": right,
            "만기월": f"{expiry:%Y-%m-%d}", "만기일": expiry.date(), "만기시각": expiry,
            "K": k, "기초자산(선물)": F,
            "종가": coin_px * index_price, "마크가격 (USD)": mark * index_price,
            "가격 기준": "중간호가" if has_q else "마크가격",
            "코인 단위 가격": coin_px,
            "매수호가": bid * index_price,
            "매도호가": ask * index_price,
            "거래량": _f(r.get("volume")) if r.get("volume") is not None else 0.0,
            "미결제": _f(r.get("open_interest")),
            "제공 내재변동성": iv / 100 if iv == iv else iv,
        })
    cols = ["종목명", "권리", "만기월", "만기일", "만기시각", "K", "기초자산(선물)", "종가", "가격 기준", "코인 단위 가격",
            "매수호가", "매도호가", "거래량", "미결제", "제공 내재변동성", "마크가격 (USD)"]
    return pd.DataFrame(out, columns=cols).sort_values(["만기시각", "권리", "K"]).reset_index(drop=True)


def fetch_deribit_chain(cur: str) -> tuple[pd.DataFrame, float, dt.datetime]:
    rows = _deribit("get_book_summary_by_currency", currency=cur, kind="option")
    index_price = fetch_crypto_index(cur)
    asof = dt.datetime.now(dt.timezone.utc)
    return parse_deribit_options(rows, index_price, asof), index_price, asof


def fetch_crypto_index(cur: str) -> float:
    price = float(_deribit("get_index_price", index_name=f"{cur.lower()}_usd")["index_price"])
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Deribit 지수가격이 유효하지 않습니다.")
    return price


def fetch_coinbase_spot(cur: str) -> tuple[float, dt.datetime]:
    """Coinbase Exchange의 USD 현물 마지막 체결가와 시각."""
    import requests

    if cur not in CRYPTO_NAMES:
        raise ValueError("지원하는 코인은 BTC와 ETH입니다.")
    response = requests.get(f"https://api.exchange.coinbase.com/products/{cur}-USD/ticker", timeout=8)
    response.raise_for_status()
    ticker = response.json()
    price = float(ticker["price"])
    when = dt.datetime.fromisoformat(ticker["time"].replace("Z", "+00:00"))
    if not math.isfinite(price) or price <= 0 or when.tzinfo is None:
        raise ValueError("Coinbase 현물 시세 응답이 유효하지 않습니다.")
    return price, when.astimezone(dt.timezone(dt.timedelta(hours=9)))


def fetch_crypto_quote(cur: str) -> dict:
    quote = {"status": "", "change_pct": None}
    try:
        price = fetch_crypto_index(cur)
    except Exception as error:
        price, when = fetch_coinbase_spot(cur)
        return dict(quote, price=price, time=when, source="Coinbase 현물 체결가",
                    warning=f"Deribit 지수 조회 실패. Coinbase 현물 체결가를 사용합니다. ({error})")
    return dict(quote, price=price, time=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))),
                source="Deribit 지수", warning=None)


def fetch_crypto_history(cur: str, days: int = 400) -> tuple[pd.Series, str]:
    """일별 종가: Deribit 무기한 선물 일봉 → 실패하면 Yahoo Finance"""
    errors = []
    try:
        end = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        start = end - days * 86_400_000
        res = _deribit("get_tradingview_chart_data", instrument_name=f"{cur}-PERPETUAL",
                       start_timestamp=start, end_timestamp=end, resolution="1D")
        s = pd.Series(res["close"], index=pd.to_datetime(res["ticks"], unit="ms")).astype(float)
        if len(s) > 30:
            return s, f"Deribit {cur}-PERPETUAL 일봉"
        errors.append("Deribit: 데이터 부족")
    except Exception as e:  # noqa: BLE001
        errors.append(f"Deribit: {e}")
    try:
        import yfinance as yf
        h = yf.Ticker(f"{cur}-USD").history(period=f"{days}d")["Close"].dropna()
        h.index = h.index.tz_localize(None) if h.index.tz is not None else h.index
        if len(h) > 30:
            return h.astype(float), "Yahoo Finance"
        errors.append("yfinance: 데이터 부족")
    except Exception as e:  # noqa: BLE001
        errors.append(f"yfinance: {e}")
    raise RuntimeError(" / ".join(errors))


def _load_crypto(out: dict) -> dict:
    cur = out["code"]
    close, src = fetch_crypto_history(cur)
    out["close"], out["history_source"] = close, src
    out["sigma"] = compute_hist_vol(close, 365, 365)
    out["vol_table"] = compute_vol_table(close, 365)
    try:
        quote = fetch_crypto_quote(cur)
        out["price"], out["price_source"], out["price_time"] = quote["price"], quote["source"], quote["time"]
        if quote.get("warning"):
            out["warnings"].append(quote["warning"])
        out["asof"] = quote["time"].date()
    except Exception:
        out["price"] = float(close.iloc[-1])
        out["price_source"] = f"{src} 마지막 일봉"
        out["price_time"] = None
        out["asof"] = close.index[-1].date()
        out["warnings"].append("Deribit 지수와 Coinbase 현물 시세를 받지 못해 마지막 일봉 값으로 계산합니다.")
    out["market_status"] = "24시간"
    out["q"], out["q_source"] = 0.0, "코인은 배당 없음"
    out["r"], out["r_date"] = 0.0, f"{dt.date.today():%Y%m%d}"
    out["r_source"] = "기본 시나리오 가정 · 옵션 체인 적용 시 선도-지수 괴리 반영"
    return out
