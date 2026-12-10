"""
시장 데이터 계산 검증 (인터넷 없이 가짜 데이터로)
실행: python -m pytest test_market_data.py -v
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from market_data import (
    compute_hist_vol, compute_vol_table, compute_dividend_yield, parse_ecos,
    find_in_listing, fallback_listing, round_strike,
)


def gbm_close(sigma, n=600, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, sigma / math.sqrt(252), n)
    idx = pd.bdate_range("2024-01-01", periods=n + 1)
    return pd.Series(70000 * np.exp(np.concatenate([[0], np.cumsum(r)])), index=idx)


def test_hist_vol_recovers_true_sigma():
    # 변동성 30%로 만든 가짜 주가 → 추정치가 30% 근처여야 한다
    assert compute_hist_vol(gbm_close(0.30, n=5000), window=5000) == pytest.approx(0.30, abs=0.01)


def test_hist_vol_uses_only_window():
    calm, wild = gbm_close(0.10, 300, 1), gbm_close(0.60, 60, 2)
    wild.index = pd.bdate_range(calm.index[-1] + pd.Timedelta(days=1), periods=len(wild))
    close = pd.concat([calm, wild * calm.iloc[-1] / wild.iloc[0]])
    assert compute_hist_vol(close, 40) > 0.4 > compute_hist_vol(close.iloc[:300], 252)


def test_vol_table_rows():
    t = compute_vol_table(gbm_close(0.25))
    assert list(t["추정 기간"]) == ["1개월 (20일)", "3개월 (60일)", "6개월 (120일)", "1년 (252일)"]


def test_dividend_yield_last_year_only():
    idx = pd.to_datetime(["2025-04-15", "2025-08-15", "2025-11-15", "2026-04-15", "2026-08-15"]).tz_localize("Asia/Seoul")
    div = pd.Series([361, 361, 361, 365, 365], index=idx)
    # 2026-12-01 기준 최근 1년(2025-12-01 이후): 2026-04-15, 2026-08-15 두 번만 포함
    q = compute_dividend_yield(div, 73000, dt.date(2026, 12, 1))
    assert q == pytest.approx((365 + 365) / 73000)


def test_dividend_yield_empty():
    assert compute_dividend_yield(pd.Series(dtype=float), 50000, dt.date(2026, 12, 1)) == 0.0


def test_parse_ecos_picks_latest():
    payload = {"StatisticSearch": {"list_total_count": 3, "row": [
        {"TIME": "20261127", "DATA_VALUE": "2.91"},
        {"TIME": "20261201", "DATA_VALUE": "2.87"},
        {"TIME": "20261128", "DATA_VALUE": "2.95"},
    ]}}
    assert parse_ecos(payload) == (2.87, "20261201")


def test_parse_ecos_error_message():
    with pytest.raises(ValueError, match="인증키"):
        parse_ecos({"RESULT": {"CODE": "INFO-100", "MESSAGE": "인증키가 유효하지 않습니다."}})


@pytest.mark.parametrize("query,code", [("삼성전자", "005930"), ("005930", "005930"), ("5930", "005930"),
                                        ("ls electric", "010120"), ("하이닉스", "000660")])
def test_find_stock(query, code):
    hit = find_in_listing(query, fallback_listing())
    assert hit.iloc[0]["Code"] == code


def test_exact_name_first():
    listing = pd.DataFrame({"Code": ["005935", "005930"], "Name": ["삼성전자우", "삼성전자"], "Market": ["KOSPI"] * 2})
    assert find_in_listing("삼성전자", listing).iloc[0]["Code"] == "005930"


@pytest.mark.parametrize("p,k", [(71300, 71000), (184500, 180000), (9870, 9900), (42.3, 42)])
def test_round_strike(p, k):
    assert round_strike(p) == k


from market_data import parse_naver_quote  # noqa: E402


def test_parse_naver_quote():
    q = parse_naver_quote({"datas": [{"closePrice": "1,863,000", "marketStatus": "OPEN",
                                      "localTradedAt": "2026-12-07T11:05:12+09:00", "fluctuationsRatio": "-1.25"}]})
    assert q["price"] == 1_863_000
    assert q["status"] == "OPEN"
    assert q["time"].hour == 11 and q["change_pct"] == -1.25


def test_parse_naver_quote_empty():
    with pytest.raises(ValueError):
        parse_naver_quote({"datas": []})


import market_data as md  # noqa: E402


def _fake_history():
    idx = pd.bdate_range(end="2026-12-04", periods=260)
    return pd.Series(np.linspace(70000, 75000, 260), index=idx)


def test_load_stock_uses_naver_for_price(monkeypatch):
    monkeypatch.setattr(md, "fetch_prices", lambda c, m: (_fake_history(), "FinanceDataReader"))
    monkeypatch.setattr(md, "fetch_dividends", lambda c, m: pd.Series(dtype=float))
    monkeypatch.setattr(md, "fetch_risk_free", lambda k=None: (2.9, "20261204"))
    monkeypatch.setattr(md, "fetch_live_quote", lambda c, m="": {
        "price": 76100.0, "status": "OPEN", "time": dt.datetime(2026, 12, 7, 11, 20), "change_pct": 0.5,
        "source": "네이버 금융 실시간"})
    out = md.load_stock("005930", "삼성전자", "KOSPI")
    assert out["price"] == 76100.0                     # 일별 종가(75000)가 아니라 네이버 현재가
    assert out["price_source"] == "네이버 금융 실시간"
    assert out["history_source"] == "FinanceDataReader"
    assert not out["warnings"]


def test_load_stock_falls_back_to_last_close(monkeypatch):
    monkeypatch.setattr(md, "fetch_prices", lambda c, m: (_fake_history(), "FinanceDataReader"))
    monkeypatch.setattr(md, "fetch_dividends", lambda c, m: pd.Series(dtype=float))
    monkeypatch.setattr(md, "fetch_risk_free", lambda k=None: (2.9, "20261204"))

    def fail(c, m=""):
        raise RuntimeError("HTTP 403")
    monkeypatch.setattr(md, "fetch_live_quote", fail)
    out = md.load_stock("005930", "삼성전자", "KOSPI")
    assert out["price"] == pytest.approx(75000.0)
    assert "마지막 종가" in out["price_source"] and any("실시간 현재가" in w for w in out["warnings"])
    assert any("403" in d for d in out["diag"])          # 실제 오류 문구는 진단 목록에 남는다


from market_data import parse_market_quotes  # noqa: E402


def test_parse_market_quotes_formats():
    text = """행사가격\t콜가격
90,000\t6,350
92000 4800
94000;3500
96000,2400
# 메모
abc def
"""
    df = parse_market_quotes(text)
    assert df["K"].tolist() == [90000, 92000, 94000, 96000]
    assert df["시장가격"].tolist() == [6350, 4800, 3500, 2400]


def test_parse_market_quotes_empty():
    assert parse_market_quotes("").empty


# KRX 옵션 / 코스피200 ---------------------------------------------------
from market_data import (second_thursday, parse_krx_options, close_on, find_in_listing as _find,  # noqa: E402
                         fallback_listing as _fb)

KRX_SAMPLE = {"OutBlock_1": [
    {"BAS_DD": "20261204", "PROD_NM": "코스피200 옵션", "ISU_NM": "코스피200 C 202612 1,000.0",
     "TDD_CLSPRC": "21.35", "ACC_TRDVOL": "15,234", "ACC_OPNINT_QTY": "40,120", "IMP_VOLT": "18.52"},
    {"ISU_NM": "코스피200 P 202612 1,000.0", "TDD_CLSPRC": "8.10", "ACC_TRDVOL": "9,876",
     "ACC_OPNINT_QTY": "30,001", "IMP_VOLT": "19.40"},
    {"ISU_NM": "코스피200 C 202612 1,050.0", "TDD_CLSPRC": "-", "ACC_TRDVOL": "0", "ACC_OPNINT_QTY": "12",
     "IMP_VOLT": "-"},
    {"ISU_NM": "코스피200 C 202701 1,000.0", "TDD_CLSPRC": "35.00", "ACC_TRDVOL": "120", "ACC_OPNINT_QTY": "800",
     "IMP_VOLT": "20.10"},
    {"ISU_NM": "미니코스피200 C 202612 1,000.0", "TDD_CLSPRC": "21.30", "ACC_TRDVOL": "500"},
    {"ISU_NM": "코스피200 위클리(목) C 2612W2 1,000.0", "TDD_CLSPRC": "5.0"},
    {"ISU_NM": "삼성전자 C 202612 95,000", "TDD_CLSPRC": "2,350", "ACC_TRDVOL": "31", "IMP_VOLT": "33.10"},
]}


def test_second_thursday():
    assert second_thursday(2026, 12) == dt.date(2026, 12, 10)
    assert second_thursday(2027, 1) == dt.date(2027, 1, 14)
    assert second_thursday(2026, 10) == dt.date(2026, 10, 8)   # 1일이 목요일인 달


def test_parse_krx_options_kospi200():
    df = parse_krx_options(KRX_SAMPLE, "코스피200")
    assert len(df) == 4                                  # 미니·위클리·삼성전자 제외
    c = df[(df["권리"] == "call") & (df["만기월"] == "202612")]
    assert c["K"].tolist() == [1000.0, 1050.0]
    assert c["종가"].iloc[0] == 21.35 and np.isnan(c["종가"].iloc[1])
    assert c["제공 내재변동성"].iloc[0] == pytest.approx(0.1852)
    assert c["만기일"].iloc[0] == dt.date(2026, 12, 10)


def test_parse_krx_options_stock():
    df = parse_krx_options(KRX_SAMPLE, "삼성전자")
    assert df["K"].tolist() == [95000.0] and df["종가"].iloc[0] == 2350


def test_parse_krx_options_bad_format():
    with pytest.raises(ValueError):
        parse_krx_options({"respCode": "401", "respMsg": "Unauthorized"}, "코스피200")


def test_close_on_uses_previous_trading_day():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"]))
    assert close_on(s, dt.date(2026, 12, 6)) == (3.0, dt.date(2026, 12, 4))   # 일요일 → 금요일 종가
    assert close_on(s, dt.date(2026, 12, 3)) == (2.0, dt.date(2026, 12, 3))


@pytest.mark.parametrize("q", ["코스피200", "kospi200", "KOSPI 200", "코스피 200 지수"])
def test_index_is_searchable(q):
    hit = _find(q, _fb())
    assert hit.iloc[0]["Code"] == "KPI200" and hit.iloc[0]["Market"] == "INDEX"


def test_parse_naver_index_old_format():
    q = parse_naver_quote({"result": {"areas": [{"datas": [{"nv": 103725, "ms": "OPEN", "cr": 0.42}]}]}})
    assert q["price"] == pytest.approx(1037.25) and q["status"] == "OPEN"



# 미국 ---------------------------------------------------------------
from market_data import normalize_us_chain  # noqa: E402


@pytest.mark.parametrize("q,code,market", [("AAPL", "AAPL", "US"), ("aapl", "AAPL", "US"), ("BRK.B", "BRK.B", "US"),
                                           ("S&P 500", "^SPX", "US_INDEX"), ("spx", "^SPX", "US_INDEX")])
def test_us_search(q, code, market):
    hit = find_in_listing(q, fallback_listing())
    assert (hit.iloc[0]["Code"], hit.iloc[0]["Market"]) == (code, market)


def test_korean_exact_name_beats_us_ticker():
    hit = find_in_listing("naver", fallback_listing())
    assert hit.iloc[0]["Code"] == "035420"                 # 한국 NAVER 가 먼저
    assert (hit["Market"] == "US").any()                   # 미국 후보도 함께 보여줌


def test_korean_name_query_has_no_us_row():
    assert not (find_in_listing("삼성전자", fallback_listing())["Market"] == "US").any()


def test_normalize_us_chain_uses_mid_and_last():
    calls = pd.DataFrame({"contractSymbol": ["AAPL261218C00200000", "AAPL261218C00250000"],
                          "strike": [200.0, 250.0], "lastPrice": [25.0, 3.1], "bid": [24.5, 0.0], "ask": [25.5, 0.0],
                          "volume": [1200, np.nan], "openInterest": [5000, 10], "impliedVolatility": [0.28, 0.31]})
    puts = pd.DataFrame({"contractSymbol": ["AAPL261218P00200000"], "strike": [200.0], "lastPrice": [4.0],
                         "bid": [3.9], "ask": [4.1], "volume": [300], "openInterest": [900], "impliedVolatility": [0.30]})
    df = normalize_us_chain(calls, puts, "2026-12-18")
    c = df[df["권리"] == "call"]
    assert c["종가"].tolist() == [25.0, 3.1]                # 호가 있으면 중간값, 없으면 마지막 체결가
    assert c["가격 기준"].tolist() == ["중간호가", "마지막 체결가"]
    assert c["거래량"].tolist() == [1200, 0]
    assert df["만기일"].iloc[0] == dt.date(2026, 12, 18)
    assert df[df["권리"] == "put"]["제공 내재변동성"].iloc[0] == 0.30


# 코인 (Deribit) ---------------------------------------------------------
from market_data import parse_deribit_name, parse_deribit_options, compute_hist_vol as _hv  # noqa: E402


@pytest.mark.parametrize("q,code", [("BTC", "BTC"), ("비트코인", "BTC"), ("bitcoin", "BTC"), ("eth", "ETH"), ("이더리움", "ETH")])
def test_crypto_search(q, code):
    hit = find_in_listing(q, fallback_listing())
    assert (hit.iloc[0]["Code"], hit.iloc[0]["Market"]) == (code, "CRYPTO")


def test_btc_also_offers_us_ticker():
    hit = find_in_listing("BTC", fallback_listing())
    assert hit["Market"].tolist() == ["CRYPTO", "US"]


def test_parse_deribit_name():
    cur, exp, k, right = parse_deribit_name("BTC-27DEC26-100000-C")
    assert (cur, k, right) == ("BTC", 100000.0, "call")
    assert exp == dt.datetime(2026, 12, 27, 8, 0, tzinfo=dt.timezone.utc)
    assert parse_deribit_name("ETH-5JAN27-3250-P")[1].day == 5
    assert parse_deribit_name("BTC-PERPETUAL") is None


def test_parse_deribit_options_converts_to_usd():
    now = dt.datetime(2026, 12, 8, 1, 0, tzinfo=dt.timezone.utc)
    rows = [
        {"instrument_name": "BTC-27DEC26-100000-C", "underlying_price": 101000.0, "bid_price": 0.030, "ask_price": 0.032,
         "mark_price": 0.0312, "mark_iv": 48.5, "volume": 120.5, "open_interest": 900.0},
        {"instrument_name": "BTC-27DEC26-100000-P", "underlying_price": 101000.0, "bid_price": None, "ask_price": 0.025,
         "mark_price": 0.0215, "mark_iv": 49.1, "volume": 0, "open_interest": 300.0},
        {"instrument_name": "BTC-7DEC26-90000-C", "underlying_price": 100500.0, "mark_price": 0.1},   # 이미 만기
        {"instrument_name": "BTC-PERPETUAL", "mark_price": 100000},
    ]
    df = parse_deribit_options(rows, now=now)
    assert len(df) == 2
    c = df[df["권리"] == "call"].iloc[0]
    assert c["종가"] == pytest.approx(0.031 * 101000)          # 중간호가 × 선물가격
    assert c["가격 기준"] == "중간호가" and c["제공 내재변동성"] == pytest.approx(0.485)
    p = df[df["권리"] == "put"].iloc[0]
    assert p["종가"] == pytest.approx(0.0215 * 101000) and p["가격 기준"] == "마크가격"


def test_crypto_vol_uses_365_days():
    s = gbm_close(0.6, n=3000)
    assert _hv(s, 3000, 365) == pytest.approx(_hv(s, 3000, 252) * math.sqrt(365 / 252))



# 미국 시세 대체 경로 -----------------------------------------------------
from market_data import find_reuters_code  # noqa: E402


def test_find_reuters_code_in_nested_payload():
    payload = {"isSuccess": True, "result": {"items": [
        {"code": "AAPL", "name": "애플", "nationCode": "USA", "reutersCode": "AAPL.O"},
        {"code": "AAPLX", "name": "다른것", "nationCode": "USA", "reutersCode": "AAPLX.O"}]}}
    assert find_reuters_code(payload, "aapl") == ("AAPL.O", "애플")
    assert find_reuters_code(payload, "MSFT") == (None, None)


def test_parse_naver_world_basic_flat():
    q = parse_naver_quote({"stockName": "애플", "closePrice": "198.42", "marketStatus": "CLOSE",
                           "localTradedAt": "2026-12-08T16:00:00-05:00", "fluctuationsRatio": "1.10"})
    assert q["price"] == 198.42 and q["status"] == "CLOSE"


def test_load_stock_survives_history_failure(monkeypatch):
    def no_hist(c, m):
        raise RuntimeError("YFRateLimitError: Too Many Requests")
    monkeypatch.setattr(md, "fetch_prices", no_hist)
    monkeypatch.setattr(md, "fetch_dividends", lambda c, m: pd.Series(dtype=float))
    monkeypatch.setattr(md, "fetch_us_risk_free", lambda: (3.9, "20261208"))
    monkeypatch.setattr(md, "fetch_live_quote", lambda c, m="": {
        "price": 201.5, "status": "CLOSE", "time": None, "change_pct": 0.4, "source": "네이버 증권 해외주식 (실시간)",
        "name": "애플"})
    out = md.load_stock("AAPL", "AAPL", "US")
    assert out["price"] == 201.5 and np.isnan(out["sigma"]) and out["name"] == "애플 (AAPL)"
    assert any("Too Many Requests" in d for d in out["diag"])


def test_load_stock_fails_only_when_everything_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("blocked")
    monkeypatch.setattr(md, "fetch_prices", boom)
    monkeypatch.setattr(md, "fetch_live_quote", boom)
    with pytest.raises(RuntimeError, match="모두"):
        md.load_stock("AAPL", "AAPL", "US")



# 회사 이름으로 미국 종목 찾기 ---------------------------------------------
from market_data import parse_naver_us_search, yahoo_us  # noqa: E402


@pytest.mark.parametrize("q,code", [("TESLA", "TSLA"), ("tesla", "TSLA"), ("테슬라", "TSLA"), ("애플", "AAPL"),
                                    ("엔비디아", "NVDA"), ("google", "GOOGL"), ("버크셔", "BRK.B"), ("TSLA", "TSLA")])
def test_us_company_name_search(q, code):
    hit = find_in_listing(q, fallback_listing())
    assert (hit.iloc[0]["Code"], hit.iloc[0]["Market"]) == (code, "US")


def test_tesla_name_is_not_used_as_ticker_first():
    hit = find_in_listing("TESLA", fallback_listing())
    assert hit["Code"].tolist()[0] == "TSLA"            # 'TESLA'라는 없는 티커보다 TSLA 가 먼저


def test_unknown_long_word_is_not_a_ticker():
    assert not (find_in_listing("BERKSHIREX", fallback_listing())["Market"] == "US").any()


def test_parse_naver_us_search():
    payload = {"result": {"items": [{"code": "TSLA", "name": "테슬라", "nationCode": "USA", "reutersCode": "TSLA.O"},
                                    {"code": "005930", "name": "삼성전자", "nationCode": "KOR", "reutersCode": "005930"}]}}
    assert parse_naver_us_search(payload) == [("TSLA", "테슬라")]


def test_yahoo_symbol_for_share_classes():
    assert yahoo_us("BRK.B") == "BRK-B" and yahoo_us("^SPX") == "^SPX" and yahoo_us("TSLA") == "TSLA"



@pytest.mark.parametrize("q,code", [("나스닥100", "^NDX"), ("NASDAQ 100", "^NDX"), ("ndx", "^NDX"), ("나스닥", "^NDX"),
                                    ("러셀2000", "^RUT"), ("S&P500", "^SPX")])
def test_us_indices_search(q, code):
    hit = find_in_listing(q, fallback_listing())
    assert (hit.iloc[0]["Code"], hit.iloc[0]["Market"]) == (code, "US_INDEX")


def test_nasdaq100_also_offers_qqq():
    assert "QQQ" in find_in_listing("나스닥100", fallback_listing())["Code"].tolist()


# ---------------- 자동완성 검색 목록 ----------------
NASDAQ_SAMPLE = """Nasdaq Traded|Symbol|Security Name|Listing Exchange|Market Category|ETF|Round Lot Size|Test Issue|Financial Status|CQS Symbol|NASDAQ Symbol|NextShares
Y|TSLA|Tesla, Inc. - Common Stock|Q|Q|N|100|N|N||TSLA|N
Y|TSM|Taiwan Semiconductor Manufacturing Company Ltd. American Depositary Shares|N| |N|100|N||TSM|TSM|N
Y|SPY|SPDR S&P 500 ETF Trust|P| |Y|100|N||SPY|SPY|N
Y|ACAHW|Acme Acquisition Corp - Warrant|Q|S|N|100|N|N||ACAHW|N
Y|ABR$D|Arbor Realty Trust 6.375% Series D Cumulative Redeemable Preferred Stock|N| |N|100|N||ABRpD|ABR-D|N
Y|ZXZZT|NASDAQ TEST STOCK|Q|G|N|100|Y|N||ZXZZT|N
Y|BRK.B|Berkshire Hathaway Inc. Class B Common Stock|N| |N|100|N||BRK.B|BRK.B|N
File Creation Time: 1210202608:01|||||||||||"""


def test_parse_nasdaqtraded_filters_and_cleans():
    df = md.parse_nasdaqtraded(NASDAQ_SAMPLE)
    assert list(df["Code"]) == ["TSLA", "TSM", "SPY", "BRK.B"]
    names = dict(zip(df["Code"], df["Name"]))
    assert names["TSLA"] == "Tesla, Inc."
    assert names["BRK.B"] == "Berkshire Hathaway Inc."
    assert names["TSM"].startswith("Taiwan Semiconductor")


def test_static_us_list_has_major_tickers():
    us = md.load_us_static()
    codes = set(us["Code"])
    assert {"TSLA", "AAPL", "BRK.B", "SPY", "QQQ", "IBIT", "T"} <= codes
    assert len(us) > 1000


def test_search_options_prefix_autocomplete():
    o = md.build_search_options(md.fallback_listing(), md.load_us_static())
    assert o["Label"].is_unique
    first = lambda t: list(md.prefix_matches(o, t)["Code"])
    # 미국 티커: 앞글자가 같은 것만, 알파벳 순
    ts = first("ts")
    assert "TSLA" in ts and all(c.startswith("TS") or c == "TSM" for c in ts)
    assert first("tsl") == ["TSLA"]
    assert first("t")[0] == "T"
    # 한국 숫자 코드와 이름
    assert first("0059") == ["005930"]
    assert first("005")[0] == "005930"
    assert first("삼성")[0] == "005930"
    # 한글 이름으로 미국 종목, 지수, 코인
    assert first("테슬") == ["TSLA"]
    assert first("코스피")[0] == md.INDEX_CODE
    assert first("s&p")[0] == "^SPX"
    assert first("나스닥")[0] == "^NDX"
    assert first("btc")[0] == "BTC"
    row = o[o["Label"].str.startswith("TSLA ·")].iloc[0]
    assert row["Market"] == "US" and "테슬라" in row["Label"]
