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
