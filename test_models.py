"""
모형 검증 테스트 — "AI가 짠 코드를 어떻게 믿을 수 있나"에 대한 근거
실행: python -m pytest test_models.py -v
"""

import numpy as np
import pytest

from models import (
    bs_price, bs_delta, binomial_price, binomial_tree, binomial_delta,
    mc_price, mc_convergence, put_call_parity_gap,
)

# 교재 대표 예제 (Hull, Options, Futures, and Other Derivatives)
EX = dict(S=42, K=40, T=0.5, r=0.10, sigma=0.20)


# 1. 교재 예제 값 재현 --------------------------------------------
def test_bs_textbook_call():
    assert bs_price(**EX, option="call") == pytest.approx(4.76, abs=0.005)


def test_bs_textbook_put():
    assert bs_price(**EX, option="put") == pytest.approx(0.81, abs=0.005)


def test_binomial_textbook_american_put():
    # S=50, K=50, r=10%, σ=40%, T=5개월, 5단계 미국형 풋 → 4.49
    p = binomial_price(50, 50, 5 / 12, 0.10, 0.40, option="put", steps=5, american=True)
    assert p == pytest.approx(4.49, abs=0.005)


# 2. 풋콜패리티 ---------------------------------------------------
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity_bs(q):
    c = bs_price(**EX, q=q, option="call")
    p = bs_price(**EX, q=q, option="put")
    assert put_call_parity_gap(c, p, EX["S"], EX["K"], EX["T"], EX["r"], q) == pytest.approx(0, abs=1e-10)


def test_put_call_parity_binomial():
    c = binomial_price(**EX, option="call", steps=300)
    p = binomial_price(**EX, option="put", steps=300)
    assert put_call_parity_gap(c, p, EX["S"], EX["K"], EX["T"], EX["r"]) == pytest.approx(0, abs=1e-10)


# 3. 수렴 --------------------------------------------------------
@pytest.mark.parametrize("option", ["call", "put"])
def test_binomial_converges_to_bs(option):
    bs = bs_price(**EX, option=option)
    assert abs(binomial_price(**EX, option=option, steps=2000) - bs) < 2e-3


def test_binomial_error_shrinks():
    bs = bs_price(**EX)
    err_small = abs(binomial_price(**EX, steps=10) - bs)
    err_large = abs(binomial_price(**EX, steps=1000) - bs)
    assert err_large < err_small / 10


@pytest.mark.parametrize("antithetic", [True, False])
def test_mc_within_confidence_interval(antithetic):
    bs = bs_price(**EX)
    price, se = mc_price(**EX, n_paths=200_000, antithetic=antithetic, seed=42)
    assert abs(price - bs) < 3 * se


def test_mc_standard_error_shrinks_like_sqrt_n():
    _, se1 = mc_price(**EX, n_paths=10_000, antithetic=False, seed=1)
    _, se2 = mc_price(**EX, n_paths=1_000_000, antithetic=False, seed=1)
    # 경로 100배 → 표준오차 약 1/10
    assert se1 / se2 == pytest.approx(10, rel=0.1)


def test_antithetic_reduces_error():
    res = mc_convergence(**EX, max_paths=100_000, seed=0)
    se_plain = res["plain"][2][-1]
    se_anti = res["antithetic"][2][-1]
    assert se_anti < se_plain


# 4. 경제적 상식 ---------------------------------------------------
def test_american_call_no_dividend_equals_european():
    # 배당 없는 콜은 조기행사할 이유가 없다
    eu = binomial_price(**EX, option="call", steps=200)
    am = binomial_price(**EX, option="call", steps=200, american=True)
    assert am == pytest.approx(eu, abs=1e-10)


def test_american_put_worth_more():
    eu = binomial_price(**EX, option="put", steps=200)
    am = binomial_price(**EX, option="put", steps=200, american=True)
    assert am > eu


def test_price_bounds():
    S, K, T, r = EX["S"], EX["K"], EX["T"], EX["r"]
    c = bs_price(**EX)
    assert max(S - K * np.exp(-r * T), 0) <= c <= S


def test_delta_numeric_matches_analytic():
    for option in ["call", "put"]:
        assert binomial_delta(**EX, option=option, steps=500) == pytest.approx(
            bs_delta(**EX, option=option), abs=0.01
        )


def test_tree_root_matches_price():
    tree = binomial_tree(50, 50, 5 / 12, 0.10, 0.40, option="put", steps=5, american=True)
    assert tree["value"][0][0] == pytest.approx(
        binomial_price(50, 50, 5 / 12, 0.10, 0.40, option="put", steps=5, american=True)
    )
    assert 0 < tree["p"] < 1
