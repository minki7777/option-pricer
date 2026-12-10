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


# 5. 헤스톤 ----------------------------------------------------------
from models import heston_price, heston_mc, heston_smile, implied_vol  # noqa: E402

H = dict(S=100, K=100, T=1.0, r=0.03, q=0.01)
HP = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)


@pytest.mark.parametrize("option", ["call", "put"])
def test_heston_reduces_to_bs_when_vol_is_constant(option):
    # ξ → 0 이고 v0 = θ = σ² 이면 변동성이 일정 → 블랙-숄즈와 같아야 한다
    h = heston_price(**H, option=option, v0=0.04, kappa=2.0, theta=0.04, xi=1e-3, rho=0.0)
    assert h == pytest.approx(bs_price(**H, sigma=0.2, option=option), abs=1e-3)


@pytest.mark.parametrize("option", ["call", "put"])
def test_heston_formula_matches_heston_monte_carlo(option):
    # 공식(푸리에 적분)과 시뮬레이션이라는 완전히 다른 두 방법이 같은 값을 내야 한다
    f = heston_price(**H, option=option, **HP)
    m, se = heston_mc(**H, option=option, **HP, n_paths=200_000, steps_per_year=250, seed=7)
    assert abs(f - m) < 4 * se + 0.02   # 0.02: 시간 이산화 오차 여유


def test_heston_put_call_parity():
    c = heston_price(**H, option="call", **HP)
    p = heston_price(**H, option="put", **HP)
    assert put_call_parity_gap(c, p, H["S"], H["K"], H["T"], H["r"], H["q"]) == pytest.approx(0, abs=1e-7)


def test_heston_negative_rho_gives_skew():
    # ρ < 0 이면 행사가격이 낮을수록 내재변동성이 높다 (주식시장의 스큐)
    Ks, iv = heston_smile(100, 1.0, 0.03, 0.0, **HP, n=7)
    assert np.all(np.diff(iv) < 0)


def test_implied_vol_roundtrip():
    p = bs_price(100, 110, 0.5, 0.03, 0.27, 0.01, "call")
    assert implied_vol(p, 100, 110, 0.5, 0.03, 0.01, "call") == pytest.approx(0.27, abs=1e-8)


# 6. 유한차분법 -------------------------------------------------------
from models import fd_grid, ftcs_min_steps, otm_smile, skew_metrics, calibrate_heston, heston_iv_surface  # noqa: E402

FD = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0)


@pytest.mark.parametrize("method", ["BTCS", "CN"])
@pytest.mark.parametrize("option", ["call", "put"])
def test_fd_implicit_matches_bs(method, option):
    g = fd_grid(**FD, option=option, method=method, M=300, N=300)
    assert g["price"] == pytest.approx(bs_price(**FD, option=option), abs=0.02)


def test_fd_ftcs_stable_when_enough_steps():
    N = ftcs_min_steps(FD["S"], FD["K"], FD["T"], FD["sigma"], FD["r"], 100)
    g = fd_grid(**FD, method="FTCS", M=100, N=N)
    assert g["stable"] and g["lam"] <= 1
    assert g["price"] == pytest.approx(bs_price(**FD), abs=0.05)


def test_fd_ftcs_blows_up_when_too_few_steps():
    g = fd_grid(**FD, method="FTCS", M=100, N=50)       # λ ≫ 1
    assert g["lam"] > 1 and not g["stable"]
    good = fd_grid(**FD, method="CN", M=100, N=50)      # 같은 격자라도 CN 은 안정
    assert good["stable"]


def test_fd_cn_more_accurate_than_btcs_in_time():
    bs = bs_price(**FD)
    e_b = abs(fd_grid(**FD, method="BTCS", M=400, N=40)["price"] - bs)
    e_c = abs(fd_grid(**FD, method="CN", M=400, N=40)["price"] - bs)
    assert e_c < e_b


def test_fd_american_put_matches_binomial():
    fd = fd_grid(**FD, option="put", method="BTCS", american=True, M=300, N=600)["price"]
    bin_ = binomial_price(**FD, option="put", steps=2000, american=True)
    assert fd == pytest.approx(bin_, abs=0.03)
    assert fd > bs_price(**FD, option="put")


# 7. 스마일 분석 ------------------------------------------------------
def test_otm_smile_picks_puts_below_and_calls_above():
    import pandas as pd
    ch = pd.DataFrame({"권리": ["call", "put"] * 3, "K": [90, 90, 100, 100, 110, 110], "종가": range(6)})
    sm = otm_smile(ch, 100.0)
    assert list(zip(sm["K"], sm["권리"])) == [(90, "put"), (100, "call"), (110, "call")]


def test_skew_metrics_on_heston_smile():
    S, T, r = 100.0, 0.5, 0.03
    Ks, iv = heston_smile(S, T, r, 0.0, v0=0.04, kappa=2, theta=0.04, xi=0.6, rho=-0.7, n=41, width=0.4)
    m = skew_metrics(Ks, iv, S, T, r)
    assert 0.15 < m["atm"] < 0.25
    assert m["rr25"] < 0                  # ρ<0 → 풋 쪽 IV 가 높음
    assert m["slope10"] < 0
    assert m["iv90"] > m["iv110"]


def test_skew_metrics_flat_smile():
    m = skew_metrics([80, 90, 100, 110, 120], [0.2] * 5, 100, 0.5, 0.0)
    assert m["atm"] == pytest.approx(0.2) and abs(m["slope10"]) < 1e-12


def test_calibrate_heston_recovers_parameters():
    S, T, r, q = 100.0, 0.5, 0.03, 0.0
    true = dict(v0=0.05, theta=0.05, kappa=2.0, xi=0.7, rho=-0.6)
    Ks = np.linspace(80, 120, 9)
    opts = ["put" if k < S else "call" for k in Ks]
    prices = [heston_price(S, k, T, r, q=q, option=o, **true) for k, o in zip(Ks, opts)]
    p, rmse = calibrate_heston(S, T, r, q, Ks, prices, opts, x0=dict(v0=0.03, xi=0.3, rho=-0.2), fixed={"kappa": 2.0})
    assert rmse < 1e-3
    assert p["rho"] == pytest.approx(-0.6, abs=0.05) and p["xi"] == pytest.approx(0.7, abs=0.08)


def test_heston_iv_surface_shape():
    Z = heston_iv_surface(100, 0.03, 0.0, dict(v0=0.04, kappa=2, theta=0.04, xi=0.5, rho=-0.7), [0.25, 1.0], [0.9, 1.0, 1.1])
    assert Z.shape == (2, 3) and np.all(np.isfinite(Z)) and np.all(Z[:, 0] > Z[:, 2])



@pytest.mark.parametrize("S,K,T,r,v", [(151985, 152000, 19.3 / 365, 0.0, 0.49), (913.1, 912.5, 6 / 365, 0.0287, 0.2),
                                       (80, 100, 0.25, 0.03, 0.3), (100, 110, 1 / 12, 0.03, 0.25)])
@pytest.mark.parametrize("option", ["call", "put"])
def test_fd_short_maturities_accurate(S, K, T, r, v, option):
    # 만기가 짧아도 격자가 주가 근처를 촘촘히 덮으므로 공식과 0.5% 이내 (또는 아주 작은 가격이면 절대오차)
    bs = bs_price(S, K, T, r, v, 0.0, option)
    g = fd_grid(S, K, T, r, v, 0.0, option, "CN", False, 200, 200)
    assert abs(g["price"] - bs) < max(0.005 * bs, 1e-3 * S)


# 8. 그릭스 ----------------------------------------------------------
from models import bs_greeks, numeric_greeks  # noqa: E402


def test_greeks_textbook_example():
    # Hull 교재 그릭스 예제: S=49, K=50, r=5%, σ=20%, T=20주 (0.3846년) 유럽형 콜
    g = bs_greeks(49, 50, 0.3846, 0.05, 0.20, 0.0, "call")
    assert g["delta"] == pytest.approx(0.522, abs=0.001)
    assert g["gamma"] == pytest.approx(0.066, abs=0.001)
    assert g["vega"] == pytest.approx(0.121, abs=0.001)            # 교재 12.1 (변동성 1.00 기준) → 1%p 당 0.121
    assert g["theta"] * 365 == pytest.approx(-4.31, abs=0.01)      # 교재 −4.31 (1년 기준)
    assert g["rho"] == pytest.approx(0.0891, abs=0.0005)           # 교재 8.91 → 1%p 당 0.0891


@pytest.mark.parametrize("option", ["call", "put"])
def test_numeric_greeks_match_formula(option):
    a = dict(K=100, q=0.01)
    fn = lambda S, T, r, s: bs_price(S, a["K"], T, r, s, a["q"], option)  # noqa: E731
    exact = bs_greeks(100, 100, 0.5, 0.03, 0.25, 0.01, option)
    num = numeric_greeks(fn, 100, 0.5, 0.03, 0.25)
    for k in ("delta", "gamma", "vega", "rho"):
        assert num[k] == pytest.approx(exact[k], rel=2e-3, abs=1e-5), k
    assert num["theta"] == pytest.approx(exact["theta"], rel=0.02)   # 하루 차이 vs 순간 변화율


def test_put_call_greek_relations():
    c, p = bs_greeks(100, 95, 0.5, 0.03, 0.3, 0.02, "call"), bs_greeks(100, 95, 0.5, 0.03, 0.3, 0.02, "put")
    assert c["delta"] - p["delta"] == pytest.approx(np.exp(-0.02 * 0.5))   # 풋콜패리티를 S로 미분
    assert c["gamma"] == pytest.approx(p["gamma"]) and c["vega"] == pytest.approx(p["vega"])


@pytest.mark.parametrize("option", ["call", "put"])
def test_binomial_greeks_match_formula(option):
    from models import binomial_greeks
    exact = bs_greeks(100, 100, 1.0, 0.03, 0.2, 0.0, option)
    tree = binomial_greeks(100, 100, 1.0, 0.03, 0.2, 0.0, option, steps=800)
    assert tree["delta"] == pytest.approx(exact["delta"], abs=2e-3)
    assert tree["gamma"] == pytest.approx(exact["gamma"], rel=0.02)
    assert tree["theta"] == pytest.approx(exact["theta"], rel=0.03)
    assert tree["vega"] == pytest.approx(exact["vega"], rel=0.01)
    assert tree["rho"] == pytest.approx(exact["rho"], rel=0.01)


def test_binomial_greeks_american_put_textbook():
    # Hull: S=50, K=50, r=10%, σ=40%, 5개월, 5단계 미국형 풋 → 델타 약 −0.41 (교재 나무 기준)
    from models import binomial_greeks
    g = binomial_greeks(50, 50, 5 / 12, 0.10, 0.40, 0.0, "put", steps=5, american=True)
    assert g["delta"] == pytest.approx(-0.41, abs=0.01)


def test_smile_shape_classifies_heston_rho():
    from models import heston_smile, skew_metrics, smile_shape
    hp = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5)
    for T in (1.0, 0.1):
        K1, iv1 = heston_smile(100, T, 0.03, 0, rho=-0.7, **hp)
        K0, iv0 = heston_smile(100, T, 0.03, 0, rho=0.0, **hp)
        Kp, ivp = heston_smile(100, T, 0.03, 0, rho=0.7, **hp)
        neg = smile_shape(skew_metrics(K1, iv1, 100, T, 0.03))
        zero = smile_shape(skew_metrics(K0, iv0, 100, T, 0.03))
        pos = smile_shape(skew_metrics(Kp, ivp, 100, T, 0.03))
        assert neg["kind"] == "스큐" and neg["side"] == "왼쪽"
        assert zero["kind"] == "스마일"
        assert pos["kind"] in ("스큐", "스머크") and pos["side"] == "오른쪽"


def test_smile_shape_flat_and_missing():
    import numpy as np
    from models import smile_shape
    assert smile_shape({"rr25": 0.0, "bf25": 0.0, "iv90": .2, "iv110": .2, "atm": .2})["kind"] == "평평"
    assert smile_shape({"rr25": np.nan, "bf25": np.nan, "iv90": np.nan, "iv110": np.nan, "atm": np.nan})["kind"] == "판단 불가"
