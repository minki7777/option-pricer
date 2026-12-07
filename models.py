"""
옵션 가격결정 모형 모음
- 블랙-숄즈 (닫힌 해)
- 이항모형 (CRR, 유럽형/미국형)
- 몬테카를로 시뮬레이션 (대조변수 기법 선택 가능)
- 델타

기호
S: 현재 주가, K: 행사가격, T: 만기(년), r: 무위험이자율(연속복리),
sigma: 변동성, q: 배당수익률(연속), option: "call" 또는 "put"
"""

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------
# 공통
# ---------------------------------------------------------------
def payoff(ST, K, option="call"):
    """만기 시점의 옵션 가치 (내재가치)"""
    if option == "call":
        return np.maximum(ST - K, 0.0)
    return np.maximum(K - ST, 0.0)


def put_call_parity_gap(call, put, S, K, T, r, q=0.0):
    """풋콜패리티 C - P = S·e^(-qT) - K·e^(-rT) 의 좌변 - 우변 (0에 가까울수록 정확)"""
    return (call - put) - (S * np.exp(-q * T) - K * np.exp(-r * T))


# ---------------------------------------------------------------
# 1. 블랙-숄즈
# ---------------------------------------------------------------
def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, q=0.0, option="call"):
    """블랙-숄즈 유럽형 옵션 가격"""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_delta(S, K, T, r, sigma, q=0.0, option="call"):
    """블랙-숄즈 델타: 주가가 1원 오를 때 옵션 가격이 얼마나 오르는가"""
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    return np.exp(-q * T) * (norm.cdf(d1) - 1.0)


# ---------------------------------------------------------------
# 2. 이항모형 (Cox-Ross-Rubinstein)
# ---------------------------------------------------------------
def _crr_params(T, r, sigma, q, steps):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))   # 상승 배수
    d = 1.0 / u                        # 하락 배수
    p = (np.exp((r - q) * dt) - d) / (u - d)  # 위험중립 상승확률
    disc = np.exp(-r * dt)             # 한 단계 할인
    return dt, u, d, p, disc


def binomial_price(S, K, T, r, sigma, q=0.0, option="call", steps=100, american=False):
    """이항모형 옵션 가격 (american=True 이면 매 마디에서 조기행사 여부 판단)"""
    steps = int(steps)
    _, u, d, p, disc = _crr_params(T, r, sigma, q, steps)

    # 만기 시점 주가: j = 하락 횟수 (0 이 가장 높은 주가)
    j = np.arange(steps + 1)
    ST = S * u ** (steps - j) * d**j
    V = payoff(ST, K, option)

    # 만기에서 현재로 거꾸로 계산 (backward induction)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            ji = np.arange(i + 1)
            Si = S * u ** (i - ji) * d**ji
            V = np.maximum(V, payoff(Si, K, option))
    return float(V[0])


def binomial_tree(S, K, T, r, sigma, q=0.0, option="call", steps=3, american=False):
    """
    시각화용 작은 이항나무.
    반환: stock[i][j], value[i][j], exercised[i][j]  (i: 단계, j: 하락 횟수)
    """
    steps = int(steps)
    _, u, d, p, disc = _crr_params(T, r, sigma, q, steps)

    stock = [S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1) for i in range(steps + 1)]
    value = [None] * (steps + 1)
    exercised = [np.zeros(i + 1, dtype=bool) for i in range(steps + 1)]

    value[steps] = payoff(stock[steps], K, option)
    for i in range(steps - 1, -1, -1):
        cont = disc * (p * value[i + 1][:-1] + (1 - p) * value[i + 1][1:])
        if american:
            ex = payoff(stock[i], K, option)
            exercised[i] = ex > cont
            value[i] = np.maximum(cont, ex)
        else:
            value[i] = cont
    return {"stock": stock, "value": value, "exercised": exercised, "p": p, "u": u, "d": d}


def binomial_convergence(S, K, T, r, sigma, q=0.0, option="call", max_steps=200, american=False):
    """단계 수 1..max_steps 에 따른 이항모형 가격"""
    n = np.arange(1, int(max_steps) + 1)
    prices = np.array([binomial_price(S, K, T, r, sigma, q, option, k, american) for k in n])
    return n, prices


# ---------------------------------------------------------------
# 3. 몬테카를로
# ---------------------------------------------------------------
def _terminal_prices(S, T, r, sigma, q, Z):
    """위험중립 세계에서 만기 주가: S_T = S·exp((r - q - σ²/2)T + σ√T·Z)"""
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def mc_price(S, K, T, r, sigma, q=0.0, option="call", n_paths=10_000, antithetic=True, seed=None):
    """
    몬테카를로 유럽형 옵션 가격.
    반환: (가격, 표준오차)
    antithetic=True 이면 Z 와 -Z 를 짝지어 사용 (총 경로 수는 n_paths 로 동일)
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    if antithetic:
        half = max(int(n_paths) // 2, 1)
        Z = rng.standard_normal(half)
        y = 0.5 * disc * (
            payoff(_terminal_prices(S, T, r, sigma, q, Z), K, option)
            + payoff(_terminal_prices(S, T, r, sigma, q, -Z), K, option)
        )
    else:
        Z = rng.standard_normal(int(n_paths))
        y = disc * payoff(_terminal_prices(S, T, r, sigma, q, Z), K, option)
    price = y.mean()
    se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else np.nan
    return float(price), float(se)


def _running_stats(y, paths_per_sample, n_points):
    """누적 평균과 표준오차를 로그 간격의 지점에서 계산"""
    n = np.arange(1, len(y) + 1)
    csum = np.cumsum(y)
    csum2 = np.cumsum(y**2)
    mean = csum / n
    var = np.where(n > 1, (csum2 - n * mean**2) / np.maximum(n - 1, 1), np.nan)
    se = np.sqrt(np.maximum(var, 0) / n)

    idx = np.unique(np.geomspace(10, len(y), n_points).astype(int)) - 1
    return n[idx] * paths_per_sample, mean[idx], se[idx]


def mc_convergence(S, K, T, r, sigma, q=0.0, option="call", max_paths=100_000, seed=0, n_points=150):
    """
    경로 수를 늘려감에 따른 몬테카를로 추정치와 표준오차.
    일반 방식과 대조변수 방식을 같은 총 경로 수로 비교.
    반환: {"plain": (경로수, 평균, 표준오차), "antithetic": (...)}
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    max_paths = int(max_paths)

    Z = rng.standard_normal(max_paths)
    y_plain = disc * payoff(_terminal_prices(S, T, r, sigma, q, Z), K, option)

    Zh = Z[: max_paths // 2]
    y_anti = 0.5 * disc * (
        payoff(_terminal_prices(S, T, r, sigma, q, Zh), K, option)
        + payoff(_terminal_prices(S, T, r, sigma, q, -Zh), K, option)
    )
    return {
        "plain": _running_stats(y_plain, 1, n_points),
        "antithetic": _running_stats(y_anti, 2, n_points),
    }


def mc_sample_paths(S, T, r, sigma, q=0.0, n_paths=30, n_steps=100, seed=1):
    """시각화용 주가 경로 몇 개 (위험중립 기하 브라운 운동)"""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    log_inc = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_path = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1)
    t = np.linspace(0, T, n_steps + 1)
    return t, S * np.exp(log_path)


# ---------------------------------------------------------------
# 4. 델타 (수치미분 버전: 이항모형으로 계산)
# ---------------------------------------------------------------
def binomial_delta(S, K, T, r, sigma, q=0.0, option="call", steps=200, american=False, h=None):
    """주가를 살짝 올리고 내려서 가격 변화로 델타를 근사 (중앙차분)"""
    h = h or 0.01 * S
    up = binomial_price(S + h, K, T, r, sigma, q, option, steps, american)
    dn = binomial_price(S - h, K, T, r, sigma, q, option, steps, american)
    return (up - dn) / (2 * h)
