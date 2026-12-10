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
    if sigma == 0:
        return np.exp(-r * T) * payoff(S * np.exp((r - q) * T), K, option)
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


# ---------------------------------------------------------------
# 5. 헤스톤 확률변동성 모형
#    dS = (r - q) S dt + √v S dW₁
#    dv = κ(θ - v) dt + ξ √v dW₂,   corr(dW₁, dW₂) = ρ
#    v0: 현재 분산, theta: 장기 평균 분산, kappa: 평균회귀 속도,
#    xi: 변동성의 변동성, rho: 주가와 변동성의 상관계수
# ---------------------------------------------------------------
from scipy.integrate import quad      # noqa: E402
from scipy.optimize import brentq     # noqa: E402


def heston_cf(u, S, T, r, q, v0, kappa, theta, xi, rho):
    """ln S_T 의 특성함수 E[exp(iu·ln S_T)] (Albrecher 등의 'little trap' 형태: 수치적으로 안정)"""
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b**2 + xi**2 * (iu + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = (r - q) * iu * T + kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0 + iu * np.log(S))


def _heston_probs(S, K, T, r, q, v0, kappa, theta, xi, rho):
    """P1, P2: 콜 가격 = S·e^(-qT)·P1 - K·e^(-rT)·P2 의 두 확률 (푸리에 역변환 적분)"""
    lnK = np.log(K)
    fwd = S * np.exp((r - q) * T)            # = 특성함수(-i)
    p = (S, T, r, q, v0, kappa, theta, xi, rho)

    def f2(u):
        return (np.exp(-1j * u * lnK) * heston_cf(u, *p) / (1j * u)).real

    def f1(u):
        return (np.exp(-1j * u * lnK) * heston_cf(u - 1j, *p) / (1j * u * fwd)).real

    opts = dict(limit=400, epsabs=1e-10, epsrel=1e-10)
    P1 = 0.5 + quad(f1, 1e-10, np.inf, **opts)[0] / np.pi
    P2 = 0.5 + quad(f2, 1e-10, np.inf, **opts)[0] / np.pi
    return P1, P2


def heston_price(S, K, T, r, sigma=None, q=0.0, option="call", v0=None, kappa=2.0, theta=None, xi=0.5, rho=-0.7):
    """
    헤스톤 유럽형 옵션 가격 (준닫힌해).
    v0, theta 를 주지 않으면 sigma² 를 쓴다 (블랙-숄즈와 같은 출발점에서 비교하기 위해).
    """
    v0 = sigma**2 if v0 is None else v0
    theta = sigma**2 if theta is None else theta
    xi = max(xi, 1e-4)
    P1, P2 = _heston_probs(S, K, T, r, q, v0, kappa, theta, xi, rho)
    if option == "call":
        return float(S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2)
    return float(K * np.exp(-r * T) * (1 - P2) - S * np.exp(-q * T) * (1 - P1))


def heston_mc(S, K, T, r, sigma=None, q=0.0, option="call", v0=None, kappa=2.0, theta=None, xi=0.5, rho=-0.7,
              n_paths=50_000, steps_per_year=200, seed=0, antithetic=True):
    """
    헤스톤 몬테카를로 (Euler, full truncation: 분산이 음수가 되면 0으로 잘라서 사용).
    공식과 완전히 다른 방법이라 헤스톤 공식 구현을 독립적으로 검증하는 데 쓴다.
    반환: (가격, 표준오차)
    """
    v0 = sigma**2 if v0 is None else v0
    theta = sigma**2 if theta is None else theta
    rng = np.random.default_rng(seed)
    n_steps = max(int(steps_per_year * T), 20)
    dt = T / n_steps
    half = int(n_paths) // 2 if antithetic else int(n_paths)
    n = 2 * half if antithetic else half
    lnS = np.full(n, np.log(S))
    v = np.full(n, v0)
    for _ in range(n_steps):
        a1, a2 = rng.standard_normal(half), rng.standard_normal(half)
        if antithetic:                       # (Z, -Z) 짝: 대조변수 기법
            a1, a2 = np.concatenate([a1, -a1]), np.concatenate([a2, -a2])
        z1 = a1
        z2 = rho * a1 + np.sqrt(1 - rho**2) * a2
        vp = np.maximum(v, 0.0)
        lnS += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    y = np.exp(-r * T) * payoff(np.exp(lnS), K, option)
    if antithetic:                           # 짝끼리 평균낸 값이 독립 표본
        y = 0.5 * (y[:half] + y[half:])
    return float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y)))


def heston_paths(S, T, r, q=0.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, n_paths=30, n_steps=100, seed=1):
    """시각화용 헤스톤 주가·변동성 경로"""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    lnS = np.full((n_paths, n_steps + 1), np.log(S))
    v = np.full((n_paths, n_steps + 1), v0)
    for k in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v[:, k], 0.0)
        lnS[:, k + 1] = lnS[:, k] + (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v[:, k + 1] = v[:, k] + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    return np.linspace(0, T, n_steps + 1), np.exp(lnS), np.sqrt(np.maximum(v, 0))


def implied_vol(price, S, K, T, r, q=0.0, option="call"):
    """시장(또는 다른 모형) 가격을 블랙-숄즈에 넣었을 때 나오는 σ. 범위 밖이면 nan"""
    lo, hi = 1e-4, 5.0
    f = lambda s: bs_price(S, K, T, r, s, q, option) - price  # noqa: E731
    try:
        if f(lo) * f(hi) > 0:
            return float("nan")
        return float(brentq(f, lo, hi, xtol=1e-10))
    except ValueError:
        return float("nan")


def heston_smile(S, T, r, q, v0, kappa, theta, xi, rho, n=21, width=0.3):
    """행사가격별 헤스톤 가격 → 블랙-숄즈 내재변동성 (변동성 스마일/스큐)"""
    Ks = np.linspace(S * (1 - width), S * (1 + width), n)
    ivs = []
    for K in Ks:
        # 외가격 옵션으로 계산하면 수치적으로 더 안정적
        opt = "put" if K < S else "call"
        p = heston_price(S, K, T, r, q=q, option=opt, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho)
        ivs.append(implied_vol(p, S, K, T, r, q, opt))
    return Ks, np.array(ivs)


# ---------------------------------------------------------------
# 6. 유한차분법: 블랙-숄즈 편미분방정식을 격자 위에서 직접 푼다
#    τ = 만기까지 남은 시간이라 두면  ∂V/∂τ = ½σ²S²·∂²V/∂S² + (r−q)S·∂V/∂S − rV
#    FTCS(명시적): 현재 값만으로 다음 값을 바로 계산. 빠르지만 Δτ가 크면 폭발(불안정)
#    BTCS(암시적): 연립방정식(삼중대각)을 풀어 다음 값을 구함. 항상 안정, 시간 정확도 1차
#    CN(크랭크-니컬슨): 둘의 평균. 항상 안정, 시간 정확도 2차
# ---------------------------------------------------------------
from scipy.linalg import solve_banded  # noqa: E402

FD_THETA = {"FTCS": 0.0, "BTCS": 1.0, "CN": 0.5}


def fd_grid(S, K, T, r, sigma, q=0.0, option="call", method="CN", american=False, M=200, N=200, width=5.0):
    """
    격자 범위: [min(S,K)·e^(−width·σ√T), max(S,K)·e^(+width·σ√T)] — 만기까지 주가가 갈 수 있는 범위만 촘촘히 덮는다.
    경계에서는 옵션이 아주 깊은 내가격/외가격이라 가치 ≈ 선도 기준 내재가치로 둔다.
    반환 dict:
      S: 주가 격자(M+1), tau: 남은 시간 격자(N+1), V: 옵션가치 (N+1)×(M+1) — V[n, i] = 남은 시간 tau[n], 주가 S[i]
      price: 현재 주가에서의 값(선형보간), lam: FTCS 안정성 지표(≤1 이면 안정), stable: 계산 결과가 유한하고 안정한지
    """
    M, N = int(M), int(N)
    theta = FD_THETA[method]
    sw = width * sigma * np.sqrt(T)
    Smin = max(min(S, K) * np.exp(-sw), 0.0)
    Smax = max(S, K) * np.exp(sw)
    if Smin < 0.05 * min(S, K):                 # 만기가 길면 0부터 시작
        Smin = 0.0
    dS = (Smax - Smin) / M
    dt = T / N
    Sg = Smin + dS * np.arange(M + 1)
    s = Sg / dS                                 # 격자 위치 (0부터 시작하는 격자면 i 와 같음)
    a = 0.5 * dt * (sigma**2 * s**2 - (r - q) * s)     # V_{i-1} 계수
    b = -dt * (sigma**2 * s**2 + r)                     # V_i 계수
    c = 0.5 * dt * (sigma**2 * s**2 + (r - q) * s)      # V_{i+1} 계수
    pay = payoff(Sg, K, option).astype(float)

    # 암시적 부분 (I − θL) 의 삼중대각 행렬 (내부 점 i = 1..M−1)
    ab = None
    if theta > 0:
        ab = np.zeros((3, M - 1))
        ab[0, 1:] = -theta * c[1:M - 1]
        ab[1, :] = 1.0 - theta * b[1:M]
        ab[2, :-1] = -theta * a[2:M]

    def edge(x, tau):
        """경계값: 선도 기준 내재가치 (미국형 풋의 아래쪽은 즉시 행사 가치)"""
        fwd = x * np.exp(-q * tau) - K * np.exp(-r * tau)
        if option == "call":
            return max(fwd, 0.0) if not american else max(fwd, x - K, 0.0)
        return max(-fwd, 0.0) if not american else max(-fwd, K - x, 0.0)

    V = pay.copy()
    grid = np.empty((N + 1, M + 1))
    grid[0] = V
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(1, N + 1):
            lo, hi = edge(Smin, n * dt), edge(Smax, n * dt)
            rhs = V[1:-1] + (1 - theta) * (a[1:M] * V[:-2] + b[1:M] * V[1:-1] + c[1:M] * V[2:])
            if theta > 0:
                rhs[0] += theta * a[1] * lo
                rhs[-1] += theta * c[M - 1] * hi
                inner = solve_banded((1, 1), ab, rhs)
            else:
                inner = rhs
            V = np.concatenate([[lo], inner, [hi]])
            if american:
                V = np.maximum(V, pay)          # 조기행사: 계속 보유 가치와 즉시 행사 가치 중 큰 값 (투영)
            grid[n] = V
    lam = float(np.max(dt * (sigma**2 * s[1:M] ** 2 + r)))   # FTCS 는 lam ≤ 1 이어야 계수가 모두 양수 → 안정
    finite = bool(np.all(np.isfinite(grid)))
    price = float(np.interp(S, Sg, grid[-1])) if finite else float("nan")
    return {"S": Sg, "tau": np.linspace(0, T, N + 1), "V": grid, "price": price, "lam": lam,
            "stable": finite and (theta > 0 or lam <= 1.0 + 1e-12), "dS": dS, "dt": dt, "Smin": Smin, "Smax": Smax}


def ftcs_min_steps(S, K, T, sigma, r, M, width=5.0):
    """FTCS 가 안정하려면 필요한 최소 시간 단계 수 N (fd_grid 와 같은 격자 기준)"""
    sw = width * sigma * np.sqrt(T)
    Smin = max(min(S, K) * np.exp(-sw), 0.0)
    Smax = max(S, K) * np.exp(sw)
    if Smin < 0.05 * min(S, K):
        Smin = 0.0
    dS = (Smax - Smin) / M
    s_top = (Smax - dS) / dS
    return int(np.ceil(T * (sigma**2 * s_top**2 + r)))


# ---------------------------------------------------------------
# 7. 변동성 스마일 분석
# ---------------------------------------------------------------
def otm_smile(chain, S0):
    """
    한 만기의 콜·풋 표(권리, K, 종가 …)에서 외가격 옵션만 골라 하나의 스마일로 합친다.
    행사가격 < 기초자산이면 풋, 이상이면 콜 — 외가격 옵션이 거래가 많고 내재변동성이 안정적이라 실무에서 쓰는 방식.
    """
    import pandas as pd
    calls = chain[(chain["권리"] == "call") & (chain["K"] >= S0)]
    puts = chain[(chain["권리"] == "put") & (chain["K"] < S0)]
    return pd.concat([puts, calls]).sort_values("K").reset_index(drop=True)


def _interp_iv_at(x_target, xs, ivs):
    """xs(단조) 위에서 x_target 의 내재변동성을 선형보간. 범위 밖이면 nan"""
    xs, ivs = np.asarray(xs, float), np.asarray(ivs, float)
    ok = np.isfinite(xs) & np.isfinite(ivs)
    xs, ivs = xs[ok], ivs[ok]
    if len(xs) < 2:
        return float("nan")
    order = np.argsort(xs)
    xs, ivs = xs[order], ivs[order]
    if not (xs[0] <= x_target <= xs[-1]):
        return float("nan")
    return float(np.interp(x_target, xs, ivs))


def skew_metrics(Ks, ivs, S, T, r, q=0.0):
    """
    스마일 요약 지표
      atm: 선도가격(F)에서의 내재변동성
      rr25: 25델타 리스크리버설 = IV(콜 Δ=0.25) − IV(풋 Δ=−0.25)  (음수면 풋이 비쌈 → 하락 위험 대비 수요)
      bf25: 25델타 버터플라이 = (IV콜25 + IV풋25)/2 − ATM        (양수면 양쪽 날개가 볼록 → 스마일)
      slope10: 머니니스(ln K/F) 10% 당 IV 변화 (±15% 구간 회귀)
      iv90, iv110: 행사가격 = 현재가의 90%, 110% 에서의 IV
    """
    Ks, ivs = np.asarray(Ks, float), np.asarray(ivs, float)
    ok = np.isfinite(Ks) & np.isfinite(ivs) & (ivs > 0)
    Ks, ivs = Ks[ok], ivs[ok]
    out = {k: float("nan") for k in ("atm", "rr25", "bf25", "slope10", "iv90", "iv110")}
    if len(Ks) < 3:
        return out
    F = S * np.exp((r - q) * T)
    x = np.log(Ks / F)
    out["atm"] = _interp_iv_at(0.0, x, ivs)
    out["iv90"] = _interp_iv_at(np.log(0.9 * S / F), x, ivs)
    out["iv110"] = _interp_iv_at(np.log(1.1 * S / F), x, ivs)
    band = np.abs(x) <= 0.15
    if band.sum() >= 3:
        out["slope10"] = float(np.polyfit(x[band], ivs[band], 1)[0] * 0.1)
    d1 = (np.log(S / Ks) + (r - q + 0.5 * ivs**2) * T) / (ivs * np.sqrt(T))
    dc = np.exp(-q * T) * norm.cdf(d1)          # 콜 델타 (각 점의 IV 사용)
    dp = dc - np.exp(-q * T)                    # 풋 델타
    up, dn = Ks >= F, Ks <= F
    c25 = _interp_iv_at(0.25, dc[up], ivs[up]) if up.sum() >= 2 else float("nan")
    p25 = _interp_iv_at(-0.25, dp[dn], ivs[dn]) if dn.sum() >= 2 else float("nan")
    out["rr25"] = c25 - p25
    out["bf25"] = (c25 + p25) / 2 - out["atm"]
    out["c25"], out["p25"] = c25, p25
    return out


def smile_shape(m):
    """
    skew_metrics 결과로 곡선 모양을 분류한다.
      기울기(tilt) = |RR25|            → 한쪽으로 기울어진 정도 (스큐)
      휨(curve)   = BF25 (없으면 90%·110% 날개 평균 − ATM) → 양쪽 날개가 올라간 정도 (스마일)
    반환: {"kind": "평평"|"스마일"|"스큐"|"스머크", "side": "왼쪽"|"오른쪽"|"", "tilt": , "curve": }
      스마일: 휨 ≥ 기울기 / 스큐: 기울기 ≥ 3×휨 / 스머크: 그 사이 (기울어진 데다 휘기도 함)
    """
    rr, bf = m.get("rr25", float("nan")), m.get("bf25", float("nan"))
    wing = (m.get("iv90", float("nan")) + m.get("iv110", float("nan"))) / 2 - m.get("atm", float("nan"))
    if not np.isfinite(rr):
        rr = m.get("iv110", float("nan")) - m.get("iv90", float("nan"))
    curve = bf if np.isfinite(bf) else wing
    if not (np.isfinite(rr) and np.isfinite(curve)):
        return {"kind": "판단 불가", "side": "", "tilt": float("nan"), "curve": float("nan")}
    tilt, curve = abs(rr), max(curve, 0.0)
    side = "왼쪽" if rr < 0 else "오른쪽"
    if tilt < 0.003 and curve < 0.002:
        kind, side = "평평", ""
    elif tilt <= curve:
        kind, side = "스마일", ""
    elif tilt >= 3 * curve:
        kind = "스큐"
    else:
        kind = "스머크"
    return {"kind": kind, "side": side, "tilt": tilt, "curve": curve}


def calibrate_heston(S, T, r, q, Ks, prices, options, x0, free=("v0", "xi", "rho"), fixed=None, max_nfev=40):
    """
    헤스톤 파라미터를 시장 옵션 가격에 맞춘다 (최소제곱).
    잔차 = (헤스톤 가격 − 시장 가격) / 베가  ≈ 내재변동성 차이 → 행사가격마다 비슷한 무게로 맞춤.
    한 만기만으로는 κ와 θ를 구분하기 어려워서 기본으로 v0, ξ, ρ 만 맞추고 θ = v0 로 둔다.
    반환: (파라미터 dict, 내재변동성 RMSE)
    """
    from scipy.optimize import least_squares
    fixed = dict(fixed or {})
    bounds = {"v0": (1e-4, 4.0), "theta": (1e-4, 4.0), "kappa": (0.05, 10.0), "xi": (0.01, 3.0), "rho": (-0.99, 0.99)}
    Ks, prices = np.asarray(Ks, float), np.asarray(prices, float)
    ivs = np.array([implied_vol(p, S, k, T, r, q, o) for p, k, o in zip(prices, Ks, options)])
    ok = np.isfinite(ivs)
    Ks, prices, ivs = Ks[ok], prices[ok], ivs[ok]
    options = [o for o, g in zip(options, ok) if g]
    if len(Ks) < 3:
        raise ValueError("내재변동성을 구할 수 있는 시장가격이 3개 이상 필요합니다")
    d1 = (np.log(S / Ks) + (r - q + 0.5 * ivs**2) * T) / (ivs * np.sqrt(T))
    vega = np.maximum(S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T), 1e-8 * S)

    def unpack(z):
        p = dict(fixed)
        p.update(dict(zip(free, z)))
        if "theta" not in p:
            p["theta"] = p["v0"]
        return p

    def resid(z):
        p = unpack(z)
        model = np.array([heston_price(S, k, T, r, q=q, option=o, **p) for k, o in zip(Ks, options)])
        return (model - prices) / vega

    lo = [bounds[k][0] for k in free]
    hi = [bounds[k][1] for k in free]
    z0 = np.clip([x0[k] for k in free], lo, hi)
    res = least_squares(resid, z0, bounds=(lo, hi), max_nfev=max_nfev, x_scale="jac")
    p = unpack(res.x)
    rmse = float(np.sqrt(np.mean(res.fun**2)))
    return p, rmse


def heston_iv_surface(S, r, q, hp, maturities, moneyness):
    """헤스톤 모형의 내재변동성 곡면: 행은 만기, 열은 머니니스(K/S)"""
    Z = np.full((len(maturities), len(moneyness)), np.nan)
    for a_, T in enumerate(maturities):
        for b_, m in enumerate(moneyness):
            K = S * m
            opt = "put" if K < S else "call"
            p = heston_price(S, K, T, r, q=q, option=opt, **hp)
            Z[a_, b_] = implied_vol(p, S, K, T, r, q, opt)
    return Z


# ---------------------------------------------------------------
# 8. 그릭스: 옵션 가격이 각 입력값에 얼마나 민감한가
#    단위: 델타·감마는 주가 1 기준, 베가는 변동성 1%p, 세타는 하루(365일 기준), 로는 금리 1%p
# ---------------------------------------------------------------
def bs_greeks(S, K, T, r, sigma, q=0.0, option="call"):
    """블랙-숄즈 공식으로 구한 그릭스 (유럽형)"""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = eq * pdf / (S * sigma * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T)
    if option == "call":
        delta = eq * norm.cdf(d1)
        theta = -S * eq * pdf * sigma / (2 * np.sqrt(T)) - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)
        rho = K * T * er * norm.cdf(d2)
    else:
        delta = eq * (norm.cdf(d1) - 1)
        theta = -S * eq * pdf * sigma / (2 * np.sqrt(T)) + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)
        rho = -K * T * er * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega / 100, "theta": theta / 365, "rho": rho / 100}


def numeric_greeks(price_fn, S, T, r, sigma):
    """
    아무 가격 함수 price_fn(S, T, r, sigma) 로 그릭스를 수치미분(값을 살짝 바꿔 다시 계산)으로 구한다.
    공식이 없는 이항모형(미국형)·헤스톤에도 쓸 수 있다. 단위는 bs_greeks 와 같다.
    """
    h = 0.01 * S
    p0 = price_fn(S, T, r, sigma)
    up, dn = price_fn(S + h, T, r, sigma), price_fn(S - h, T, r, sigma)
    dv = 0.01
    vega = (price_fn(S, T, r, sigma + dv) - price_fn(S, T, r, max(sigma - dv, 1e-4))) / (sigma + dv - max(sigma - dv, 1e-4)) / 100
    dt = 1 / 365
    theta = price_fn(S, max(T - dt, 1e-6), r, sigma) - p0 if T > dt else float("nan")
    dr = 0.0001
    rho = (price_fn(S, T, r + dr, sigma) - price_fn(S, T, r - dr, sigma)) / (2 * dr) / 100
    return {"delta": (up - dn) / (2 * h), "gamma": (up - 2 * p0 + dn) / h**2, "vega": vega, "theta": theta, "rho": rho}


def binomial_greeks(S, K, T, r, sigma, q=0.0, option="call", steps=800, american=False):
    """
    이항모형 그릭스 (교재 방식): 델타·감마·세타는 나무의 첫 두 단계 마디 값으로 구한다.
    주가를 살짝 바꿔 다시 계산하면 나무 마디 위치가 바뀌어 감마가 크게 흔들리기 때문.
    베가·로는 σ, r 을 살짝 바꿔 다시 계산한다.
    """
    steps = int(steps)
    dt, u, d, p, disc = _crr_params(T, r, sigma, q, steps)
    j = np.arange(steps + 1)
    V = payoff(S * u ** (steps - j) * d**j, K, option)
    levels = {}
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            ji = np.arange(i + 1)
            V = np.maximum(V, payoff(S * u ** (i - ji) * d**ji, K, option))
        if i <= 2:
            levels[i] = V.copy()
    f0 = levels[0][0]
    fu, fd = levels[1]
    fuu, fud, fdd = levels[2]
    delta = (fu - fd) / (S * u - S * d)
    h = 0.5 * (S * u * u - S * d * d)
    gamma = ((fuu - fud) / (S * u * u - S) - (fud - fdd) / (S - S * d * d)) / h
    theta = (fud - f0) / (2 * dt) / 365
    dv, dr = 0.01, 0.0001
    price = lambda s_, r_: binomial_price(S, K, T, r_, s_, q, option, steps, american)  # noqa: E731
    vega = (price(sigma + dv, r) - price(max(sigma - dv, 1e-4), r)) / (sigma + dv - max(sigma - dv, 1e-4)) / 100
    rho = (price(sigma, r + dr) - price(sigma, r - dr)) / (2 * dr) / 100
    return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega), "theta": float(theta), "rho": float(rho)}
