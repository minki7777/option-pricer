"""
옵션 가격결정 비교기
"미래 주가는 모르는데, 옵션 가격은 어떻게 하나로 정해질까?
 전혀 다른 세 가지 방법으로 계산해도 같은 답이 나올까?"

실행: streamlit run app.py
"""

import datetime as dt
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_data import (close_on, fetch_deribit_chain, fetch_krx_options, fetch_live_quote,
                         fetch_us_chain, fetch_us_expiries, is_any_index, is_crypto, is_index, is_us,
                         load_stock,
                         parse_market_quotes, round_strike, second_thursday)
from models import (
    bs_price, bs_delta,
    binomial_price, binomial_tree, binomial_convergence, binomial_delta,
    mc_price, mc_convergence, mc_sample_paths,
    payoff, put_call_parity_gap,
    heston_price, heston_mc, heston_smile, implied_vol,
    fd_grid, ftcs_min_steps, otm_smile, calibrate_heston,
)

COLORS = {"bs": "#2563eb", "bin": "#ea580c", "mc": "#16a34a", "anti": "#9333ea", "k": "#6b7280"}
NA = "적용 불가"

st.set_page_config(page_title="옵션 가격결정 비교기", page_icon="📈", layout="wide")


# ---------------------------------------------------------------
# 무거운 계산은 캐시
# ---------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_binomial_convergence(S, K, T, r, sigma, q, option, max_steps, american):
    return binomial_convergence(S, K, T, r, sigma, q, option, max_steps, american)


@st.cache_data(show_spinner=False)
def cached_mc_convergence(S, K, T, r, sigma, q, option, max_paths, seed):
    return mc_convergence(S, K, T, r, sigma, q, option, max_paths, seed)


@st.cache_data(show_spinner=False)
def cached_binomial_price(S, K, T, r, sigma, q, option, steps, american):
    return binomial_price(S, K, T, r, sigma, q, option, steps, american)


@st.cache_data(ttl=3600, show_spinner="시장 데이터를 불러오는 중...")
def cached_load_stock(code, name, market, ecos_key):
    return load_stock(code, name, market, ecos_key)


def ecos_key_from_secrets():
    try:
        return st.secrets.get("ECOS_API_KEY", "")
    except Exception:  # secrets 파일이 없을 때
        return ""


US_OPTION_EXAMPLES = {
    "AAPL": "애플", "MSFT": "마이크로소프트", "NVDA": "엔비디아",
    "TSLA": "테슬라", "AMZN": "아마존",
}


def load_us_option_stock():
    code = st.session_state.get("us_option_pick")
    if code is None:
        return
    name = US_OPTION_EXAMPLES[code]
    try:
        expiries = cached_us_expiries(code)
        if not expiries:
            raise ValueError("Yahoo Finance가 옵션 만기를 반환하지 않았습니다.")
    except Exception:
        st.session_state["load_error"] = (
            f"{code}의 옵션 만기를 Yahoo Finance에서 확인하지 못했습니다. 잠시 뒤 다시 시도해 주세요."
        )
        return
    apply_stock(code, name, "US")
    if st.session_state.get("load_error"):
        return
    stock = st.session_state["stock"]
    day = dt.datetime.now(ZoneInfo("America/New_York")).date()
    st.session_state["chain"] = {
        "kind": "US", "expiries": expiries, "day": day, "S0": stock["price"],
        "svc": f"Yahoo Finance 옵션 · 기초자산 {stock['asof']:%Y-%m-%d} 기준", "error": None,
    }


DEFAULTS = {"S": 100.0, "K": 100.0, "T": 1.0, "r_pct": 3.0, "sigma_pct": 20.0, "q_pct": 0.0}
for k_, v_ in DEFAULTS.items():
    st.session_state.setdefault(k_, v_)


def sidebar_number(label, key, default, *, min_value=None, max_value=None, step, help=None, format=None):
    """한 계산값을 입력칸과 슬라이더에서 공유한다."""
    direct = min_value is None or st.session_state["sidebar_input_mode"] == "직접 입력"
    widget = st.number_input if direct else st.slider
    input_kind = "unbounded" if min_value is None else "number" if direct else "slider"
    widget_key = f"_sidebar_{key}_{input_kind}"
    st.session_state[widget_key] = st.session_state.setdefault(key, default)

    def update():
        st.session_state[key] = st.session_state[widget_key]
        if key in ("q_pct", "r_pct"):
            st.session_state[f"{key}_manual"] = True

    return widget(
        label, min_value=min_value, max_value=max_value, step=step,
        key=widget_key, on_change=update, help=help, format=format,
    )


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def loaded_market():
    stk = st.session_state.get("stock")
    return stk["market"] if stk else ""


def index_loaded():
    return is_any_index(loaded_market())


def px(x):
    """기초자산 가격 표시: 한국 주식은 원, 미국 주식은 달러, 지수는 포인트"""
    mk = loaded_market()
    if is_any_index(mk):
        return f"{x:,.2f}pt"
    if is_us(mk) or is_crypto(mk):
        return f"${x:,.2f}"
    return f"{x:,.0f}원"


def atm_strike(price, market):
    """등가격 행사가격: 코스피200은 2.5pt, S&P 500은 5pt, 미국 주식은 가격대별 흔한 간격"""
    if is_index(market):
        return round(price / 2.5) * 2.5
    if str(market).upper() == "US_INDEX":
        return round(price / 5) * 5
    if is_us(market):
        step = 0.5 if price < 25 else 1.0 if price < 200 else 5.0
        return round(price / step) * step
    if is_crypto(market):
        step = 1000.0 if price > 20000 else 50.0 if price > 1000 else 1.0
        return round(price / step) * step
    return round_strike(price)


def apply_stock(code, name, market):
    """'불러와서 채우기' 버튼: 시장 데이터를 받아 사이드바 입력값을 채운다"""
    key = st.session_state.get("ecos_key", "") or ecos_key_from_secrets()
    try:
        data = cached_load_stock(code, name, market, key)
    except Exception as e:  # noqa: BLE001
        st.session_state["load_error"] = f"{name}({code}) 주가를 불러오지 못했습니다: {e}"
        return
    st.session_state["load_error"] = None
    st.session_state["stock"] = data
    st.session_state["S"] = float(data["price"])
    st.session_state["K"] = float(atm_strike(float(data["price"]), market))
    reset_market_comparison()
    st.session_state["live"] = False
    for key in ("T", "r_pct", "q_pct", "sigma_pct"):
        st.session_state[key] = DEFAULTS[key]
    if data["sigma"] == data["sigma"]:  # NaN 이 아니면
        st.session_state["sigma_pct"] = round(clamp(data["sigma"] * 100, 5.0, 150.0), 1)
    if data.get("q") is not None:
        st.session_state["q_pct"] = round(clamp(data["q"] * 100, 0.0, 10.0), 2)
    if data.get("r") is not None:
        st.session_state["r_pct"] = round(clamp(data["r"], 0.0, 10.0), 2)


def reset_market_comparison():
    st.session_state.pop("q_pct_manual", None)
    st.session_state.pop("r_pct_manual", None)
    for key in ("chain", "chain_applied", "mkt_price", "mkt_table", "live_price", "live_quote", "surface_market", "heston_fit"):
        st.session_state.pop(key, None)


def clear_stock():
    st.session_state.pop("us_option_pick", None)
    reset_market_comparison()
    st.session_state["stock"] = None
    st.session_state["live"] = False
    st.session_state["load_error"] = None
    for k_, v_ in DEFAULTS.items():
        st.session_state[k_] = v_


@st.cache_data(show_spinner=False)
def cached_heston_mc(S, K, T, r, q, option, hp, seed):
    return heston_mc(S, K, T, r, q=q, option=option, **dict(hp), n_paths=60_000, steps_per_year=100, seed=seed)


@st.cache_data(max_entries=256, show_spinner=False)
def cached_heston_smile(S, T, r, q, hp):
    return heston_smile(S, T, r, q, **dict(hp))


@st.cache_data(max_entries=32, show_spinner="만기별 헤스톤 내재변동성을 계산하는 중...")
def cached_heston_surface(S, maturities, r, q, hp):
    slices = [cached_heston_smile(S, T, r, q, hp) for T in maturities]
    return slices[0][0], np.stack([ivs for _, ivs in slices])


def live_toggled():
    """실시간 갱신을 켜면 현재 S에서 출발, 끄면 마지막 실시간 가격을 S 입력칸에 남긴다"""
    if st.session_state.get("live"):
        st.session_state["live_price"] = float(st.session_state["S"])
        st.session_state["live_quote"] = None
    elif st.session_state.get("live_price"):
        st.session_state["S"] = float(st.session_state["live_price"])


@st.cache_data(ttl=3600, show_spinner="KRX 옵션 시세를 불러오는 중...")
def cached_krx_options(key, name, market):
    return fetch_krx_options(key, name, market)


def krx_key_default():
    try:
        return st.secrets.get("KRX_API_KEY", "")
    except Exception:  # secrets 파일이 없을 때
        return ""


@st.cache_data(ttl=600, show_spinner="Yahoo Finance에서 옵션 만기 목록을 불러오는 중...")
def cached_us_expiries(code):
    return fetch_us_expiries(code)


@st.cache_data(ttl=300, show_spinner="Yahoo Finance에서 옵션 체인을 불러오는 중...")
def cached_us_chain(code, expiry):
    return fetch_us_chain(code, expiry)


def days_to_expiry(sub, ch):
    """만기까지 남은 일수. 코인은 시간 단위까지(만기 UTC 08:00), 나머지는 날짜 차이"""
    if ch["kind"] == "CRYPTO":
        secs = (sub["만기시각"].iloc[0] - ch["loaded_at"]).total_seconds()
        return secs / 86400
    return max((sub["만기일"].iloc[0] - ch["day"]).days, 1)


def load_krx_chain():
    """'옵션 시세 불러오기' 버튼: 한국은 KRX Open API(전일 종가), 미국은 Yahoo Finance(약 15분 지연)"""
    stk = st.session_state.get("stock")
    st.session_state["chain_applied"] = None
    st.session_state.pop("surface_market", None)
    try:
        if is_crypto(stk["market"]):
            df, index_price, asof = fetch_deribit_chain(stk["code"])
            if df.empty:
                raise RuntimeError("Deribit에서 옵션을 받지 못했습니다")
            st.session_state["chain"] = {"kind": "CRYPTO", "df": df, "day": dt.date.today(),
                                         "svc": "Deribit 호가 스냅샷", "error": None,
                                         "S0": index_price, "loaded_at": asof}
        elif is_us(stk["market"]):
            exps = cached_us_expiries(stk["code"])
            quote = fetch_live_quote(stk["code"], stk["market"])
            st.session_state["chain"] = {"kind": "US", "expiries": exps, "day": dt.date.today(),
                                         "S0": quote["price"], "svc": "Yahoo Finance (약 15분 지연)", "error": None}
        else:
            key = st.session_state.get("krx_key", "") or krx_key_default()
            df, day, svc = cached_krx_options(key, stk["name"], stk["market"])
            st.session_state["chain"] = {"kind": "KRX", "df": df, "day": day, "svc": f"KRX Open API ({svc})",
                                         "error": None}
    except Exception as e:  # noqa: BLE001
        st.session_state["chain"] = {"error": str(e)}


def chain_slice(ch, stk, exp_key, right):
    """선택한 만기·권리의 옵션 표, 기준 기초자산 가격과 그 날짜"""
    if ch["kind"] == "US":
        df = cached_us_chain(stk["code"], exp_key)
        return df[df["권리"] == right].copy(), float(ch["S0"]), ch["day"]
    if ch["kind"] == "CRYPTO":
        df = ch["df"]
        sub = df[(df["만기월"] == exp_key) & (df["권리"] == right)].copy()
        return sub, ch["S0"], ch["day"]
    df = ch["df"]
    sub = df[(df["만기월"] == exp_key) & (df["권리"] == right)].copy()
    S0, sday = close_on(stk["close"], ch["day"])
    return sub, S0, sday


def apply_chain(ym, right, include_zero):
    """선택한 만기·권리의 시세로 사이드바 조건과 비교 입력칸을 채운다"""
    ch, stk = st.session_state["chain"], st.session_state["stock"]
    sub, S0, sday = chain_slice(ch, stk, ym, right)
    sub = sub[sub["종가"] > 0]
    if ch["kind"] == "CRYPTO":
        sub = sub[np.isfinite(sub["기초자산(선물)"]) & (sub["기초자산(선물)"] > 0)]
        if not sub.empty and sub["만기시각"].iloc[0] <= dt.datetime.now(dt.timezone.utc):
            st.session_state["chain_applied"] = {"error": "이미 만기된 옵션입니다. 옵션 시세를 다시 불러오세요."}
            return
    if not include_zero:
        sub = sub[sub["거래량"] > 0]
    if ch["kind"] in ("US", "CRYPTO"):       # 행사가격이 매우 많아서 현재가 ±25% 안만 사용
        sub = sub[(sub["K"] > S0 * 0.75) & (sub["K"] < S0 * 1.25)]
    if sub.empty:
        st.session_state["chain_applied"] = {"error": "가격이 있는 행사가격이 없습니다"}
        return
    expiry = sub["만기일"].iloc[0]
    days = days_to_expiry(sub, ch)
    atm = sub.iloc[int((sub["K"] - S0).abs().argmin())]
    st.session_state["live"] = False                    # 옵션은 그날 종가이므로 주가도 그날 종가로 고정
    st.session_state["S"] = float(S0)
    st.session_state["T"] = days / 365
    if ch["kind"] == "CRYPTO":
        st.session_state.pop("q_pct_manual", None)
        st.session_state.pop("r_pct_manual", None)
        st.session_state["r_pct"] = float(np.log(atm["기초자산(선물)"] / S0) / (days / 365) * 100)
        st.session_state["q_pct"] = 0.0
    st.session_state["K"] = float(atm["K"])
    st.session_state["opt_label"] = "콜" if right == "call" else "풋"
    st.session_state["style_label"] = "유럽형"           # 국내 옵션과 S&P 500(SPX)은 유럽형. 미국 개별주식은 아래 안내 참고
    st.session_state["mkt_price"] = float(atm["종가"])
    st.session_state["mkt_table"] = "\n".join(f"{k:g}\t{p:g}" for k, p in zip(sub["K"], sub["종가"]))
    st.session_state["chain_applied"] = {"day": ch["day"], "sday": sday, "S0": S0, "expiry": expiry, "days": days,
                                         "right": right, "n": len(sub), "K": float(atm["K"]), "error": None,
                                         "kind": ch["kind"]}


@st.cache_data(show_spinner="격자를 푸는 중...", max_entries=6)
def cached_fd(S, K, T, r, sigma, q, option, method, american, M, N, mult):
    t0 = time.perf_counter()
    g = fd_grid(S, K, T, r, sigma, q, option, method, american, M, N, mult)
    g["ms"] = (time.perf_counter() - t0) * 1000
    return g


def us_market_iv_points(code, expiries, spot, day, r, q):
    """미국 옵션의 양방향 호가 중간값 → 만기·행사가별 유럽형 환산 IV."""
    valid = sorted({e for e in expiries if 2 <= (dt.date.fromisoformat(e) - day).days <= 400})
    picks = [valid[i] for i in np.linspace(0, len(valid) - 1, min(6, len(valid))).round().astype(int)]
    points, errors = [], []
    for expiry in picks:
        try:
            chain = cached_us_chain(code, expiry)
        except Exception:
            errors.append(expiry)
            continue
        if chain.empty:
            errors.append(expiry)
            continue
        days = (dt.date.fromisoformat(expiry) - day).days
        bids, asks = chain["매수호가"], chain["매도호가"]
        eligible = (bids > 0) & (asks >= bids) & chain["K"].between(spot * 0.7, spot * 1.3)
        quotes = otm_smile(chain[eligible], spot * np.exp((r - q) * days / 365))
        for strike, bid, ask, right in zip(quotes["K"], quotes["매수호가"], quotes["매도호가"], quotes["권리"]):
            iv = implied_vol((bid + ask) / 2, spot, strike, days / 365, r, q, right)
            if np.isfinite(iv):
                points.append((float(strike), days, float(iv * 100), expiry, right, float(bid), float(ask)))
    return points, errors


def hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r_, g_, b_ = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r_},{g_},{b_},{alpha})"


def base_layout(fig, x_title, y_title, height=420):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    return fig


def show_strategy():
    st.title("옵션 전략 손익")
    st.caption("콜과 풋을 각각 1계약 매수하고 같은 만기까지 보유하는 시나리오입니다. "
               "초기 행사가와 프리미엄은 예시이며 모든 금액은 포인트 기준입니다.")

    left, right = st.columns(2)
    spot = left.number_input("기준 지수", min_value=0.01, value=351.2, step=0.1)
    strategy = right.radio("매수 전략", ["스트래들", "스트랭글"], horizontal=True, key="strategy_kind")
    with st.expander("후보 행사가 편집"):
        strike_text = st.text_input(
            "같은 만기의 행사가를 쉼표로 구분해 입력",
            value="340, 342.5, 345, 347.5, 350, 352.5, 355, 357.5, 360",
        )

    try:
        strikes = sorted({float(item.strip()) for item in strike_text.split(",")})
        if any(not np.isfinite(strike) or strike <= 0 for strike in strikes):
            raise ValueError
    except ValueError:
        st.error("행사가는 양수만 입력해 주세요. 예시 347.5, 350, 352.5")
        return

    below = [strike for strike in strikes if strike < spot]
    above = [strike for strike in strikes if strike > spot]
    if strategy == "스트래들":
        nearest = min(strikes, key=lambda strike: abs(strike - spot))
        candidates = [nearest] if nearest == spot else (
            below[-1:] + above[:1]
        )
        with st.expander("스트래들 행사가 조절"):
            call_strike = put_strike = st.selectbox(
                "콜·풋 공통 행사가", candidates, index=candidates.index(nearest),
                format_func=lambda strike: f"{strike:g}",
                key=f"straddle_strike_{tuple(candidates)}_{nearest}",
            )
    else:
        if not below or not above:
            st.info("스트랭글을 구성하려면 후보 목록에 기준 지수보다 낮은 행사가와 높은 행사가가 모두 필요합니다.")
            return
        put_strike = left.selectbox("OTM 풋 행사가", below[::-1], format_func=lambda strike: f"{strike:g}")
        call_strike = right.selectbox("OTM 콜 행사가", above, format_func=lambda strike: f"{strike:g}")

    st.write(f"풋 **{put_strike:g}** 매수 · 콜 **{call_strike:g}** 매수")
    put_col, call_col = st.columns(2)
    put_premium = put_col.number_input(
        "풋 매수 프리미엄", min_value=0.0, value=3.0, step=0.1,
        key=f"put_premium_{strategy}_{put_strike}",
    )
    call_premium = call_col.number_input(
        "콜 매수 프리미엄", min_value=0.0, value=4.0, step=0.1,
        key=f"call_premium_{strategy}_{call_strike}",
    )

    cost = call_premium + put_premium
    lower = put_strike - cost
    upper = call_strike + cost
    cost_col, loss_col, break_col = st.columns(3)
    cost_col.metric("총 진입 비용", f"{cost:,.2f}p")
    loss_col.metric("최대 손실액", f"{cost:,.2f}p")
    if cost == 0:
        breakeven = f"{put_strike:,.2f}~{call_strike:,.2f}" if put_strike != call_strike else f"{call_strike:,.2f}"
    else:
        breakeven = f"{lower:,.2f} / {upper:,.2f}" if lower >= 0 else f"{upper:,.2f}"
    break_col.metric("만기 손익분기", breakeven)

    padding = 0.15 * spot
    lo = max(0.0, min(lower, spot) - padding)
    hi = max(upper, spot) + padding
    terminal = np.unique(np.r_[np.linspace(lo, hi, 200), put_strike, call_strike])
    profit = payoff(terminal, call_strike, "call") + payoff(terminal, put_strike, "put") - cost
    fig = go.Figure(go.Scatter(x=terminal, y=profit, name="만기 순손익", mode="lines"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    if lower >= 0:
        fig.add_vline(x=lower, line_dash="dot")
    if upper != lower:
        fig.add_vline(x=upper, line_dash="dot")
    st.plotly_chart(base_layout(fig, "만기 지수", "순손익 (p)"), use_container_width=True)
    st.caption("순손익은 콜·풋의 만기 지급액 합계에서 매수 프리미엄을 뺀 값입니다. 수수료는 제외합니다.")


if st.sidebar.radio("분석 화면", ["가격모형 비교", "전략 손익"], key="analysis_screen") == "전략 손익":
    show_strategy()
    st.stop()


# ---------------------------------------------------------------
# 사이드바: 옵션 조건
# ---------------------------------------------------------------
with st.sidebar:
    st.radio("수치 입력 방식", ["직접 입력", "슬라이더"], horizontal=True, key="sidebar_input_mode")
    st.header("미국 주식 옵션")
    query = st.text_input("종목명 또는 티커", key="query", placeholder="예: AAPL, 엔비디아")
    term = query.strip().casefold()
    suggestions = [code for code, name in US_OPTION_EXAMPLES.items()
                   if term in code.casefold() or term in name.casefold()]
    if suggestions:
        st.pills(
            "검색 결과" if term else "예시 종목",
            suggestions, format_func=lambda code: f"{code} · {US_OPTION_EXAMPLES[code]}",
            key="us_option_pick", on_change=load_us_option_stock,
        )
        if st.session_state.get("load_error") and st.session_state.get("us_option_pick"):
            st.button("종목 다시 불러오기", on_click=load_us_option_stock)
    else:
        st.caption("지원 종목은 AAPL, MSFT, NVDA, TSLA, AMZN입니다.")
    if st.session_state.get("stock"):
        st.toggle("실시간 시세 반영", key="live", on_change=live_toggled,
                  help="켜 두면 현재가를 주기적으로 다시 받아 모든 계산을 새로 합니다. 장 마감 후에는 마지막 체결가가 유지됩니다.")
        if st.session_state.get("live"):
            sidebar_number("갱신 주기 (초)", "live_every", 30, min_value=15, max_value=120, step=1)
        st.button("예시 값으로 되돌리기", on_click=clear_stock)
    live = bool(st.session_state.get("stock") and st.session_state.get("live"))

    st.header("옵션 조건")
    option_label = st.radio("옵션 종류", options=["콜", "풋"], horizontal=True, key="opt_label")
    style_label = st.radio("행사 방식", options=["유럽형", "미국형"], horizontal=True, key="style_label")
    if live:
        S = float(st.session_state.get("live_price") or st.session_state["S"])
        st.metric("현재 주가 S (실시간)", f"{S:,.2f}" if index_loaded() else f"{S:,.0f}")
    else:
        S = st.number_input("현재 주가 S", min_value=1.0, step=1.0, key="S")
    K = st.number_input("행사가격 K", min_value=1.0, step=1.0, key="K")
    T = st.number_input("만기 T (년)", min_value=0.0, max_value=5.0, step=0.01, format="%.8f", key="T",
                        help="30일이면 30/365 ≈ 0.082")
    st.caption(f"= 약 {T * 365:.0f}일")
    if is_crypto(loaded_market()):
        r = sidebar_number("모형 금리 r (%)", "r_pct", DEFAULTS["r_pct"], step=0.01, format="%.6f") / 100
    else:
        r = sidebar_number("무위험이자율 r (%)", "r_pct", DEFAULTS["r_pct"], min_value=0.0, max_value=10.0, step=0.01) / 100
    sigma = sidebar_number("변동성 σ (%)", "sigma_pct", DEFAULTS["sigma_pct"], min_value=5.0, max_value=150.0, step=0.1) / 100
    q = sidebar_number("배당수익률 q (%)", "q_pct", DEFAULTS["q_pct"], min_value=0.0, max_value=10.0, step=0.01) / 100

    with st.expander("헤스톤 모형 설정"):
        st.caption("헤스톤은 변동성도 무작위로 움직인다고 보는 모형입니다. 기본값은 주식에서 흔히 쓰는 수준입니다.")
        if st.checkbox("현재·장기 변동성을 위의 σ와 같게", value=True, key="h_link"):
            h_v0 = h_theta = sigma**2
        else:
            h_v0 = (sidebar_number("현재 변동성 √v₀ (%)", "h_v0_pct", float(round(sigma * 100, 1)), min_value=5.0, max_value=150.0, step=0.1) / 100) ** 2
            h_theta = (sidebar_number("장기 평균 변동성 √θ (%)", "h_theta_pct", float(round(sigma * 100, 1)), min_value=5.0, max_value=150.0, step=0.1) / 100) ** 2
        h_kappa = sidebar_number("평균회귀 속도 κ", "h_kappa", 2.0, min_value=0.1, max_value=10.0, step=0.1, help="변동성이 장기 평균으로 돌아가는 속도")
        h_xi = sidebar_number("변동성의 변동성 ξ", "h_xi", 0.5, min_value=0.01, max_value=2.0, step=0.01, help="0에 가까우면 블랙-숄즈와 같아집니다")
        h_rho = sidebar_number("주가·변동성 상관계수 ρ", "h_rho", -0.7, min_value=-0.99, max_value=0.99, step=0.01,
                          help="음수면 주가가 떨어질 때 변동성이 커집니다 (주식시장에서 흔한 현상)")

    st.header("계산 설정")
    steps = sidebar_number("이항모형 단계 수 N", "binomial_steps", 200, min_value=1, max_value=1000, step=1)
    n_paths = sidebar_number("몬테카를로 경로 수", "mc_n_paths", 50_000,
                             min_value=1_000, max_value=500_000, step=1_000)
    antithetic = st.checkbox("대조변수 기법 사용 (Z와 −Z를 짝지어 뽑기)", value=True)
    seed = int(st.number_input("난수 시드", min_value=0, max_value=9999, value=42, step=1))

if T <= 0:
    st.info("만기는 0보다 큰 값으로 설정하세요.")
    st.stop()

option = "call" if option_label == "콜" else "put"
american = style_label == "미국형"
args = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
HP = dict(v0=h_v0, kappa=h_kappa, theta=h_theta, xi=h_xi, rho=h_rho)
HP_KEY = tuple(sorted(HP.items()))      # 캐시용
dec = 2 if S >= 1000 else 4          # 주가가 큰 한국 종목은 소수 둘째 자리까지만


def fmt(x):
    return f"{x:,.{dec}f}"

# ---------------------------------------------------------------
# 머리말
# ---------------------------------------------------------------
st.title("📈 옵션 가격결정 비교기")
st.markdown(
    "**미래 주가는 아무도 모르는데, 옵션 가격은 어떻게 하나로 정해질까?**  \n"
    "전혀 다른 세 가지 방법 — **블랙-숄즈**(공식), **이항모형**(동전 던지기 나무), "
    "**몬테카를로**(미래를 수만 번 시뮬레이션) — 으로 계산해 보고 같은 답이 나오는지 확인합니다. "
    "실무에서 쓰는 **헤스톤 모형**(변동성도 움직이는 모형)과도 비교합니다."
)

# ---------------------------------------------------------------
# 불러온 종목 정보
# ---------------------------------------------------------------
if st.session_state.get("load_error"):
    st.error(st.session_state["load_error"] + "  \n사이드바에서 값을 직접 입력해도 계산은 됩니다.")

stock = st.session_state.get("stock")
if stock:
    with st.container(border=True):
        stock_label = stock["name"] if is_crypto(stock["market"]) else f"{stock['name']} ({stock['code']})"
        st.subheader(f"{stock_label} 기준 옵션")
        m1, m2, m3, m4 = st.columns(4)
        if live:
            m1.metric("현재 지수 (실시간)" if index_loaded() else "현재 가격 (실시간)" if is_crypto(loaded_market())
                      else "현재 주가 (실시간)", px(S))
            m1.caption("아래 실시간 시세 줄 참고")
        else:
            m1.metric("현재 지수" if index_loaded() else "현재 가격" if is_crypto(stock["market"]) else "현재 주가",
                      px(stock["price"]))
            if is_crypto(stock["market"]) and stock.get("price_time"):
                basis = "체결" if stock["price_source"].startswith("Coinbase") else "조회"
                when = f"{stock['price_time']:%Y-%m-%d %H:%M} KST {basis}"
            else:
                when = (f"{stock['price_time']:%Y-%m-%d %H:%M} 체결" if stock.get("price_time")
                        else f"{stock['asof']:%Y-%m-%d} 일봉" if is_crypto(stock["market"])
                        else f"{stock['asof']:%Y-%m-%d} 종가")
            m1.caption(f"{when} · {stock['price_source']}")
        q_manual = st.session_state.get("q_pct_manual", False)
        r_manual = st.session_state.get("r_pct_manual", False)
        m2.metric("배당수익률 q", f"{q * 100:.2f}%")
        if q_manual:
            m2.caption("직접 입력")
        elif stock.get("q") is None:
            m2.caption("기본값 · 사이드바에서 조정")
        else:
            m2.caption(stock.get("q_source") if is_crypto(stock["market"]) else "최근 1년 주당배당금 합계 ÷ 현재가")

        m3.metric("모형 금리 r" if is_crypto(stock["market"]) else "무위험이자율 r", f"{r * 100:.2f}%")
        if r_manual:
            m3.caption("직접 입력")
        elif (st.session_state.get("chain_applied") or {}).get("kind") == "CRYPTO":
            m3.caption("옵션 체인의 선도·지수가격으로 계산")
        elif stock.get("r") is None:
            m3.caption("기본값 · 사이드바에서 조정")
        else:
            date = stock["r_date"]
            m3.caption(f"{stock.get('r_source', '')} · {date[:4]}-{date[4:6]}-{date[6:]}")
        m4.metric("변동성 σ (추정)", f"{stock['sigma'] * 100:.1f}%")
        m4.caption(f"과거 1년 일별 수익률로 추정 · {stock.get('history_source', '')}")
        for warning in stock.get("warnings", []):
            if warning.startswith(("지수 배당수익률", "배당 정보를 못")):
                if not q_manual:
                    st.warning("배당수익률을 자동으로 채우지 못했습니다. 사이드바에서 조정할 수 있습니다.")
            elif warning.startswith("무위험이자율을 못"):
                if not r_manual:
                    st.warning("금리를 자동으로 불러오지 못했습니다. 사이드바에서 조정할 수 있습니다.")
            else:
                st.warning(warning)
        st.caption(f"행사가격은 현재가에 가까운 {px(atm_strike(stock['price'], stock['market']))}(등가격)으로 자동 설정했습니다. "
                   "만기와 행사가격은 사이드바에서 정하세요.")

        with st.expander("변동성 σ만 '검색'이 안 되는 이유"):
            st.markdown(
                "주가, 배당, 금리는 시장에서 바로 보이지만 **앞으로의 변동성은 아무도 모릅니다.** "
                "그래서 과거 주가의 흔들림으로 추정합니다: 일별 로그수익률의 표준편차 × √252.  \n"
                "아래처럼 **어느 기간을 보느냐에 따라 σ가 달라지고, 옵션 가격도 따라 달라집니다.** "
                "모형이 정확해도 결과는 입력값을 어떻게 정하느냐에 달려 있습니다."
            )
            vt = stock["vol_table"].copy()
            prices_by_vol = []
            for v_txt in vt["연 변동성 σ"]:
                v_ = float(v_txt.rstrip("%")) / 100
                prices_by_vol.append(fmt(bs_price(S, K, T, r, v_, q, option)) if not american else "-")
            vt[f"이 σ로 계산한 BS {'콜' if option == 'call' else '풋'} 가격"] = prices_by_vol
            st.dataframe(vt, hide_index=True)
            st.line_chart(stock["close"].rename("종가"), height=220)

# ---------------------------------------------------------------
# 실시간 시세: 정해진 주기마다 이 부분만 다시 실행되고, 가격이 바뀌면 전체를 다시 계산
# ---------------------------------------------------------------
@st.cache_data(ttl=10, show_spinner=False)
def cached_crypto_quote(code):
    return fetch_live_quote(code, "CRYPTO")


if live:
    @st.fragment(run_every=st.session_state.get("live_every", 30))
    def live_ticker():
        try:
            qd = cached_crypto_quote(stock["code"]) if is_crypto(stock["market"]) else fetch_live_quote(stock["code"], stock["market"])
        except Exception as e:  # noqa: BLE001
            st.warning(f"실시간 시세를 가져오지 못했습니다 ({e}). 마지막 값 {px(S)}으로 계산합니다.")
            return
        st.session_state["live_quote"] = qd
        status = {"OPEN": "장중", "CLOSE": "장 마감 · 마지막 체결가"}.get(qd["status"], "")
        parts = [f"**{px(qd['price'])}**"]
        if qd.get("change_pct") is not None:
            parts.append(f"전일 대비 {qd['change_pct']:+.2f}%")
        if status:
            parts.append(status)
        if qd.get("time"):
            time_basis = "KST 조회" if qd["source"] == "Deribit 지수" else "KST 체결" if is_crypto(stock["market"]) else "체결"
            parts.append(f"{qd['time']:%H:%M:%S} {time_basis}")
        parts.append(f"{qd['source']} · {st.session_state.get('live_every', 30)}초마다 갱신")
        st.markdown("실시간 시세: " + " · ".join(parts))
        if qd.get("warning"):
            st.caption(qd["warning"])
        prev = st.session_state.get("live_price")
        if prev is None or abs(qd["price"] - prev) > 1e-9:
            st.session_state["live_price"] = qd["price"]
            st.rerun()          # 가격이 바뀌었으면 모든 탭을 새 가격으로 다시 계산

    live_ticker()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["① 가격 비교", "② 수렴 과정", "③ 원리 보기", "④ 델타", "⑤ 시장가격과 비교", "⑥ 유한차분법"])

# ===============================================================
# ① 가격 비교
# ===============================================================
with tab1:
    t0 = time.perf_counter()
    p_bs = None if american else bs_price(**args, option=option)
    t_bs = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_bin = binomial_price(**args, option=option, steps=steps, american=american)
    t_bin = time.perf_counter() - t0

    t0 = time.perf_counter()
    if american:
        p_mc, se_mc = None, None
    else:
        p_mc, se_mc = mc_price(**args, option=option, n_paths=n_paths, antithetic=antithetic, seed=seed)
    t_mc = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_h = None if american else heston_price(S, K, T, r, q=q, option=option, **HP)
    t_h = time.perf_counter() - t0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("블랙-숄즈", NA if p_bs is None else fmt(p_bs))
        st.caption("유럽형 전용 공식" if american else f"계산 시간 {t_bs * 1000:.2f} ms")
    with c2:
        st.metric(
            f"이항모형 (N={steps})",
            fmt(p_bin),
            delta=None if p_bs is None else f"BS 대비 {p_bin - p_bs:+,.{dec}f}",
            delta_color="off",
        )
        st.caption(f"계산 시간 {t_bin * 1000:.2f} ms")
    with c3:
        st.metric(
            f"몬테카를로 ({n_paths:,}개 경로)",
            NA if p_mc is None else fmt(p_mc),
            delta=None if (p_mc is None or p_bs is None) else f"BS 대비 {p_mc - p_bs:+,.{dec}f}",
            delta_color="off",
        )
        st.caption(
            "조기행사 판단이 어려워 이 프로그램에서는 유럽형만 계산"
            if p_mc is None
            else f"95% 신뢰구간 ±{1.96 * se_mc:.4f} · 계산 시간 {t_mc * 1000:.1f} ms"
        )
    with c4:
        st.metric(
            "헤스톤 (확률변동성)",
            NA if p_h is None else fmt(p_h),
            delta=None if (p_h is None or p_bs is None) else f"BS 대비 {p_h - p_bs:+,.{dec}f}",
            delta_color="off",
        )
        st.caption("유럽형만 계산" if p_h is None else f"다른 모형이라 차이가 나는 게 정상 · {t_h * 1000:.1f} ms")

    if american:
        st.info(
            "**미국형 옵션**은 만기 전 언제든 행사할 수 있어서, 매 시점마다 '지금 행사할까, 기다릴까'를 "
            "판단해야 합니다. 나무의 각 마디에서 이 판단을 할 수 있는 **이항모형만** 바로 계산할 수 있어요. "
            "→ 공식이 있는 방법(블랙-숄즈)이 항상 만능은 아니라는 점!"
        )
        eu = binomial_price(**args, option=option, steps=steps, american=False)
        st.write(
            f"같은 조건의 유럽형 가격은 **{fmt(eu)}**, 미국형은 **{fmt(p_bin)}** → "
            f"조기행사 권리의 가치 = **{fmt(p_bin - eu)}**"
        )
    else:
        st.subheader("검증: 풋콜패리티")
        st.markdown(
            "어떤 모형이든 맞게 계산했다면 **C − P = S·e<sup>−qT</sup> − K·e<sup>−rT</sup>** 가 성립해야 합니다.",
            unsafe_allow_html=True,
        )
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        c_bs, p_bs2 = bs_price(**args, option="call"), bs_price(**args, option="put")
        c_bin = binomial_price(**args, option="call", steps=steps)
        p_bin2 = binomial_price(**args, option="put", steps=steps)
        c_mc, _ = mc_price(**args, option="call", n_paths=n_paths, antithetic=antithetic, seed=seed)
        p_mc2, _ = mc_price(**args, option="put", n_paths=n_paths, antithetic=antithetic, seed=seed)
        c_h = heston_price(S, K, T, r, q=q, option="call", **HP)
        p_h2 = heston_price(S, K, T, r, q=q, option="put", **HP)
        rows = []
        for name, c, p in [("블랙-숄즈", c_bs, p_bs2), ("이항모형", c_bin, p_bin2), ("몬테카를로", c_mc, p_mc2),
                           ("헤스톤", c_h, p_h2)]:
            rows.append({
                "방법": name,
                "콜 C": round(c, 4),
                "풋 P": round(p, 4),
                "C − P": round(c - p, 4),
                "S·e^(−qT) − K·e^(−rT)": round(rhs, 4),
                "차이": f"{put_call_parity_gap(c, p, S, K, T, r, q):.2e}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            "블랙-숄즈와 이항모형은 차이가 사실상 0, 몬테카를로는 무작위 오차만큼 차이가 납니다. "
            "헤스톤은 콜·풋 가격 자체는 블랙-숄즈와 다르지만 C − P는 똑같이 나옵니다. "
            "풋콜패리티는 어떤 모형을 쓰든 성립해야 하는 무차익 조건이기 때문입니다."
        )

        st.subheader("헤스톤 모형: 변동성도 움직인다면")
        h_mc, h_se = cached_heston_mc(S, K, T, r, q, option, HP_KEY, seed)
        hc1, hc2, hc3 = st.columns(3)
        hc1.metric("헤스톤 공식 (푸리에 적분)", fmt(p_h))
        hc2.metric("헤스톤 몬테카를로 (6만 경로)", fmt(h_mc), delta=f"±{1.96 * h_se:,.{dec}f} (95%)", delta_color="off")
        hc3.metric("블랙-숄즈와의 차이", f"{p_h - p_bs:+,.{dec}f}")
        st.caption(
            "공식과 시뮬레이션이라는 전혀 다른 두 방법이 신뢰구간 안에서 같은 값을 내므로 헤스톤 계산도 검증됩니다. "
            "블랙-숄즈 몬테카를로에서 '변동성도 함께 시뮬레이션'하도록 한 줄만 바꾸면 되는 것이 몬테카를로의 장점입니다."
        )

        Ks, ivs = cached_heston_smile(S, T, r, q, HP_KEY)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Ks, y=ivs * 100, mode="lines+markers", name="헤스톤 가격의 내재변동성",
                                 line=dict(color=COLORS["anti"], width=2), marker=dict(size=5)))
        fig.add_hline(y=sigma * 100, line_dash="dash", line_color=COLORS["bs"],
                      annotation_text=f"블랙-숄즈: 모든 행사가격에서 σ = {sigma * 100:.1f}%", annotation_position="top right")
        fig.add_vline(x=S, line_dash="dot", line_color=COLORS["k"], annotation_text="현재 주가")
        st.plotly_chart(base_layout(fig, "행사가격 K", "내재변동성 (%)", height=360))
        st.caption(
            "헤스톤 가격을 블랙-숄즈 공식에 거꾸로 넣어 σ를 구하면 행사가격마다 다른 값이 나옵니다(변동성 스마일·스큐). "
            "실제 시장 옵션 가격도 이런 모양을 보이는데, σ가 하나뿐인 블랙-숄즈로는 설명할 수 없어서 실무에서 헤스톤 같은 모형을 씁니다. "
            "사이드바에서 ρ를 0으로, ξ를 0.01로 바꾸면 곡선이 평평해지며 블랙-숄즈와 같아집니다."
        )

        if st.checkbox("만기별 내재변동성 3D로 보기", key="heston_3d"):
            maturities = tuple(sorted({7 / 365, 14 / 365, 30 / 365, 60 / 365,
                                       90 / 365, 180 / 365, 1.0, T}))
            days = np.array(maturities) * 365
            strikes, iv_surface = cached_heston_surface(S, maturities, r, q, HP_KEY)
            surface = go.Figure(go.Surface(
                x=strikes, y=days, z=iv_surface * 100, colorscale="Viridis",
                colorbar=dict(title="IV (%)"), connectgaps=False,
                hovertemplate="행사가 %{x:,.2f}<br>잔존일수 %{y:.1f}일<br>IV %{z:.2f}%<extra></extra>",
                showscale=True,
            ))
            chain = st.session_state.get("chain") or {}
            if stock and chain.get("kind") == "US":
                market_key = (stock["code"], chain["S0"], chain["day"], r, q)
                if st.button("미국 옵션 호가로 시장 IV 점 가져오기"):
                    with st.spinner("여러 만기의 호가를 조회하는 중..."):
                        st.session_state["surface_market"] = (
                            market_key, *us_market_iv_points(stock["code"], chain["expiries"], chain["S0"], chain["day"], r, q),
                        )
                snapshot = st.session_state.get("surface_market")
                if snapshot and snapshot[0] == market_key:
                    _, points, errors = snapshot
                    if points:
                        market_strike, market_days, market_iv, expiries, rights, bids, asks = zip(*points)
                        surface.add_trace(go.Scatter3d(
                            x=market_strike, y=market_days, z=market_iv, mode="markers",
                            name="Yahoo Finance 시장 IV", marker=dict(color="#f472d0", size=5),
                            customdata=list(zip(expiries, ["콜" if right == "call" else "풋" for right in rights], bids, asks)),
                            hovertemplate=("만기 %{customdata[0]} · %{customdata[1]}<br>행사가 $%{x:,.2f}"
                                           "<br>시장 IV %{z:.2f}%<br>매수 $%{customdata[2]:.2f} / 매도 $%{customdata[3]:.2f}<extra></extra>"),
                        ))
                        st.caption(f"시장 IV는 조회한 기초자산 가격 {chain['S0']:,.2f} 기준입니다. "
                                   "미국형 개별주식 옵션은 유럽형 공식으로 역산한 근사값입니다.")
                    else:
                        st.info("양방향 호가에서 계산할 수 있는 시장 IV가 없습니다.")
                    if errors:
                        st.caption("조회 실패 만기 · " + ", ".join(errors))
            else:
                st.caption("시장 IV를 보려면 사이드바에서 미국 주식 옵션 종목을 선택하세요.")
            surface.update_layout(
                height=550, margin=dict(l=0, r=0, t=15, b=0),
                scene=dict(xaxis_title="행사가 K", yaxis_title="만기까지 남은 일수",
                           zaxis_title="내재변동성 (%)"),
            )
            st.plotly_chart(surface, key="heston_iv_surface")
            st.caption("표면은 헤스톤 모형 IV입니다. 분홍색 점은 Yahoo Finance 양방향 호가의 중간값으로 역산한 시장 IV입니다.")

    with st.expander("네 방법 한 줄 요약"):
        st.markdown(
            "- **블랙-숄즈**: 주가가 연속적으로 무작위하게 움직인다고 보고 유도한 닫힌 공식. 가장 빠르고 정확하지만 유럽형에만 쓸 수 있음\n"
            "- **이항모형**: 주가가 한 기간마다 오르거나 내린다고 보고 나무를 그린 뒤, 만기에서부터 거꾸로 가치를 계산. 단계를 잘게 쪼갤수록 블랙-숄즈에 가까워짐\n"
            "- **몬테카를로**: 미래 주가를 수만 번 무작위로 만들어 보고, 그때의 옵션 수익을 평균 내서 현재가치로 할인. 경로가 많을수록 정확해짐\n"
            "- **헤스톤**: 위 세 방법은 같은 가정(σ 일정)을 다르게 푼 것이고, 헤스톤은 가정 자체를 바꿔 변동성도 무작위로 움직이게 한 모형. 실무에서 쓰는 확률변동성 모형의 대표\n\n"
            "네 방법 모두 **위험중립 세계**(모든 자산의 기대수익률 = 무위험이자율)를 가정한다는 점이 공통점입니다."
        )

# ===============================================================
# ② 수렴 과정
# ===============================================================
with tab2:
    st.subheader("이항모형: 나무를 잘게 쪼갤수록")
    max_n = st.slider("그래프에 표시할 최대 단계 수", min_value=10, max_value=500, value=150, key="max_n")
    n_arr, bin_arr = cached_binomial_convergence(S, K, T, r, sigma, q, option, max_n, american)

    if american:
        ref, ref_name = cached_binomial_price(S, K, T, r, sigma, q, option, 2000, True), "이항모형 N=2000 (참값 근사)"
    else:
        ref, ref_name = bs_price(**args, option=option), "블랙-숄즈"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=n_arr, y=bin_arr, mode="lines+markers", name="이항모형",
                             line=dict(color=COLORS["bin"], width=1), marker=dict(size=3)))
    fig.add_hline(y=ref, line_dash="dash", line_color=COLORS["bs"],
                  annotation_text=f"{ref_name} = {ref:.4f}", annotation_position="top right")
    st.plotly_chart(base_layout(fig, "단계 수 N", "옵션 가격"))
    st.caption(
        "단계 수가 짝수냐 홀수냐에 따라 값이 위아래로 번갈아 튀면서도, 진폭이 점점 줄어들며 한 값으로 모입니다. "
        "동전 던지기를 무한히 잘게 쪼갠 극한이 바로 블랙-숄즈입니다."
    )

    st.divider()
    st.subheader("몬테카를로: 시뮬레이션을 많이 할수록")
    if american:
        st.info("몬테카를로 수렴 그래프는 유럽형 옵션에서만 보여줍니다. 사이드바에서 '유럽형'을 선택하세요.")
    else:
        max_paths = st.select_slider("최대 경로 수", options=[10_000, 50_000, 100_000, 300_000], value=100_000,
                                     key="max_paths")
        res = cached_mc_convergence(S, K, T, r, sigma, q, option, max_paths, seed)
        bs_val = bs_price(**args, option=option)

        fig = go.Figure()
        for key, name, color in [("plain", "일반 몬테카를로", COLORS["mc"]), ("antithetic", "대조변수 기법", COLORS["anti"])]:
            n, mean, se = res[key]
            fig.add_trace(go.Scatter(x=n, y=mean + 1.96 * se, mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=n, y=mean - 1.96 * se, mode="lines", line=dict(width=0),
                                     fill="tonexty", fillcolor=hex_to_rgba(color, 0.18),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=n, y=mean, mode="lines", name=name, line=dict(color=color, width=2)))
        fig.add_hline(y=bs_val, line_dash="dash", line_color=COLORS["bs"],
                      annotation_text=f"블랙-숄즈 = {bs_val:.4f}", annotation_position="top right")
        fig.update_xaxes(type="log")
        st.plotly_chart(base_layout(fig, "경로 수 (로그 눈금)", "추정 가격"))

        se_plain, se_anti = res["plain"][2][-1], res["antithetic"][2][-1]
        m1, m2, m3 = st.columns(3)
        m1.metric("일반 방식 표준오차", f"{se_plain:.4f}")
        m2.metric("대조변수 표준오차", f"{se_anti:.4f}")
        m3.metric("오차 감소", f"{(1 - se_anti / se_plain) * 100:.0f}%")
        st.caption(
            "색 띠는 95% 신뢰구간입니다. 경로를 100배 늘리면 오차는 약 1/10로 줄어듭니다 (오차 ∝ 1/√n). "
            "Z와 −Z를 짝지어 뽑는 대조변수 기법을 쓰면 같은 경로 수로도 오차가 더 작아집니다."
        )

# ===============================================================
# ③ 원리 보기
# ===============================================================
with tab3:
    st.subheader("이항나무: 주가가 동전 던지기로 움직인다면?")
    tree_n = st.slider("나무 단계 수", min_value=1, max_value=6, value=3, key="tree_n")
    tree = binomial_tree(**args, option=option, steps=tree_n, american=american)

    st.markdown(
        f"한 단계마다 주가가 **u = {tree['u']:.4f}배**로 오르거나 **d = {tree['d']:.4f}배**로 내립니다. "
        f"위험중립 상승확률 **p = {tree['p']:.4f}**  \n"
        "① 만기(맨 오른쪽)에서 옵션 가치 = 내재가치  "
        "② 한 칸씩 왼쪽으로 오면서 *p·(위) + (1−p)·(아래)* 를 할인  ③ 맨 왼쪽 값이 오늘의 옵션 가격"
    )

    fig = go.Figure()
    ex, ey = [], []
    for i in range(tree_n):
        for j in range(i + 1):
            for jj in (j, j + 1):
                ex += [i, i + 1, None]
                ey += [i - 2 * j, (i + 1) - 2 * jj, None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cbd5e1", width=1.5),
                             hoverinfo="skip", showlegend=False))

    nx, ny, txt, col = [], [], [], []
    for i in range(tree_n + 1):
        for j in range(i + 1):
            nx.append(i)
            ny.append(i - 2 * j)
            txt.append(f"주가 {tree['stock'][i][j]:,.{0 if S >= 1000 else 2}f}<br><b>옵션 {tree['value'][i][j]:,.{0 if S >= 1000 else 2}f}</b>")
            col.append("#dc2626" if tree["exercised"][i][j] else COLORS["bin"])
    fig.add_trace(go.Scatter(x=nx, y=ny, mode="markers+text", text=txt, textposition="top center",
                             marker=dict(size=12, color=col), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(tickmode="array", tickvals=list(range(tree_n + 1)),
                     ticktext=[f"t={i}" for i in range(tree_n + 1)])
    fig.update_yaxes(visible=False, range=[-tree_n - 1, tree_n + 1.8])
    st.plotly_chart(base_layout(fig, "시점", "", height=380 + 40 * tree_n))
    if american:
        st.caption("🔴 빨간 마디 = 기다리는 것보다 지금 행사하는 게 더 이득인 지점 (조기행사)")

    st.divider()
    st.subheader("몬테카를로: 미래를 여러 번 상상해 보기")
    t_grid, paths = mc_sample_paths(**{k: args[k] for k in ("S", "T", "r", "sigma", "q")}, n_paths=40, seed=seed)

    fig = go.Figure()
    for path in paths:
        fig.add_trace(go.Scatter(x=t_grid, y=path, mode="lines", line=dict(width=1, color=COLORS["mc"]),
                                 opacity=0.35, showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=K, line_dash="dash", line_color=COLORS["k"], annotation_text=f"행사가격 K = {K:g}")
    st.plotly_chart(base_layout(fig, "시간 (년)", "주가", height=360))

    _, end = mc_sample_paths(S=S, T=T, r=r, sigma=sigma, q=q, n_paths=20_000, n_steps=1, seed=seed)
    ST = end[:, -1]
    itm = (ST > K) if option == "call" else (ST < K)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ST[itm], name="수익 발생 (내가격)", marker_color=COLORS["mc"], nbinsx=80))
    fig.add_trace(go.Histogram(x=ST[~itm], name="수익 없음 (외가격)", marker_color="#cbd5e1", nbinsx=80))
    fig.add_vline(x=K, line_dash="dash", line_color=COLORS["k"])
    fig.update_layout(barmode="overlay", hovermode=False)
    st.plotly_chart(base_layout(fig, "만기 주가 S_T", "빈도", height=320))
    st.caption(
        f"2만 번 시뮬레이션 중 **{itm.mean() * 100:.1f}%** 에서 옵션이 수익을 냅니다. "
        "각 시나리오의 수익을 평균 내고 현재가치로 할인한 값이 몬테카를로 가격입니다."
    )

# ===============================================================
# ④ 델타
# ===============================================================
with tab4:
    st.subheader("델타: 주가가 1만큼 오르면 옵션 가격은 얼마나 오를까?")
    st.markdown(
        "델타는 옵션을 헤지할 때 필요한 주식 수이기도 합니다. "
        "예를 들어 델타가 0.6인 콜옵션 1개를 팔았다면, 주식 0.6주를 사 두면 작은 주가 변동에는 손익이 상쇄됩니다."
    )

    if american:
        st.info("블랙-숄즈 델타는 유럽형 기준입니다. 아래 곡선은 비교를 위해 유럽형으로 그립니다.")

    S_grid = np.linspace(0.5 * K, 1.5 * K, 200)
    fig = go.Figure()
    t_list = sorted({round(T, 4), round(T / 4, 4), 0.02}, reverse=True)
    shades = ["#1e3a8a", "#3b82f6", "#93c5fd"]
    for t_val, color in zip(t_list, shades):
        fig.add_trace(go.Scatter(x=S_grid, y=bs_delta(S_grid, K, t_val, r, sigma, q, option),
                                 mode="lines", name=f"만기까지 {t_val:g}년", line=dict(color=color, width=2)))
    fig.add_vline(x=K, line_dash="dash", line_color=COLORS["k"], annotation_text="K")
    fig.add_vline(x=S, line_dash="dot", line_color=COLORS["bin"], annotation_text="현재 S")
    st.plotly_chart(base_layout(fig, "주가 S", "델타"))
    st.caption(
        "만기가 다가올수록 곡선이 계단처럼 가팔라집니다. 행사가격 근처에서는 주가가 조금만 움직여도 "
        "델타가 크게 바뀌어서 헤지가 어려워집니다 (이 기울기가 감마)."
    )

    d_bs = bs_delta(**args, option=option)
    d_bin = binomial_delta(**args, option=option, steps=1000, american=american)
    c1, c2 = st.columns(2)
    c1.metric("블랙-숄즈 델타 (공식)", NA if american else f"{d_bs:.4f}")
    c2.metric("이항모형 델타 (주가를 살짝 움직여 계산)", f"{d_bin:.4f}")

# ===============================================================
# ⑤ 시장가격과 비교
# ===============================================================
with tab5:
    st.subheader("옵션 시세 불러오기")
    if not stock:
        st.info("사이드바에서 미국 주식 옵션 종목을 선택하세요.")
    else:
        us_mode = is_us(stock["market"])
        crypto_mode = is_crypto(stock["market"])
        want_kind = "CRYPTO" if crypto_mode else "US" if us_mode else "KRX"
        if crypto_mode:
            st.markdown(
                f"**{stock['name']}** 옵션을 Deribit 공개 API에서 조회합니다. "
                "조회 시점의 지수가격으로 프리미엄을 달러로 환산합니다."
            )
            st.button("Deribit에서 코인 옵션 시세 불러오기", on_click=load_krx_chain)
        elif us_mode:
            st.markdown(
                f"**{stock['name']}** 옵션 체인을 Yahoo Finance에서 받아옵니다. **인증키가 필요 없고**, 약 15분 지연 시세입니다. "
                "가격은 매수·매도 호가의 중간값(호가가 없으면 마지막 체결가)을 씁니다."
            )
            st.button("Yahoo Finance에서 옵션 시세 불러오기", on_click=load_krx_chain)
        else:
            st.markdown(
                f"**{stock['name']}** 옵션의 행사가격별 종가를 KRX Open API(무료, 인증키 필요)에서 받아옵니다. "
                "전 영업일 장 마감 기준이며, 거래가 적은 행사가격도 포함할 수 있습니다."
            )
            st.text_input("KRX Open API 인증키", key="krx_key", type="password",
                          help="openapi.krx.co.kr 가입 → 인증키 신청 → 파생상품 '옵션 일별매매정보'(주식옵션이면 '주식옵션 일별매매정보')"
                               " 서비스 이용신청. 배포 사이트에서는 Secrets에 KRX_API_KEY로 넣어도 됩니다.")
            st.button("KRX 옵션 시세 불러오기", on_click=load_krx_chain)
        ch = st.session_state.get("chain")
        if ch and not ch.get("error") and ch.get("kind") != want_kind:
            ch = None                         # 다른 시장의 체인이 남아 있으면 숨김
        if ch and ch.get("error"):
            st.error(f"옵션 시세를 불러오지 못했습니다: {ch['error']}  \n아래에 시장가격을 직접 입력해도 비교할 수 있습니다.")
        elif ch:
            cc1, cc2, cc3 = st.columns(3)
            if ch["kind"] == "CRYPTO":
                cdf = ch["df"]
                st.caption(f"{ch['loaded_at'] + dt.timedelta(hours=9):%Y-%m-%d %H:%M} KST 조회 · {ch['svc']} · 옵션 {len(cdf)}종목 · "
                           "다시 누르면 최신 시세로 갱신")
                exp_opts = list(dict.fromkeys(cdf["만기월"]))       # 만기 시각 순

                def exp_label(e):
                    t = cdf.loc[cdf["만기월"] == e, "만기시각"].iloc[0]
                    hrs = (t - dt.datetime.now(dt.timezone.utc)).total_seconds() / 3600
                    left = f"{hrs:.0f}시간 남음" if hrs < 48 else f"{hrs / 24:.0f}일 남음"
                    kst = t + dt.timedelta(hours=9)
                    return f"{kst:%Y-%m-%d %H:%M} KST ({left})"
            elif ch["kind"] == "US":
                st.caption(f"{ch['day']:%Y-%m-%d} · {ch['svc']} · 불러올 때 기초자산 {px(ch['S0'])} · 만기 {len(ch['expiries'])}개")
                exp_opts = ch["expiries"]

                def exp_label(e):
                    d = dt.date.fromisoformat(e)
                    return f"{d:%Y-%m-%d} ({(d - ch['day']).days}일 남음)"
            else:
                cdf = ch["df"]
                st.caption(f"{ch['day']:%Y-%m-%d} 종가 기준 · {ch['svc']} · 월물 옵션 {len(cdf)}종목")
                exp_opts = sorted(cdf["만기월"].unique())

                def exp_label(y):
                    return f"{y[:4]}년 {int(y[4:])}월물 (최종거래일 {second_thursday(int(y[:4]), int(y[4:])):%m/%d})"
            ym = cc1.selectbox("만기", options=exp_opts, key="chain_exp", format_func=exp_label)
            right_lbl = cc2.radio("권리", options=["콜", "풋"], horizontal=True, key="chain_right")
            incl0 = cc3.checkbox("거래량 0인 행사가격도 포함", value=True, key="chain_zero")
            right = "call" if right_lbl == "콜" else "put"
            try:
                sub, S0, sday = chain_slice(ch, stock, ym, right)
            except Exception as e:  # noqa: BLE001
                st.error(f"이 만기의 옵션 시세를 불러오지 못했습니다: {e}")
                sub, S0, sday = pd.DataFrame(), S, ch["day"]
            if not sub.empty:
                if not incl0:
                    sub = sub[sub["거래량"] > 0]
                if ch["kind"] in ("US", "CRYPTO"):
                    sub = sub[(sub["K"] > S0 * 0.75) & (sub["K"] < S0 * 1.25)]
            if sub.empty:
                st.info("조건에 맞는 행사가격이 없습니다.")
            else:
                days_c = days_to_expiry(sub, ch)
                T_c = days_c / 365
                if ch["kind"] == "CRYPTO":
                    forwards = sub["기초자산(선물)"].where(sub["기초자산(선물)"] > 0)
                    rates = np.log(forwards / S0) / T_c
                    sub["우리 계산 내재변동성"] = [
                        implied_vol(p, S0, k, T_c, rate, 0.0, right)
                        if p > 0 and np.isfinite(rate) else np.nan
                        for k, p, rate in zip(sub["K"], sub["마크가격 (USD)"], rates)
                    ]
                else:
                    sub["우리 계산 내재변동성"] = [
                        implied_vol(p, S0, k, T_c, r, q, right) if p > 0 else np.nan
                        for k, p in zip(sub["K"], sub["종가"])
                    ]
                src_iv = {"US": "Yahoo 내재변동성", "CRYPTO": "Deribit 내재변동성"}.get(ch["kind"], "KRX 내재변동성")
                cols = {
                    "행사가격": sub["K"].map(lambda x: f"{x:,.2f}" if (index_loaded() or us_mode or crypto_mode) else f"{x:,.0f}"),
                    {"US": "가격 (중간호가)", "CRYPTO": "가격 (USD)"}.get(ch["kind"], "종가"):
                        sub["종가"].map(lambda x: "-" if np.isnan(x) else f"{x:,.2f}"),
                }
                if ch["kind"] == "CRYPTO":
                    cols[f"{stock['code']} 단위"] = [f"{c:.4f} ({b})" for c, b in zip(sub["코인 단위 가격"], sub["가격 기준"])]
                if ch["kind"] in ("US", "CRYPTO"):
                    cols["매수호가 / 매도호가 (USD)"] = [
                        " / ".join(f"{v:,.2f}" if v > 0 else "–" for v in (bid, ask))
                        for bid, ask in zip(sub["매수호가"], sub["매도호가"])
                    ]
                cols.update({
                    "거래량": sub["거래량"].map(lambda x: "-" if np.isnan(x) else f"{x:,.0f}"),
                    "미결제": sub["미결제"].map(lambda x: "-" if np.isnan(x) else f"{x:,.0f}"),
                    src_iv: sub["제공 내재변동성"].map(lambda x: "-" if np.isnan(x) else f"{x * 100:.1f}%"),
                    "우리 계산 내재변동성": sub["우리 계산 내재변동성"].map(lambda x: "-" if np.isnan(x) else f"{x * 100:.1f}%"),
                })
                view = pd.DataFrame(cols)
                st.dataframe(view, hide_index=True, height=min(420, 38 + 35 * len(view)))
                if ch["kind"] == "CRYPTO":
                    basis = f"마크가격, 조회 지수({px(S0)}), 계약별 선도가격에서 구한 금리와 "
                    left_txt = f"{days_c * 24:.0f}시간" if days_c < 2 else f"{days_c:.1f}일"
                else:
                    when = "불러올 때" if ch["kind"] == "US" else f"같은 날({sday:%m/%d})"
                    basis = f"{when} 기초자산 가격({px(S0)})과 사이드바의 r·q, "
                    left_txt = f"{days_c:.0f}일"
                st.caption(
                    f"'우리 계산 내재변동성'은 {basis}만기까지 남은 기간({left_txt})을 넣어 "
                    f"블랙-숄즈를 거꾸로 풀어 구했습니다. 조회 시차와 입력 가정에 따라 제공 IV와 차이가 날 수 있습니다."
                    + (" 미국 개별주식 옵션은 미국형이라 블랙-숄즈 내재변동성은 근사치입니다(배당 없는 콜은 유럽형과 같음)."
                       if (us_mode and not index_loaded()) else "")
                    + (" 행사가격이 많아서 현재가 ±25% 안만 보여줍니다." if (us_mode or crypto_mode) else "")
                    + (" 코인 옵션은 24시간 거래되고, 만기는 UTC 08:00(한국 오후 5시)입니다." if crypto_mode else "")
                )
                st.button("이 만기·권리로 아래 비교에 적용", type="primary", on_click=apply_chain, args=(ym, right, incl0))
        ap = st.session_state.get("chain_applied")
        if ap and ap.get("error"):
            st.warning(ap["error"])
        elif ap and ap.get("kind") == "CRYPTO":
            st.success(
                f"조회 지수 {px(ap['S0'])}와 등가격 근처 계약의 선도-지수 괴리에서 구한 금리를 적용했습니다. "
                f"조회 시점 기준 만기까지 {ap['days']:.1f}일, "
                f"행사가격 {ap['K']:,g}(등가격 근처), 행사가격 {ap['n']}개를 아래 스마일 비교에 넣었습니다."
            )
        elif ap and ap.get("kind") == "US":
            st.success(
                f"적용했습니다. 옵션 시세를 불러온 시점의 기초자산 가격 {px(ap['S0'])}으로 맞추고 실시간 시세는 껐습니다. "
                f"만기 {ap['days']}일({ap['expiry']:%Y-%m-%d}), 행사가격 {ap['K']:,g}(등가격 근처), "
                f"행사가격 {ap['n']}개를 아래 스마일 비교에 넣었습니다."
                + (" 미국 개별주식 옵션은 미국형이지만, 스마일 비교를 위해 유럽형으로 계산합니다. 사이드바에서 미국형으로 바꾸면 "
                   "이항모형으로 조기행사 가치까지 반영한 가격을 볼 수 있습니다." if not index_loaded() else "")
            )
        elif ap:
            st.success(
                f"적용했습니다. 옵션 가격이 {ap['day']:%Y-%m-%d} 종가라서 기초자산도 같은 날 종가 {px(ap['S0'])}로 맞추고 "
                f"실시간 시세는 껐습니다. 만기 {ap['days']}일(최종거래일 {ap['expiry']:%m/%d}), "
                f"행사가격 {ap['K']:,g}(등가격 근처), 행사가격 {ap['n']}개를 아래 스마일 비교에 넣었습니다."
            )
    st.divider()

    kind_txt = f"{'미국형' if american else '유럽형'} {'콜' if option == 'call' else '풋'}"
    st.subheader("실제 시장 옵션 가격과 이론가 비교")
    st.markdown(
        "위에서 불러와 적용하거나, 증권사 앱(HTS·MTS)·KRX 정보데이터시스템에서 본 가격을 직접 입력하세요. "
        f"지금 사이드바 조건(**{kind_txt}**, 행사가격 **{K:,g}**, 만기 **{T * 365:.0f}일**)과 같은 옵션의 가격이어야 합니다."
    )
    st.caption(
        "국내 개별주식옵션은 거래가 적어 호가가 비어 있거나 가격이 오래된 경우가 많습니다. "
        "비교가 잘 되는 건 코스피200 옵션, 그리고 거래가 많은 미국 대형주·S&P 500 옵션입니다."
    )

    st.session_state.setdefault("mkt_price", 0.0)
    mkt = st.number_input("시장 옵션 가격", min_value=0.0, step=1.0 if (S >= 1000 and not index_loaded()) else 0.01,
                          format="%.2f", key="mkt_price")
    if mkt <= 0:
        st.info("시장 옵션 가격을 입력하면 네 가지 이론가와의 차이, 그리고 시장가격에 담긴 변동성(내재변동성)을 보여줍니다.")
    else:
        theo = [("블랙-숄즈", p_bs), (f"이항모형 ({steps}단계)", p_bin), ("몬테카를로", p_mc), ("헤스톤", p_h)]
        rows_cmp = []
        for nm, val in theo:
            if val is None:
                rows_cmp.append({"방법": nm, "이론가": NA, "시장가 − 이론가": "-", "차이 (%)": "-"})
            else:
                rows_cmp.append({"방법": nm, "이론가": fmt(val), "시장가 − 이론가": f"{mkt - val:+,.{dec}f}",
                                 "차이 (%)": f"{(mkt - val) / val * 100:+.1f}%" if val else "-"})
        iv = implied_vol(mkt, S, K, T, r, q, option)
        i1, i2, i3 = st.columns(3)
        i1.metric("시장 옵션 가격", fmt(mkt))
        i2.metric("시장의 내재변동성", "계산 불가" if np.isnan(iv) else f"{iv * 100:.1f}%",
                  delta=None if np.isnan(iv) else f"입력 σ 대비 {(iv - sigma) * 100:+.1f}%p", delta_color="off")
        i3.metric("입력한 변동성 σ", f"{sigma * 100:.1f}%")
        st.dataframe(pd.DataFrame(rows_cmp), hide_index=True)

        if np.isnan(iv):
            fs, fk = S * np.exp(-q * T), K * np.exp(-r * T)
            lo_b, hi_b = (max(fs - fk, 0), fs) if option == "call" else (max(fk - fs, 0), fk)
            st.warning(f"이 가격을 설명하는 변동성이 없습니다. 무차익 조건상 이 옵션 가격은 {fmt(lo_b)} ~ {fmt(hi_b)} "
                       "사이여야 합니다. 콜·풋, 행사가격, 만기가 사이드바 조건과 같은지 확인하세요.")
        else:
            gap_pp = (iv - sigma) * 100
            if abs(gap_pp) < 0.5:
                verdict = "입력한 σ로 계산한 이론가와 시장가격이 **거의 같습니다**. 시장의 예상 변동성이 과거와 비슷하다는 뜻입니다."
            elif gap_pp > 0:
                verdict = ("입력한 σ로 계산한 이론가보다 시장 옵션이 **비쌉니다**. "
                           "시장은 과거보다 **앞으로 더 크게 움직일 것**이라고 보고 있다는 뜻입니다.")
            else:
                verdict = ("입력한 σ로 계산한 이론가보다 시장 옵션이 **쌉니다**. "
                           "시장은 과거보다 **앞으로 덜 움직일 것**이라고 보고 있다는 뜻입니다.")
            st.markdown(f"시장가격을 블랙-숄즈에 거꾸로 넣으면 σ = **{iv * 100:.1f}%** 가 나옵니다. " + verdict)
            if american:
                st.caption("미국형은 조기행사 가치가 있어 블랙-숄즈 내재변동성은 근사치입니다.")
        with st.expander("이론가와 시장가가 다른 이유"):
            st.markdown(
                "- **변동성 가정**: 모형은 과거 변동성을 쓰지만, 시장은 앞으로의 변동성을 예상해서 가격을 매깁니다. 차이의 대부분은 여기서 나옵니다.\n"
                "- **호가 스프레드와 유동성**: 거래가 적으면 매수·매도 호가 차이가 크고, 마지막 체결가가 오래된 값일 수 있습니다.\n"
                "- **배당·금리 가정**: 예상 배당이나 할인에 쓰는 금리가 시장 참여자와 다를 수 있습니다.\n"
                "- **모형의 한계**: σ가 일정하다는 가정 자체가 틀렸다는 것이 변동성 스마일로 드러나며, 이 때문에 헤스톤 같은 모형을 씁니다."
            )

    st.divider()
    st.subheader("여러 행사가격 한꺼번에: 시장의 변동성 스마일")
    st.markdown(
        f"같은 만기({T:g}년)의 **{'콜' if option == 'call' else '풋'}** 옵션 가격을 행사가격별로 붙여 넣으세요. "
        "한 줄에 `행사가격 시장가격` 형식이며, 엑셀에서 두 열을 복사해 붙여 넣어도 됩니다."
    )
    example = "\n".join(f"{round_strike(S * m):.0f}\t" for m in (0.9, 0.95, 1.0, 1.05, 1.1))
    text = st.text_area("행사가격과 시장가격", key="mkt_table", height=160, placeholder=example.replace("\t", "  (가격)"))
    quotes = parse_market_quotes(text) if text else pd.DataFrame(columns=["K", "시장가격"])
    if quotes.empty:
        st.caption("붙여 넣으면 행사가격별 내재변동성을 계산해 헤스톤 모형의 스마일, 블랙-숄즈의 평평한 선과 함께 그립니다.")
    elif american:
        st.info("행사가격별 비교는 유럽형 기준입니다. 사이드바에서 유럽형을 고르세요.")
    else:
        out = []
        for Kq, mq in zip(quotes["K"], quotes["시장가격"]):
            bs_q = bs_price(S, Kq, T, r, sigma, q, option)
            h_q = heston_price(S, Kq, T, r, q=q, option=option, **HP)
            out.append({
                "행사가격": Kq, "시장가격": mq, "BS 이론가": bs_q, "헤스톤 이론가": h_q,
                "시장 내재변동성": implied_vol(mq, S, Kq, T, r, q, option),
                "헤스톤 내재변동성": implied_vol(h_q, S, Kq, T, r, q, option),
            })
        res = pd.DataFrame(out)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res["행사가격"], y=res["시장 내재변동성"] * 100, mode="markers+lines", name="시장",
                                 line=dict(color="#111827", width=2), marker=dict(size=9)))
        fig.add_trace(go.Scatter(x=res["행사가격"], y=res["헤스톤 내재변동성"] * 100, mode="lines", name="헤스톤",
                                 line=dict(color=COLORS["anti"], width=2)))
        with st.expander("시장가격으로 헤스톤 보정"):
            st.caption("같은 만기의 가격으로 v₀·ξ·ρ를 맞춥니다. κ는 고정하고 θ는 v₀와 같게 둡니다. "
                       "아래 오차는 이 만기의 보정에 사용한 데이터에서 계산합니다.")
            valid = res[np.isfinite(res["시장 내재변동성"])].drop_duplicates("행사가격")
            fitting = valid.iloc[np.linspace(0, len(valid) - 1, min(15, len(valid))).round().astype(int)]
            fit_key = (S, T, r, q, option, HP_KEY, tuple(zip(res["행사가격"], res["시장가격"])))
            if st.button("헤스톤 보정 실행", disabled=len(fitting) < 5):
                try:
                    with st.spinner("헤스톤 파라미터를 보정하는 중..."):
                        params, rmse = calibrate_heston(
                            S, T, r, q, fitting["행사가격"], fitting["시장가격"],
                            [option] * len(fitting), x0=HP, fixed={"kappa": h_kappa},
                        )
                    prices = [heston_price(S, strike, T, r, q=q, option=option, **params)
                              for strike in res["행사가격"]]
                    fitted = [implied_vol(price, S, strike, T, r, q, option)
                              for price, strike in zip(prices, res["행사가격"])]
                    st.session_state["heston_fit"] = (fit_key, params, rmse, fitted)
                except (ValueError, FloatingPointError) as error:
                    st.session_state.pop("heston_fit", None)
                    st.warning(str(error))
            if len(fitting) < 5:
                st.caption("서로 다른 행사가의 유효한 시장 IV가 5개 이상 필요합니다.")
            fit = st.session_state.get("heston_fit")
            if fit and fit[0] == fit_key:
                _, params, rmse, fitted = fit
                st.write(f"IV RMSE {rmse * 100:.2f}%p · 사용한 행사가 {len(fitting)}개")
                st.json({name: round(float(value), 5) for name, value in params.items()})
                fig.add_trace(go.Scatter(
                    x=res["행사가격"], y=np.asarray(fitted) * 100, mode="lines", name="보정한 헤스톤",
                    line=dict(color="#f59e0b", dash="dash"),
                ))
        fig.add_hline(y=sigma * 100, line_dash="dash", line_color=COLORS["bs"], annotation_text=f"블랙-숄즈 σ = {sigma * 100:.1f}%")
        fig.add_vline(x=S, line_dash="dot", line_color=COLORS["k"], annotation_text="현재 주가")
        st.plotly_chart(base_layout(fig, "행사가격 K", "내재변동성 (%)", height=380))
        show = res.copy()
        for c in ["시장가격", "BS 이론가", "헤스톤 이론가"]:
            show[c] = show[c].map(fmt)
        for c in ["시장 내재변동성", "헤스톤 내재변동성"]:
            show[c] = show[c].map(lambda x: "-" if np.isnan(x) else f"{x * 100:.1f}%")
        show["행사가격"] = show["행사가격"].map(lambda x: f"{x:,.{0 if S >= 1000 else 2}f}")
        st.dataframe(show, hide_index=True)
        st.caption(
            "시장 내재변동성이 행사가격마다 다르면(스마일·스큐) σ 하나로는 모든 시장가격을 맞출 수 없다는 뜻입니다. "
            "사이드바의 헤스톤 파라미터(특히 ρ, ξ)를 움직여 보라색 선을 검은 점에 가깝게 맞춰 보세요. "
            "실무에서는 이 작업을 최적화로 자동화하는데, 이를 캘리브레이션이라고 합니다."
        )


with tab6:
    st.subheader("유한차분법으로 푼 옵션 가격 곡면")
    st.markdown(
        "블랙-숄즈 공식을 쓰지 않고, 옵션 가격이 따르는 **편미분방정식**을 주가 × 시간 격자 위에서 직접 풉니다.  \n"
        "τ를 만기까지 남은 시간이라 하면 ∂V/∂τ = ½σ²S²·∂²V/∂S² + (r−q)S·∂V/∂S − rV 이고, 만기(τ = 0)의 내재가치에서 출발해 "
        "τ를 한 칸씩 늘려 가며 오늘(τ = T)의 가격까지 계산합니다."
    )
    if st.checkbox("유한차분법 격자 계산", key="show_fd"):
        f1, f2, f3, f4 = st.columns(4)
        fd_label = f1.radio("방법", options=["FTCS (명시적)", "BTCS (암시적)", "CN (크랭크-니컬슨)"], index=2, key="fd_method")
        fd_M = f2.slider("주가 칸 수 M", min_value=20, max_value=400, value=150, step=10, key="fd_M")
        fd_N = f3.slider("시간 칸 수 N", min_value=10, max_value=3000, value=200, step=10, key="fd_N")
        fd_mult = f4.slider("격자 범위 (± k·σ√T)", min_value=3.0, max_value=8.0, value=5.0, step=0.5, key="fd_mult",
                            help="만기까지 주가가 움직일 수 있는 범위(표준편차 σ√T의 몇 배)만큼만 격자로 덮습니다. 넓을수록 경계 오차는 줄고 칸은 성겨집니다.")
        meth = fd_label.split()[0]
        need_N = ftcs_min_steps(S, K, T, sigma, r, fd_M, fd_mult)
        g = cached_fd(S, K, T, r, sigma, q, option, meth, american, fd_M, fd_N, fd_mult)
        ref = (cached_binomial_price(S, K, T, r, sigma, q, option, 2000, True) if american else bs_price(**args, option=option))
        ref_name = "이항모형 2000단계" if american else "블랙-숄즈 공식"

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(f"{meth} 가격", fmt(g["price"]) if g["stable"] else "불안정")
        e2.metric(f"기준값 ({ref_name})", fmt(ref))
        e3.metric("오차", "-" if not g["stable"] else f"{g['price'] - ref:+.{max(dec, 4)}f}")
        e4.metric("계산 시간", f"{g['ms']:.1f} ms")
        if meth == "FTCS":
            if fd_N < need_N:
                st.error(f"**FTCS 불안정**: 안정 조건 λ = Δτ·(σ²M² + r) ≤ 1 인데 지금 λ = {g['lam']:.2f} 입니다. "
                         f"시간 칸 수 N을 **{need_N} 이상**으로 늘리거나 BTCS·CN을 쓰세요. "
                         "아래 곡면이 톱니처럼 튀거나 폭발하는 게 바로 수치적 불안정입니다.")
            else:
                st.success(f"FTCS 안정 조건 만족: λ = {g['lam']:.2f} ≤ 1 (N ≥ {need_N} 필요)")
        else:
            st.caption(f"{meth}는 암시적 방법이라 명시적 FTCS의 시간 간격 제한을 피하는 방법입니다. (같은 격자에서 FTCS라면 λ = {g['lam']:.2f}, N ≥ {need_N} 필요)")
        if american:
            st.caption("미국형은 매 시간 칸마다 '계속 보유 가치'와 '즉시 행사 가치' 중 큰 값을 택하는 투영하는 근사 방식으로 계산했습니다.")

        Sg_, tau_, V_ = g["S"], g["tau"], g["V"]
        si = np.arange(len(Sg_))
        si = si[np.linspace(0, len(si) - 1, min(len(si), 70)).round().astype(int)]
        ti = np.linspace(0, len(tau_) - 1, min(len(tau_), 60)).round().astype(int)
        Z = V_[np.ix_(ti, si)].astype(float)
        cap = 3 * max(S, K)
        Z = np.where(np.isfinite(Z), np.clip(Z, -cap, cap), np.nan)
        fig = go.Figure()
        fig.add_trace(go.Surface(x=Sg_[si], y=tau_[ti] * 365, z=Z, colorscale="Viridis", opacity=0.95,
                                 colorbar=dict(title="옵션 가치", len=0.7),
                                 hovertemplate="S=%{x:,.2f}<br>남은 일수=%{y:.1f}<br>V=%{z:,.4f}<extra></extra>"))
        if g["stable"]:
            fig.add_trace(go.Scatter3d(x=[S], y=[T * 365], z=[g["price"]], mode="markers+text", text=["오늘 가격"],
                                       marker=dict(size=6, color="#dc2626"), name="현재 S, 오늘"))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          scene=dict(xaxis_title="주가 S", yaxis_title="만기까지 남은 일수", zaxis_title="옵션 가치",
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
        st.plotly_chart(fig)
        st.caption(f"격자: 주가 {px(g['Smin'])} ~ {px(g['Smax'])}를 {fd_M}칸(ΔS = {g['dS']:,.4g}), 시간을 {fd_N}칸(Δτ = {g['dt'] * 365:.3g}일)으로 나눴습니다. "
                   "남은 일수 0인 가장자리가 만기의 내재가치(꺾인 직선)이고, 만기가 멀수록 시간가치가 붙어 곡면이 부드러워집니다. "
                   "마우스로 돌려 볼 수 있습니다.")

        rows_fd = []
        for mth, order in (("FTCS", "Δτ 1차"), ("BTCS", "Δτ 1차"), ("CN", "Δτ 2차")):
            gg = cached_fd(S, K, T, r, sigma, q, option, mth, american, fd_M, fd_N, fd_mult)
            ok_ = np.isfinite(gg["price"])
            rows_fd.append({"방법": mth, "가격": fmt(gg["price"]) if ok_ and gg["stable"] else "불안정",
                            "오차": f"{gg['price'] - ref:+.6f}" if ok_ else "-",
                            "계산 시간": f"{gg['ms']:.1f} ms", "안정": "예" if gg["stable"] else "아니오 (λ > 1)",
                            "정확도": order + ", ΔS 2차", "특징": {"FTCS": "명시적, 빠르지만 조건부 안정",
                                                              "BTCS": "암시적(삼중대각 연립방정식)",
                                                              "CN": "FTCS와 BTCS의 평균, 암시적, 시간 방향 2차"}[mth]})
        st.markdown(f"**세 방법 비교** (M = {fd_M}, N = {fd_N})")
        st.dataframe(pd.DataFrame(rows_fd), hide_index=True)
        if not american and g["stable"]:
            band_ = (Sg_ > g["Smin"] + 2 * g["dS"]) & (Sg_ < g["Smax"] - 2 * g["dS"])
            err_s = g["V"][-1][band_] - bs_price(Sg_[band_], K, T, r, sigma, q, option)
            fig = go.Figure(go.Scatter(x=Sg_[band_], y=err_s, mode="lines", line=dict(color=COLORS["bin"], width=2),
                                       name=f"{meth} − 블랙-숄즈"))
            fig.add_hline(y=0, line_color=COLORS["k"])
            fig.add_vline(x=K, line_dash="dash", line_color=COLORS["k"], annotation_text="K")
            st.plotly_chart(base_layout(fig, "주가 S", "오차 (유한차분 − 공식)", height=280))
            st.caption("격자 간격과 경계 설정에 따라 오차가 달라집니다.")


st.divider()
st.caption("모든 모형은 test_models.py 의 검증 테스트(교재 예제 재현, 풋콜패리티, 수렴, 경제적 상식)를 통과했습니다.")
