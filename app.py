"""
옵션 가격결정 비교기
"미래 주가는 모르는데, 옵션 가격은 어떻게 하나로 정해질까?
 전혀 다른 세 가지 방법으로 계산해도 같은 답이 나올까?"

실행: streamlit run app.py
"""

import datetime as dt
from zoneinfo import ZoneInfo
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_data import (load_us_static, US_POPULAR, close_on, fetch_deribit_chain, fetch_krx_options, fetch_live_quote,
                         fetch_us_chain, fetch_us_expiries, is_any_index, is_crypto, is_index, is_us,
                         load_stock,
                         parse_market_quotes, round_strike, second_thursday)
from models import (
    bs_price, bs_delta,
    binomial_price, binomial_tree, binomial_convergence, binomial_delta,
    mc_price, mc_convergence, mc_sample_paths,
    payoff, put_call_parity_gap,
    heston_price, heston_mc, heston_smile, implied_vol,
    fd_grid, ftcs_min_steps, otm_smile, skew_metrics, smile_shape, calibrate_heston, heston_iv_surface,
    bs_greeks, numeric_greeks, binomial_greeks,
)
from scipy.stats import norm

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


@st.cache_data(show_spinner=False)
def cached_search_options():
    listing = load_us_static()
    priority = {"AAPL": 0, "MSFT": 1, "NVDA": 2, "AMZN": 3, "TSLA": 4}
    rows = sorted(listing.itertuples(index=False, name=None),
                  key=lambda row: (priority.get(row[0], len(priority)), row[0]))
    return {code: " · ".join(dict.fromkeys(filter(None, (
        code, US_POPULAR.get(code, ("", []))[0], name,
    )))) for code, name in rows}


@st.cache_data(ttl=3600, show_spinner="시장 데이터를 불러오는 중...")
def cached_load_stock(code, name, market, ecos_key):
    return load_stock(code, name, market, ecos_key)


def ecos_key_from_secrets():
    try:
        return st.secrets.get("ECOS_API_KEY", "")
    except Exception:  # secrets 파일이 없을 때
        return ""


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
        step = 50 if price > 10000 else 5            # 나스닥100(약 2만pt)은 행사가격 간격이 넓음
        return round(price / step) * step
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
        hint = ("  \n미국 종목은 회사 이름이 아니라 **티커**로 찾아야 합니다(예: 테슬라 → TSLA, 애플 → AAPL). "
                "검색창에 한글·영문 회사 이름을 넣으면 티커가 붙은 후보가 나옵니다." if is_us(market) else "")
        st.session_state["load_error"] = f"{name}({code}) 주가를 불러오지 못했습니다: {e}{hint}"
        return
    st.session_state["load_error"] = None
    st.session_state["stock"] = data
    st.session_state["S"] = float(data["price"])
    st.session_state["K"] = float(atm_strike(float(data["price"]), market))
    st.session_state["chain"] = None
    st.session_state["live"] = False
    for key in ("q_pct_manual", "r_pct_manual", "us_multi", "chain_applied",
                "mkt_price", "mkt_table", "calib_err", "live_quote", "live_price"):
        st.session_state.pop(key, None)
    for key in ("r_pct", "q_pct", "sigma_pct", "T"):
        st.session_state[key] = DEFAULTS[key]
    st.session_state["smile_src"] = None
    st.session_state["calib_params"] = None
    st.session_state["calib_msg"] = None
    if data["sigma"] == data["sigma"]:  # NaN 이 아니면
        st.session_state["sigma_pct"] = round(clamp(data["sigma"] * 100, 5.0, 150.0), 1)
    if data.get("q") is not None:
        st.session_state["q_pct"] = round(clamp(data["q"] * 100, 0.0, 10.0), 2)
    if data.get("r") is not None:
        st.session_state["r_pct"] = round(clamp(data["r"], 0.0, 10.0), 2)


def clear_stock():
    for key in ("search_pick", "q_pct_manual", "r_pct_manual", "chain", "us_multi",
                "chain_applied", "smile_src", "calib_params", "calib_msg", "calib_err", "mkt_price", "mkt_table"):
        st.session_state.pop(key, None)
    st.session_state["stock"] = None
    st.session_state["live"] = False
    st.session_state["load_error"] = None
    for k_, v_ in DEFAULTS.items():
        st.session_state[k_] = v_


@st.cache_data(show_spinner=False)
def cached_heston_mc(S, K, T, r, q, option, hp, seed):
    return heston_mc(S, K, T, r, q=q, option=option, **dict(hp), n_paths=60_000, steps_per_year=100, seed=seed)


@st.cache_data(show_spinner=False)
def cached_heston_smile(S, T, r, q, hp):
    return heston_smile(S, T, r, q, **dict(hp))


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
        secs = (sub["만기시각"].iloc[0] - dt.datetime.now(dt.timezone.utc)).total_seconds()
        return max(secs / 86400, 0.05)
    return max((sub["만기일"].iloc[0] - ch["day"]).days, 1)


def load_krx_chain():
    """'옵션 시세 불러오기' 버튼: 한국은 KRX Open API(전일 종가), 미국은 Yahoo Finance(약 15분 지연)"""
    stk = st.session_state.get("stock")
    st.session_state["chain_applied"] = None
    try:
        if is_crypto(stk["market"]):
            df = fetch_deribit_chain(stk["code"])
            if df.empty:
                raise RuntimeError("Deribit에서 옵션을 받지 못했습니다")
            st.session_state["chain"] = {"kind": "CRYPTO", "df": df, "day": dt.date.today(),
                                         "svc": "Deribit (실시간, 인증키 없음)", "error": None,
                                         "loaded_at": dt.datetime.now()}
        elif is_us(stk["market"]):
            exps = cached_us_expiries(stk["code"])
            day = dt.datetime.now(ZoneInfo("America/New_York")).date()
            exps = sorted(e for e in exps if dt.date.fromisoformat(e) > day)
            if not exps:
                raise ValueError("남은 만기 목록이 비어 있습니다.")
            try:
                quote = fetch_live_quote(stk["code"], stk["market"])
                spot = quote["price"]
                source = quote["source"]
            except Exception:
                spot = stk["price"]
                source = f"{stk['price_source']} ({stk['asof']:%Y-%m-%d} 저장값)"
            st.session_state["chain"] = {"kind": "US", "expiries": exps, "day": day,
                                         "S0": spot, "svc": f"Yahoo Finance 옵션 · 기초가격 {source}", "error": None}
            st.session_state.pop("us_multi", None)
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
        F = float(df.loc[df["만기월"] == exp_key, "기초자산(선물)"].median())   # 그 만기의 선물가격
        return sub, F, ch["day"]
    df = ch["df"]
    sub = df[(df["만기월"] == exp_key) & (df["권리"] == right)].copy()
    S0, sday = close_on(stk["close"], ch["day"])
    return sub, S0, sday


def chain_expiry(ch, stk, exp_key):
    """한 만기의 콜·풋 전체 표와 기준 기초자산 가격"""
    if ch["kind"] == "US":
        return cached_us_chain(stk["code"], exp_key).copy(), float(ch["S0"])
    df = ch["df"]
    sub = df[df["만기월"] == exp_key].copy()
    if ch["kind"] == "CRYPTO":
        return sub, float(sub["기초자산(선물)"].median())
    return sub, close_on(stk["close"], ch["day"])[0]


def apply_chain(ym, right, include_zero):
    """선택한 만기·권리의 시세로 사이드바 조건과 비교 입력칸을 채운다"""
    ch, stk = st.session_state["chain"], st.session_state["stock"]
    sub, S0, sday = chain_slice(ch, stk, ym, right)
    sub = sub[sub["종가"] > 0]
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
    st.session_state["T"] = max(round(days / 365, 5), 0.002)
    if ch["kind"] == "CRYPTO":                # Deribit 방식: 기초자산 = 만기 선물가격, 금리·배당 0
        st.session_state["r_pct"] = 0.0
        st.session_state["q_pct"] = 0.0
    st.session_state["K"] = float(atm["K"])
    st.session_state["opt_label"] = "콜" if right == "call" else "풋"
    st.session_state["style_label"] = "유럽형"           # 국내 옵션과 S&P 500(SPX)은 유럽형. 미국 개별주식은 아래 안내 참고
    st.session_state["mkt_price"] = float(atm["종가"])
    st.session_state["mkt_table"] = "\n".join(f"{k:g}\t{p:g}" for k, p in zip(sub["K"], sub["종가"]))
    st.session_state["chain_applied"] = {"day": ch["day"], "sday": sday, "S0": S0, "expiry": expiry, "days": days,
                                         "right": right, "n": len(sub), "K": float(atm["K"]), "error": None,
                                         "kind": ch["kind"]}
    full, _ = chain_expiry(ch, stk, ym)
    full = full[(full["종가"] > 0) & (full["K"] > S0 * 0.6) & (full["K"] < S0 * 1.4)]
    if not include_zero:
        full = full[full["거래량"] > 0]
    st.session_state["smile_src"] = {"kind": ch["kind"], "code": stk["code"], "exp": ym, "S0": float(S0),
                                     "T": max(days / 365, 0.002), "zero_rq": ch["kind"] == "CRYPTO", "df": full}


@st.cache_data(show_spinner="격자를 푸는 중...", max_entries=20)
def cached_fd(S, K, T, r, sigma, q, option, method, american, M, N, mult):
    t0 = time.perf_counter()
    g = fd_grid(S, K, T, r, sigma, q, option, method, american, M, N, mult)
    g["ms"] = (time.perf_counter() - t0) * 1000
    return g


@st.cache_data(show_spinner="헤스톤 곡면을 계산하는 중...", max_entries=10)
def cached_heston_surface(S, r, q, hp, days, mny):
    return heston_iv_surface(S, r, q, dict(hp), [d / 365 for d in days], list(mny))


def load_us_multi():
    """미국: 만기 여러 개의 체인을 한 번에 받아 둔다 (곡면·스큐용, 최대 8개)"""
    ch, stk = st.session_state.get("chain"), st.session_state.get("stock")
    today = ch["day"]
    picks = [e for e in ch["expiries"] if 2 <= (dt.date.fromisoformat(e) - today).days <= 400]
    if len(picks) > 8:
        picks = [picks[int(i)] for i in np.linspace(0, len(picks) - 1, 8).round()]
    got, errs = [], []
    for e in picks:
        try:
            got.append((e, cached_us_chain(stk["code"], e)))
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{e}: {ex}")
    st.session_state["us_multi"] = {"code": stk["code"], "data": got, "errors": errs}


def chain_expiry_items(ch, stk, r, q, max_n=8):
    """불러온 옵션 체인을 만기별로 나눈다: [(만기, 그 만기의 콜·풋 표, 기준가격, 남은 일수, r, q), ...]"""
    if ch["kind"] == "US":
        um = st.session_state.get("us_multi")
        if not um or um["code"] != stk["code"]:
            return []
        return [(e, d, float(ch["S0"]), max((dt.date.fromisoformat(e) - ch["day"]).days, 1), r, q) for e, d in um["data"]]
    df = ch["df"]
    items = []
    for e in dict.fromkeys(df["만기월"]):
        sub = df[df["만기월"] == e]
        if ch["kind"] == "CRYPTO":
            S0 = float(sub["기초자산(선물)"].median())
            days = (sub["만기시각"].iloc[0] - dt.datetime.now(dt.timezone.utc)).total_seconds() / 86400
        else:
            S0 = close_on(stk["close"], ch["day"])[0]
            days = (sub["만기일"].iloc[0] - ch["day"]).days
        if days >= 1:
            items.append((e, sub, S0, days))
    rr, qq = (0.0, 0.0) if ch["kind"] == "CRYPTO" else (r, q)
    return [(e, d, S0, days, rr, qq) for e, d, S0, days in items[:max_n]]


SNAPSHOT_COLUMNS = ("symbol", "as_of", "spot", "expiry", "strike", "right", "bid", "ask")


def snapshot_iv_points(uploaded, r, q):
    data = pd.read_csv(uploaded, usecols=SNAPSHOT_COLUMNS, dtype={"symbol": str})
    if data.empty or data.isna().any().any():
        raise ValueError("CSV가 비어 있거나 필수 값이 빠졌습니다.")
    for key in ("symbol", "as_of", "spot"):
        if data[key].nunique() != 1:
            raise ValueError("종목·조회일·기초가격이 같은 호가를 한 파일에 넣어 주세요.")
    symbol, as_of, spot = data[["symbol", "as_of", "spot"]].iloc[0]
    day = dt.date.fromisoformat(str(as_of))
    spot = float(spot)
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("기초가격 spot은 양수여야 합니다.")
    data["right"] = data["right"].str.lower().str.strip()
    if not data["right"].isin(["put", "call"]).all():
        raise ValueError("right는 call 또는 put으로 입력해 주세요.")
    data = data.rename(columns={"strike": "K", "right": "권리", "bid": "매수호가", "ask": "매도호가"})
    for field in ("K", "매수호가", "매도호가"):
        data[field] = pd.to_numeric(data[field], errors="raise")
    data = data.drop_duplicates(["expiry", "K", "권리"])
    items = [(str(e), frame, spot, (dt.date.fromisoformat(str(e)) - day).days, r, q)
             for e, frame in data.groupby("expiry", sort=True)]
    points = market_surface_points({"kind": "US", "items": items}, None, r, q)
    return points, f"{symbol} · {day:%Y-%m-%d} · 기준 주가 {spot:,.2f}"


def market_surface_points(ch, stk, r, q):
    """불러온 옵션 체인에서 만기별 외가격 스마일 점들(머니니스, IV)을 만든다"""
    out = []
    items = ch["items"] if "items" in ch else chain_expiry_items(ch, stk, r, q)
    for e, d, S0, days, rr, qq in items:
        if days <= 0 or d.empty:
            continue
        if ch["kind"] == "US":
            d = d[np.isfinite(d[["매수호가", "매도호가"]]).all(axis=1)
                  & (d["매수호가"] > 0) & (d["매도호가"] >= d["매수호가"])].copy()
            d["종가"] = (d["매수호가"] + d["매도호가"]) / 2
        T_ = days / 365
        sm = otm_smile(d[(d["종가"] > 0) & (d["K"] > S0 * 0.7) & (d["K"] < S0 * 1.3)], S0)
        if sm.empty:
            continue
        iv = np.array([implied_vol(p, S0, k, T_, rr, qq, o) for p, k, o in zip(sm["종가"], sm["K"], sm["권리"])])
        ok = np.isfinite(iv)
        if ok.any():
            out.append({"exp": e, "days": float(days), "S0": S0, "K": sm["K"].values[ok], "m": sm["K"].values[ok] / S0,
                        "iv": iv[ok], "T": T_, "r": rr, "q": qq})
    return out


def market_price_points(ch, stk, r, q, right, with_zero_volume, width=0.3):
    """만기별 실제 상장 옵션 가격 (한 권리만): [{"exp", "days", "S0", "T", "r", "q", "K", "price", "vol"}, ...]"""
    out = []
    for e, d, S0, days, rr, qq in chain_expiry_items(ch, stk, r, q):
        sub = d[(d["권리"] == right) & (d["종가"] > 0) & (d["K"] >= S0 * (1 - width)) & (d["K"] <= S0 * (1 + width))]
        if not with_zero_volume and "거래량" in sub:
            sub = sub[sub["거래량"].fillna(0) > 0]
        sub = sub.sort_values("K").drop_duplicates("K")
        if len(sub) >= 2:
            out.append({"exp": str(e), "days": float(days), "S0": float(S0), "T": days / 365, "r": rr, "q": qq,
                        "K": sub["K"].to_numpy(float), "price": sub["종가"].to_numpy(float),
                        "vol": sub["거래량"].fillna(0).to_numpy(float) if "거래량" in sub else np.zeros(len(sub))})
    return out


@st.cache_data(show_spinner="행사가격 × 만기 이론가를 계산하는 중...", max_entries=20)
def cached_price_grid(Ks, rows, option, model, sigma, hp):
    """Ks × 만기(rows = ((S0, T, r, q), ...)) 이론가 표. model: 'BS' 또는 'Heston'"""
    Z = np.full((len(rows), len(Ks)), np.nan)
    for i, (S0, T_, rr, qq) in enumerate(rows):
        for j, k in enumerate(Ks):
            Z[i, j] = (bs_price(S0, k, T_, rr, sigma, qq, option) if model == "BS"
                       else heston_price(S0, k, T_, rr, q=qq, option=option, **dict(hp)))
    return Z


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


# ---------------------------------------------------------------
# 사이드바: 옵션 조건
# ---------------------------------------------------------------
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


with st.sidebar:
    st.radio("수치 입력 방식", ["직접 입력", "슬라이더"], horizontal=True, key="sidebar_input_mode")
    st.header("미국 주식 옵션")
    listing = cached_search_options()
    picked = st.selectbox("종목 검색", list(listing), index=None, key="search_pick",
                          format_func=listing.get, placeholder="티커 또는 종목명 검색",
                          help="검색창을 열면 AAPL·MSFT·NVDA·AMZN·TSLA가 먼저 나옵니다. 목록은 종목 검색용입니다.")
    if picked:
        st.button("불러와서 채우기", type="primary", on_click=apply_stock,
                  args=(picked, listing[picked].split(" · ", 1)[-1], "US"))
    if st.session_state.get("stock"):
        st.toggle("실시간 시세 반영", key="live", on_change=live_toggled,
                  help="켜 두면 현재가를 주기적으로 다시 받아 모든 계산을 새로 합니다. 장 마감 후에는 마지막 체결가가 유지됩니다.")
        if st.session_state.get("live"):
            st.select_slider("갱신 주기 (초)", options=[15, 30, 60, 120], value=30, key="live_every")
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
    T = st.number_input("만기 T (년)", min_value=0.002, max_value=5.0, step=0.05, format="%.3f", key="T",
                        help="30일이면 30/365 ≈ 0.082")
    st.caption(f"= 약 {T * 365:.0f}일")
    r = sidebar_number("무위험이자율 r (%)", "r_pct", 3.0, min_value=0.0, max_value=10.0, step=0.01) / 100
    sigma = sidebar_number("변동성 σ (%)", "sigma_pct", 20.0, min_value=5.0, max_value=150.0, step=0.1) / 100
    q = sidebar_number("배당수익률 q (%)", "q_pct", 0.0, min_value=0.0, max_value=10.0, step=0.01) / 100

    for k_, v_ in {"h_link": True, "h_kappa": 2.0, "h_xi": 0.5, "h_rho": -0.7}.items():
        st.session_state.setdefault(k_, v_)
    with st.expander("헤스톤 모형 설정", expanded=bool(st.session_state.get("calib_msg"))):
        st.caption("헤스톤은 변동성도 무작위로 움직인다고 보는 모형입니다. 기본값은 주식에서 흔히 쓰는 수준이고, "
                   "⑤ 탭의 '헤스톤을 시장에 맞추기'를 누르면 시장 스마일에 맞춘 값으로 바뀝니다.")
        if st.session_state.get("calib_msg"):
            st.success(st.session_state["calib_msg"])
        if st.checkbox("현재·장기 변동성을 위의 σ와 같게", key="h_link"):
            h_v0 = h_theta = sigma**2
        else:
            st.session_state.setdefault("h_v0vol", float(round(sigma * 100, 1)))
            st.session_state.setdefault("h_thetavol", float(round(sigma * 100, 1)))
            h_v0 = (sidebar_number("현재 변동성 √v₀ (%)", "h_v0vol", 20.0, min_value=1.0, max_value=200.0, step=0.1) / 100) ** 2
            h_theta = (sidebar_number("장기 평균 변동성 √θ (%)", "h_thetavol", 20.0, min_value=1.0, max_value=200.0, step=0.1) / 100) ** 2
        h_kappa = sidebar_number("평균회귀 속도 κ", "h_kappa", 2.0, min_value=0.1, max_value=10.0, step=0.1,
                            help="변동성이 장기 평균으로 돌아가는 속도")
        h_xi = sidebar_number("변동성의 변동성 ξ", "h_xi", 0.5, min_value=0.01, max_value=3.0, step=0.01,
                         help="0에 가까우면 블랙-숄즈와 같아집니다")
        h_rho = sidebar_number("주가·변동성 상관계수 ρ", "h_rho", -0.7, min_value=-0.99, max_value=0.99, step=0.01,
                          help="음수면 주가가 떨어질 때 변동성이 커집니다 (주식시장에서 흔한 현상)")

    st.header("계산 설정")
    steps = sidebar_number("이항모형 단계 수 N", "binomial_steps", 200, min_value=1, max_value=1000, step=1)
    n_paths = sidebar_number("몬테카를로 경로 수", "mc_n_paths", 50_000,
                             min_value=1_000, max_value=500_000, step=1_000)
    antithetic = st.checkbox("대조변수 기법 사용 (Z와 −Z를 짝지어 뽑기)", value=True)
    seed = int(st.number_input("난수 시드", min_value=0, max_value=9999, value=42, step=1))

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
        st.subheader(f"{stock['name']} ({stock['code']}) 기준 옵션")
        m1, m2, m3, m4 = st.columns(4)
        if live:
            m1.metric("현재 지수 (실시간)" if index_loaded() else "현재 가격 (실시간)" if is_crypto(loaded_market())
                      else "현재 주가 (실시간)", px(S))
            m1.caption("아래 실시간 시세 줄 참고")
        else:
            m1.metric("현재 지수" if index_loaded() else "현재 가격" if is_crypto(stock["market"]) else "현재 주가",
                      px(stock["price"]))
            when = (f"{stock['price_time']:%Y-%m-%d %H:%M} 체결" if stock.get("price_time")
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
        m4.metric("변동성 σ (추정)", f"{sigma * 100:.1f}%")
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
        if stock.get("diag"):
            with st.expander("데이터 출처·오류 자세히"):
                for d_ in stock["diag"]:
                    st.text(d_)
                if is_us(stock["market"]):
                    st.caption("미국 정규장은 한국 시간 밤 11시 30분~새벽 6시(서머타임 기간은 1시간 빠름)라서, "
                               "한국 낮에는 미국 주가가 움직이지 않는 게 정상입니다. "
                               "Yahoo Finance 오류에 'Too Many Requests'가 보이면 클라우드 서버 IP가 일시적으로 막힌 것입니다.")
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
            if vt.empty:
                st.info("과거 가격을 받지 못해 기간별 변동성을 보여줄 수 없습니다.")
            prices_by_vol = []
            for v_txt in vt["연 변동성 σ"]:
                v_ = float(v_txt.rstrip("%")) / 100
                prices_by_vol.append(fmt(bs_price(S, K, T, r, v_, q, option)) if not american else "-")
            vt[f"이 σ로 계산한 BS {'콜' if option == 'call' else '풋'} 가격"] = prices_by_vol
            st.dataframe(vt, hide_index=True)
            if len(stock["close"]):
                st.line_chart(stock["close"].rename("종가"), height=220)

# ---------------------------------------------------------------
# 실시간 시세: 정해진 주기마다 이 부분만 다시 실행되고, 가격이 바뀌면 전체를 다시 계산
# ---------------------------------------------------------------
if live:
    live_every = st.session_state.get("live_every", 30)
    if is_us(stock["market"]):
        live_every = max(live_every, 60)        # 미국: 요청 제한에 덜 걸리도록 60초 이상

    @st.fragment(run_every=live_every)
    def live_ticker():
        try:
            qd = fetch_live_quote(stock["code"], stock["market"])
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
            parts.append(f"{qd['time']:%H:%M:%S} 체결")
        parts.append(f"{qd['source']} · {live_every}초마다 갱신")
        st.markdown("실시간 시세: " + " · ".join(parts))
        prev = st.session_state.get("live_price")
        if prev is None or abs(qd["price"] - prev) > 1e-9:
            st.session_state["live_price"] = qd["price"]
            st.rerun()          # 가격이 바뀌었으면 모든 탭을 새 가격으로 다시 계산

    live_ticker()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["① 가격 비교", "② 수렴 과정", "③ 원리 보기", "④ 그릭 문자", "⑤ 시장가격과 비교",
                                              "⑥ 3D 그래프"])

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

        st.subheader("변동성 스마일과 스큐: 행사가격별 내재변동성")
        Ks, ivs = cached_heston_smile(S, T, r, q, HP_KEY)
        # 비교용 곡선: 지금 ρ가 음수/양수면 ρ = 0(대칭 스마일)을, ρ ≈ 0 이면 ρ = −0.7(스큐)을 같이 그린다
        rho_cmp = 0.0 if abs(h_rho) >= 0.05 else -0.7
        HP_CMP = dict(HP, rho=rho_cmp)
        Ks2, ivs2 = cached_heston_smile(S, T, r, q, tuple(sorted(HP_CMP.items())))
        m_cur, m_cmp = skew_metrics(Ks, ivs, S, T, r, q), skew_metrics(Ks2, ivs2, S, T, r, q)
        sh_cur, sh_cmp = smile_shape(m_cur), smile_shape(m_cmp)

        def rho_txt(x):
            return "0" if abs(x) < 0.005 else f"{x:+.2f}"

        def shape_name(sh):
            return f"{sh['side']}이 높은 {sh['kind']}" if sh["side"] else sh["kind"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Ks, y=ivs * 100, mode="lines+markers",
                                 name=f"헤스톤 (지금 설정 ρ = {rho_txt(h_rho)}) → {shape_name(sh_cur)}",
                                 line=dict(color=COLORS["anti"], width=2.5), marker=dict(size=5),
                                 hovertemplate="K=%{x:,.2f}<br>IV=%{y:.2f}%<extra>지금 설정</extra>"))
        fig.add_trace(go.Scatter(x=Ks2, y=ivs2 * 100, mode="lines+markers",
                                 name=f"헤스톤 (비교 ρ = {rho_txt(rho_cmp)}, 나머지 같음) → {shape_name(sh_cmp)}",
                                 line=dict(color="#0d9488", width=2, dash="dash"), marker=dict(size=4, symbol="diamond"),
                                 hovertemplate="K=%{x:,.2f}<br>IV=%{y:.2f}%<extra>비교</extra>"))
        fig.add_hline(y=sigma * 100, line_dash="dot", line_color=COLORS["bs"],
                      annotation_text=f"블랙-숄즈 σ = {sigma * 100:.1f}% (평평)", annotation_position="bottom right")
        fig.add_vline(x=S, line_dash="dot", line_color=COLORS["k"], annotation_text="현재 주가", annotation_position="top")
        fig.update_layout(hovermode="closest")
        st.plotly_chart(base_layout(fig, "행사가격 K", "내재변동성 (%)", height=400))
        st.caption(
            "헤스톤 가격을 블랙-숄즈 공식에 거꾸로 넣어 구한 σ(내재변동성)를 행사가격마다 찍은 그래프입니다. "
            "**스마일**은 등가격이 가장 낮고 양쪽 날개가 함께 올라가는 U자(외환옵션에 흔함), "
            "**스큐**는 한쪽으로 기울어진 모양(주식·지수는 보통 왼쪽이 높음)입니다. "
            "두 곡선은 ρ만 다르고 나머지 파라미터는 같아서, **모양을 기울이는 것이 ρ**라는 점을 보여 줍니다."
        )

        # ---- 그래프 해석 ----
        def pp(x):
            return f"{x * 100:.1f}%" if np.isfinite(x) else "-"

        def otm_premium(m):
            """같은 ATM 변동성 하나로 계산할 때보다 10% 외가격 풋·콜이 몇 % 비싼지"""
            out = []
            for k_, iv_, o_ in ((0.9 * S, m["iv90"], "put"), (1.1 * S, m["iv110"], "call")):
                base = bs_price(S, k_, T, r, m["atm"], q, o_) if np.isfinite(m["atm"]) else float("nan")
                val = bs_price(S, k_, T, r, iv_, q, o_) if np.isfinite(iv_) else float("nan")
                out.append(val / base - 1 if base > 1e-12 and np.isfinite(val) else float("nan"))
            return out

        def describe(sh, m, label):
            lines = [f"**{label}: {shape_name(sh)}**"]
            lines.append(f"- 현재가의 90% 행사가격 IV **{pp(m['iv90'])}**, 등가격(ATM) **{pp(m['atm'])}**, "
                         f"110% 행사가격 **{pp(m['iv110'])}**")
            if np.isfinite(m["rr25"]):
                who = "풋(하락 대비)" if m["rr25"] < 0 else "콜(상승 기대)"
                lines.append(f"- 기울기(25Δ 리스크리버설) **{m['rr25'] * 100:+.2f}%p** → "
                             + ("휨보다 작아서 좌우가 거의 대칭입니다." if abs(m["rr25"]) < max(0.003, m["bf25"] if np.isfinite(m["bf25"]) else 0)
                                else f"{who} 쪽 변동성이 더 높습니다."))
            if np.isfinite(m["bf25"]):
                lines.append(f"- 휨(25Δ 버터플라이) **{m['bf25'] * 100:+.2f}%p** → "
                             + ("양쪽 날개가 ATM보다 올라가 있습니다." if m["bf25"] > 0.002 else "날개의 휨은 작습니다."))
            pp_, pc_ = otm_premium(m)
            if np.isfinite(pp_) and np.isfinite(pc_):
                lines.append(f"- ATM 변동성 하나로 계산한 가격과 비교하면 10% 외가격 풋 **{pp_ * 100:+.0f}%**, "
                             f"10% 외가격 콜 **{pc_ * 100:+.0f}%** (+면 그만큼 더 비쌈)")
            return "\n".join(lines)

        i_min = int(np.nanargmin(ivs)) if np.isfinite(ivs).any() else 0
        with st.container(border=True):
            st.markdown("#### 그래프 해석")
            c_a, c_b = st.columns(2)
            c_a.markdown(describe(sh_cur, m_cur, f"보라색 실선 (ρ = {rho_txt(h_rho)})"))
            c_b.markdown(describe(sh_cmp, m_cmp, f"청록색 점선 (ρ = {rho_txt(rho_cmp)})"))
            notes = []
            if np.isfinite(m_cur["rr25"]) and np.isfinite(m_cmp["rr25"]):
                notes.append(f"ρ 하나만 다를 뿐인데(점선 {rho_txt(rho_cmp)}, 실선 {rho_txt(h_rho)}) 기울기가 "
                             f"점선 {m_cmp['rr25'] * 100:+.2f}%p, 실선 {m_cur['rr25'] * 100:+.2f}%p로 크게 다릅니다. "
                             "ρ < 0은 '주가가 떨어질 때 변동성이 커진다'(레버리지 효과·폭락 공포)는 뜻이라 왼쪽 꼬리가 두꺼워지고, "
                             "ρ = 0이면 위아래 급변 위험이 비슷해 U자에 가까워집니다.")
            if sh_cur["kind"] in ("스큐", "스머크") and 0 < i_min < len(Ks) - 1:
                notes.append(f"보라색 선은 행사가격 약 {Ks[i_min]:,.4g}(현재가의 {Ks[i_min] / S * 100:.0f}%)에서 가장 낮고 "
                             "그 오른쪽은 다시 올라갑니다. 기울어진 데다 끝이 휘는 이런 모양을 **스머크(smirk)**라고도 부릅니다.")
            if np.isfinite(m_cur["atm"]):
                gap = m_cur["atm"] - sigma
                notes.append(f"등가격 IV({pp(m_cur['atm'])})와 블랙-숄즈 σ({pp(sigma)})의 차이는 {gap * 100:+.1f}%p입니다. "
                             "블랙-숄즈 선과 만나는 행사가격에서만 두 모형의 가격이 같고, 나머지에서는 곡선이 위면 헤스톤이 더 비싸고 아래면 더 쌉니다.")
            notes.append("ξ(변동성의 변동성)를 키우면 두 곡선 모두 양 끝이 더 휘고(스마일 성분↑), "
                         "ρ를 0으로, ξ를 0.01로 바꾸면 곡선이 평평해져 블랙-숄즈와 같아집니다.")
            st.markdown("**정리**\n" + "\n".join(f"- {n}" for n in notes))
            st.caption("분류 기준: 기울기 |RR25| ≤ 휨 BF25 → 스마일, |RR25| ≥ 3×BF25 → 스큐, 그 사이 → 스머크(둘 다). "
                       "실제 시장 곡선의 모양은 ⑤ 탭에서 같은 기준으로 확인할 수 있습니다.")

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
    st.subheader("그릭 문자: 옵션 가격은 무엇에 얼마나 민감한가")
    st.markdown(
        "그릭스는 입력값 하나를 조금 바꿨을 때 옵션 가격이 얼마나 변하는지를 나타냅니다. "
        "옵션을 팔거나 산 사람이 **어떤 위험에 노출돼 있는지** 보여주는 숫자라서, 헤지(위험 상쇄)의 기준이 됩니다."
    )

    @st.cache_data(show_spinner="그릭스를 계산하는 중...", max_entries=30)
    def cached_greeks(S, K, T, r, sigma, q, option, american, hp):
        hp = dict(hp)
        bs_g = None if american else bs_greeks(S, K, T, r, sigma, q, option)
        bin_g = binomial_greeks(S, K, T, r, sigma, q, option, 800, american)
        if american:
            h_g = None
        else:
            def h_fn(S_, T_, r_, s_):
                p = dict(hp)
                if st.session_state.get("h_link", True):          # σ와 연결돼 있으면 σ를 바꿀 때 v0·θ도 같이
                    p["v0"] = p["theta"] = s_**2
                else:                                               # 아니면 √v0, √θ 를 σ 변화만큼 같이 이동
                    p["v0"] = (np.sqrt(p["v0"]) + (s_ - sigma)) ** 2
                    p["theta"] = (np.sqrt(p["theta"]) + (s_ - sigma)) ** 2
                return heston_price(S_, K, T_, r_, q=q, option=option, **p)
            h_g = numeric_greeks(h_fn, S, T, r, sigma)
        return bs_g, bin_g, h_g

    bs_g, bin_g, h_g = cached_greeks(S, K, T, r, sigma, q, option, american, HP_KEY)
    unit_s = "1원" if not (index_loaded() or is_us(loaded_market()) or is_crypto(loaded_market())) else ("1pt" if index_loaded() else "$1")
    GREEKS = [
        ("delta", "Δ", "델타", f"주가가 {unit_s} 오를 때 옵션 가격 변화", "헤지에 필요한 주식 수"),
        ("gamma", "Γ", "감마", f"주가가 {unit_s} 오를 때 델타의 변화", "델타가 얼마나 빨리 변하나 (헤지를 자주 고쳐야 하는 정도)"),
        ("vega", "ν", "베가", "변동성이 1%p 오를 때 옵션 가격 변화", "변동성 위험"),
        ("theta", "Θ", "세타", "하루가 지날 때 옵션 가격 변화", "시간가치 감소 (보통 음수)"),
        ("rho", "ρ", "로", "금리가 1%p 오를 때 옵션 가격 변화", "금리 위험 (헤스톤의 ρ와 다른 뜻)"),
    ]

    def gfmt(x, key):
        if x is None or not np.isfinite(x):
            return NA if x is None else "-"
        d_ = 6 if key == "gamma" else 4
        return f"{x:+,.{d_}f}" if key != "gamma" else f"{x:,.{d_}g}"
    rows_g = []
    for key, sym, read, meaning, use in GREEKS:
        rows_g.append({
            "기호": sym, "읽는 법": read, "뜻": meaning,
            "블랙-숄즈 (공식)": gfmt(bs_g[key], key) if bs_g else NA,
            "이항모형 (나무)": gfmt(bin_g[key], key),
            "헤스톤 (수치미분)": gfmt(h_g[key], key) if h_g else NA,
            "쓰임": use,
        })
    st.dataframe(pd.DataFrame(rows_g), hide_index=True)
    ref_g = bs_g or bin_g
    st.caption(
        f"지금 조건({'콜' if option == 'call' else '풋'}, S = {fmt(S)}, K = {fmt(K)}, 만기 {T * 365:.0f}일)에서 "
        f"주가가 {unit_s} 오르면 옵션은 약 {ref_g['delta']:+.4f}, 변동성이 1%p 오르면 약 {ref_g['vega']:+.4f}, "
        f"하루가 지나면 약 {ref_g['theta']:+.4f} 변합니다. "
        "블랙-숄즈는 공식으로, 이항모형은 나무의 첫 두 단계 마디 값(델타·감마·세타)과 입력값을 살짝 바꾼 재계산(베가·로)으로, "
        "헤스톤은 입력값을 살짝 바꿔 가격을 다시 계산하는 수치미분으로 구했습니다. "
        "두 방법이 같은 값을 내면 계산이 맞다는 근거가 되고, 헤스톤 값이 다른 것은 모형 가정(변동성도 움직임)이 다르기 때문입니다."
        + (" 미국형은 공식이 없어서 이항모형 값만 나옵니다." if american else "")
    )

    # ---- 지금 값 해석 ----
    price_ref = p_bin if american else p_bs
    g = ref_g
    kind_kr = "콜" if option == "call" else "풋"
    unit_amt = unit_s[:-1] if unit_s.endswith(("원",)) else unit_s
    one_pct = 0.01 * S
    lines = []
    d_ = g["delta"]
    ad = abs(d_)
    money = ("깊은 내가격(행사될 가능성이 매우 높음)" if ad > 0.8 else "내가격 쪽" if ad > 0.6 else
             "등가격 근처(행사될지 반반)" if ad >= 0.4 else "외가격 쪽" if ad >= 0.2 else "깊은 외가격(행사될 가능성이 낮음)")
    lines.append(
        f"**Δ 델타 {d_:+.4f}** — 주가가 {unit_s} 오르면 이 {kind_kr}은 약 {ad:.4f} {'오르고' if d_ > 0 else '내리고'}, "
        f"주가가 1%({fmt(one_pct)}) 오르면 약 {d_ * one_pct:+,.4f} 변합니다. "
        f"옵션 1개는 주식 {ad:.2f}주를 {'산' if d_ > 0 else '판(공매도한)'} 것처럼 움직이므로, "
        f"이 옵션 1개를 판 사람은 주식 {ad:.2f}주를 {'사서' if d_ > 0 else '팔아서'} 헤지합니다. "
        f"델타 크기로 보면 지금은 **{money}**입니다."
    )
    gm = g["gamma"]
    near_atm = abs(np.log(S / K)) < 0.5 * sigma * np.sqrt(T)
    lines.append(
        f"**Γ 감마 {gm:.6f}** — 주가가 1%({fmt(one_pct)}) 오르면 델타가 약 {gm * one_pct:+.4f} 변합니다 "
        f"({d_:+.4f} → {d_ + gm * one_pct:+.4f}). "
        + ("현재 주가가 행사가격 근처라 감마가 큰 구간이에요. 주가가 조금만 움직여도 델타가 크게 바뀌어 헤지를 자주 고쳐야 합니다."
           if near_atm else "현재 주가가 행사가격에서 떨어져 있어 감마가 비교적 작고, 델타가 천천히 변합니다.")
        + (" 만기가 가까워 감마가 더 뾰족해지는 시기입니다." if T < 30 / 365 and near_atm else "")
    )
    vg = g["vega"]
    lines.append(
        f"**ν 베가 {vg:+.4f}** — 변동성이 1%p 오르면 옵션이 약 {vg:+,.4f}"
        + (f"(현재 가격의 {vg / price_ref * 100:+.1f}%)" if price_ref and price_ref > 0 else "")
        + f" 변하고, 5%p 오르면 약 {5 * vg:+,.4f} 변합니다. "
        "옵션을 산 사람은 변동성이 커질수록 이득, 판 사람은 손해입니다."
    )
    th = g["theta"]
    if np.isfinite(th):
        lines.append(
            f"**Θ 세타 {th:+.4f}** — 다른 조건이 그대로면 하루에 약 {th:+,.4f}"
            + (f"(현재 가격의 {th / price_ref * 100:+.2f}%)" if price_ref and price_ref > 0 else "")
            + f", 일주일이면 약 {7 * th:+,.4f} 변합니다. "
            + ("시간이 지날수록 시간가치가 줄어드는 것으로, 옵션을 산 사람이 매일 내는 비용입니다."
               if th < 0 else "깊은 내가격 풋처럼 행사 대금의 이자 효과가 커서 시간이 지날수록 오히려 가치가 오르는 드문 경우입니다.")
        )
    rh = g["rho"]
    lines.append(
        f"**ρ 로 {rh:+.4f}** — 금리가 1%p 오르면 옵션이 약 {rh:+,.4f} 변합니다. "
        + ("만기가 1년 가까이 이상 남아 금리 영향이 큰 편입니다." if T >= 0.75 else
           "만기가 짧아 금리 영향은 다른 그릭보다 작습니다.")
    )
    # 하루 기준 가장 큰 위험
    day_move = sigma * S / np.sqrt(252)
    risks = {"주가 움직임(델타·감마)": abs(d_) * day_move + 0.5 * abs(gm) * day_move**2,
             "변동성 변화(베가, 1%p 기준)": abs(vg),
             "시간 경과(세타, 하루)": abs(th) if np.isfinite(th) else 0.0}
    top = max(risks, key=risks.get)
    lines.append(
        f"**정리** — 하루에 흔히 있는 주가 움직임(σ 기준 약 {fmt(day_move)})을 넣어 비교하면, 지금 이 옵션 가격을 가장 크게 흔드는 건 "
        f"**{top}**입니다 (주가 {risks['주가 움직임(델타·감마)']:,.4f} · 변동성 {risks['변동성 변화(베가, 1%p 기준)']:,.4f} · "
        f"시간 {risks['시간 경과(세타, 하루)']:,.4f})."
    )
    if h_g and abs(h_g["delta"] - g["delta"]) > 0.03:
        lines.append(
            f"**헤스톤과 비교** — 헤스톤 델타는 {h_g['delta']:+.4f}로 블랙-숄즈와 {h_g['delta'] - g['delta']:+.4f} 다릅니다. "
            "헤스톤은 주가가 움직일 때 변동성도 함께 움직인다고(ρ) 보기 때문에, 실제 헤지 수량이 달라질 수 있다는 뜻입니다."
        )
    st.markdown("**지금 값 해석**")
    st.markdown("\n".join(f"- {l_}" for l_ in lines))
    st.caption("해석은 위 표의 " + ("이항모형" if american else "블랙-숄즈") +
               " 값을 기준으로 하며, 다른 입력값은 그대로라고 가정한 근사입니다.")

    st.markdown("**주가에 따른 그릭 문자 곡선** (블랙-숄즈, 유럽형 기준)")
    gsel = st.radio("그릭", options=["Δ 델타", "Γ 감마", "ν 베가", "Θ 세타", "ρ 로"], horizontal=True, key="greek_sel")
    gkey = {"Δ": "delta", "Γ": "gamma", "ν": "vega", "Θ": "theta", "ρ": "rho"}[gsel.split()[0]]
    S_grid = np.linspace(0.5 * K, 1.5 * K, 200)
    fig = go.Figure()
    t_list = sorted({round(T, 4), round(T / 4, 4), 0.02}, reverse=True)
    shades = ["#1e3a8a", "#3b82f6", "#93c5fd"]
    for t_val, color in zip(t_list, shades):
        fig.add_trace(go.Scatter(x=S_grid, y=bs_greeks(S_grid, K, t_val, r, sigma, q, option)[gkey],
                                 mode="lines", name=f"만기까지 {t_val * 365:.0f}일", line=dict(color=color, width=2)))
    fig.add_vline(x=K, line_dash="dash", line_color=COLORS["k"], annotation_text="K")
    fig.add_vline(x=S, line_dash="dot", line_color=COLORS["bin"], annotation_text="현재 S")
    st.plotly_chart(base_layout(fig, "주가 S", gsel))
    st.caption({
        "delta": "만기가 다가올수록 곡선이 계단처럼 가팔라집니다. 행사가격 근처에서는 주가가 조금만 움직여도 델타가 크게 바뀝니다.",
        "gamma": "감마는 행사가격 근처에서 가장 크고, 만기가 가까울수록 뾰족해집니다. 만기 직전 등가격 옵션은 헤지가 가장 어렵습니다.",
        "vega": "베가도 행사가격 근처에서 가장 크지만, 감마와 반대로 만기가 길수록 큽니다. 오래 남은 옵션일수록 변동성에 민감합니다.",
        "theta": "세타는 보통 음수이고(하루 지날 때마다 가치 감소) 등가격·만기 직전에서 가장 크게 떨어집니다.",
        "rho": "콜은 금리가 오르면 가치가 오르고(+), 풋은 내립니다(−). 만기가 길수록 영향이 큽니다.",
    }[gkey])
    if american:
        st.info("곡선은 공식이 있는 유럽형으로 그렸습니다. 미국형 값은 위 표의 이항모형 열을 보세요.")

# ===============================================================
# ⑤ 시장가격과 비교
# ===============================================================
with tab5:
    st.subheader("옵션 시세 불러오기")
    if not stock:
        st.info("먼저 사이드바에서 종목이나 지수를 불러오세요. 한국은 **코스피200**·삼성전자 등, 미국은 **AAPL**·**S&P500** 등, "
                "코인은 **BTC**·**ETH**를 검색하면 됩니다. 그 기초자산의 옵션 시세를 가져옵니다.")
    else:
        us_mode = is_us(stock["market"])
        crypto_mode = is_crypto(stock["market"])
        want_kind = "CRYPTO" if crypto_mode else "US" if us_mode else "KRX"
        if crypto_mode:
            st.markdown(
                f"**{stock['name']}** 옵션을 세계 최대 코인 옵션 거래소 **Deribit**에서 받아옵니다. **인증키가 필요 없고 실시간**입니다. "
                "Deribit 옵션 가격은 코인 단위라서, 그 만기의 선물가격을 곱해 **달러로 환산**해 보여줍니다."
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
                st.caption(f"{ch['loaded_at']:%Y-%m-%d %H:%M} 불러옴 · {ch['svc']} · 옵션 {len(cdf)}종목 · "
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
                r_c, q_c = (0.0, 0.0) if ch["kind"] == "CRYPTO" else (r, q)   # 코인: Deribit 방식(선물가격·금리 0)
                sub["우리 계산 내재변동성"] = [implied_vol(p, S0, k, T_c, r_c, q_c, right) if p > 0 else np.nan
                                       for k, p in zip(sub["K"], sub["종가"])]
                src_iv = {"US": "Yahoo 내재변동성", "CRYPTO": "Deribit 내재변동성"}.get(ch["kind"], "KRX 내재변동성")
                cols = {
                    "행사가격": sub["K"].map(lambda x: f"{x:,.2f}" if (index_loaded() or us_mode) else f"{x:,.0f}"),
                    {"US": "가격 (중간호가)", "CRYPTO": "가격 (USD)"}.get(ch["kind"], "종가"):
                        sub["종가"].map(lambda x: "-" if np.isnan(x) else f"{x:,.2f}"),
                }
                if ch["kind"] == "CRYPTO":
                    cols[f"{stock['code']} 단위"] = [f"{c:.4f} ({b})" for c, b in zip(sub["코인 단위 가격"], sub["가격 기준"])]
                if ch["kind"] in ("US", "CRYPTO"):
                    cols["매수/매도"] = [f"{b:,.2f} / {s:,.2f}" if (b > 0 and s > 0) else "호가 없음"
                                     for b, s in zip(sub["매수호가"], sub["매도호가"])]
                cols.update({
                    "거래량": sub["거래량"].map(lambda x: "-" if np.isnan(x) else f"{x:,.0f}"),
                    "미결제": sub["미결제"].map(lambda x: "-" if np.isnan(x) else f"{x:,.0f}"),
                    src_iv: sub["제공 내재변동성"].map(lambda x: "-" if np.isnan(x) else f"{x * 100:.1f}%"),
                    "우리 계산 내재변동성": sub["우리 계산 내재변동성"].map(lambda x: "-" if np.isnan(x) else f"{x * 100:.1f}%"),
                })
                view = pd.DataFrame(cols)
                st.dataframe(view, hide_index=True, height=min(420, 38 + 35 * len(view)))
                if ch["kind"] == "CRYPTO":
                    basis = f"그 만기의 선물가격({px(S0)})을 기초자산으로 하고 금리·배당은 0으로 둔 채(Deribit과 같은 방식), "
                    left_txt = f"{days_c * 24:.0f}시간" if days_c < 2 else f"{days_c:.1f}일"
                else:
                    when = "불러올 때" if ch["kind"] == "US" else f"같은 날({sday:%m/%d})"
                    basis = f"{when} 기초자산 가격({px(S0)})과 사이드바의 r·q, "
                    left_txt = f"{days_c:.0f}일"
                st.caption(
                    f"'우리 계산 내재변동성'은 {basis}만기까지 남은 기간({left_txt})을 넣어 "
                    f"블랙-숄즈를 거꾸로 풀어 구했습니다. {src_iv.split()[0]}가 발표한 값과 비슷하면 우리 계산이 맞다는 또 하나의 근거가 됩니다. "
                    "약간의 차이는 금리·배당 가정과 만기 계산 방식 차이에서 옵니다. 거래량 0인 줄의 가격은 실제 체결가가 아닐 수 있습니다."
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
                f"적용했습니다. 기초자산을 그 만기의 선물가격 {px(ap['S0'])}으로, 금리와 배당을 0으로 맞췄습니다"
                f"(Deribit이 내재변동성을 계산하는 방식). 실시간 시세는 껐습니다. 만기까지 {ap['days']:.1f}일, "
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
    st.subheader("변동성 스마일: 행사가격별 내재변동성")
    src = st.session_state.get("smile_src")
    chain_ok = bool(src and stock and src.get("code") == stock["code"])
    manual = (not chain_ok) or st.toggle("직접 붙여 넣은 표로 그리기", key="smile_manual",
                                         help="끄면 위에서 '적용'한 옵션 체인의 콜·풋으로 그립니다.")
    if chain_ok and not manual:
        S_s, T_s = src["S0"], src["T"]
        r_s, q_s = (0.0, 0.0) if src["zero_rq"] else (r, q)
        sm = otm_smile(src["df"], S_s)
        sdata = pd.DataFrame({
            "K": sm["K"].astype(float), "권리": sm["권리"], "시장가격": sm["종가"].astype(float),
            "매수": sm["매수호가"].astype(float) if "매수호가" in sm else np.nan,
            "매도": sm["매도호가"].astype(float) if "매도호가" in sm else np.nan,
            "제공IV": sm["제공 내재변동성"].astype(float), "거래량": sm["거래량"].astype(float),
        })
        prov = {"US": "Yahoo", "CRYPTO": "Deribit", "KRX": "KRX"}[src["kind"]]
        st.caption(
            f"위에서 적용한 만기({T_s * 365:.1f}일)의 옵션 체인으로 그립니다. 기준가격 {px(S_s)}"
            + (" (그 만기의 선물가격, 금리·배당 0)" if src["zero_rq"] else f", r = {r_s * 100:.2f}%, q = {q_s * 100:.2f}%")
            + ". **외가격 원칙**: 행사가격이 기준가격보다 낮으면 풋, 높으면 콜을 씁니다. "
            "내가격 옵션은 가격 대부분이 내재가치라서 내재변동성이 불안정하게 나오기 때문입니다."
        )
    else:
        S_s, T_s, r_s, q_s, prov = S, T, r, q, None
        st.markdown(
            f"같은 만기({T * 365:.0f}일)의 **{'콜' if option == 'call' else '풋'}** 옵션 가격을 행사가격별로 붙여 넣으세요. "
            "한 줄에 `행사가격 시장가격` 형식이며, 엑셀에서 두 열을 복사해 붙여 넣어도 됩니다. "
            "위에서 옵션 체인을 불러와 '적용'하면 콜·풋을 함께 써서 자동으로 그립니다."
        )
        example = "\n".join(f"{atm_strike(S * m_, loaded_market()):g}\t" for m_ in (0.9, 0.95, 1.0, 1.05, 1.1))
        text = st.text_area("행사가격과 시장가격", key="mkt_table", height=160, placeholder=example.replace("\t", "  (가격)"))
        quotes = parse_market_quotes(text) if text else pd.DataFrame(columns=["K", "시장가격"])
        sdata = pd.DataFrame({"K": quotes["K"].astype(float), "권리": option, "시장가격": quotes["시장가격"].astype(float),
                              "매수": np.nan, "매도": np.nan, "제공IV": np.nan, "거래량": np.nan})

    if sdata.empty:
        st.caption("시장가격이 들어오면 행사가격별 내재변동성을 계산해 헤스톤 모형의 스마일, 블랙-숄즈의 평평한 선과 함께 그립니다.")
    elif american and manual:
        st.info("스마일 비교는 유럽형 기준입니다. 사이드바에서 유럽형을 고르세요.")
    else:
        def _iv(p, k, o):
            return implied_vol(p, S_s, k, T_s, r_s, q_s, o) if (p == p and p > 0) else np.nan
        sdata["시장IV"] = [_iv(p, k, o) for p, k, o in zip(sdata["시장가격"], sdata["K"], sdata["권리"])]
        sdata["매수IV"] = [_iv(p, k, o) for p, k, o in zip(sdata["매수"], sdata["K"], sdata["권리"])]
        sdata["매도IV"] = [_iv(p, k, o) for p, k, o in zip(sdata["매도"], sdata["K"], sdata["권리"])]
        sdata["BS"] = [bs_price(S_s, k, T_s, r_s, sigma, q_s, o) for k, o in zip(sdata["K"], sdata["권리"])]
        sdata["헤스톤"] = [heston_price(S_s, k, T_s, r_s, q=q_s, option=o, **HP) for k, o in zip(sdata["K"], sdata["권리"])]
        sdata["헤스톤IV"] = [_iv(p, k, o) for p, k, o in zip(sdata["헤스톤"], sdata["K"], sdata["권리"])]
        d1_ = (np.log(S_s / sdata["K"]) + (r_s - q_s + 0.5 * sdata["시장IV"] ** 2) * T_s) / (sdata["시장IV"] * np.sqrt(T_s))
        dcall = np.exp(-q_s * T_s) * norm.cdf(d1_)
        sdata["델타"] = np.where(sdata["권리"] == "call", dcall, dcall - np.exp(-q_s * T_s))
        valid = sdata[np.isfinite(sdata["시장IV"])]

        # 지표
        mk_m = skew_metrics(valid["K"], valid["시장IV"], S_s, T_s, r_s, q_s)
        Kd = np.linspace(sdata["K"].min(), sdata["K"].max(), 41)
        hd = [implied_vol(heston_price(S_s, k, T_s, r_s, q=q_s, option="put" if k < S_s else "call", **HP),
                          S_s, k, T_s, r_s, q_s, "put" if k < S_s else "call") for k in Kd]
        hs_m = skew_metrics(Kd, hd, S_s, T_s, r_s, q_s)

        def pct(x, signed=False):
            return "-" if not np.isfinite(x) else (f"{x * 100:+.2f}%p" if signed else f"{x * 100:.2f}%")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("ATM 내재변동성", pct(mk_m["atm"]), delta=f"헤스톤 {pct(hs_m['atm'])}", delta_color="off",
                  help="선도가격(F = S·e^((r−q)T)) 위치의 내재변동성")
        g2.metric("25Δ 리스크리버설", pct(mk_m["rr25"], True), delta=f"헤스톤 {pct(hs_m['rr25'], True)}", delta_color="off",
                  help="IV(콜 델타 0.25) − IV(풋 델타 −0.25). 음수면 하락에 대비하는 풋이 더 비싸다는 뜻(스큐)")
        g3.metric("25Δ 버터플라이", pct(mk_m["bf25"], True), delta=f"헤스톤 {pct(hs_m['bf25'], True)}", delta_color="off",
                  help="(IV콜25 + IV풋25)/2 − ATM. 양수면 양쪽 날개가 올라간 스마일 모양")
        g4.metric("기울기 (10%당)", pct(mk_m["slope10"], True), delta=f"헤스톤 {pct(hs_m['slope10'], True)}", delta_color="off",
                  help="행사가격이 10% 오를 때 IV 변화 (현재가 ±15% 구간 회귀)")
        _sh_m, _sh_h = smile_shape(mk_m), smile_shape(hs_m)
        _nm = (lambda sh: f"{sh['side']}이 높은 {sh['kind']}" if sh["side"] else sh["kind"])
        st.markdown(f"**곡선 모양**: 시장 = **{_nm(_sh_m)}**, 헤스톤(사이드바) = **{_nm(_sh_h)}** "
                    "(기울기 |RR25| ≤ 휨 BF25 → 스마일, ≥ 3배 → 스큐, 그 사이 → 스머크)")
        st.caption(f"현재가의 90% 행사가격 IV {pct(mk_m['iv90'])}, 110% 행사가격 IV {pct(mk_m['iv110'])} · "
                   f"IV를 구한 점 {len(valid)}개 / 전체 {len(sdata)}개")

        xmode = st.radio("가로축", options=["행사가격 K", "머니니스 K/S"], horizontal=True, key="smile_x")
        xs_ = (lambda k: k) if xmode == "행사가격 K" else (lambda k: np.asarray(k) / S_s)
        fig = go.Figure()
        has_ba = np.isfinite(valid["매수IV"]).any() and np.isfinite(valid["매도IV"]).any()
        err = dict(type="data", symmetric=False, array=((valid["매도IV"] - valid["시장IV"]) * 100).clip(lower=0).fillna(0),
                   arrayminus=((valid["시장IV"] - valid["매수IV"]) * 100).clip(lower=0).fillna(0),
                   thickness=1, width=3, color="#9ca3af") if has_ba else None
        fig.add_trace(go.Scatter(
            x=xs_(valid["K"]), y=valid["시장IV"] * 100, mode="markers+lines", name="시장 (외가격 옵션)",
            line=dict(color="#111827", width=1.5), marker=dict(size=8, symbol=["triangle-down" if o_ == "put" else "circle" for o_ in valid["권리"]]),
            error_y=err, customdata=np.stack([valid["K"], valid["시장가격"], valid["델타"]], axis=1),
            hovertemplate="K=%{customdata[0]:,.2f}<br>시장 IV=%{y:.2f}%<br>가격=%{customdata[1]:,.4f}<br>델타=%{customdata[2]:.3f}<extra></extra>"))
        if prov and np.isfinite(valid["제공IV"]).any():
            fig.add_trace(go.Scatter(x=xs_(valid["K"]), y=valid["제공IV"] * 100, mode="markers", name=f"{prov} 발표 IV",
                                     marker=dict(size=7, symbol="x", color="#9ca3af"),
                                     hovertemplate=f"{prov} IV=%{{y:.2f}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs_(Kd), y=np.array(hd) * 100, mode="lines", name="헤스톤 모형 (사이드바 파라미터)",
                                 line=dict(color=COLORS["anti"], width=2.5),
                                 hovertemplate="헤스톤 IV=%{y:.2f}%<extra></extra>"))
        fig.add_hline(y=sigma * 100, line_dash="dash", line_color=COLORS["bs"],
                      annotation_text=f"블랙-숄즈: 모든 행사가격에서 σ = {sigma * 100:.2f}%")
        fig.add_vline(x=float(xs_(S_s)), line_dash="dot", line_color=COLORS["k"], annotation_text="기준가격(ATM)")
        fig.update_layout(hovermode="closest")
        st.plotly_chart(base_layout(fig, xmode, "내재변동성 (%)", height=420))
        st.info(
            "**보라색 선 = 헤스톤 모형이 만들어 내는 스마일**입니다. 사이드바 '헤스톤 모형 설정'의 파라미터(v₀, θ, κ, ξ, ρ)로 "
            "행사가격마다 헤스톤 가격을 계산한 뒤, 그 가격을 블랙-숄즈에 거꾸로 넣어 구한 내재변동성을 이은 선이에요. "
            "시장 데이터가 아니라 **모형의 예측**이라서, 검은 점(시장)에 가까울수록 모형이 시장을 잘 설명하는 것입니다. "
            "ρ가 음수면 왼쪽(낮은 행사가격)이 올라가는 스큐가, ξ가 크면 양쪽 날개가 올라가는 스마일이 생깁니다."
            + (" 회색 세로줄은 매수·매도 호가로 구한 IV 범위, × 표시는 거래소·데이터 제공처가 발표한 IV입니다." if has_ba or prov else "")
        )

        def calibrate_cb(Ks_, ps_, os_):
            try:
                p_, rm_ = calibrate_heston(S_s, T_s, r_s, q_s, Ks_, ps_, os_,
                                           x0=dict(v0=h_v0, xi=max(h_xi, 0.05), rho=h_rho), fixed={"kappa": h_kappa})
            except Exception as e:  # noqa: BLE001
                st.session_state["calib_msg"] = None
                st.session_state["calib_err"] = f"맞추지 못했습니다: {e}"
                return
            st.session_state["h_link"] = False
            st.session_state["h_v0vol"] = float(round(np.sqrt(p_["v0"]) * 100, 1))
            st.session_state["h_thetavol"] = float(round(np.sqrt(p_["theta"]) * 100, 1))
            st.session_state["h_xi"] = float(round(min(max(p_["xi"], 0.01), 3.0), 2))
            st.session_state["h_rho"] = float(round(min(max(p_["rho"], -0.99), 0.99), 2))
            st.session_state["calib_err"] = None
            st.session_state["calib_msg"] = (f"시장 스마일에 맞췄습니다: √v₀ = {np.sqrt(p_['v0']) * 100:.1f}%, "
                                             f"ξ = {p_['xi']:.2f}, ρ = {p_['rho']:.2f} (κ = {h_kappa:.1f} 고정, θ = v₀) · "
                                             f"평균 IV 오차 약 {rm_ * 100:.2f}%p")
            st.session_state["calib_params"] = {**{k_: float(v_) for k_, v_ in p_.items()}, "rmse": float(rm_),
                                                "n": len(Ks_), "days": T_s * 365}

        fit = valid.iloc[np.linspace(0, len(valid) - 1, min(len(valid), 21)).round().astype(int)] if len(valid) else valid
        st.button("헤스톤을 이 시장 스마일에 맞추기 (캘리브레이션)", on_click=calibrate_cb,
                  args=(fit["K"].tolist(), fit["시장가격"].tolist(), fit["권리"].tolist()), disabled=len(valid) < 3,
                  help="v₀, ξ, ρ 를 최소제곱으로 찾아 사이드바에 넣습니다. 한 만기만으로는 κ와 θ를 구분하기 어려워 κ는 고정, θ = v₀ 로 둡니다.")
        if st.session_state.get("calib_err"):
            st.warning(st.session_state["calib_err"])
        elif st.session_state.get("calib_msg"):
            st.success(st.session_state["calib_msg"])
        cp = st.session_state.get("calib_params")
        if cp and not st.session_state.get("calib_err"):
            feller_l, feller_r = 2 * cp["kappa"] * cp["theta"], cp["xi"] ** 2
            st.markdown(f"**캘리브레이션 결과** (만기 {cp['days']:.1f}일, 시장 점 {cp['n']}개 사용)")
            st.dataframe(pd.DataFrame([
                {"기호": "v₀", "읽는 법": "브이 제로", "뜻": "현재 분산 (√v₀ = 현재 변동성)",
                 "값": f"{cp['v0']:.4f}  (√v₀ = {np.sqrt(cp['v0']) * 100:.2f}%)", "구한 방법": "시장에 맞춤"},
                {"기호": "θ", "읽는 법": "세타", "뜻": "장기 평균 분산 (√θ = 장기 변동성)",
                 "값": f"{cp['theta']:.4f}  (√θ = {np.sqrt(cp['theta']) * 100:.2f}%)", "구한 방법": "v₀와 같게 둠"},
                {"기호": "κ", "읽는 법": "카파", "뜻": "평균회귀 속도 (분산이 θ로 돌아가는 빠르기)",
                 "값": f"{cp['kappa']:.2f}", "구한 방법": "고정 (사이드바 값)"},
                {"기호": "ξ", "읽는 법": "크사이", "뜻": "변동성의 변동성 → 스마일(양쪽 날개) 크기",
                 "값": f"{cp['xi']:.4f}", "구한 방법": "시장에 맞춤"},
                {"기호": "ρ", "읽는 법": "로", "뜻": "주가와 변동성의 상관계수 → 스큐(기울기) 방향·크기",
                 "값": f"{cp['rho']:+.4f}", "구한 방법": "시장에 맞춤"},
                {"기호": "RMSE", "읽는 법": "-", "뜻": "시장 IV와 헤스톤 IV의 평균 차이",
                 "값": f"{cp['rmse'] * 100:.3f}%p", "구한 방법": "-"},
                {"기호": "2κθ > ξ²", "읽는 법": "펠러 조건", "뜻": "만족하면 분산이 0까지 떨어지지 않음",
                 "값": f"{feller_l:.4f} {'>' if feller_l > feller_r else '≤'} {feller_r:.4f}",
                 "구한 방법": "충족" if feller_l > feller_r else "미충족 (계산은 되지만 해석상 한계)"},
            ]), hide_index=True)
            st.caption("슬라이더는 반올림된 값(변동성 0.1%, ξ·ρ 0.01 단위)이라 표의 값과 끝자리가 조금 다를 수 있습니다. "
                       "발표 자료에는 이 표의 값을 쓰세요.")

        dec_k = 2 if (S_s < 1000 or index_loaded() or is_us(loaded_market())) else 0
        tbl = pd.DataFrame({
            "행사가격": sdata["K"].map(lambda x: f"{x:,.{dec_k}f}"),
            "K/S": (sdata["K"] / S_s).map(lambda x: f"{x:.3f}"),
            "사용": sdata["권리"].map({"call": "콜", "put": "풋"}),
            "시장가격": sdata["시장가격"].map(lambda x: "-" if not np.isfinite(x) else f"{x:,.4f}"),
            "매수 IV": sdata["매수IV"].map(pct), "시장 IV": sdata["시장IV"].map(pct), "매도 IV": sdata["매도IV"].map(pct),
        })
        if prov:
            tbl[f"{prov} IV"] = sdata["제공IV"].map(pct)
        tbl["델타"] = sdata["델타"].map(lambda x: "-" if not np.isfinite(x) else f"{x:+.3f}")
        tbl[f"BS 이론가 (σ={sigma * 100:.1f}%)"] = sdata["BS"].map(lambda x: f"{x:,.4f}")
        tbl["헤스톤 이론가"] = sdata["헤스톤"].map(lambda x: f"{x:,.4f}")
        tbl["헤스톤 IV"] = sdata["헤스톤IV"].map(pct)
        tbl["시장 − 헤스톤 IV"] = (sdata["시장IV"] - sdata["헤스톤IV"]).map(lambda x: pct(x, True))
        st.dataframe(tbl, hide_index=True, height=min(460, 38 + 35 * len(tbl)))
        st.caption("IV가 '-'인 줄은 그 가격을 설명하는 변동성이 없는 경우입니다(무차익 범위 밖, 호가 없음, 만기 직전 등). "
                   "3차원 곡면과 만기별 스큐는 ⑥ 탭에서 볼 수 있습니다.")

# ===============================================================
# ⑥ 3D 그래프
# ===============================================================
with tab6:
    st.subheader("유한차분법으로 푼 옵션 가격 곡면")
    st.markdown(
        "블랙-숄즈 공식을 쓰지 않고, 옵션 가격이 따르는 **편미분방정식**을 주가 × 시간 격자 위에서 직접 풉니다.  \n"
        "τ를 만기까지 남은 시간이라 하면 ∂V/∂τ = ½σ²S²·∂²V/∂S² + (r−q)S·∂V/∂S − rV 이고, 만기(τ = 0)의 내재가치에서 출발해 "
        "τ를 한 칸씩 늘려 가며 오늘(τ = T)의 가격까지 계산합니다."
    )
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
    e1.metric(f"{meth} 가격", "발산" if not np.isfinite(g["price"]) else fmt(g["price"]))
    e2.metric(f"기준값 ({ref_name})", fmt(ref))
    e3.metric("오차", "-" if not np.isfinite(g["price"]) else f"{g['price'] - ref:+.{max(dec, 4)}f}")
    e4.metric("계산 시간", f"{g['ms']:.1f} ms")
    if meth == "FTCS":
        if fd_N < need_N:
            st.error(f"**FTCS 불안정**: 안정 조건 λ = Δτ·(σ²M² + r) ≤ 1 인데 지금 λ = {g['lam']:.2f} 입니다. "
                     f"시간 칸 수 N을 **{need_N} 이상**으로 늘리거나 BTCS·CN을 쓰세요. "
                     "아래 곡면이 톱니처럼 튀거나 폭발하는 게 바로 수치적 불안정입니다.")
        else:
            st.success(f"FTCS 안정 조건 만족: λ = {g['lam']:.2f} ≤ 1 (N ≥ {need_N} 필요)")
    else:
        st.caption(f"{meth}는 암시적 방법이라 Δτ와 상관없이 안정합니다. (같은 격자에서 FTCS라면 λ = {g['lam']:.2f}, N ≥ {need_N} 필요)")
    if american:
        st.caption("미국형은 매 시간 칸마다 '계속 보유 가치'와 '즉시 행사 가치' 중 큰 값을 택하는 투영 방식으로 계산했습니다.")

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
    if np.isfinite(g["price"]):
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
        rows_fd.append({"방법": mth, "가격": fmt(gg["price"]) if ok_ else "발산",
                        "오차": f"{gg['price'] - ref:+.6f}" if ok_ else "-",
                        "계산 시간": f"{gg['ms']:.1f} ms", "안정": "예" if gg["stable"] else "아니오 (λ > 1)",
                        "정확도": order + ", ΔS 2차", "특징": {"FTCS": "명시적, 빠르지만 조건부 안정",
                                                          "BTCS": "암시적(삼중대각 연립방정식), 항상 안정",
                                                          "CN": "FTCS와 BTCS의 평균, 항상 안정·가장 정확"}[mth]})
    st.markdown(f"**세 방법 비교** (M = {fd_M}, N = {fd_N})")
    st.dataframe(pd.DataFrame(rows_fd), hide_index=True)
    if not american and np.isfinite(g["price"]):
        band_ = (Sg_ > g["Smin"] + 2 * g["dS"]) & (Sg_ < g["Smax"] - 2 * g["dS"])
        err_s = g["V"][-1][band_] - bs_price(Sg_[band_], K, T, r, sigma, q, option)
        fig = go.Figure(go.Scatter(x=Sg_[band_], y=err_s, mode="lines", line=dict(color=COLORS["bin"], width=2),
                                   name=f"{meth} − 블랙-숄즈"))
        fig.add_hline(y=0, line_color=COLORS["k"])
        fig.add_vline(x=K, line_dash="dash", line_color=COLORS["k"], annotation_text="K")
        st.plotly_chart(base_layout(fig, "주가 S", "오차 (유한차분 − 공식)", height=280))
        st.caption("오차는 행사가격 근처(만기 내재가치가 꺾이는 곳)에서 가장 큽니다. M과 N을 늘리면 줄어듭니다.")

    st.divider()
    st.subheader("가격 곡면: 여러 행사가격 × 여러 만기")
    st.markdown(
        "위 곡면은 **옵션 하나**의 가치가 주가와 시간에 따라 어떻게 변하는지였다면, 이 곡면은 **오늘 거래되는 여러 옵션**을 "
        "행사가격 × 만기 판에 펼친 것입니다. 곡면은 모형 이론가, 점은 실제 시장가격입니다."
    )
    chv_p = st.session_state.get("chain")
    chain_ok_p = bool(chv_p and not chv_p.get("error") and stock and (
        (chv_p.get("kind") == "CRYPTO" and is_crypto(stock["market"])) or
        (chv_p.get("kind") == "US" and is_us(stock["market"])) or
        (chv_p.get("kind") == "KRX" and not is_us(stock["market"]) and not is_crypto(stock["market"]))))
    pc1, pc2, pc3 = st.columns(3)
    pmodel = pc1.radio("이론가 모형", options=["블랙-숄즈 (사이드바 σ)", "헤스톤 (사이드바 파라미터)"], key="pg_model")
    pright = pc2.radio("권리", options=["콜", "풋"], horizontal=True, key="pg_right",
                       index=0 if option == "call" else 1)
    pzero = pc3.checkbox("거래량 0인 행사가격도 포함", value=False, key="pg_zero",
                         help="한국 옵션은 거래가 없어도 종가(기준가)가 나옵니다. 실제 체결이 아니라서 기본은 뺍니다.")
    p_opt = "call" if pright == "콜" else "put"
    model_key = "BS" if pmodel.startswith("블랙") else "Heston"
    mpts = []
    if chain_ok_p:
        if chv_p["kind"] == "US" and not chain_expiry_items(chv_p, stock, r, q):
            st.button("만기 여러 개 불러오기 (최대 8개, Yahoo Finance)", on_click=load_us_multi, key="pg_us_multi")
        mpts = market_price_points(chv_p, stock, r, q, p_opt, pzero)
    if len(mpts) >= 2:
        allK = np.unique(np.concatenate([p_["K"] for p_ in mpts]))
        if len(allK) > 45:
            allK = allK[np.linspace(0, len(allK) - 1, 45).round().astype(int)]
        rows_p = tuple((p_["S0"], p_["T"], p_["r"], p_["q"]) for p_ in mpts)
        Zp = cached_price_grid(tuple(allK), rows_p, p_opt, model_key, sigma, HP_KEY)
        days_p = [p_["days"] for p_ in mpts]
        # 시장가격 − 이론가
        mk_k, mk_d, mk_p, mk_th, mk_e = [], [], [], [], []
        for p_ in mpts:
            th = cached_price_grid(tuple(p_["K"]), ((p_["S0"], p_["T"], p_["r"], p_["q"]),), p_opt, model_key, sigma, HP_KEY)[0]
            mk_k += list(p_["K"]); mk_d += [p_["days"]] * len(p_["K"]); mk_p += list(p_["price"]); mk_th += list(th)
            mk_e += [p_["exp"]] * len(p_["K"])
        mdf_p = pd.DataFrame({"만기": mk_e, "남은 일수": mk_d, "K": mk_k, "시장가격": mk_p, "이론가": mk_th})
        mdf_p["차이"] = mdf_p["시장가격"] - mdf_p["이론가"]
        # 가격 차이를 %로 보면 싼 외가격 옵션(이론가 ≈ 0)에서 수천 %로 튀므로, 내재변동성 차이(%p)로 비교한다
        S0_of = {p_["exp"]: (p_["S0"], p_["T"], p_["r"], p_["q"]) for p_ in mpts}
        iv_m, iv_t = [], []
        for e_, k_, mp_, tp_ in zip(mdf_p["만기"], mdf_p["K"], mdf_p["시장가격"], mdf_p["이론가"]):
            S0_, T_, r_, q_ = S0_of[e_]
            iv_m.append(implied_vol(mp_, S0_, k_, T_, r_, q_, p_opt))
            iv_t.append(sigma if model_key == "BS" else implied_vol(tp_, S0_, k_, T_, r_, q_, p_opt))
        mdf_p["시장IV"], mdf_p["모형IV"] = np.array(iv_m, float), np.array(iv_t, float)
        mdf_p["IV차이"] = (mdf_p["시장IV"] - mdf_p["모형IV"]) * 100      # %p

        fig = go.Figure(go.Surface(x=allK, y=days_p, z=Zp, colorscale="Viridis", opacity=0.75,
                                   colorbar=dict(title="이론가", len=0.7),
                                   hovertemplate="K=%{x:,.2f}<br>만기 %{y:.1f}일<br>이론가=%{z:,.4f}<extra></extra>"))
        above = mdf_p["차이"] >= 0
        for msk, col, nm in ((above, "#dc2626", "시장가 > 이론가"), (~above, "#2563eb", "시장가 < 이론가")):
            d_ = mdf_p[msk]
            fig.add_trace(go.Scatter3d(
                x=d_["K"], y=d_["남은 일수"], z=d_["시장가격"], mode="markers", name=nm,
                marker=dict(size=4, color=col),
                customdata=np.stack([d_["이론가"], d_["차이"], d_["IV차이"]], axis=1) if len(d_) else None,
                hovertemplate="K=%{x:,.2f}<br>%{y:.1f}일<br>시장가=%{z:,.4f}<br>이론가=%{customdata[0]:,.4f}"
                              "<br>가격 차이=%{customdata[1]:+,.4f}<br>IV 차이=%{customdata[2]:+.2f}%p<extra></extra>"))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), showlegend=True,
                          legend=dict(orientation="h", y=0, yanchor="bottom", x=0),
                          scene=dict(xaxis_title="행사가격 K (실제 상장)", yaxis_title="만기까지 일수 (실제 만기)",
                                     zaxis_title=f"{pright} 가격", camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
        st.plotly_chart(fig)
        S_ref = float(np.median([p_["S0"] for p_ in mpts]))
        st.caption(f"실제 만기 {len(mpts)}개 × 상장 행사가격 {len(allK)}개(기준가격 {px(S_ref)}의 ±30%). "
                   "빨간 점은 시장가가 이론가보다 비싼 옵션, 파란 점은 싼 옵션입니다. 손가락으로 돌려 볼 수 있습니다.")

        # 한눈에 보기: 어디서 벌어지나 (2D 열지도)
        hm = mdf_p.pivot_table(index="만기", columns="K", values="IV차이", aggfunc="mean")
        order = mdf_p.drop_duplicates("만기").sort_values("남은 일수")["만기"].tolist()
        hm = hm.reindex(order)
        lim = max(float(np.nanpercentile(np.abs(hm.values), 95)), 0.5) if np.isfinite(hm.values).any() else 5.0
        fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns.astype(float), y=[f"{d:.0f}일 ({e})" for e, d in
                                   zip(order, mdf_p.drop_duplicates("만기").set_index("만기").loc[order, "남은 일수"])],
                                   colorscale="RdBu_r", zmid=0, zmin=-lim, zmax=lim,
                                   colorbar=dict(title="IV 차이 %p"),
                                   hovertemplate="K=%{x:,.2f}<br>%{y}<br>시장 IV − 모형 IV = %{z:+.2f}%p<extra></extra>"))
        fig.add_vline(x=S_ref, line_dash="dot", line_color=COLORS["k"], annotation_text="기준가격")
        fig = base_layout(fig, "행사가격 K", "", height=340)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=50))
        fig.update_yaxes(automargin=True, type="category")
        fig.update_xaxes(automargin=True)
        st.plotly_chart(fig)
        st.caption("한눈에 보기: 칸마다 (시장가격으로 구한 내재변동성) − (모형의 변동성). 빨간 칸은 시장이 모형보다 비싸게, "
                   "파란 칸은 싸게 거래하는 옵션입니다. 가격 차이를 %로 보면 이론가가 0에 가까운 외가격 옵션에서 수천 %로 튀어서, "
                   "실무처럼 변동성 단위로 비교합니다. 빈 칸은 그 만기에 그 행사가격이 없거나 내재변동성을 구할 수 없는 경우입니다.")

        # 해석
        dd = mdf_p.dropna(subset=["IV차이"])
        if len(dd):
            lo, hi = dd.loc[dd["IV차이"].idxmin()], dd.loc[dd["IV차이"].idxmax()]
            left, right_ = dd[dd["K"] < S_ref]["IV차이"].mean(), dd[dd["K"] > S_ref]["IV차이"].mean()
            dmed = dd["남은 일수"].median()
            short_, long_ = dd[dd["남은 일수"] <= dmed]["IV차이"].mean(), dd[dd["남은 일수"] > dmed]["IV차이"].mean()
            mdl = "σ" if model_key == "BS" else "헤스톤 IV"
            lines = [f"내재변동성을 구한 {len(dd)}개 옵션에서 시장 IV − {mdl} IV 평균은 **{dd['IV차이'].mean():+.2f}%p**, "
                     f"절댓값 평균은 **{dd['IV차이'].abs().mean():.2f}%p**입니다. "
                     + ("시장이 전반적으로 모형보다 비싸게(변동성을 높게) 보고 있습니다." if dd["IV차이"].mean() > 1
                        else "시장이 전반적으로 모형보다 싸게(변동성을 낮게) 보고 있습니다." if dd["IV차이"].mean() < -1
                        else "전체 수준은 모형과 비슷합니다."),
                     f"가장 비싸게 거래: K {hi['K']:,g} · {hi['만기']} (**{hi['IV차이']:+.2f}%p**), "
                     f"가장 싸게 거래: K {lo['K']:,g} · {lo['만기']} (**{lo['IV차이']:+.2f}%p**)"]
            if np.isfinite(left) and np.isfinite(right_):
                lines.append(f"기준가격보다 낮은 행사가격 평균 {left:+.2f}%p, 높은 행사가격 평균 {right_:+.2f}%p → "
                             + ("낮은 행사가격 쪽이 상대적으로 비쌉니다(왼쪽이 높은 **스큐**를 모형이 덜 반영)." if left > right_ + 1
                                else "높은 행사가격 쪽이 상대적으로 비쌉니다." if right_ > left + 1
                                else "좌우 차이는 크지 않아 모형이 기울기를 잘 맞춥니다."))
            if np.isfinite(short_) and np.isfinite(long_) and dd["남은 일수"].nunique() > 1:
                lines.append(f"짧은 만기 평균 {short_:+.2f}%p, 긴 만기 평균 {long_:+.2f}%p → "
                             + ("만기에 따라 시장이 보는 변동성이 다릅니다(**기간구조**)." if abs(short_ - long_) > 1
                                else "만기에 따른 차이는 크지 않습니다."))
            lines.append("판 전체가 한 색이면 변동성 **수준**이 시장과 다른 것이고, 행사가격·만기에 따라 색이 갈리면 모형의 **모양**이 "
                         "시장과 다른 것입니다. 만기가 며칠 안 남은 깊은 외가격 옵션은 가격이 아주 작아 IV가 크게 흔들리니 덜 믿으세요.")
            with st.container(border=True):
                st.markdown("**그래프 해석**\n" + "\n".join(f"- {x}" for x in lines))
        with st.expander("숫자로 보기"):
            show_p = mdf_p.copy()
            for c_ in ("시장가격", "이론가", "차이"):
                show_p[c_] = show_p[c_].map(lambda v: f"{v:,.4f}")
            for c_ in ("시장IV", "모형IV"):
                show_p[c_] = show_p[c_].map(lambda v: f"{v * 100:.2f}%" if np.isfinite(v) else "-")
            show_p["IV차이"] = show_p["IV차이"].map(lambda v: f"{v:+.2f}%p" if np.isfinite(v) else "-")
            show_p["남은 일수"] = show_p["남은 일수"].map(lambda v: f"{v:.1f}")
            st.dataframe(show_p, hide_index=True)
    else:
        if chain_ok_p:
            st.info("만기가 2개 이상 있어야 판으로 펼칠 수 있습니다." +
                    (" 위 버튼으로 미국 옵션 만기를 여러 개 불러오세요." if chv_p["kind"] == "US" else
                     " '거래량 0인 행사가격도 포함'을 켜 보세요."))
        else:
            st.caption("⑤ 탭에서 옵션 시세를 불러오면 **실제 상장 행사가격과 실제 만기**로 그립니다. "
                       "지금은 현재가 주변의 가상 행사가격 × 대표 만기로 모형 곡면만 보여 줍니다.")
        hK = np.round(np.linspace(S * 0.7, S * 1.3, 25), 6)
        hdays = [7, 30, 60, 91, 182, 273, 365]
        Zh = cached_price_grid(tuple(hK), tuple((S, d_ / 365, r, q) for d_ in hdays), p_opt, model_key, sigma, HP_KEY)
        fig = go.Figure(go.Surface(x=hK, y=hdays, z=Zh, colorscale="Viridis", opacity=0.9,
                                   colorbar=dict(title="이론가", len=0.7),
                                   hovertemplate="K=%{x:,.2f}<br>만기 %{y:.0f}일<br>이론가=%{z:,.4f}<extra></extra>"))
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          scene=dict(xaxis_title="행사가격 K (가상)", yaxis_title="만기까지 일수", zaxis_title=f"{pright} 가격",
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
        st.plotly_chart(fig)

    st.divider()
    st.subheader("내재변동성 곡면: 행사가격 × 만기")
    chv = st.session_state.get("chain")
    chain_here = bool(chv and not chv.get("error") and stock and (
        (chv.get("kind") == "CRYPTO" and is_crypto(stock["market"])) or
        (chv.get("kind") == "US" and is_us(stock["market"])) or
        (chv.get("kind") == "KRX" and not is_us(stock["market"]) and not is_crypto(stock["market"]))))
    with st.expander("저장해 둔 옵션 호가 CSV 사용"):
        upload = st.file_uploader("옵션 호가 스냅샷", type=["csv"], key="iv_snapshot")
        st.caption("필수 열 · " + ", ".join(SNAPSHOT_COLUMNS) + " · 날짜는 YYYY-MM-DD")
        fetched = st.session_state.get("us_multi") or {}
        if chain_here and chv["kind"] == "US" and fetched.get("code") == stock["code"] and fetched.get("data"):
            export = pd.concat([
                frame[["K", "권리", "매수호가", "매도호가"]].assign(
                    symbol=stock["code"], as_of=chv["day"].isoformat(), spot=chv["S0"], expiry=expiry)
                for expiry, frame in fetched["data"] if not frame.empty
            ], ignore_index=True) if any(not frame.empty for _, frame in fetched["data"]) else pd.DataFrame()
            if not export.empty:
                export = export.rename(columns={"K": "strike", "권리": "right", "매수호가": "bid", "매도호가": "ask"})
                export = export.dropna(subset=["bid", "ask"])
                st.download_button("조회한 호가 CSV 저장", export[list(SNAPSHOT_COLUMNS)].to_csv(index=False),
                                   f"{stock['code']}-option-quotes.csv", "text/csv")
    src_opts = ["헤스톤 모형"] + (["시장 (불러온 옵션 체인)"] if chain_here else [])
    surf_src = st.radio("곡면 데이터", options=src_opts, horizontal=True, key="surf_src")
    if not chain_here and upload is None:
        st.caption("미국 종목의 옵션 호가를 조회하거나 저장된 CSV를 올리면 시장 IV 점을 볼 수 있습니다.")

    if stock and is_us(stock["market"]):
        def refresh_surface_quotes():
            if not (st.session_state.get("chain") or {}).get("expiries"):
                load_krx_chain()
            if (st.session_state.get("chain") or {}).get("expiries"):
                load_us_multi()

        st.button("Yahoo 옵션 호가를 분홍색 점으로 표시", on_click=refresh_surface_quotes)
        if chv and chv.get("error"):
            st.warning(f"옵션 만기 조회 실패 · {chv['error']}")
        um = st.session_state.get("us_multi") or {}
        if um.get("code") == stock["code"] and um.get("errors"):
            st.warning("일부 만기 호가 조회 실패 · " + " / ".join(um["errors"][:3]))
    observations = market_surface_points(chv, stock, r, q) if chain_here else []
    observation_label = "Yahoo 시장 IV (중간호가)"
    if upload is not None:
        try:
            observations, snapshot_label = snapshot_iv_points(upload, r, q)
            observation_label = "CSV 시장 IV (중간호가)"
            st.caption(f"CSV 스냅샷 · {snapshot_label}")
            if not observations:
                st.info("CSV에서 계산할 수 있는 양방향 호가가 없습니다.")
        except (ValueError, TypeError, AttributeError) as error:
            st.warning(f"호가 CSV 확인 필요 · {error}")

    pts = []
    if surf_src.startswith("시장"):
        pts = observations
        if not pts:
            st.info("곡면을 만들 만큼 내재변동성을 구한 만기가 없습니다." +
                    (" 위 버튼으로 만기 여러 개를 불러오세요." if chv["kind"] == "US" else ""))
        mny = np.round(np.arange(0.70, 1.3001, 0.025), 3)
        if pts:
            days_l = [p_["days"] for p_ in pts]
            Zs = np.array([[np.interp(m_, p_["m"], p_["iv"], left=np.nan, right=np.nan) for m_ in mny] for p_ in pts])
    else:
        days_l = [30, 60, 91, 182, 273, 365, 547, 730]
        mny = np.round(np.arange(0.70, 1.3001, 0.05), 3)
        Zs = cached_heston_surface(S, r, q, HP_KEY, tuple(days_l), tuple(mny))
        for d_, row_ in zip(days_l, Zs):
            ok_ = np.isfinite(row_)
            pts.append({"exp": f"{d_}일", "days": d_, "S0": S, "K": mny[ok_] * S, "m": mny[ok_], "iv": row_[ok_],
                        "T": d_ / 365, "r": r, "q": q})
    if pts:
        fig = go.Figure(go.Surface(x=mny, y=days_l, z=Zs * 100, colorscale="RdYlBu_r", opacity=0.9,
                                   colorbar=dict(title="IV (%)", len=0.7),
                                   hovertemplate="K/S=%{x:.3f}<br>만기 %{y:.0f}일<br>IV=%{z:.2f}%<extra></extra>"))
        if observations:
            fig.add_trace(go.Scatter3d(x=np.concatenate([p_["m"] for p_ in observations]),
                                       y=np.concatenate([[p_["days"]] * len(p_["m"]) for p_ in observations]),
                                       z=np.concatenate([p_["iv"] for p_ in observations]) * 100, mode="markers",
                                       marker=dict(size=4, color="#f472d0"), name=observation_label,
                                       hovertemplate="K/S=%{x:.3f}<br>%{y:.1f}일<br>IV=%{z:.2f}%<extra></extra>"))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          scene=dict(xaxis_title="머니니스 K/S", yaxis_title="만기까지 일수", zaxis_title="내재변동성 (%)",
                                     camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.8))))
        st.plotly_chart(fig)
        st.caption("블랙-숄즈가 맞다면 이 곡면은 σ 높이의 **평평한 판**이어야 합니다. 실제로는 행사가격 방향으로 기울고(스큐) "
                   "휘며(스마일), 만기 방향으로도 높이가 달라집니다(기간구조). "
                   + ("시장 곡면은 만기별 점을 보간하며, 데이터가 없는 구간은 비워 둡니다."
                      if surf_src.startswith("시장") else "헤스톤 곡면은 사이드바의 헤스톤 파라미터로 계산합니다."))

        if observations:
            st.caption("분홍색 점은 양방향 호가의 중간값에서 역산했습니다. 미국 개별주식 옵션에는 유럽형 공식으로 계산한 근사 IV를 표시합니다.")
        st.subheader("스큐 한눈에 보기")
        sk1, sk2 = st.columns(2)
        palette = ["#1e3a8a", "#2563eb", "#0891b2", "#16a34a", "#ca8a04", "#ea580c", "#dc2626", "#9333ea"]
        fig = go.Figure()
        metrics_rows = []
        for j, p_ in enumerate(pts):
            fig.add_trace(go.Scatter(x=p_["m"], y=p_["iv"] * 100, mode="lines+markers", name=f"{p_['days']:.0f}일",
                                     line=dict(color=palette[j % len(palette)], width=2), marker=dict(size=4),
                                     hovertemplate="K/S=%{x:.3f}<br>IV=%{y:.2f}%<extra></extra>"))
            mt = skew_metrics(p_["K"], p_["iv"], p_["S0"], p_["T"], p_["r"], p_["q"])
            metrics_rows.append({"만기": p_["exp"], "남은 일수": p_["days"], "ATM": mt["atm"], "RR25": mt["rr25"],
                                 "BF25": mt["bf25"], "기울기10": mt["slope10"], "점 수": len(p_["m"])})
        fig.add_vline(x=1.0, line_dash="dot", line_color=COLORS["k"])
        fig.update_layout(hovermode="closest", legend=dict(orientation="h", y=1.12))
        with sk1:
            st.plotly_chart(base_layout(fig, "머니니스 K/S", "내재변동성 (%)", height=360))
            st.caption("만기별 스마일. 만기가 짧을수록 보통 더 가파르게 휩니다.")
        mdf = pd.DataFrame(metrics_rows)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mdf["남은 일수"], y=mdf["ATM"] * 100, mode="lines+markers", name="ATM IV (%)",
                                 line=dict(color=COLORS["bs"], width=2)))
        fig.add_trace(go.Scatter(x=mdf["남은 일수"], y=mdf["RR25"] * 100, mode="lines+markers", name="25Δ 리스크리버설 (%p)",
                                 line=dict(color=COLORS["anti"], width=2, dash="dash"), yaxis="y2"))
        fig.update_layout(yaxis2=dict(title="리스크리버설 (%p)", overlaying="y", side="right", showgrid=False),
                          hovermode="x unified")
        with sk2:
            st.plotly_chart(base_layout(fig, "만기까지 일수", "ATM 내재변동성 (%)", height=360))
            st.caption("만기별 ATM 변동성(기간구조)과 스큐 크기. 리스크리버설이 음수일수록 하락에 대비하는 풋이 비싼 것입니다.")
        show_m = mdf.copy()
        show_m["남은 일수"] = show_m["남은 일수"].map(lambda x: f"{x:.1f}")
        for c_ in ["ATM"]:
            show_m[c_] = show_m[c_].map(lambda x: "-" if not np.isfinite(x) else f"{x * 100:.2f}%")
        for c_ in ["RR25", "BF25", "기울기10"]:
            show_m[c_] = show_m[c_].map(lambda x: "-" if not np.isfinite(x) else f"{x * 100:+.2f}%p")
        show_m = show_m.rename(columns={"ATM": "ATM IV", "RR25": "25Δ 리스크리버설", "BF25": "25Δ 버터플라이",
                                        "기울기10": "기울기 (10%당)"})
        st.dataframe(show_m, hide_index=True)

st.divider()
st.caption("모든 모형은 test_models.py 의 검증 테스트(교재 예제 재현, 풋콜패리티, 수렴, 경제적 상식)를 통과했습니다.")
