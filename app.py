"""
옵션 가격결정 비교기
"미래 주가는 모르는데, 옵션 가격은 어떻게 하나로 정해질까?
 전혀 다른 세 가지 방법으로 계산해도 같은 답이 나올까?"

실행: streamlit run app.py
"""

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_data import fetch_listing, find_in_listing, load_stock, round_strike
from models import (
    bs_price, bs_delta,
    binomial_price, binomial_tree, binomial_convergence, binomial_delta,
    mc_price, mc_convergence, mc_sample_paths,
    payoff, put_call_parity_gap,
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


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_listing():
    return fetch_listing()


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


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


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
    st.session_state["K"] = round_strike(float(data["price"]))
    if data["sigma"] == data["sigma"]:  # NaN 이 아니면
        st.session_state["sigma_pct"] = round(clamp(data["sigma"] * 100, 5.0, 150.0), 1)
    if data.get("q") is not None:
        st.session_state["q_pct"] = round(clamp(data["q"] * 100, 0.0, 10.0), 2)
    if data.get("r") is not None:
        st.session_state["r_pct"] = round(clamp(data["r"], 0.0, 10.0), 2)


def clear_stock():
    st.session_state["stock"] = None
    st.session_state["load_error"] = None
    for k_, v_ in DEFAULTS.items():
        st.session_state[k_] = v_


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
    st.header("종목 불러오기")
    query = st.text_input("종목명 또는 코드", key="query", placeholder="예: 삼성전자, 005930")
    if query:
        listing, listing_src = cached_listing()
        matches = find_in_listing(query, listing).head(30)
        st.caption(listing_src)
    else:
        matches = pd.DataFrame()
    if query and matches.empty:
        st.caption("검색 결과가 없습니다. 6자리 종목코드로도 검색해 보세요.")
    if not matches.empty:
        rows = list(matches[["Code", "Name", "Market"]].itertuples(index=False, name=None))
        pick = st.selectbox("종목 선택", options=range(len(rows)),
                            format_func=lambda i: f"{rows[i][1]} ({rows[i][0]}, {rows[i][2]})")
        st.text_input("ECOS API 키 (선택)", key="ecos_key", type="password",
                      help="한국은행 ECOS에서 무료로 발급. 비워 두면 공개 sample 키로 시도하고, 실패하면 직접 입력합니다.")
        st.button("불러와서 채우기", type="primary", on_click=apply_stock, args=rows[pick])
    if st.session_state.get("stock"):
        st.button("예시 값으로 되돌리기", on_click=clear_stock)

    st.header("옵션 조건")
    option_label = st.radio("옵션 종류", options=["콜", "풋"], horizontal=True)
    style_label = st.radio("행사 방식", options=["유럽형", "미국형"], horizontal=True)
    S = st.number_input("현재 주가 S", min_value=1.0, step=1.0, key="S")
    K = st.number_input("행사가격 K", min_value=1.0, step=1.0, key="K")
    T = st.slider("만기 T (년)", min_value=0.05, max_value=3.0, step=0.05, key="T")
    r = st.slider("무위험이자율 r (%)", min_value=0.0, max_value=10.0, step=0.01, key="r_pct") / 100
    sigma = st.slider("변동성 σ (%)", min_value=5.0, max_value=150.0, step=0.1, key="sigma_pct") / 100
    q = st.slider("배당수익률 q (%)", min_value=0.0, max_value=10.0, step=0.01, key="q_pct") / 100

    st.header("계산 설정")
    steps = st.slider("이항모형 단계 수 N", min_value=1, max_value=1000, value=200)
    n_paths = st.select_slider(
        "몬테카를로 경로 수",
        options=[1_000, 5_000, 10_000, 50_000, 100_000, 500_000],
        value=50_000,
    )
    antithetic = st.checkbox("대조변수 기법 사용 (Z와 −Z를 짝지어 뽑기)", value=True)
    seed = int(st.number_input("난수 시드", min_value=0, max_value=9999, value=42, step=1))

option = "call" if option_label == "콜" else "put"
american = style_label == "미국형"
args = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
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
    "**몬테카를로**(미래를 수만 번 시뮬레이션) — 으로 계산해 보고 같은 답이 나오는지 확인합니다."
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
        m1.metric("현재 주가", f"{stock['price']:,.0f}원")
        m1.caption(f"{stock['asof']:%Y-%m-%d} 종가 · {stock['price_source']}")
        if stock.get("q") is not None:
            m2.metric("배당수익률 q", f"{stock['q'] * 100:.2f}%")
            m2.caption("최근 1년 주당배당금 합계 ÷ 현재가")
        else:
            m2.metric("배당수익률 q", "직접 입력")
        if stock.get("r") is not None:
            m3.metric("무위험이자율 r", f"{stock['r']:.2f}%")
            m3.caption(f"국고채 3년 · {stock['r_date'][:4]}-{stock['r_date'][4:6]}-{stock['r_date'][6:]} · 한국은행 ECOS")
        else:
            m3.metric("무위험이자율 r", "직접 입력")
        m4.metric("변동성 σ (추정)", f"{stock['sigma'] * 100:.1f}%")
        m4.caption("과거 1년 일별 수익률로 추정")
        for w in stock.get("warnings", []):
            st.warning(w)
        st.caption(f"행사가격은 현재가에 가까운 {round_strike(stock['price']):,.0f}원(등가격)으로 자동 설정했습니다. "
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

tab1, tab2, tab3, tab4 = st.tabs(["① 가격 비교", "② 수렴 과정", "③ 원리 보기", "④ 델타"])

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

    c1, c2, c3 = st.columns(3)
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
        rows = []
        for name, c, p in [("블랙-숄즈", c_bs, p_bs2), ("이항모형", c_bin, p_bin2), ("몬테카를로", c_mc, p_mc2)]:
            rows.append({
                "방법": name,
                "콜 C": round(c, 4),
                "풋 P": round(p, 4),
                "C − P": round(c - p, 4),
                "S·e^(−qT) − K·e^(−rT)": round(rhs, 4),
                "차이": f"{put_call_parity_gap(c, p, S, K, T, r, q):.2e}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("블랙-숄즈와 이항모형은 차이가 사실상 0, 몬테카를로는 무작위 오차만큼 차이가 납니다.")

    with st.expander("세 방법 한 줄 요약"):
        st.markdown(
            "- **블랙-숄즈**: 주가가 연속적으로 무작위하게 움직인다고 보고 유도한 닫힌 공식. 가장 빠르고 정확하지만 유럽형에만 쓸 수 있음\n"
            "- **이항모형**: 주가가 한 기간마다 오르거나 내린다고 보고 나무를 그린 뒤, 만기에서부터 거꾸로 가치를 계산. 단계를 잘게 쪼갤수록 블랙-숄즈에 가까워짐\n"
            "- **몬테카를로**: 미래 주가를 수만 번 무작위로 만들어 보고, 그때의 옵션 수익을 평균 내서 현재가치로 할인. 경로가 많을수록 정확해짐\n\n"
            "세 방법 모두 **위험중립 세계**(모든 자산의 기대수익률 = 무위험이자율)를 가정한다는 점이 공통점입니다."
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
    st.subheader("델타: 주가가 1원 오르면 옵션 가격은 얼마나 오를까?")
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

st.divider()
st.caption("모든 모형은 test_models.py 의 검증 테스트(교재 예제 재현, 풋콜패리티, 수렴, 경제적 상식)를 통과했습니다.")
