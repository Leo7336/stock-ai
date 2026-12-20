import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from google import genai
from openai import OpenAI

st.set_page_config(
    page_title="多市场股票批量排雷与周期分析",
    page_icon="📊",
    layout="wide",
)

DEFAULT_FAVORITES = {
    "核心自选": "AMAT, MU, NVDA, TSM, STM, 0981.HK, 9988.HK",
    "收息与观察": "ME8U.SI, 601985.SS, GOOGL, MSFT",
}

ALIAS_HINTS = {
    "micron": [("MU", "Micron Technology, Inc.", "NASDAQ", "EQUITY")],
    "美光": [("MU", "Micron Technology, Inc.", "NASDAQ", "EQUITY")],
    "腾讯": [
        ("0700.HK", "Tencent Holdings Ltd.", "Hong Kong", "EQUITY"),
        ("TCEHY", "Tencent Holdings Ltd.", "OTC", "EQUITY"),
    ],
    "阿里": [
        ("9988.HK", "Alibaba Group Holding Ltd.", "Hong Kong", "EQUITY"),
        ("BABA", "Alibaba Group Holding Ltd.", "NYSE", "EQUITY"),
    ],
    "中芯": [
        ("0981.HK", "SMIC", "Hong Kong", "EQUITY"),
        ("688981.SS", "SMIC", "Shanghai", "EQUITY"),
    ],
    "台积电": [
        ("TSM", "Taiwan Semiconductor Manufacturing", "NYSE", "EQUITY"),
        ("2330.TW", "TSMC", "Taiwan", "EQUITY"),
    ],
    "英伟达": [("NVDA", "NVIDIA Corporation", "NASDAQ", "EQUITY")],
    "谷歌": [("GOOGL", "Alphabet Inc.", "NASDAQ", "EQUITY")],
    "微软": [("MSFT", "Microsoft Corporation", "NASDAQ", "EQUITY")],
    "意法": [("STM", "STMicroelectronics N.V.", "NYSE", "EQUITY")],
    "应用材料": [("AMAT", "Applied Materials, Inc.", "NASDAQ", "EQUITY")],
}


# ---------------------------------------------------------
# 0. Favorite 持久化读写（优先 GitHub favorites.json，无 Token 时退回会话内存）
# ---------------------------------------------------------
def _gh_config() -> tuple[str, str, str, str]:
    token = str(st.secrets.get("GITHUB_TOKEN", "") or "").strip()
    repo = str(st.secrets.get("GITHUB_REPO", "Leo7336/stock-ai") or "").strip()
    branch = str(st.secrets.get("GITHUB_BRANCH", "main") or "main").strip()
    path = (
        str(st.secrets.get("FAVORITES_PATH", "favorites.json") or "favorites.json")
        .strip()
        .lstrip("/")
    )
    return token, repo, branch, path


def _gh_request(
    method: str, url: str, token: str, payload: dict | None = None
) -> tuple[int, dict]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "streamlit-stock-ai",
    }
    data_bytes = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(body) if body else {}
        except Exception:
            parsed = {"message": body}
        return e.code, parsed


def load_favorites_from_github() -> tuple[dict[str, str], str | None, str]:
    token, repo, branch, path = _gh_config()
    if not token or not repo:
        return (
            dict(DEFAULT_FAVORITES),
            None,
            "未配置 GITHUB_TOKEN，当前仅在本次会话中修改（刷新会重置）。",
        )

    url = (
        f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"
        f"?ref={urllib.parse.quote(branch)}"
    )
    status, data = _gh_request("GET", url, token)
    if status == 200 and "content" in data:
        raw_json = base64.b64decode(data["content"]).decode("utf-8")
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict) and parsed:
            cleaned = {
                str(k).strip(): str(v).strip()
                for k, v in parsed.items()
                if str(k).strip()
            }
            return (
                cleaned or dict(DEFAULT_FAVORITES),
                data.get("sha"),
                f"已从 GitHub ({path}) 读取自选分组。",
            )
    if status == 404:
        return (
            dict(DEFAULT_FAVORITES),
            None,
            f"仓库中尚无 {path}，保存时将自动创建。",
        )
    return (
        dict(DEFAULT_FAVORITES),
        None,
        f"读取 {path} 失败（HTTP {status}），暂用默认分组。",
    )


def save_favorites_to_github(
    fav_dict: dict[str, str], sha: str | None
) -> tuple[bool, str, str | None]:
    token, repo, branch, path = _gh_config()
    if not token or not repo:
        return (
            False,
            "未配置 GITHUB_TOKEN，无法写入仓库；已更新当前页面会话。",
            sha,
        )

    url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"
    get_status, get_data = _gh_request(
        "GET", f"{url}?ref={urllib.parse.quote(branch)}", token
    )
    latest_sha = get_data.get("sha") if get_status == 200 else sha

    encoded = base64.b64encode(
        json.dumps(fav_dict, ensure_ascii=False, indent=2).encode("utf-8")
    ).decode("ascii")

    payload = {
        "message": "Update favorite stock groups",
        "content": encoded,
        "branch": branch,
    }
    if latest_sha:
        payload["sha"] = latest_sha

    put_status, put_data = _gh_request("PUT", url, token, payload=payload)
    if put_status in (200, 201):
        new_sha = (put_data.get("content") or {}).get("sha") or latest_sha
        return True, f"已保存到 GitHub {path}。", new_sha

    err_msg = put_data.get("message") or f"HTTP {put_status}"
    return False, f"保存失败：{err_msg}", latest_sha


# ---------------------------------------------------------
# 0.5 宏观红黄绿灯监控（VIX / MOVE / BIZD / HYG / USDJPY + 可选 FRED）
# ---------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def _fetch_fred_latest(series_id: str, api_key: str) -> float | None:
    if not api_key:
        return None
    params = urllib.parse.urlencode(
        {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 5,
        }
    )
    url = f"https://api.stlouisfed.org/fred/series/observations?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "streamlit-stock-ai"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for obs in data.get("observations") or []:
        val = obs.get("value")
        if val not in (None, "", "."):
            try:
                return float(val)
            except Exception:
                continue
    return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_macro_traffic_light(fred_key: str = "") -> dict:
    symbols = {
        "VIX": "^VIX",
        "MOVE": "^MOVE",
        "BIZD": "BIZD",
        "HYG": "HYG",
        "USDJPY": "USDJPY=X",
    }
    snapshots: dict[str, dict] = {}
    for label, sym in symbols.items():
        try:
            hist = yf.Ticker(sym).history(period="1mo")
            closes = (
                pd.to_numeric(hist["Close"], errors="coerce").dropna()
                if not hist.empty
                else pd.Series(dtype=float)
            )
            if len(closes) >= 2:
                last_v = float(closes.iloc[-1])
                prev_5d = float(closes.iloc[max(0, len(closes) - 6)])
                chg_5d = (last_v - prev_5d) / prev_5d * 100.0 if prev_5d else 0.0
                snapshots[label] = {"val": round(last_v, 2), "chg_5d": round(chg_5d, 2)}
            elif len(closes) == 1:
                snapshots[label] = {"val": round(float(closes.iloc[-1]), 2), "chg_5d": 0.0}
            else:
                snapshots[label] = {"val": None, "chg_5d": None}
        except Exception:
            snapshots[label] = {"val": None, "chg_5d": None}

    ccc_spread_bps = None
    bb_spread_bps = None
    if fred_key:
        try:
            ccc = _fetch_fred_latest("BAMLH0A3HYC", fred_key)
            bb = _fetch_fred_latest("BAMLH0A1HYBB", fred_key)
            if ccc is not None and bb is not None:
                ccc_spread_bps = round((ccc - bb) * 100.0, 0)
                bb_spread_bps = round(bb * 100.0, 0)
        except Exception:
            pass

    red_reasons = []
    yellow_reasons = []

    vix_v = snapshots["VIX"]["val"]
    move_v = snapshots["MOVE"]["val"]
    bizd_chg = snapshots["BIZD"]["chg_5d"]
    hyg_chg = snapshots["HYG"]["chg_5d"]
    usdjpy_chg = snapshots["USDJPY"]["chg_5d"]

    if vix_v is not None:
        if vix_v >= 30:
            red_reasons.append(f"VIX {vix_v} ≥ 30")
        elif vix_v >= 22:
            yellow_reasons.append(f"VIX {vix_v} ≥ 22")

    if move_v is not None:
        if move_v >= 130:
            red_reasons.append(f"MOVE {move_v} ≥ 130")
        elif move_v >= 115:
            yellow_reasons.append(f"MOVE {move_v} ≥ 115")

    if bizd_chg is not None and bizd_chg <= -6.0:
        yellow_reasons.append(f"BIZD 5日跌 {bizd_chg}%")
    if hyg_chg is not None and hyg_chg <= -3.5:
        red_reasons.append(f"HYG 5日跌 {hyg_chg}%")
    elif hyg_chg is not None and hyg_chg <= -1.8:
        yellow_reasons.append(f"HYG 5日跌 {hyg_chg}%")

    if usdjpy_chg is not None and usdjpy_chg <= -4.0:
        red_reasons.append(f"日元5日急升({usdjpy_chg}%)")
    elif usdjpy_chg is not None and usdjpy_chg <= -2.0:
        yellow_reasons.append(f"USDJPY 5日跌 {usdjpy_chg}%")

    if ccc_spread_bps is not None:
        if ccc_spread_bps >= 1350:
            red_reasons.append(f"CCC-BB {ccc_spread_bps:.0f}bps")
        elif ccc_spread_bps >= 1150:
            yellow_reasons.append(f"CCC-BB {ccc_spread_bps:.0f}bps")

    if red_reasons:
        light = "🔴 红灯（系统性防守）"
        action = "优先降杠杆/减周期，保流动性"
    elif yellow_reasons:
        light = "🟡 黄灯（提高警惕）"
        action = "不追高、留现金、收紧安全边际"
    else:
        light = "🟢 绿灯（正常运作）"
        action = "按纪律分批接货与跟踪"

    return {
        "light": light,
        "action": action,
        "snapshots": snapshots,
        "ccc_spread_bps": ccc_spread_bps,
        "bb_spread_bps": bb_spread_bps,
        "reasons": red_reasons or yellow_reasons or ["主要指标处于常规区间"],
    }


if "favorites" not in st.session_state:
    loaded_fav, loaded_sha, fav_msg = load_favorites_from_github()
    st.session_state["favorites"] = loaded_fav
    st.session_state["favorites_sha"] = loaded_sha
    st.session_state["favorites_status"] = fav_msg

first_group_name = next(iter(st.session_state["favorites"].keys()))
if (
    "active_fav_group" not in st.session_state
    or st.session_state["active_fav_group"] not in st.session_state["favorites"]
):
    st.session_state["active_fav_group"] = first_group_name
if "tickers_input" not in st.session_state:
    st.session_state["tickers_input"] = st.session_state["favorites"][
        st.session_state["active_fav_group"]
    ]
if "search_candidates" not in st.session_state:
    st.session_state["search_candidates"] = []
if "search_status" not in st.session_state:
    st.session_state["search_status"] = ""
if "brief_df" not in st.session_state:
    st.session_state["brief_df"] = None
if "metrics_list" not in st.session_state:
    st.session_state["metrics_list"] = []
if "history_details" not in st.session_state:
    st.session_state["history_details"] = {}
if "ai_reports" not in st.session_state:
    st.session_state["ai_reports"] = []


# ---------------------------------------------------------
# 1. 侧边栏：红黄绿灯宏观监控 + 多服务商与多模型配置
# ---------------------------------------------------------
with st.sidebar:
    st.subheader("🚦 宏观红黄绿灯监控")
    fred_key = str(st.secrets.get("FRED_API_KEY", "") or "").strip()
    col_m_ref, _ = st.columns([2, 3])
    with col_m_ref:
        if st.button("刷新灯号", use_container_width=True):
            fetch_macro_traffic_light.clear()

    macro_state = fetch_macro_traffic_light(fred_key=fred_key)
    st.markdown(f"**{macro_state['light']}**")
    st.caption(f"动作：{macro_state['action']}｜依据：{'；'.join(macro_state['reasons'])}")

    snap = macro_state["snapshots"]
    m_rows = []
    for k in ["VIX", "MOVE", "BIZD", "HYG", "USDJPY"]:
        item = snap.get(k) or {}
        m_rows.append({
            "指标": k,
            "最新": item.get("val"),
            "5日(%)": item.get("chg_5d"),
        })
    if macro_state["ccc_spread_bps"] is not None:
        m_rows.append({
            "指标": "CCC-BB(bps)",
            "最新": macro_state["ccc_spread_bps"],
            "5日(%)": None,
        })
    st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.header("AI 模型与 API 配置")

    provider = st.selectbox(
        "选择模型服务商",
        options=["Gemini", "DeepSeek", "自定义 OpenAI 兼容接口"],
        index=0,
    )

    custom_base_url = ""

    if provider == "Gemini":
        api_key = st.text_input(
            "粘贴你的 Gemini API Key",
            type="password",
            placeholder="AIza... 或 AQ...",
        )
        gemini_options = [
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "自定义输入...",
        ]
        selected_gemini = st.selectbox(
            "选择 Gemini 模型",
            options=gemini_options,
            index=0,
        )
        if selected_gemini == "自定义输入...":
            model_name = st.text_input(
                "输入自定义 Gemini 模型名称",
                value="gemini-4-hydrogen",
            )
        else:
            model_name = selected_gemini
        st.caption("Gemini 适合免费配额轮换与快速批量分析。")

    elif provider == "DeepSeek":
        api_key = st.text_input(
            "粘贴你的 DeepSeek API Key",
            type="password",
            placeholder="sk-...",
        )
        deepseek_options = [
            "deepseek-chat",
            "deepseek-reasoner",
            "自定义输入...",
        ]
        selected_deepseek = st.selectbox(
            "选择 DeepSeek 模型",
            options=deepseek_options,
            index=0,
        )
        if selected_deepseek == "自定义输入...":
            model_name = st.text_input(
                "输入自定义 DeepSeek 模型名称",
                value="deepseek-chat",
            )
        else:
            model_name = selected_deepseek
        st.caption("DeepSeek 走 OpenAI 兼容接口，需确保账户有可用 API 额度。")

    else:
        custom_base_url = st.text_input(
            "Base URL（接口根地址）",
            placeholder="例如：https://api.groq.com/openai/v1 或 https://openrouter.ai/api/v1",
        )
        api_key = st.text_input(
            "粘贴 API Key",
            type="password",
            placeholder="填入对应平台的 API Key",
        )
        model_name = st.text_input(
            "输入模型名称（Model ID）",
            placeholder="例如：llama-3.3-70b-versatile 或免费模型 ID",
        )
        st.caption("支持任何遵循 OpenAI `/v1/chat/completions` 规范的接口。")

    st.divider()
    st.subheader("可选：备选行情与缓存设置")
    data_source_mode = st.selectbox(
        "行情抓取策略",
        options=["yfinance 优先 + Finnhub 补缺", "仅用 yfinance"],
        index=0,
    )
    finnhub_key = st.text_input(
        "Finnhub API Key（可选，主要补美股报价）",
        type="password",
        placeholder="留空则仅用 yfinance",
    )
    cache_ttl_hours = st.slider(
        "历史财报缓存时长（小时）", min_value=1, max_value=24, value=6
    )

    st.divider()
    st.caption(
        "代码格式：美股 GOOGL | 港股 0981.HK | A股 601985.SS / 002430.SZ | "
        "新加坡 ME8U.SI | 马来 1023.KL | 印尼 BBRI.JK"
    )


# ---------------------------------------------------------
# 2. 关键字搜公司代码
# ---------------------------------------------------------
def _http_yahoo_search(kw: str, max_results: int = 8) -> list[dict]:
    url = (
        "https://query2.finance.yahoo.com/v1/finance/search?q="
        + urllib.parse.quote(kw)
        + f"&quotesCount={max_results}&newsCount=0"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        },
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    quotes = data.get("quotes") or []
    items = []
    for q in quotes:
        symbol = q.get("symbol")
        if not symbol:
            continue
        items.append({
            "代码": symbol,
            "名称": q.get("shortname") or q.get("longname") or "",
            "市场/交易所": q.get("exchDisp") or q.get("exchange") or "",
            "类型": q.get("quoteType") or "",
        })
    return items


def search_companies_by_keyword(
    keyword: str, max_results: int = 8
) -> tuple[list[dict], str]:
    kw = (keyword or "").strip()
    if not kw:
        return [], "请输入关键字。"

    items: list[dict] = []
    seen: set[str] = set()
    sources_used: list[str] = []

    def add_rows(rows: list[dict], src_label: str) -> None:
        added = False
        for r in rows:
            sym = (r.get("代码") or "").strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                items.append({
                    "代码": sym,
                    "名称": r.get("名称") or "",
                    "市场/交易所": r.get("市场/交易所") or "",
                    "类型": r.get("类型") or "",
                })
                added = True
        if added and src_label not in sources_used:
            sources_used.append(src_label)

    try:
        res = yf.Search(query=kw, max_results=max_results)
        quotes = getattr(res, "quotes", None) or []
        yf_rows = [
            {
                "代码": q.get("symbol"),
                "名称": q.get("shortname") or q.get("longname") or "",
                "市场/交易所": q.get("exchDisp") or q.get("exchange") or "",
                "类型": q.get("quoteType") or "",
            }
            for q in quotes
            if q.get("symbol")
        ]
        add_rows(yf_rows, "yf.Search")
    except Exception:
        pass

    if len(items) < 3:
        try:
            http_rows = _http_yahoo_search(kw, max_results=max_results)
            add_rows(http_rows, "Yahoo直连")
        except Exception:
            pass

    kw_lower = kw.lower()
    alias_rows = []
    for alias_key, tuple_list in ALIAS_HINTS.items():
        if alias_key in kw_lower or kw_lower in alias_key:
            for sym, nm, exch, qt in tuple_list:
                alias_rows.append({
                    "代码": sym,
                    "名称": nm,
                    "市场/交易所": exch,
                    "类型": qt,
                })
    if alias_rows:
        add_rows(alias_rows, "常用映射")

    final_items = items[:max_results]
    if not final_items:
        return [], f"未搜到“{kw}”的匹配结果，可尝试英文名或直接在下方输入代码。"

    src_text = " / ".join(sources_used) if sources_used else "默认"
    return final_items, f"已找到 {len(final_items)} 条结果（来源：{src_text}）"


# ---------------------------------------------------------
# 3. 股票代码解析、4季度+5年历史抓取（含5年PEG/ROE/负债率）、多源行情指标与排雷计算
# ---------------------------------------------------------
def parse_tickers(raw_text: str, max_count: int = 10) -> list[str]:
    parts = [t.strip().upper() for t in raw_text.replace("\n", ",").split(",")]
    cleaned = []
    for p in parts:
        if p and p not in cleaned:
            cleaned.append(p)
    return cleaned[:max_count]


def append_tickers_to_input(new_symbols: list[str]) -> None:
    current_list = parse_tickers(
        st.session_state.get("tickers_input", ""), max_count=20
    )
    for sym in new_symbols:
        s = sym.strip().upper()
        if s and s not in current_list:
            current_list.append(s)
    st.session_state["tickers_input"] = ", ".join(current_list[:10])


def _safe_df_attr(stock: yf.Ticker, attr_names: list[str]) -> pd.DataFrame:
    for name in attr_names:
        try:
            df = getattr(stock, name, None)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except Exception:
            continue
    return pd.DataFrame()


def _extract_series(df: pd.DataFrame, candidates: list[str], limit: int) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    row = None
    for cand in candidates:
        if cand in df.index:
            row = df.loc[cand]
            break
    if row is None:
        lower_map = {str(idx).strip().lower(): idx for idx in df.index}
        for cand in candidates:
            key = cand.strip().lower()
            if key in lower_map:
                row = df.loc[lower_map[key]]
                break
    if row is None:
        return pd.Series(dtype=float)

    s = pd.to_numeric(row, errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=float)
    try:
        s.index = pd.to_datetime(s.index)
    except Exception:
        pass
    s = s.sort_index()
    return s.tail(limit)


def _calc_cagr(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return None
    start_val = float(clean.iloc[0])
    end_val = float(clean.iloc[-1])
    periods = len(clean) - 1
    if start_val <= 0 or end_val <= 0 or periods <= 0:
        return None
    return (end_val / start_val) ** (1.0 / periods) - 1.0


def _calc_yoy_last(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return None
    prev_val = float(clean.iloc[-2])
    curr_val = float(clean.iloc[-1])
    if prev_val == 0:
        return None
    return (curr_val - prev_val) / abs(prev_val) * 100.0


def _series_to_records(series: pd.Series, fmt: str) -> dict[str, float]:
    if series is None or series.empty:
        return {}
    out = {}
    for k, v in series.items():
        try:
            label = pd.to_datetime(k).strftime(fmt)
        except Exception:
            label = str(k)
        out[label] = float(v)
    return out


@st.cache_data(ttl=21600, show_spinner=False)
def _cached_statements(
    ticker: str,
    ttl_bucket: int,
    current_pe: float | None = None,
    current_roe_pct: float | None = None,
) -> dict:
    _ = ttl_bucket
    stock = yf.Ticker(ticker)

    inc_ann = _safe_df_attr(stock, ["income_stmt", "financials"])
    cf_ann = _safe_df_attr(stock, ["cashflow", "cash_flow"])
    bs_ann = _safe_df_attr(stock, ["balance_sheet", "balance_sheet_stmt"])

    inc_qtr = _safe_df_attr(stock, ["quarterly_income_stmt", "quarterly_financials"])
    cf_qtr = _safe_df_attr(stock, ["quarterly_cashflow", "quarterly_cash_flow"])

    rev_5y = _extract_series(inc_ann, ["Total Revenue", "Operating Revenue"], 5)
    ni_5y = _extract_series(inc_ann, ["Net Income", "Net Income Common Stockholders"], 5)
    ebit_5y = _extract_series(inc_ann, ["EBIT", "Operating Income"], 5)
    ocf_5y = _extract_series(
        cf_ann, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], 5
    )
    capex_5y = _extract_series(cf_ann, ["Capital Expenditure"], 5)
    fcf_5y = _extract_series(cf_ann, ["Free Cash Flow"], 5)
    if fcf_5y.empty and not ocf_5y.empty and not capex_5y.empty:
        aligned = pd.DataFrame({"ocf": ocf_5y, "capex": capex_5y}).dropna()
        if not aligned.empty:
            fcf_5y = aligned["ocf"] + aligned["capex"].abs() * -1.0

    eq_5y = _extract_series(
        bs_ann, ["Stockholders Equity", "Total Equity Gross Minority Interest"], 5
    )
    debt_5y = _extract_series(bs_ann, ["Total Debt"], 5)
    assets_5y = _extract_series(bs_ann, ["Total Assets"], 5)
    cash_5y = _extract_series(
        bs_ann,
        ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
        5,
    )

    roic_5y_dict: dict[str, float] = {}
    roe_5y_dict: dict[str, float] = {}
    debt_ratio_5y_dict: dict[str, float] = {}

    if not ebit_5y.empty and not eq_5y.empty:
        for dt in ebit_5y.index.intersection(eq_5y.index):
            ebit_v = float(ebit_5y.loc[dt])
            eq_v = float(eq_5y.loc[dt])
            debt_v = float(debt_5y.get(dt, 0.0) or 0.0) if not debt_5y.empty else 0.0
            cash_v = float(cash_5y.get(dt, 0.0) or 0.0) if not cash_5y.empty else 0.0
            ic = eq_v + debt_v - cash_v
            if ic > 0:
                roic_5y_dict[pd.to_datetime(dt).strftime("%Y")] = round(
                    (ebit_v * 0.79) / ic * 100.0, 2
                )

    if not ni_5y.empty and not eq_5y.empty:
        for dt in ni_5y.index.intersection(eq_5y.index):
            eq_v = float(eq_5y.loc[dt])
            if eq_v != 0:
                roe_5y_dict[pd.to_datetime(dt).strftime("%Y")] = round(
                    float(ni_5y.loc[dt]) / abs(eq_v) * 100.0, 2
                )

    if not debt_5y.empty and not assets_5y.empty:
        for dt in debt_5y.index.intersection(assets_5y.index):
            assets_v = float(assets_5y.loc[dt])
            if assets_v > 0:
                debt_ratio_5y_dict[pd.to_datetime(dt).strftime("%Y")] = round(
                    float(debt_5y.loc[dt]) / assets_v * 100.0, 2
                )

    rev_4q = _extract_series(inc_qtr, ["Total Revenue", "Operating Revenue"], 4)
    ni_4q = _extract_series(inc_qtr, ["Net Income", "Net Income Common Stockholders"], 4)
    fcf_4q = _extract_series(cf_qtr, ["Free Cash Flow"], 4)
    if fcf_4q.empty:
        ocf_4q = _extract_series(
            cf_qtr, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], 4
        )
        capex_4q = _extract_series(cf_qtr, ["Capital Expenditure"], 4)
        if not ocf_4q.empty and not capex_4q.empty:
            aligned_q = pd.DataFrame({"ocf": ocf_4q, "capex": capex_4q}).dropna()
            if not aligned_q.empty:
                fcf_4q = aligned_q["ocf"] + aligned_q["capex"].abs() * -1.0

    rev_5y_cagr = _calc_cagr(rev_5y)
    ni_5y_cagr = _calc_cagr(ni_5y)
    fcf_5y_cagr = _calc_cagr(fcf_5y)
    rev_4q_trend = _calc_yoy_last(rev_4q)

    ni_cagr_pct = round(ni_5y_cagr * 100.0, 2) if ni_5y_cagr is not None else None
    peg_5y = (
        round(float(current_pe) / float(ni_cagr_pct), 2)
        if (
            current_pe is not None
            and current_pe > 0
            and ni_cagr_pct is not None
            and ni_cagr_pct > 0
        )
        else None
    )

    roe_vals = list(roe_5y_dict.values())
    roe_5y_avg = round(float(np.mean(roe_vals)), 2) if roe_vals else current_roe_pct

    debt_vals = list(debt_ratio_5y_dict.values())
    debt_ratio_5y_avg = round(float(np.mean(debt_vals)), 2) if debt_vals else None

    roic_vals = list(roic_5y_dict.values())
    roic_5y_avg = round(float(np.mean(roic_vals)), 2) if roic_vals else None
    roic_trend = (
        f"{roic_vals[0]:.1f}%→{roic_vals[-1]:.1f}%"
        if len(roic_vals) >= 2
        else (f"{roic_vals[0]:.1f}%" if len(roic_vals) == 1 else "N/A")
    )

    return {
        "5Y营收CAGR(%)": round(rev_5y_cagr * 100.0, 2) if rev_5y_cagr is not None else None,
        "5Y净利CAGR(%)": ni_cagr_pct,
        "5Y_PEG(代理)": peg_5y,
        "5Y_ROE均值(%)": roe_5y_avg,
        "5Y资产负债率均值(%)": debt_ratio_5y_avg,
        "5Y_FCF_CAGR(%)": round(fcf_5y_cagr * 100.0, 2) if fcf_5y_cagr is not None else None,
        "近4季营收环比(%)": round(rev_4q_trend, 2) if rev_4q_trend is not None else None,
        "近4季FCF正值": (
            f"{int((fcf_4q > 0).sum())}/{len(fcf_4q)}" if not fcf_4q.empty else "N/A"
        ),
        "近5年FCF正值": (
            f"{int((fcf_5y > 0).sum())}/{len(fcf_5y)}" if not fcf_5y.empty else "N/A"
        ),
        "5Y_ROIC均值(%)": roic_5y_avg,
        "5Y_ROIC轨迹": roic_trend,
        "4Q_records": {
            "营收": _series_to_records(rev_4q, "%Y-%m-%d"),
            "净利润": _series_to_records(ni_4q, "%Y-%m-%d"),
            "自由现金流": _series_to_records(fcf_4q, "%Y-%m-%d"),
        },
        "5Y_records": {
            "营收": _series_to_records(rev_5y, "%Y"),
            "净利润": _series_to_records(ni_5y, "%Y"),
            "自由现金流": _series_to_records(fcf_5y, "%Y"),
            "近似ROIC(%)": roic_5y_dict,
            "ROE(%)": roe_5y_dict,
            "资产负债率(%)": debt_ratio_5y_dict,
        },
    }


def _fetch_finnhub_quote(ticker: str, token: str) -> dict:
    clean_token = (token or "").strip()
    if not clean_token or "." in ticker:
        return {}
    url = (
        f"https://finnhub.io/api/v1/quote?symbol={urllib.parse.quote(ticker)}"
        f"&token={urllib.parse.quote(clean_token)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict) or not data.get("c"):
        return {}
    return {
        "current_price": data.get("c"),
        "high_52w": data.get("h"),
        "low_52w": data.get("l"),
    }


def fetch_stock_metrics(
    ticker: str,
    use_finnhub: bool = False,
    finnhub_token: str = "",
    ttl_hours: int = 6,
) -> tuple[dict, dict]:
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    hist = stock.history(period="1y")

    current_price = info.get("currentPrice") or info.get("regularMarketPrice")
    if current_price is None and not hist.empty:
        current_price = float(hist["Close"].iloc[-1])

    currency = info.get("currency") or ""
    pe_ttm = info.get("trailingPE")
    pb = info.get("priceToBook")
    roe = info.get("returnOnEquity")
    debt_to_equity = info.get("debtToEquity")
    free_cashflow = info.get("freeCashflow")
    market_cap = info.get("marketCap")

    high_52w = info.get("fiftyTwoWeekHigh")
    low_52w = info.get("fiftyTwoWeekLow")
    if not hist.empty:
        if high_52w is None:
            high_52w = float(hist["High"].max())
        if low_52w is None:
            low_52w = float(hist["Low"].min())

    source_tag = "yfinance"
    if use_finnhub and finnhub_token and (
        current_price is None or high_52w is None or low_52w is None
    ):
        try:
            fh = _fetch_finnhub_quote(ticker, finnhub_token)
            if fh:
                if current_price is None and fh.get("current_price") is not None:
                    current_price = float(fh["current_price"])
                if high_52w is None and fh.get("high_52w") is not None:
                    high_52w = float(fh["high_52w"])
                if low_52w is None and fh.get("low_52w") is not None:
                    low_52w = float(fh["low_52w"])
                source_tag = "yfinance+Finnhub"
        except Exception:
            pass

    drawdown_from_high_pct = None
    if current_price is not None and high_52w and high_52w > 0:
        drawdown_from_high_pct = round(
            (float(current_price) - float(high_52w)) / float(high_52w) * 100, 2
        )

    current_roe_pct = round(float(roe) * 100, 2) if roe is not None else None
    ttl_seconds = max(1, int(ttl_hours)) * 3600
    ttl_bucket = int(time.time() // ttl_seconds)
    try:
        hist_summary = _cached_statements(
            ticker,
            ttl_bucket,
            current_pe=(float(pe_ttm) if pe_ttm is not None else None),
            current_roe_pct=current_roe_pct,
        )
    except Exception:
        hist_summary = {
            "5Y营收CAGR(%)": None,
            "5Y净利CAGR(%)": None,
            "5Y_PEG(代理)": None,
            "5Y_ROE均值(%)": current_roe_pct,
            "5Y资产负债率均值(%)": None,
            "5Y_FCF_CAGR(%)": None,
            "近4季营收环比(%)": None,
            "近4季FCF正值": "N/A",
            "近5年FCF正值": "N/A",
            "5Y_ROIC均值(%)": None,
            "5Y_ROIC轨迹": "N/A",
            "4Q_records": {},
            "5Y_records": {},
        }

    red_flags = []
    if pe_ttm is not None and pe_ttm < 0:
        red_flags.append("TTM PE为负(亏损)")
    if debt_to_equity is not None and debt_to_equity > 200:
        red_flags.append(f"负债权益比偏高({debt_to_equity:.0f}%)")
    if free_cashflow is not None and free_cashflow < 0:
        red_flags.append("自由现金流为负")
    if roe is not None and roe < 0:
        red_flags.append("ROE为负")
    if hist_summary["近4季FCF正值"].startswith("0/"):
        red_flags.append("近4季FCF全负")
    if (
        hist_summary["5Y营收CAGR(%)"] is not None
        and hist_summary["5Y营收CAGR(%)"] < 0
    ):
        red_flags.append("5Y营收萎缩")

    row = {
        "股票代码": ticker,
        "名称": info.get("shortName") or info.get("longName") or ticker,
        "币种": currency,
        "现价": round(float(current_price), 3) if current_price is not None else None,
        "52周最高": round(float(high_52w), 3) if high_52w is not None else None,
        "52周最低": round(float(low_52w), 3) if low_52w is not None else None,
        "52周高点回撤(%)": drawdown_from_high_pct,
        "PE(TTM)": round(float(pe_ttm), 2) if pe_ttm is not None else None,
        "5Y_PEG(代理)": hist_summary["5Y_PEG(代理)"],
        "PB": round(float(pb), 2) if pb is not None else None,
        "ROE(%)": current_roe_pct,
        "5Y_ROE均值(%)": hist_summary["5Y_ROE均值(%)"],
        "5Y资产负债率均值(%)": hist_summary["5Y资产负债率均值(%)"],
        "5Y_ROIC均值(%)": hist_summary["5Y_ROIC均值(%)"],
        "5Y_ROIC轨迹": hist_summary["5Y_ROIC轨迹"],
        "5Y营收CAGR(%)": hist_summary["5Y营收CAGR(%)"],
        "5Y净利CAGR(%)": hist_summary["5Y净利CAGR(%)"],
        "近4季营收环比(%)": hist_summary["近4季营收环比(%)"],
        "近4季FCF正值": hist_summary["近4季FCF正值"],
        "近5年FCF正值": hist_summary["近5年FCF正值"],
        "负债权益比": (
            round(float(debt_to_equity), 1) if debt_to_equity is not None else None
        ),
        "自由现金流": free_cashflow,
        "市值": market_cap,
        "数据源": source_tag,
        "硬规则排雷": "；".join(red_flags) if red_flags else "无明显硬规则红灯",
    }

    detail = {
        "名称": row["名称"],
        "币种": currency,
        "4Q_records": hist_summary["4Q_records"],
        "5Y_records": hist_summary["5Y_records"],
    }
    return row, detail


def build_prompt(
    metrics: dict,
    detail: dict | None = None,
    macro_light: str = "",
    macro_action: str = "",
) -> str:
    trend_note = ""
    if detail:
        trend_note = json.dumps(
            {
                "4Q_records": detail.get("4Q_records", {}),
                "5Y_records": detail.get("5Y_records", {}),
            },
            ensure_ascii=False,
        )
    macro_line = (
        f"当前宏观灯号：{macro_light}（{macro_action}）\n" if macro_light else ""
    )
    return f"""
{macro_line}请基于以下股票客观快照与近4季度/近5年趋势（含5Y代理PEG、5Y ROE、5Y资产负债率与ROIC），给出简洁、克制、偏重排雷与周期定位的分析（约200~300字，分三点：1. 估值与5Y PEG位置；2. 4Q/5Y现金流、ROE与负债质量；3. 结合宏观灯号的周期与跟踪要点）：

快照：{metrics}
历史明细：{trend_note}
""".strip()


# ---------------------------------------------------------
# 4. 统一 AI 调用
# ---------------------------------------------------------
def ask_ai_analysis(
    provider: str,
    api_key: str,
    model_name: str,
    prompt: str,
    base_url: str = "",
) -> str:
    clean_key = (api_key or "").strip()
    clean_model = (model_name or "").strip()
    clean_url = (base_url or "").strip().rstrip("/")

    if not clean_key:
        raise ValueError(f"请先在左侧边栏填入 {provider} 的 API Key。")
    if not clean_model:
        raise ValueError("模型名称不能为空。")

    if provider == "Gemini":
        client = genai.Client(api_key=clean_key)
        response = client.models.generate_content(
            model=clean_model,
            contents=prompt,
        )
        return (response.text or "").strip()

    if provider == "DeepSeek":
        client = OpenAI(api_key=clean_key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model=clean_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一位严谨的多市场股票估值与排雷分析师，回答客观、简练、不夸大。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return (response.choices[0].message.content or "").strip()

    if provider == "自定义 OpenAI 兼容接口":
        if not clean_url:
            raise ValueError("请先在左侧边栏填入 Base URL。")
        client = OpenAI(api_key=clean_key, base_url=clean_url)
        response = client.chat.completions.create(
            model=clean_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一位严谨的多市场股票估值与排雷分析师，回答客观、简练、不夸大。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return (response.choices[0].message.content or "").strip()

    raise ValueError(f"不支持的服务商：{provider}")


def _render_history_section(history_details: dict) -> None:
    if not history_details:
        return
    st.subheader("1.5 近 4 季度 & 近 5 年趋势明细（含 5Y PEG / ROE / 负债率）")
    symbols = list(history_details.keys())

    col_sel, col_cmp = st.columns([2, 3])
    with col_sel:
        selected = st.selectbox(
            "单只查看（4Q / 5Y 完整序列）",
            options=symbols,
            key="hist_symbol_sel",
        )
    with col_cmp:
        compare_syms = st.multiselect(
            "多只并排对比（5Y ROE% / 资产负债率% / 近似ROIC%）",
            options=symbols,
            default=symbols[: min(3, len(symbols))],
            key="hist_compare_sel",
        )

    if selected:
        d = history_details[selected]
        tab_4q, tab_5y = st.tabs(["近 4 个季度", "近 5 年年度"])

        with tab_4q:
            rec_4q = d.get("4Q_records") or {}
            if rec_4q:
                df_4q = pd.DataFrame(rec_4q).sort_index()
                st.dataframe(df_4q, use_container_width=True)
                numeric_cols = [
                    c for c in ["营收", "净利润", "自由现金流"] if c in df_4q.columns
                ]
                if numeric_cols:
                    st.bar_chart(df_4q[numeric_cols])
            else:
                st.info("该标的暂无可用季度财报序列（常见于部分 REITs/ETF 或特定市场）。")

        with tab_5y:
            rec_5y = d.get("5Y_records") or {}
            if rec_5y:
                df_5y = pd.DataFrame(rec_5y).sort_index()
                st.dataframe(df_5y, use_container_width=True)
                cf_cols = [
                    c for c in ["营收", "净利润", "自由现金流"] if c in df_5y.columns
                ]
                if cf_cols:
                    st.line_chart(df_5y[cf_cols])
                ratio_cols = [
                    c
                    for c in ["近似ROIC(%)", "ROE(%)", "资产负债率(%)"]
                    if c in df_5y.columns
                ]
                if ratio_cols:
                    st.caption(
                        "5Y 质量比率：近似ROIC = EBIT×0.79/(权益+总债-现金)；"
                        "ROE = 净利/|权益|；资产负债率 = 总负债/总资产"
                    )
                    st.line_chart(df_5y[ratio_cols])
            else:
                st.info("该标的暂无可用年度财报序列。")

    if len(compare_syms) >= 2:
        st.markdown("**多只并排对比（5Y 年度比率）**")
        for metric_key in ["ROE(%)", "资产负债率(%)", "近似ROIC(%)"]:
            merged = {}
            for sym in compare_syms:
                series_map = ((history_details.get(sym) or {}).get("5Y_records") or {}).get(metric_key) or {}
                if series_map:
                    merged[sym] = series_map
            if merged:
                df_cmp = pd.DataFrame(merged).sort_index()
                st.caption(f"{metric_key} 横向对比")
                st.line_chart(df_cmp)


# ---------------------------------------------------------
# 5. 主界面
# ---------------------------------------------------------
st.title("📊 多市场股票批量排雷与周期分析（最多10只 · 含 4Q/5Y & 宏观灯号）")

with st.expander("🔍 用关键字搜公司代码（支持中/英文公司名或关键词）", expanded=False):
    col_kw, col_btn = st.columns([4, 1])
    with col_kw:
        keyword = st.text_input(
            "输入公司名或关键字",
            placeholder="例如：micron、腾讯、Mapletree、中芯",
            label_visibility="collapsed",
        )
    with col_btn:
        do_search = st.button("搜索代码", use_container_width=True)

    if do_search:
        with st.spinner("正在搜索匹配的公司代码..."):
            rows, status_msg = search_companies_by_keyword(keyword, max_results=8)
            st.session_state["search_candidates"] = rows
            st.session_state["search_status"] = status_msg

    if st.session_state.get("search_status"):
        st.caption(st.session_state["search_status"])

    candidates = st.session_state.get("search_candidates", [])
    if candidates:
        st.dataframe(pd.DataFrame(candidates), use_container_width=True, hide_index=True)
        option_labels = [
            f"{c['代码']} | {c['名称']} ({c['市场/交易所']})" for c in candidates
        ]
        label_to_symbol = {
            option_labels[i]: candidates[i]["代码"] for i in range(len(candidates))
        }
        picked_labels = st.multiselect("勾选要加入分析的代码：", options=option_labels)
        if st.button("➕ 加入下方股票代码框"):
            picked_symbols = [label_to_symbol[lbl] for lbl in picked_labels]
            if not picked_symbols:
                st.warning("请先勾选至少 1 个搜索结果。")
            else:
                append_tickers_to_input(picked_symbols)
                st.rerun()

with st.expander("⭐ 我的 Favorite 分组管理（支持增删改并保存到 GitHub）", expanded=True):
    fav_dict: dict[str, str] = st.session_state["favorites"]
    group_names = list(fav_dict.keys())
    cur_group = st.session_state.get("active_fav_group", group_names[0])
    if cur_group not in fav_dict:
        cur_group = group_names[0]

    col_g1, col_g2, col_g3 = st.columns([3, 2, 2])
    with col_g1:
        selected_group = st.selectbox(
            "选择 Favorite 分组",
            options=group_names,
            index=group_names.index(cur_group),
        )
        if selected_group != st.session_state.get("active_fav_group"):
            st.session_state["active_fav_group"] = selected_group
            st.session_state["tickers_input"] = fav_dict[selected_group]
            st.rerun()

    with col_g2:
        if st.button("📥 载入该组到输入框", use_container_width=True):
            st.session_state["tickers_input"] = fav_dict[selected_group]
            st.rerun()

    with col_g3:
        if st.button("💾 把当前输入框存为该组", use_container_width=True):
            cleaned_list = parse_tickers(
                st.session_state.get("tickers_input", ""), max_count=10
            )
            if not cleaned_list:
                st.warning("当前输入框没有有效股票代码。")
            else:
                fav_dict[selected_group] = ", ".join(cleaned_list)
                st.session_state["favorites"] = fav_dict
                ok, msg, new_sha = save_favorites_to_github(
                    fav_dict, st.session_state.get("favorites_sha")
                )
                st.session_state["favorites_sha"] = new_sha
                st.session_state["favorites_status"] = msg
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)

    col_n1, col_n2, col_n3 = st.columns([3, 2, 2])
    with col_n1:
        new_group_name = st.text_input(
            "新建或重命名分组名称",
            placeholder="例如：半导体设备、新加坡REITs",
        )
    with col_n2:
        if st.button("➕ 新建分组（用当前代码）", use_container_width=True):
            g_name = (new_group_name or "").strip()
            if not g_name:
                st.warning("先填一个新分组名称。")
            else:
                cleaned_list = parse_tickers(
                    st.session_state.get("tickers_input", ""), max_count=10
                )
                fav_dict[g_name] = ", ".join(cleaned_list) if cleaned_list else "GOOGL, MSFT"
                st.session_state["favorites"] = fav_dict
                st.session_state["active_fav_group"] = g_name
                st.session_state["tickers_input"] = fav_dict[g_name]
                ok, msg, new_sha = save_favorites_to_github(
                    fav_dict, st.session_state.get("favorites_sha")
                )
                st.session_state["favorites_sha"] = new_sha
                st.session_state["favorites_status"] = msg
                st.rerun()
    with col_n3:
        if st.button("🗑️ 删除当前分组", use_container_width=True):
            if len(fav_dict) <= 1:
                st.warning("至少保留 1 个 Favorite 分组。")
            else:
                del fav_dict[selected_group]
                next_g = next(iter(fav_dict.keys()))
                st.session_state["favorites"] = fav_dict
                st.session_state["active_fav_group"] = next_g
                st.session_state["tickers_input"] = fav_dict[next_g]
                ok, msg, new_sha = save_favorites_to_github(
                    fav_dict, st.session_state.get("favorites_sha")
                )
                st.session_state["favorites_sha"] = new_sha
                st.session_state["favorites_status"] = msg
                st.rerun()

    if st.session_state.get("favorites_status"):
        st.caption(st.session_state["favorites_status"])

col_act1, _ = st.columns([2, 8])
with col_act1:
    if st.button("🧹 清空输入框"):
        st.session_state["tickers_input"] = ""
        st.rerun()

raw_tickers = st.text_area(
    "输入股票代码（用逗号或换行分隔，最多10只，可随时修改）：",
    key="tickers_input",
    height=90,
)

start_btn = st.button("🚀 先出财务简报并开始批量分析", type="primary")

brief_section = st.container()
history_section = st.container()
ai_section = st.container()

if start_btn:
    tickers = parse_tickers(raw_tickers, max_count=10)
    if not tickers:
        st.error("请至少输入 1 只有效的股票代码。")
        st.stop()

    use_fh = data_source_mode == "yfinance 优先 + Finnhub 补缺"
    overview_rows = []
    valid_metrics = []
    details_map = {}

    with brief_section:
        st.subheader("1 客观财务简报与重要指标（含 4Q/5Y 趋势）")
        brief_placeholder = st.empty()
        brief_progress = st.progress(0, text="正在拉取财务简报与 4Q/5Y 趋势...")

        for idx, ticker in enumerate(tickers):
            brief_progress.progress(
                idx / len(tickers),
                text=f"正在拉取指标 ({idx + 1}/{len(tickers)})：{ticker}",
            )
            try:
                metrics, detail = fetch_stock_metrics(
                    ticker,
                    use_finnhub=use_fh,
                    finnhub_token=finnhub_key,
                    ttl_hours=cache_ttl_hours,
                )
                overview_rows.append(metrics)
                valid_metrics.append(metrics)
                details_map[ticker] = detail
            except Exception as e:
                overview_rows.append({
                    "股票代码": ticker,
                    "硬规则排雷": f"行情/财务拉取异常：{e}",
                })

            brief_placeholder.dataframe(pd.DataFrame(overview_rows), use_container_width=True)

        brief_progress.progress(1.0, text="财务简报与 4Q/5Y 趋势已就绪。")

    st.session_state["brief_df"] = pd.DataFrame(overview_rows)
    st.session_state["metrics_list"] = valid_metrics
    st.session_state["history_details"] = details_map
    st.session_state["ai_reports"] = []

    with history_section:
        _render_history_section(details_map)

    with ai_section:
        st.subheader(f"2 AI 深度解读（{provider} · {model_name}）")
        if not api_key or not api_key.strip():
            st.info(
                f"上方财务简报与 4Q/5Y 明细已生成。若需生成 AI 解读，请在左侧边栏填入 {provider} 的 API Key 后重新点击按钮。"
            )
        elif not valid_metrics:
            st.warning("没有可用的股票财务快照，跳过 AI 分析。")
        else:
            ai_progress = st.progress(0, text="财务简报已出，开始后台逐只 AI 分析...")
            reports = []

            for idx, metrics in enumerate(valid_metrics):
                ticker = metrics["股票代码"]
                name = metrics.get("名称", ticker)
                ai_progress.progress(
                    idx / len(valid_metrics),
                    text=f"正在 AI 分析 ({idx + 1}/{len(valid_metrics)})：{ticker} [{provider} / {model_name}]",
                )
                try:
                    prompt = build_prompt(
                        metrics,
                        details_map.get(ticker),
                        macro_light=macro_state["light"],
                        macro_action=macro_state["action"],
                    )
                    analysis_text = ask_ai_analysis(
                        provider=provider,
                        api_key=api_key,
                        model_name=model_name,
                        prompt=prompt,
                        base_url=custom_base_url,
                    )
                    reports.append((ticker, name, analysis_text))
                    with st.expander(f"{ticker} — {name}", expanded=True):
                        st.markdown(analysis_text)
                except Exception as e:
                    st.warning(f"{ticker} AI 分析跳过：{e}")

                if idx < len(valid_metrics) - 1:
                    time.sleep(1.0)

            ai_progress.progress(1.0, text="AI 批量分析完成。")
            st.session_state["ai_reports"] = reports

else:
    if st.session_state.get("brief_df") is not None:
        with brief_section:
            st.subheader("1 客观财务简报与重要指标（含 4Q/5Y 趋势）")
            st.dataframe(st.session_state["brief_df"], use_container_width=True)

    if st.session_state.get("history_details"):
        with history_section:
            _render_history_section(st.session_state["history_details"])

    if st.session_state.get("ai_reports"):
        with ai_section:
            st.subheader(f"2 AI 深度解读（{provider} · {model_name}）")
            for ticker, name, text in st.session_state["ai_reports"]:
                with st.expander(f"{ticker} — {name}", expanded=True):
                    st.markdown(text)