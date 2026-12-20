import hashlib
import json
import secrets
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

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
DRIVE_SCOPE = "openid email https://www.googleapis.com/auth/drive.file"


# ---------------------------------------------------------
# 0. Google OAuth + 个人 Drive 读写
# ---------------------------------------------------------
def _google_oauth_config() -> tuple[str, str, str]:
    client_id = str(st.secrets.get("GOOGLE_OAUTH_CLIENT_ID", "") or "").strip()
    client_secret = str(st.secrets.get("GOOGLE_OAUTH_CLIENT_SECRET", "") or "").strip()
    redirect_uri = str(st.secrets.get("GOOGLE_OAUTH_REDIRECT_URI", "") or "").strip()
    return client_id, client_secret, redirect_uri


def _http_json(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None = None,
) -> tuple[int, dict | bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "application/json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8") or "{}")
            return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="ignore")
        try:
            return e.code, json.loads(raw or "{}")
        except Exception:
            return e.code, {"error": raw}


def build_google_login_url() -> tuple[str | None, str]:
    client_id, _, redirect_uri = _google_oauth_config()
    if not client_id or not redirect_uri:
        return None, "未配置 GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_REDIRECT_URI。"

    state = secrets.token_urlsafe(16)
    st.session_state["oauth_state"] = state
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": DRIVE_SCOPE,
        "access_type": "online",
        "include_granted_scopes": "true",
        "prompt": "select_account",
        "state": state,
    }
    return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}", ""


def exchange_google_code_if_present() -> str | None:
    code = st.query_params.get("code")
    state = st.query_params.get("state")
    if not code:
        return None

    expected_state = st.session_state.get("oauth_state")
    st.query_params.clear()

    if expected_state and state != expected_state:
        return "Google 登录校验失败（state 不匹配），请重试。"

    client_id, client_secret, redirect_uri = _google_oauth_config()
    if not client_id or not client_secret or not redirect_uri:
        return "服务端缺少 Google OAuth Client Secret 配置。"

    form = urllib.parse.urlencode({
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode("utf-8")

    status, data = _http_json(
        "POST",
        GOOGLE_TOKEN_URL,
        {"Content-Type": "application/x-www-form-urlencoded"},
        form,
    )
    if status != 200 or not isinstance(data, dict) or not data.get("access_token"):
        return f"换取 Google Token 失败（HTTP {status}）。"

    access_token = str(data["access_token"])
    st.session_state["gdrive_token"] = access_token
    st.session_state["gdrive_file_id"] = None

    u_status, u_data = _http_json(
        "GET",
        GOOGLE_USERINFO_URL,
        {"Authorization": f"Bearer {access_token}"},
    )
    if u_status == 200 and isinstance(u_data, dict):
        st.session_state["google_email"] = u_data.get("email") or "已登录用户"
    else:
        st.session_state["google_email"] = "已登录用户"
    return None


def _find_drive_favorites_file(token: str) -> str | None:
    query = urllib.parse.urlencode({
        "q": "name='favorites.json' and mimeType='application/json' and trashed=false",
        "spaces": "drive",
        "fields": "files(id,name,modifiedTime)",
        "pageSize": 5,
    })
    status, data = _http_json(
        "GET",
        f"{DRIVE_FILES_URL}?{query}",
        {"Authorization": f"Bearer {token}"},
    )
    if status == 200 and isinstance(data, dict):
        files = data.get("files") or []
        if files:
            return files[0].get("id")
    return None


def load_favorites_from_drive_or_session() -> tuple[dict[str, str], str]:
    token = str(st.session_state.get("gdrive_token") or "").strip()
    if not token:
        return (
            dict(DEFAULT_FAVORITES),
            "未登录 Google：当前仅保存在本浏览器会话（不读写公共 GitHub 仓库）。",
        )

    file_id = st.session_state.get("gdrive_file_id") or _find_drive_favorites_file(token)
    st.session_state["gdrive_file_id"] = file_id
    if not file_id:
        email = st.session_state.get("google_email", "当前账号")
        return (
            dict(DEFAULT_FAVORITES),
            f"已登录 {email}；Drive 中尚无 favorites.json，保存时将自动创建。",
        )

    status, raw = _http_json(
        "GET",
        f"{DRIVE_FILES_URL}/{urllib.parse.quote(file_id)}?alt=media",
        {"Authorization": f"Bearer {token}"},
    )
    if status == 200:
        try:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else json.dumps(raw)
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed:
                cleaned = {
                    str(k).strip(): str(v).strip()
                    for k, v in parsed.items()
                    if str(k).strip()
                }
                if cleaned:
                    email = st.session_state.get("google_email", "当前账号")
                    return cleaned, f"已从 {email} 的 Google Drive 读取 favorites.json。"
        except Exception:
            pass
    return dict(DEFAULT_FAVORITES), "Drive 读取异常，暂用默认分组。"


def save_favorites_to_drive_or_session(fav_dict: dict[str, str]) -> tuple[bool, str]:
    if not isinstance(fav_dict, dict) or not fav_dict:
        return False, "自选分组为空，已阻止覆盖保存。"

    token = str(st.session_state.get("gdrive_token") or "").strip()
    if not token:
        return (
            False,
            "未登录 Google：已更新当前浏览器会话（刷新后会重置，不会写入 GitHub）。",
        )

    payload_text = json.dumps(fav_dict, ensure_ascii=False, indent=2).encode("utf-8")
    file_id = st.session_state.get("gdrive_file_id") or _find_drive_favorites_file(token)

    if file_id:
        status, _ = _http_json(
            "PATCH",
            f"{DRIVE_UPLOAD_URL}/{urllib.parse.quote(file_id)}?uploadType=media",
            {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            payload_text,
        )
        if status in (200, 201):
            st.session_state["gdrive_file_id"] = file_id
            return True, "已更新你 Google Drive 中的 favorites.json。"
        return False, f"Drive 更新失败（HTTP {status}）。"

    boundary = (
        "stock_ai_boundary_" + hashlib.sha256(secrets.token_bytes(8)).hexdigest()[:12]
    )
    metadata = json.dumps({
        "name": "favorites.json",
        "mimeType": "application/json",
    }).encode("utf-8")
    multipart_body = (
        f"--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
        + metadata
        + f"\r\n--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
        + payload_text
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    status, data = _http_json(
        "POST",
        f"{DRIVE_UPLOAD_URL}?uploadType=multipart",
        {
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/related; boundary={boundary}",
        },
        multipart_body,
    )
    if status in (200, 201) and isinstance(data, dict) and data.get("id"):
        st.session_state["gdrive_file_id"] = data["id"]
        return True, "已在你的 Google Drive 创建并保存 favorites.json。"
    return False, f"Drive 创建失败（HTTP {status}）。"


# ---------------------------------------------------------
# 0.5 宏观红黄绿灯监控
# ---------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def _fetch_fred_latest(series_id: str, api_key: str) -> float | None:
    if not api_key:
        return None
    params = urllib.parse.urlencode({
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": 5,
    })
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
                snapshots[label] = {
                    "val": round(float(closes.iloc[-1]), 2),
                    "chg_5d": 0.0,
                }
            else:
                snapshots[label] = {"val": None, "chg_5d": None}
        except Exception:
            snapshots[label] = {"val": None, "chg_5d": None}

    ccc_spread_bps = None
    if fred_key:
        try:
            ccc = _fetch_fred_latest("BAMLH0A3HYC", fred_key)
            bb = _fetch_fred_latest("BAMLH0A1HYBB", fred_key)
            if ccc is not None and bb is not None:
                ccc_spread_bps = round((ccc - bb) * 100.0, 0)
        except Exception:
            pass

    red_reasons, yellow_reasons = [], []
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
        light, action = "🔴 红灯（系统性防守）", "优先降杠杆/减周期，保流动性"
    elif yellow_reasons:
        light, action = "🟡 黄灯（提高警惕）", "不追高、留现金、收紧安全边际"
    else:
        light, action = "🟢 绿灯（正常运作）", "按纪律分批接货与跟踪"

    return {
        "light": light,
        "action": action,
        "snapshots": snapshots,
        "ccc_spread_bps": ccc_spread_bps,
        "reasons": red_reasons or yellow_reasons or ["主要指标处于常规区间"],
    }


# 处理 OAuth 回调并初始化会话状态
oauth_err = exchange_google_code_if_present()
if oauth_err:
    st.error(oauth_err)

if "favorites_loaded_for" not in st.session_state:
    loaded_fav, fav_msg = load_favorites_from_drive_or_session()
    st.session_state["favorites"] = loaded_fav
    st.session_state["favorites_status"] = fav_msg
    st.session_state["favorites_loaded_for"] = st.session_state.get("google_email") or "guest"

group_names = list(st.session_state["favorites"].keys())
first_group_name = group_names[0]
if (
    "active_fav_group" not in st.session_state
    or st.session_state["active_fav_group"] not in st.session_state["favorites"]
):
    st.session_state["active_fav_group"] = first_group_name
if "tickers_input" not in st.session_state:
    st.session_state["tickers_input"] = st.session_state["favorites"][
        st.session_state["active_fav_group"]
    ]
for k, default in [
    ("search_candidates", []),
    ("search_status", ""),
    ("brief_df", None),
    ("metrics_list", []),
    ("history_details", {}),
    ("ai_reports", []),
]:
    if k not in st.session_state:
        st.session_state[k] = default


# ---------------------------------------------------------
# 1. 侧边栏
# ---------------------------------------------------------
with st.sidebar:
    st.subheader("🚦 宏观红黄绿灯监控")
    fred_key = str(st.secrets.get("FRED_API_KEY", "") or "").strip()
    if st.button("刷新灯号", use_container_width=True):
        fetch_macro_traffic_light.clear()

    macro_state = fetch_macro_traffic_light(fred_key=fred_key)
    st.markdown(f"**{macro_state['light']}**")
    st.caption(
        f"动作：{macro_state['action']}｜依据：{'；'.join(macro_state['reasons'])}"
    )

    snap = macro_state["snapshots"]
    m_rows = [
        {
            "指标": k,
            "最新": (snap.get(k) or {}).get("val"),
            "5日(%)": (snap.get(k) or {}).get("chg_5d"),
        }
        for k in ["VIX", "MOVE", "BIZD", "HYG", "USDJPY"]
    ]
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
            "粘贴你的 Gemini API Key", type="password", placeholder="AIza..."
        )
        selected_gemini = st.selectbox(
            "选择 Gemini 模型",
            options=["gemini-3.8-flash", "gemini-4-hydrogen", "自定义输入..."],
            index=0,
        )
        model_name = (
            st.text_input("输入自定义 Gemini 模型名称", value="gemini-4-hydrogen")
            if selected_gemini == "自定义输入..."
            else selected_gemini
        )
    elif provider == "DeepSeek":
        api_key = st.text_input(
            "粘贴你的 DeepSeek API Key", type="password", placeholder="sk-..."
        )
        selected_ds = st.selectbox(
            "选择 DeepSeek 模型",
            options=["deepseek-chat", "deepseek-reasoner", "自定义输入..."],
            index=0,
        )
        model_name = (
            st.text_input("输入自定义 DeepSeek 模型名称", value="deepseek-chat")
            if selected_ds == "自定义输入..."
            else selected_ds
        )
    else:
        custom_base_url = st.text_input(
            "Base URL", placeholder="https://api.groq.com/openai/v1"
        )
        api_key = st.text_input("粘贴 API Key", type="password")
        model_name = st.text_input("输入模型名称（Model ID）")

    st.divider()
    data_source_mode = st.selectbox(
        "行情抓取策略",
        options=["yfinance 优先 + Finnhub 补缺", "仅用 yfinance"],
        index=0,
    )
    finnhub_key = st.text_input("Finnhub API Key（可选）", type="password")
    cache_ttl_hours = st.slider("历史财报缓存时长（小时）", 1, 24, 6)


# ---------------------------------------------------------
# 2. 关键字搜索与代码解析
# ---------------------------------------------------------
def _http_yahoo_search(kw: str, max_results: int = 8) -> list[dict]:
    url = (
        "https://query2.finance.yahoo.com/v1/finance/search?q="
        + urllib.parse.quote(kw)
        + f"&quotesCount={max_results}&newsCount=0"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [
        {
            "代码": q.get("symbol"),
            "名称": q.get("shortname") or q.get("longname") or "",
            "市场/交易所": q.get("exchDisp") or q.get("exchange") or "",
            "类型": q.get("quoteType") or "",
        }
        for q in (data.get("quotes") or [])
        if q.get("symbol")
    ]


def search_companies_by_keyword(
    keyword: str, max_results: int = 8
) -> tuple[list[dict], str]:
    kw = (keyword or "").strip()
    if not kw:
        return [], "请输入关键字。"
    items, seen = [], set()
    for rows in [
        getattr(yf.Search(query=kw, max_results=max_results), "quotes", None) or [],
    ]:
        for q in rows:
            sym = str(q.get("symbol") or "").strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                items.append({
                    "代码": sym,
                    "名称": q.get("shortname") or q.get("longname") or "",
                    "市场/交易所": q.get("exchDisp") or q.get("exchange") or "",
                    "类型": q.get("quoteType") or "",
                })
    if len(items) < 3:
        try:
            for r in _http_yahoo_search(kw, max_results=max_results):
                sym = str(r.get("代码") or "").strip().upper()
                if sym and sym not in seen:
                    seen.add(sym)
                    items.append({**r, "代码": sym})
        except Exception:
            pass
    kw_lower = kw.lower()
    for k, tuple_list in ALIAS_HINTS.items():
        if k in kw_lower or kw_lower in k:
            for sym, nm, exch, qt in tuple_list:
                if sym not in seen:
                    seen.add(sym)
                    items.append({"代码": sym, "名称": nm, "市场/交易所": exch, "类型": qt})
    return items[:max_results], (
        f"已找到 {len(items[:max_results])} 条结果" if items else "未搜到匹配结果。"
    )


def parse_tickers(raw_text: str, max_count: int = 10) -> list[str]:
    parts = [t.strip().upper() for t in raw_text.replace("\n", ",").split(",")]
    out = []
    for p in parts:
        if p and p not in out:
            out.append(p)
    return out[:max_count]


def append_tickers_to_input(new_symbols: list[str]) -> None:
    cur = parse_tickers(st.session_state.get("tickers_input", ""), max_count=20)
    for sym in new_symbols:
        s = sym.strip().upper()
        if s and s not in cur:
            cur.append(s)
    st.session_state["tickers_input"] = ", ".join(cur[:10])


# ---------------------------------------------------------
# 3. 财务抓取（含 4Q/5Y、5Y PEG/ROE/负债率、百万 M 单位转换）
# ---------------------------------------------------------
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
    lower_map = {str(idx).strip().lower(): idx for idx in df.index}
    for cand in candidates:
        if cand in df.index:
            row = df.loc[cand]
            break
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
    return s.sort_index().tail(limit)


def _calc_cagr(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return None
    s0, s1 = float(clean.iloc[0]), float(clean.iloc[-1])
    periods = len(clean) - 1
    if s0 <= 0 or s1 <= 0 or periods <= 0:
        return None
    return (s1 / s0) ** (1.0 / periods) - 1.0


def _calc_yoy_last(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return None
    prev_v, curr_v = float(clean.iloc[-2]), float(clean.iloc[-1])
    if prev_v == 0:
        return None
    return (curr_v - prev_v) / abs(prev_v) * 100.0


def _series_to_millions(series: pd.Series, fmt: str) -> dict[str, float]:
    if series is None or series.empty:
        return {}
    out = {}
    for k, v in series.items():
        try:
            label = pd.to_datetime(k).strftime(fmt)
        except Exception:
            label = str(k)
        out[label] = round(float(v) / 1e6, 2)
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

    roic_5y_dict, roe_5y_dict, debt_ratio_5y_dict = {}, {}, {}
    if not ebit_5y.empty and not eq_5y.empty:
        for dt in ebit_5y.index.intersection(eq_5y.index):
            eq_v = float(eq_5y.loc[dt])
            debt_v = float(debt_5y.get(dt, 0.0) or 0.0) if not debt_5y.empty else 0.0
            cash_v = float(cash_5y.get(dt, 0.0) or 0.0) if not cash_5y.empty else 0.0
            ic = eq_v + debt_v - cash_v
            if ic > 0:
                roic_5y_dict[pd.to_datetime(dt).strftime("%Y")] = round(
                    (float(ebit_5y.loc[dt]) * 0.79) / ic * 100.0, 2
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

    rev_cagr = _calc_cagr(rev_5y)
    ni_cagr = _calc_cagr(ni_5y)
    ni_cagr_pct = round(ni_cagr * 100.0, 2) if ni_cagr is not None else None
    peg_5y = (
        round(float(current_pe) / float(ni_cagr_pct), 2)
        if (current_pe and current_pe > 0 and ni_cagr_pct and ni_cagr_pct > 0)
        else None
    )

    roe_vals = list(roe_5y_dict.values())
    debt_vals = list(debt_ratio_5y_dict.values())
    roic_vals = list(roic_5y_dict.values())

    return {
        "5Y营收CAGR(%)": round(rev_cagr * 100.0, 2) if rev_cagr is not None else None,
        "5Y净利CAGR(%)": ni_cagr_pct,
        "5Y_PEG(代理)": peg_5y,
        "5Y_ROE均值(%)": round(float(np.mean(roe_vals)), 2) if roe_vals else current_roe_pct,
        "5Y资产负债率均值(%)": round(float(np.mean(debt_vals)), 2) if debt_vals else None,
        "近4季营收环比(%)": (
            round(_calc_yoy_last(rev_4q), 2) if _calc_yoy_last(rev_4q) is not None else None
        ),
        "近4季FCF正值": f"{int((fcf_4q > 0).sum())}/{len(fcf_4q)}" if not fcf_4q.empty else "N/A",
        "近5年FCF正值": f"{int((fcf_5y > 0).sum())}/{len(fcf_5y)}" if not fcf_5y.empty else "N/A",
        "5Y_ROIC均值(%)": round(float(np.mean(roic_vals)), 2) if roic_vals else None,
        "5Y_ROIC轨迹": (
            f"{roic_vals[0]:.1f}%→{roic_vals[-1]:.1f}%"
            if len(roic_vals) >= 2
            else (f"{roic_vals[0]:.1f}%" if len(roic_vals) == 1 else "N/A")
        ),
        "4Q_records_M": {
            "营收(M)": _series_to_millions(rev_4q, "%Y-%m-%d"),
            "净利润(M)": _series_to_millions(ni_4q, "%Y-%m-%d"),
            "自由现金流(M)": _series_to_millions(fcf_4q, "%Y-%m-%d"),
        },
        "5Y_records_M": {
            "营收(M)": _series_to_millions(rev_5y, "%Y"),
            "净利润(M)": _series_to_millions(ni_5y, "%Y"),
            "自由现金流(M)": _series_to_millions(fcf_5y, "%Y"),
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
    return (
        {"current_price": data.get("c"), "high_52w": data.get("h"), "low_52w": data.get("l")}
        if isinstance(data, dict) and data.get("c")
        else {}
    )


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
    if use_finnhub and finnhub_token and (current_price is None or high_52w is None or low_52w is None):
        try:
            fh = _fetch_finnhub_quote(ticker, finnhub_token)
            if fh:
                current_price = current_price if current_price is not None else fh.get("current_price")
                high_52w = high_52w if high_52w is not None else fh.get("high_52w")
                low_52w = low_52w if low_52w is not None else fh.get("low_52w")
                source_tag = "yfinance+Finnhub"
        except Exception:
            pass

    drawdown = (
        round((float(current_price) - float(high_52w)) / float(high_52w) * 100, 2)
        if (current_price is not None and high_52w and high_52w > 0)
        else None
    )
    current_roe_pct = round(float(roe) * 100, 2) if roe is not None else None
    ttl_bucket = int(time.time() // (max(1, int(ttl_hours)) * 3600))
    hist_summary = _cached_statements(
        ticker,
        ttl_bucket,
        current_pe=(float(pe_ttm) if pe_ttm is not None else None),
        current_roe_pct=current_roe_pct,
    )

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
    if hist_summary["5Y营收CAGR(%)"] is not None and hist_summary["5Y营收CAGR(%)"] < 0:
        red_flags.append("5Y营收萎缩")

    row = {
        "股票代码": ticker,
        "名称": info.get("shortName") or info.get("longName") or ticker,
        "币种": currency,
        "现价": round(float(current_price), 3) if current_price is not None else None,
        "52周最高": round(float(high_52w), 3) if high_52w is not None else None,
        "52周最低": round(float(low_52w), 3) if low_52w is not None else None,
        "52周高点回撤(%)": drawdown,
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
        "负债权益比": round(float(debt_to_equity), 1) if debt_to_equity is not None else None,
        "自由现金流(M)": round(float(free_cashflow) / 1e6, 2) if free_cashflow is not None else None,
        "市值(M)": round(float(market_cap) / 1e6, 2) if market_cap is not None else None,
        "数据源": source_tag,
        "硬规则排雷": "；".join(red_flags) if red_flags else "无明显硬规则红灯",
    }
    detail = {
        "名称": row["名称"],
        "币种": currency,
        "4Q_records_M": hist_summary["4Q_records_M"],
        "5Y_records_M": hist_summary["5Y_records_M"],
    }
    return row, detail


def build_prompt(
    metrics: dict,
    detail: dict | None = None,
    macro_light: str = "",
    macro_action: str = "",
) -> str:
    trend_note = json.dumps(detail or {}, ensure_ascii=False)
    macro_line = f"当前宏观灯号：{macro_light}（{macro_action}）\n" if macro_light else ""
    return (
        f"{macro_line}请基于以下股票客观快照与近4季度/近5年趋势（金额单位均为百万 M），"
        "给出简洁、克制、偏重排雷与周期定位的分析（约200~300字，分三点）：\n"
        f"快照：{metrics}\n历史明细：{trend_note}"
    )


def _get_or_create_ai_client(
    provider: str, api_key: str, base_url: str = "", force_new: bool = False
):
    clean_key = (api_key or "").strip()
    clean_url = (
        "https://api.deepseek.com"
        if provider == "DeepSeek"
        else (base_url or "").strip().rstrip("/")
    )
    cache_key = (
        f"_ai_client_{provider}_"
        + hashlib.sha256(f"{clean_key}|{clean_url}".encode("utf-8")).hexdigest()[:12]
    )

    client = None if force_new else st.session_state.get(cache_key)
    if client is None:
        old = st.session_state.get(cache_key)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        if provider == "Gemini":
            client = genai.Client(api_key=clean_key)
        else:
            if not clean_url:
                raise ValueError("请先填入 Base URL。")
            client = OpenAI(
                api_key=clean_key, base_url=clean_url, timeout=45.0, max_retries=1
            )
        st.session_state[cache_key] = client
    return client


def ask_ai_analysis(
    provider: str, api_key: str, model_name: str, prompt: str, base_url: str = ""
) -> str:
    clean_key, clean_model = (api_key or "").strip(), (model_name or "").strip()
    if not clean_key:
        raise ValueError(f"请先在左侧边栏填入 {provider} 的 API Key。")
    if not clean_model:
        raise ValueError("请先选择或输入模型名称。")

    last_err: Exception | None = None
    for attempt in range(2):
        force_new = attempt > 0
        try:
            client = _get_or_create_ai_client(
                provider, clean_key, base_url=base_url, force_new=force_new
            )
            if provider == "Gemini":
                resp = client.models.generate_content(model=clean_model, contents=prompt)
                return (resp.text or "").strip()
            resp = client.chat.completions.create(
                model=clean_model,
                messages=[
                    {"role": "system", "content": "你是一位严谨的多市场股票估值与排雷分析师。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            is_retryable = any(
                k in msg
                for k in ("client has been closed", "closed", "connection", "reset", "timeout")
            )
            if attempt == 0 and is_retryable:
                time.sleep(1.5)
                continue
            raise
    raise last_err or RuntimeError("AI 分析失败")


def _sort_df_by_date_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    dt_idx = pd.to_datetime(df.index, errors="coerce")
    return df.assign(_dt=dt_idx).sort_values("_dt").drop(columns=["_dt"])


def _render_history_section(history_details: dict) -> None:
    if not history_details:
        return
    st.subheader("1.5 近 4 季度 & 近 5 年趋势明细（单位：百万 M）")
    symbols = list(history_details.keys())
    col_sel, col_cmp = st.columns([2, 3])
    with col_sel:
        selected = st.selectbox(
            "单只查看（4Q / 5Y 完整序列）", options=symbols, key="hist_symbol_sel"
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
        tab_4q, tab_5y = st.tabs(["近 4 个季度 (M)", "近 5 年年度 (M)"])
        with tab_4q:
            rec_4q = d.get("4Q_records_M") or {}
            if rec_4q:
                df_4q = _sort_df_by_date_index(pd.DataFrame(rec_4q))
                st.dataframe(df_4q, use_container_width=True)
                cols = [
                    c for c in ["营收(M)", "净利润(M)", "自由现金流(M)"] if c in df_4q.columns
                ]
                if cols:
                    st.bar_chart(df_4q[cols])
            else:
                st.info("该标的暂无可用季度财报序列。")
        with tab_5y:
            rec_5y = d.get("5Y_records_M") or {}
            if rec_5y:
                df_5y = _sort_df_by_date_index(pd.DataFrame(rec_5y))
                st.dataframe(df_5y, use_container_width=True)
                cf_cols = [
                    c for c in ["营收(M)", "净利润(M)", "自由现金流(M)"] if c in df_5y.columns
                ]
                if cf_cols:
                    st.line_chart(df_5y[cf_cols])
                ratio_cols = [
                    c for c in ["近似ROIC(%)", "ROE(%)", "资产负债率(%)"] if c in df_5y.columns
                ]
                if ratio_cols:
                    st.line_chart(df_5y[ratio_cols])
            else:
                st.info("该标的暂无可用年度财报序列。")
    if len(compare_syms) >= 2:
        for metric_key in ["ROE(%)", "资产负债率(%)", "近似ROIC(%)"]:
            merged = {
                sym: (
                    ((history_details.get(sym) or {}).get("5Y_records_M") or {}).get(
                        metric_key
                    )
                    or {}
                )
                for sym in compare_syms
            }
            merged = {k: v for k, v in merged.items() if v}
            if merged:
                st.caption(f"{metric_key} 横向对比")
                st.line_chart(_sort_df_by_date_index(pd.DataFrame(merged)))


# ---------------------------------------------------------
# 4. 主界面：Google 登录区 + Favorite + 批量分析
# ---------------------------------------------------------
st.title("📊 多市场股票批量排雷与周期分析（Google Drive 个人存档 · 百万 M）")

auth_col1, auth_col2 = st.columns([5, 2])
with auth_col1:
    if st.session_state.get("gdrive_token"):
        st.success(
            f"已连接 Google Drive：{st.session_state.get('google_email', '已登录用户')}"
        )
    else:
        login_url, login_hint = build_google_login_url()
        if login_url:
            st.link_button(
                "🔐 使用 Google 登录并同步个人 Drive", login_url, use_container_width=False
            )
        else:
            st.info(login_hint or "未配置 Google OAuth，当前仅使用浏览器会话。")
with auth_col2:
    if st.session_state.get("gdrive_token"):
        if st.button("退出 Google 登录", use_container_width=True):
            for k in [
                "gdrive_token",
                "gdrive_file_id",
                "google_email",
                "favorites_loaded_for",
            ]:
                st.session_state.pop(k, None)
            st.rerun()

with st.expander("🔍 用关键字搜公司代码", expanded=False):
    col_kw, col_btn = st.columns([4, 1])
    with col_kw:
        keyword = st.text_input("输入公司名或关键字", label_visibility="collapsed")
    with col_btn:
        do_search = st.button("搜索代码", use_container_width=True)
    if do_search:
        rows, status_msg = search_companies_by_keyword(keyword, max_results=8)
        st.session_state["search_candidates"], st.session_state["search_status"] = (
            rows,
            status_msg,
        )
    if st.session_state.get("search_status"):
        st.caption(st.session_state["search_status"])
    candidates = st.session_state.get("search_candidates", [])
    if candidates:
        st.dataframe(pd.DataFrame(candidates), use_container_width=True, hide_index=True)
        labels = [
            f"{c['代码']} | {c['名称']} ({c['市场/交易所']})" for c in candidates
        ]
        label_map = {labels[i]: candidates[i]["代码"] for i in range(len(candidates))}
        picked = st.multiselect("勾选要加入分析的代码：", options=labels)
        if st.button("➕ 加入下方股票代码框"):
            append_tickers_to_input([label_map[lbl] for lbl in picked])
            st.rerun()

with st.expander(
    "⭐ 我的 Favorite 分组管理（个人 Google Drive / 会话隔离）", expanded=True
):
    fav_dict = st.session_state["favorites"]
    group_names = list(fav_dict.keys())
    cur_group = st.session_state.get("active_fav_group", group_names[0])
    if cur_group not in fav_dict:
        cur_group = group_names[0]

    col_g1, col_g2, col_g3 = st.columns([3, 2, 2])
    with col_g1:
        selected_group = st.selectbox(
            "选择 Favorite 分组", options=group_names, index=group_names.index(cur_group)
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
        if st.button("💾 保存到我的 Drive", use_container_width=True):
            cleaned = parse_tickers(
                st.session_state.get("tickers_input", ""), max_count=10
            )
            if not cleaned:
                st.warning("当前输入框没有有效股票代码。")
            else:
                fav_dict[selected_group] = ", ".join(cleaned)
                ok, msg = save_favorites_to_drive_or_session(fav_dict)
                st.session_state["favorites_status"] = msg
                (st.success if ok else st.info)(msg)

    col_n1, col_n2, col_n3 = st.columns([3, 2, 2])
    with col_n1:
        new_group_name = st.text_input("新建分组名称", placeholder="例如：半导体设备")
    with col_n2:
        if st.button("➕ 新建分组", use_container_width=True):
            g_name = (new_group_name or "").strip()
            if g_name:
                cleaned = parse_tickers(
                    st.session_state.get("tickers_input", ""), max_count=10
                )
                fav_dict[g_name] = ", ".join(cleaned) if cleaned else "GOOGL, MSFT"
                st.session_state["active_fav_group"] = g_name
                st.session_state["tickers_input"] = fav_dict[g_name]
                _, msg = save_favorites_to_drive_or_session(fav_dict)
                st.session_state["favorites_status"] = msg
                st.rerun()
    with col_n3:
        if st.button("🗑️ 删除当前分组", use_container_width=True) and len(fav_dict) > 1:
            del fav_dict[selected_group]
            next_g = next(iter(fav_dict.keys()))
            st.session_state["active_fav_group"] = next_g
            st.session_state["tickers_input"] = fav_dict[next_g]
            _, msg = save_favorites_to_drive_or_session(fav_dict)
            st.session_state["favorites_status"] = msg
            st.rerun()

    if st.session_state.get("favorites_status"):
        st.caption(st.session_state["favorites_status"])

raw_tickers = st.text_area(
    "输入股票代码（逗号或换行分隔，最多10只）：", key="tickers_input", height=90
)
start_btn = st.button("🚀 先出财务简报并开始批量分析", type="primary")

brief_section, history_section, ai_section = st.container(), st.container(), st.container()

if start_btn:
    tickers = parse_tickers(raw_tickers, max_count=10)
    if not tickers:
        st.error("请至少输入 1 只有效的股票代码。")
        st.stop()
    use_fh = data_source_mode == "yfinance 优先 + Finnhub 补缺"
    overview_rows, valid_metrics, details_map = [], [], {}

    with brief_section:
        st.subheader("1 客观财务简报与重要指标（金额单位：百万 M）")
        ph = st.empty()
        prog = st.progress(0, text="正在拉取财务简报...")
        for idx, ticker in enumerate(tickers):
            prog.progress(
                idx / len(tickers), text=f"({idx + 1}/{len(tickers)}) {ticker}"
            )
            try:
                m, d = fetch_stock_metrics(
                    ticker,
                    use_finnhub=use_fh,
                    finnhub_token=finnhub_key,
                    ttl_hours=cache_ttl_hours,
                )
                overview_rows.append(m)
                valid_metrics.append(m)
                details_map[ticker] = d
            except Exception as e:
                overview_rows.append({"股票代码": ticker, "硬规则排雷": f"拉取异常：{e}"})
            ph.dataframe(pd.DataFrame(overview_rows), use_container_width=True)
        prog.progress(1.0, text="财务简报已就绪。")

    st.session_state["brief_df"] = pd.DataFrame(overview_rows)
    st.session_state["metrics_list"] = valid_metrics
    st.session_state["history_details"] = details_map
    st.session_state["ai_reports"] = []

    with history_section:
        _render_history_section(details_map)

    with ai_section:
        st.subheader(f"2 AI 深度解读（{provider} · {model_name}）")
        if api_key and api_key.strip() and valid_metrics:
            reports = []
            prog_ai = st.progress(0, text="开始 AI 分析...")
            for idx, m in enumerate(valid_metrics):
                prog_ai.progress(
                    idx / len(valid_metrics),
                    text=f"AI 分析 ({idx + 1}/{len(valid_metrics)})：{m['股票代码']}",
                )
                try:
                    txt = ask_ai_analysis(
                        provider,
                        api_key,
                        model_name,
                        build_prompt(
                            m,
                            details_map.get(m["股票代码"]),
                            macro_state["light"],
                            macro_state["action"],
                        ),
                        custom_base_url,
                    )
                    reports.append((m["股票代码"], m.get("名称", m["股票代码"]), txt))
                    with st.expander(
                        f"{m['股票代码']} — {m.get('名称', m['股票代码'])}", expanded=True
                    ):
                        st.markdown(txt)
                except Exception as e:
                    st.warning(
                        f"{m['股票代码']} AI 分析跳过（{type(e).__name__}）：{e}"
                    )
                if idx < len(valid_metrics) - 1:
                    time.sleep(1.5)
            prog_ai.progress(1.0, text="AI 批量分析完成。")
            st.session_state["ai_reports"] = reports
        else:
            st.info("若需 AI 解读，请在左侧边栏填入 API Key 后重新点击按钮。")
else:
    if st.session_state.get("brief_df") is not None:
        with brief_section:
            st.subheader("1 客观财务简报与重要指标（金额单位：百万 M）")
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