import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import baostock as bs
import pandas as pd
from tqdm import tqdm

TARGETS_FILE = Path(__file__).resolve().parent / "targets.json"
LIQUID_UNIVERSE_SIZE = 1500
OUTPUT_TOP_N = 60
MAX_BUYABLE_PRICE = 20.0


def normalize_code(raw_code: str) -> str:
    digits = "".join(re.findall(r"\d", str(raw_code)))
    return digits[-6:]


def to_bs_code(code6: str) -> str:
    if code6.startswith("6"):
        return f"sh.{code6}"
    if code6.startswith(("0", "3")):
        return f"sz.{code6}"
    return ""


def build_liquid_stock_pool() -> list[str]:
    spot_df = ak.stock_zh_a_spot_em()
    if spot_df is None or spot_df.empty:
        raise RuntimeError("ak.stock_zh_a_spot_em 返回空数据")

    working = spot_df.copy()
    required_cols = ["代码", "名称", "成交额", "最新价"]
    if any(col not in working.columns for col in required_cols):
        raise RuntimeError(f"快照字段缺失，当前字段: {list(working.columns)}")

    working["代码"] = working["代码"].astype(str).apply(normalize_code)
    working["名称"] = working["名称"].astype(str)
    working["成交额"] = pd.to_numeric(working["成交额"], errors="coerce")
    working["最新价"] = pd.to_numeric(working["最新价"], errors="coerce")

    # 剔除 ST、*ST、退市（名称带“退”）与无效代码
    working = working[~working["名称"].str.contains(r"ST|\*ST|退", case=False, regex=True, na=False)]
    working = working[working["代码"].str.fullmatch(r"\d{6}", na=False)]
    working = working.dropna(subset=["成交额", "最新价"])
    # 2000本金最小100股，优先扫描可买入标的
    working = working[(working["最新价"] > 2) & (working["最新价"] <= MAX_BUYABLE_PRICE)]

    top = (
        working.sort_values("成交额", ascending=False)
        .drop_duplicates(subset=["代码"], keep="first")
        .head(LIQUID_UNIVERSE_SIZE)
    )
    return top["代码"].tolist()


def fetch_daily_data(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(
        code=code,
        fields="date,code,close,pctChg,volume",
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag="3",
    )
    if rs.error_code != "0":
        raise RuntimeError(f"baostock query failed: {rs.error_msg}")

    rows: list[list[str]] = []
    while rs.next():
        rows.append(rs.get_row_data())

    if not rows:
        return pd.DataFrame(columns=["date", "code", "close", "pctChg", "volume"])

    df = pd.DataFrame(rows, columns=rs.fields)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["pctChg"] = pd.to_numeric(df["pctChg"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    return df


def score_stock(df: pd.DataFrame) -> tuple[float, dict[str, float]]:
    latest = df.iloc[-1]
    score = 0.0

    close = float(latest["close"])
    ma20 = float(latest["ma20"])
    pct = float(latest["pctChg"])
    vol = float(latest["volume"])
    vol_ma5_prev = float(latest["vol_ma5_prev"])

    # 趋势强于20日线
    if close > ma20:
        score += 2.0
        score += min((close / ma20 - 1.0) * 50, 2.0)

    # 动量区间适配10点追踪：不过弱、不过热
    if 1.0 <= pct <= 7.0:
        score += 2.0
    elif 0.2 <= pct < 1.0:
        score += 1.0

    # 量能放大
    vol_ratio = 0.0
    if vol_ma5_prev > 0:
        vol_ratio = vol / vol_ma5_prev
        if vol_ratio >= 1.5:
            score += 2.0
        elif vol_ratio >= 1.2:
            score += 1.0

    # 温和加分：低价更贴近 2000 元仓位管理
    if close <= 12:
        score += 1.0

    return score, {"close": close, "pct": pct, "vol_ratio": vol_ratio}


def run_offline_scan() -> None:
    print("[offline_scanner] 1/5 获取全市场快照...")
    candidate_codes = build_liquid_stock_pool()
    print(f"[offline_scanner] 2/5 流动性筛选完成，候选数={len(candidate_codes)}")

    print("[offline_scanner] 3/5 登录 BaoStock...")
    login_result = bs.login()
    if login_result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login_result.error_msg}")

    try:
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=120)
        scored_candidates: list[tuple[str, float, float, float]] = []

        print("[offline_scanner] 4/5 开始计算因子（MA20/涨幅/量能）...")
        for code6 in tqdm(candidate_codes, desc="Scanning", unit="stock"):
            bs_code = to_bs_code(code6)
            if not bs_code:
                print(f"[skip] 不支持的代码前缀: {code6}")
                continue

            try:
                df = fetch_daily_data(bs_code, start_date.isoformat(), end_date.isoformat())
                if df.empty:
                    print(f"[skip] {code6} 无K线数据")
                    continue

                df = df.sort_values("date").reset_index(drop=True)
                df = df.tail(25).copy()
                if len(df) < 25:
                    print(f"[skip] {code6} 交易日不足25天")
                    continue

                df["ma20"] = df["close"].rolling(window=20, min_periods=20).mean()
                df["vol_ma5_prev"] = df["volume"].shift(1).rolling(window=5, min_periods=5).mean()
                df = df.dropna(subset=["close", "pctChg", "volume", "ma20", "vol_ma5_prev"])
                if df.empty:
                    continue

                latest = df.iloc[-1]
                # 基础硬条件适当放宽，避免候选过少
                hard_close = float(latest["close"]) > float(latest["ma20"])
                hard_momentum = 0.2 <= float(latest["pctChg"]) <= 8.0
                hard_liquidity = float(latest["vol_ma5_prev"]) > 0
                if not (hard_close and hard_momentum and hard_liquidity):
                    continue

                score, metrics = score_stock(df)
                if score >= 4.0:
                    scored_candidates.append((code6, score, metrics["pct"], metrics["vol_ratio"]))
            except Exception as exc:
                print(f"[skip] {code6} 获取失败: {exc}")
                continue

        scored_candidates.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
        unique_codes = [code for code, _, _, _ in scored_candidates[:OUTPUT_TOP_N]]
        TARGETS_FILE.write_text(json.dumps(unique_codes, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[offline_scanner] 5/5 扫描完成，候选={len(scored_candidates)}，已写入 {len(unique_codes)} 个标的 -> {TARGETS_FILE}")
    finally:
        bs.logout()
        print("[offline_scanner] BaoStock 已登出")


if __name__ == "__main__":
    run_offline_scan()
