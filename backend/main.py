import asyncio
import json
import os
os.environ["NO_PROXY"] = "*"
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import akshare as ak
import baostock as bs
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="A-Share Quant Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://192.168.44.1:5173",
        "http://192.168.206.1:5173"  # 加上你截图里显示的这些网络 IP
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GLOBAL_RADAR_DATA: list[dict[str, Any]] = []
LAST_UPDATE_TIME = ""
RADAR_LOCK = asyncio.Lock()
TARGETS_FILE = Path(__file__).resolve().parent / "targets.json"


def format_code(code: str) -> str:
    digits = "".join(re.findall(r"\d", code))
    clean_code = digits[-6:]
    if len(clean_code) != 6:
        raise ValueError("Invalid stock code. Expected 6 digits.")
    return clean_code


def _safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.fillna(0).to_dict(orient="records")


def load_target_codes() -> list[str]:
    try:
        if not TARGETS_FILE.exists():
            print(f"[radar_updater] 未找到目标文件: {TARGETS_FILE}")
            return []
        data = json.loads(TARGETS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            print("[radar_updater] targets.json 格式错误，应为数组。")
            return []
        codes: list[str] = []
        for item in data:
            code = "".join(re.findall(r"\d", str(item)))
            if len(code) == 6:
                codes.append(code)
        return sorted(set(codes))
    except Exception as exc:
        print(f"[radar_updater] 读取 targets.json 失败: {exc}")
        return []


async def background_update_radar() -> None:
    global GLOBAL_RADAR_DATA, LAST_UPDATE_TIME
    while True:
        try:
            target_codes = load_target_codes()
            if not target_codes:
                print("[radar_updater] 目标列表为空，15秒后重试。")
                async with RADAR_LOCK:
                    GLOBAL_RADAR_DATA = []
                    LAST_UPDATE_TIME = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                await asyncio.sleep(15)
                continue

            spot_df = ak.stock_zh_a_spot()
            if spot_df is None or spot_df.empty:
                print("[radar_updater] 新浪实时接口返回空数据，15秒后重试。")
                await asyncio.sleep(15)
                continue

            working = spot_df.copy()
            working.replace(["-", ""], pd.NA, inplace=True)

            required_columns = ["代码", "名称", "最新价", "涨跌幅"]
            missing_columns = [c for c in required_columns if c not in working.columns]
            if missing_columns:
                raise ValueError(f"Missing expected sina columns: {missing_columns}")

            working["代码"] = working["代码"].astype(str).str.extract(r"(\d{6})", expand=False)
            working.dropna(subset=["代码"], inplace=True)
            target_set = set(target_codes)
            selected = working[working["代码"].isin(target_set)].copy()

            if selected.empty:
                records = []
            else:
                selected["最新价"] = pd.to_numeric(selected["最新价"], errors="coerce")
                selected["涨跌幅"] = pd.to_numeric(selected["涨跌幅"], errors="coerce")
                selected["volume_ratio"] = 1.0
                normalized = (
                    selected[["代码", "名称", "最新价", "涨跌幅", "volume_ratio"]]
                    .rename(
                        columns={
                            "代码": "code",
                            "名称": "name",
                            "最新价": "latest_price",
                            "涨跌幅": "pct_change",
                        }
                    )
                    .copy()
                )
                normalized.fillna(0, inplace=True)
                records = normalized.to_dict(orient="records")

            update_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            async with RADAR_LOCK:
                GLOBAL_RADAR_DATA = records
                LAST_UPDATE_TIME = update_time
            print(f"[radar_updater] 更新成功，记录数={len(records)}，更新时间={update_time}")
            await asyncio.sleep(15)
        except Exception as exc:
            print(f"[radar_updater] 抓取失败：{exc}，15秒后重试。")
            await asyncio.sleep(15)


@app.on_event("startup")
async def startup_background_tasks() -> None:
    asyncio.create_task(background_update_radar())


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/analyze/{code}")
async def get_analysis(code: str) -> list[dict[str, Any]]:
    try:
        clean_code = format_code(code)
        if clean_code.startswith("6"):
            bs_code = f"sh.{clean_code}"
        elif clean_code.startswith(("0", "3")):
            bs_code = f"sz.{clean_code}"
        else:
            return []

        login_result = bs.login()
        if login_result.error_code != "0":
            print(f"[analyze] baostock login failed: {login_result.error_msg}")
            return []

        try:
            end_date = datetime.now().date()
            start_date = end_date - timedelta(days=60)
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,close,high,low,volume,pctChg",
                start_date=start_date.isoformat(),
                end_date=end_date.isoformat(),
                frequency="d",
                adjustflag="3",
            )
            if rs.error_code != "0":
                print(f"[analyze] baostock query failed: {rs.error_msg}")
                return []

            rows: list[list[str]] = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                return []

            df = pd.DataFrame(rows, columns=rs.fields)
            df = df.rename(
                columns={
                    "date": "date",
                    "open": "open",
                    "close": "close",
                    "high": "high",
                    "low": "low",
                    "volume": "volume",
                }
            )
            for col in ["open", "close", "high", "low", "volume", "pctChg"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            # 价格字段必须有效，避免 0 值把前端主图 Y 轴拉到 0
            df.dropna(subset=["open", "close", "high", "low"], inplace=True)
            df = df[(df["open"] > 0) & (df["close"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
            if df.empty:
                return []
            df["pctChg"] = df["pctChg"].fillna(0)
            df["volume"] = df["volume"].fillna(0)
            df.rename(
                columns={
                    "date": "日期",
                    "open": "开盘",
                    "close": "收盘",
                    "high": "最高",
                    "low": "最低",
                    "volume": "成交量",
                    "pctChg": "涨跌幅",
                },
                inplace=True,
            )
            df["ma5"] = df["收盘"].rolling(window=5, min_periods=1).mean()
            df["ma20"] = df["收盘"].rolling(window=20, min_periods=1).mean()
            df["ma60"] = df["收盘"].rolling(window=60, min_periods=1).mean()
            # 兼容旧前端字段
            df["MA20"] = df["ma20"]
            return df.to_dict(orient="records")
        finally:
            bs.logout()
    except Exception:
        import traceback

        traceback.print_exc()
        return []


@app.get("/api/radar")
async def market_radar() -> list[dict[str, Any]]:
    try:
        async with RADAR_LOCK:
            snapshot = [dict(item) for item in GLOBAL_RADAR_DATA]
            update_time = LAST_UPDATE_TIME

        if not snapshot:
            return [
                {
                    "code": "INIT",
                    "name": "系统初始化中",
                    "latest_price": 0,
                    "pct_change": 0,
                    "volume_ratio": 0,
                    "signal_note": "后台数据正在缓慢初始化中，请稍后刷新...",
                    "above_ma20": False,
                    "last_update_time": "",
                }
            ]

        filtered = [
            item
            for item in snapshot
            if 0.2 < float(item.get("pct_change", 0)) < 8.0
        ]
        filtered.sort(key=lambda item: float(item.get("pct_change", 0)), reverse=True)
        if not filtered:
            # 行情较弱或接口抖动时，避免前端完全无数据
            filtered = sorted(
                snapshot,
                key=lambda item: float(item.get("pct_change", 0)),
                reverse=True,
            )

        records: list[dict[str, Any]] = []
        for item in filtered[:40]:
            records.append(
                {
                    "code": item.get("code", ""),
                    "name": item.get("name", ""),
                    "latest_price": item.get("latest_price", 0),
                    "pct_change": item.get("pct_change", 0),
                    "volume_ratio": item.get("volume_ratio", 0),
                    "signal_note": "雷达捕获",
                    "above_ma20": True,
                    "last_update_time": update_time,
                }
            )
        return records
    except Exception:
        import traceback

        traceback.print_exc()
        return []