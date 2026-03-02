from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

import json
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import yfinance as yf
import pandas as pd
import numpy as np
import requests
from io import StringIO

from sqlalchemy.orm import Session
from sqlalchemy import select, delete

from db import engine, SessionLocal, Base
from models import PriceBar, CacheMeta, PredictionRun, IndicatorRow
from indicators import compute_indicators

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AI Stock Prediction Dashboard (Demo)")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Create tables at startup (demo-friendly)
Base.metadata.create_all(bind=engine)


# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------- Demo fallback data (for Yahoo rate limit / blocked network) ----------
def make_demo_ohlcv(days: int = 180, start_price: float = 180.0):
    """Generate demo OHLCV so the app works even when Yahoo is blocked/rate-limited."""
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    rng = np.random.default_rng(42)

    rets = rng.normal(0, 0.01, size=len(idx))
    close = start_price * np.cumprod(1 + rets)

    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, size=len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, size=len(idx)))
    vol = rng.integers(10_000_000, 60_000_000, size=len(idx))

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )
    df.index.name = "Date"
    return df


def _demo_start_price_for_ticker(ticker: str) -> float:
    t = ticker.upper()
    if t in ("MSFT",):
        return 420.0
    if t in ("TSLA",):
        return 200.0
    if t in ("NVDA",):
        return 850.0
    return 180.0


def fetch_history_from_yf(ticker: str, period: str = "6mo", interval: str = "1d"):
    """
    Fetch REAL daily OHLCV from Stooq (stable, no API key).
    """

    ticker = ticker.upper().strip()

    # Stooq uses lowercase and .us suffix for US stocks
    symbol = ticker
    if "." not in symbol:
        symbol = symbol + ".US"

    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}&i=d"

    r = requests.get(url, timeout=10)
    r.raise_for_status()

    df = pd.read_csv(StringIO(r.text))

    if df.empty or "Close" not in df.columns:
        raise ValueError("Stooq returned empty data.")

    # 根据 period 控制返回数据量
    if period == "5d":
        df = df.tail(5)
    elif period == "1mo":
        df = df.tail(22)
    elif period == "3mo":
        df = df.tail(66)
    elif period == "6mo":
        df = df.tail(132)
    elif period == "1y":
        df = df.tail(252)
    else:
        df = df.tail(180)

    rows = []
    for _, r0 in df.iterrows():
        rows.append({
            "Date": str(r0["Date"]),
            "Open": float(r0["Open"]) if pd.notna(r0["Open"]) else None,
            "High": float(r0["High"]) if pd.notna(r0["High"]) else None,
            "Low": float(r0["Low"]) if pd.notna(r0["Low"]) else None,
            "Close": float(r0["Close"]) if pd.notna(r0["Close"]) else None,
            "Volume": float(r0["Volume"]) if pd.notna(r0["Volume"]) else None,
        })

    rows = [x for x in rows if x["Close"] is not None]

    if not rows:
        raise ValueError("No valid close prices returned from Stooq.")

    return rows


# ---------- Basic Stats ----------
def simple_stats(rows):
    closes = [x["Close"] for x in rows if x.get("Close") is not None]
    if len(closes) < 2:
        return {
            "rows": len(rows),
            "start": rows[0]["Date"],
            "end": rows[-1]["Date"],
            "last_close": closes[-1] if closes else None,
            "period_return": None,
            "vol_annualized": None,
            "low": min(closes) if closes else None,
            "high": max(closes) if closes else None,
        }

    period_return = (closes[-1] / closes[0]) - 1.0

    rets = []
    for i in range(1, len(closes)):
        if closes[i - 1] != 0:
            rets.append((closes[i] / closes[i - 1]) - 1.0)

    if len(rets) >= 2:
        mean = sum(rets) / len(rets)
        var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
        std = var ** 0.5
        vol_annual = std * (252 ** 0.5)
    else:
        vol_annual = None

    return {
        "rows": len(rows),
        "start": rows[0]["Date"],
        "end": rows[-1]["Date"],
        "last_close": closes[-1],
        "period_return": float(period_return),
        "vol_annualized": float(vol_annual) if vol_annual is not None else None,
        "low": float(min(closes)),
        "high": float(max(closes)),
    }


# ---------- Stub Prediction ----------
def predict_stub(last_close: float):
    """
    Placeholder AI prediction output (demo UI).
    Replace later with your real model inference.
    """
    seed = int((last_close * 100) % 100000)
    rng = random.Random(seed)

    direction = "UP" if rng.random() > 0.45 else "DOWN"
    up_prob = min(0.95, max(0.05, (0.62 if direction == "UP" else 0.38) + rng.uniform(-0.08, 0.08)))
    confidence = min(0.90, max(0.55, 0.65 + rng.uniform(-0.10, 0.10)))

    exp_return = (up_prob - 0.5) * 0.06
    target_mid = last_close * (1 + exp_return)
    band = last_close * 0.05

    return {
        "model": {"name": "DEMO-MOCK", "version": "0.1", "note": "Replace with your AI model later"},
        "prediction": {
            "horizon": "5 Trading Days",
            "direction": direction,
            "up_probability": float(up_prob),
            "down_probability": float(1.0 - up_prob),
            "confidence": float(confidence),
            "expected_return": float(exp_return),
            "target_price_mid": float(target_mid),
            "target_price_low": float(target_mid - band),
            "target_price_high": float(target_mid + band),
        },
        "explain": {
            "highlights": [
                "Momentum feature indicates short-term trend alignment",
                "Volatility is within a typical range (demo assumption)",
                "No macro/news signals included in this classroom demo",
                "This output is a placeholder for later model integration",
            ],
            "risk_notes": [
                "Earnings/news can invalidate statistical signals",
                "Predictions are probabilistic and may be wrong",
                "Slippage/liquidity not modeled in this demo",
            ],
        },
    }


# ---------- Caching strategy (DB first, refresh intraday every 15 mins) ----------
def _now_utc():
    return datetime.now(timezone.utc)


def should_refresh_cache(meta: Optional[CacheMeta], interval: str) -> bool:
    """
    Refresh policy:
    - If no meta: refresh.
    - For '1d' interval: if fetched within last 15 minutes -> no refresh,
      else refresh (helps avoid yfinance rate limit while still keeping recent).
    - For '1wk' interval: refresh at most once per day.
    """
    if meta is None:
        return True

    now = _now_utc()
    age = now - meta.last_fetched_at.replace(tzinfo=timezone.utc)

    if interval == "1d":
        return age > timedelta(minutes=15)
    if interval == "1wk":
        return age > timedelta(days=1)

    # Default conservative behavior
    return age > timedelta(hours=6)


def get_history_cached(db: Session, ticker: str, period: str, interval: str):
    """
    Return OHLCV rows from DB if fresh; otherwise fetch from yfinance and update DB.
    This implements:
    - cache OHLCV
    - Update strategy (15 minutes for daily interval)
    """
    ticker = ticker.upper().strip()

    meta_stmt = select(CacheMeta).where(
        CacheMeta.ticker == ticker,
        CacheMeta.period == period,
        CacheMeta.interval == interval,
    )
    meta = db.execute(meta_stmt).scalars().first()

    # If cache exists and considered fresh -> read bars from DB
    if meta and not should_refresh_cache(meta, interval):
        bars_stmt = (
            select(PriceBar)
            .where(
                PriceBar.ticker == ticker,
                PriceBar.period == period,
                PriceBar.interval == interval,
            )
            .order_by(PriceBar.date.asc())
        )
        bars = db.execute(bars_stmt).scalars().all()
        if bars:
            return [{
                "Date": b.date,
                "Open": b.open,
                "High": b.high,
                "Low": b.low,
                "Close": b.close,
                "Volume": b.volume,
            } for b in bars]

    # Otherwise fetch from yfinance (safe) and upsert
    rows = fetch_history_from_yf(ticker, period=period, interval=interval)

    # Replace bars for this key
    db.execute(delete(PriceBar).where(
        PriceBar.ticker == ticker,
        PriceBar.period == period,
        PriceBar.interval == interval,
    ))
    for r in rows:
        db.add(PriceBar(
            ticker=ticker, period=period, interval=interval,
            date=r["Date"],
            open=r["Open"], high=r["High"], low=r["Low"], close=r["Close"], volume=r["Volume"]
        ))

    # Upsert meta
    last_bar_date = rows[-1]["Date"]
    now = _now_utc().replace(tzinfo=None)  # store naive UTC for SQLite simplicity
    if meta is None:
        meta = CacheMeta(ticker=ticker, period=period, interval=interval, last_fetched_at=now, last_bar_date=last_bar_date)
        db.add(meta)
    else:
        meta.last_fetched_at = now
        meta.last_bar_date = last_bar_date

    db.commit()
    return rows


# ---------- Compute and store indicators ----------
def upsert_indicators(db: Session, ticker: str, period: str, interval: str, rows):
    """
    Compute indicators and store them for later reporting or backtesting.
    """
    ind_list = compute_indicators(rows)

    # Replace indicators for this (ticker,period,interval)
    db.execute(delete(IndicatorRow).where(
        IndicatorRow.ticker == ticker,
        IndicatorRow.period == period,
        IndicatorRow.interval == interval,
    ))
    for ind in ind_list:
        db.add(IndicatorRow(
            ticker=ticker, period=period, interval=interval, date=ind["Date"],
            sma_5=ind["sma_5"],
            sma_20=ind["sma_20"],
            rsi_14=ind["rsi_14"],
            macd=ind["macd"],
            macd_signal=ind["macd_signal"],
            drawdown=ind["drawdown"],
        ))
    db.commit()
    return ind_list


# ---------- Model integration with hard fallback ----------
def try_model_predict(rows, indicators):
    """
    Replace this with your real AI model inference later.

    Requirements:
    - Return EXACT same structure as predict_stub(): {model, prediction, explain}
    - If anything fails, raise or return None, caller will fall back.
    """
    return None  # no model for now


def save_prediction_run(db: Session, ticker: str, period: str, interval: str, payload: dict):
    """
    Implements:
    - server-side run history
    - store the full output JSON payload for future comparison
    """
    p = payload.get("prediction", {}) or {}
    m = payload.get("model", {}) or {}

    db.add(PredictionRun(
        ticker=ticker,
        period=period,
        interval=interval,
        model_name=m.get("name"),
        model_version=m.get("version"),
        direction=p.get("direction"),
        up_probability=p.get("up_probability"),
        confidence=p.get("confidence"),
        payload_json=json.dumps(payload, ensure_ascii=False),
    ))
    db.commit()


# ---------- API endpoints ----------
@app.get("/api/history")
def api_history(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
    db: Session = Depends(get_db),
):
    """
    Returns:
    - stats: summary statistics
    - data: OHLCV rows (from DB cache or yfinance)
    """
    ticker = ticker.strip().upper()
    try:
        rows = get_history_cached(db, ticker, period, interval)
        stats = simple_stats(rows)
        stats.update({"ticker": ticker, "period": period, "interval": interval})

        upsert_indicators(db, ticker, period, interval, rows)

        return {"stats": stats, "data": rows}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"History error: {e}")


@app.get("/api/predict")
def api_predict(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
    db: Session = Depends(get_db),
):
    """
    Front-end depends on this response shape for KPI rendering.
    We guarantee:
    - Always returns a valid payload (fallback to stub on model failure)
    - Stores run history in DB for cross-device access
    """
    ticker = ticker.strip().upper()
    try:
        rows = get_history_cached(db, ticker, period, interval)
        last_close = float(rows[-1]["Close"])
        last_date = rows[-1]["Date"]

        ind_stmt = (
            select(IndicatorRow)
            .where(
                IndicatorRow.ticker == ticker,
                IndicatorRow.period == period,
                IndicatorRow.interval == interval,
            )
            .order_by(IndicatorRow.date.asc())
        )
        ind_rows = db.execute(ind_stmt).scalars().all()
        indicators = [{
            "Date": x.date,
            "sma_5": x.sma_5,
            "sma_20": x.sma_20,
            "rsi_14": x.rsi_14,
            "macd": x.macd,
            "macd_signal": x.macd_signal,
            "drawdown": x.drawdown,
        } for x in ind_rows] if ind_rows else upsert_indicators(db, ticker, period, interval, rows)

        pred = None
        try:
            pred = try_model_predict(rows, indicators)
        except Exception:
            pred = None

        if pred is None:
            pred = predict_stub(last_close)
            pred["model"]["name"] = "FALLBACK-STUB"
            pred["model"]["version"] = "0.1"

        pred["ticker"] = ticker
        pred["data_meta"] = {"period": period, "interval": interval, "rows": len(rows)}
        pred["last_close"] = last_close
        pred["last_date"] = last_date

        # Store the run server-side
        save_prediction_run(db, ticker, period, interval, pred)

        return pred
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict error: {e}")


# Server-side run history endpoint
@app.get("/api/runs")
def api_runs(
    ticker: Optional[str] = None,
    limit: int = 15,
    db: Session = Depends(get_db),
):
    """
    Returns recent prediction runs from server DB.
    This enables cross-device history.
    """
    limit = max(1, min(100, int(limit)))

    stmt = select(PredictionRun).order_by(PredictionRun.created_at.desc()).limit(limit)
    if ticker:
        stmt = select(PredictionRun).where(PredictionRun.ticker == ticker.strip().upper()) \
            .order_by(PredictionRun.created_at.desc()).limit(limit)

    runs = db.execute(stmt).scalars().all()

    # Return a light list for UI
    out = []
    for r in runs:
        out.append({
            "ticker": r.ticker,
            "time": r.created_at.isoformat(),
            "period": r.period,
            "interval": r.interval,
            "direction": r.direction,
            "up_probability": r.up_probability,
            "confidence": r.confidence,
            "model_name": r.model_name,
            "model_version": r.model_version,
        })
    return {"items": out}