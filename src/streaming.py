"""
Phase 4: Real-Time Data Streaming Pipeline for Crypto Portfolio

Implements streaming inference over trained models using a rolling window
of 60 one-minute candles (SEQUENCE_LENGTH = 60).

Modes:
  - simulate : Replays historical parquet data as if it were live
  - live     : Connects to Binance WebSocket for real 1-min candles

Author: Team D07
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from collections import deque
from threading import Thread, Event
import warnings

warnings.filterwarnings("ignore")

# Ensure src/ is on the path so config/model imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    ASSETS, SEQUENCE_LENGTH, NUM_FEATURES,
    DATA_DIR, INPUT_FEATURES, BASE_DIR
)
from model import NHiTS, CryptoTCN, CryptoLSTM

# Device selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================================================================
# 1. STREAM BUFFER — Rolling window of SEQUENCE_LENGTH (60) candles
# ====================================================================
class StreamBuffer:
    """
    Maintains a per-asset rolling buffer of raw OHLCV candles and
    computes the same 9 INPUT_FEATURES used during training so that
    model input is consistent.
    """

    def __init__(self, sequence_length: int = SEQUENCE_LENGTH,
                 num_features: int = NUM_FEATURES):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.buffers: dict = {}        # asset -> deque of feature rows
        self.raw_buffers: dict = {}    # asset -> deque of raw OHLCV dicts
        self.ready: dict = {}          # asset -> bool

    # ------------------------------------------------------------------
    def initialize_from_parquet(self, asset: str, warmup_rows: int = 200) -> bool:
        """Warm-start the buffer from the tail of the Parquet file."""
        file_path = os.path.join(DATA_DIR, f"{asset}.parquet")
        if not os.path.exists(file_path):
            print(f"  [WARN] No data file for {asset}")
            return False

        df = pd.read_parquet(file_path)
        df = df.iloc[-warmup_rows:].copy()

        self.raw_buffers[asset] = deque(maxlen=warmup_rows)
        for _, row in df.iterrows():
            self.raw_buffers[asset].append({
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            })

        features = self._compute_features(asset)
        self.buffers[asset] = deque(features, maxlen=self.sequence_length + 50)
        self.ready[asset] = len(self.buffers[asset]) >= self.sequence_length
        print(f"  [OK]   Buffer for {asset}: {len(self.buffers[asset])} rows ready")
        return True

    # ------------------------------------------------------------------
    def add_candle(self, asset: str, candle: dict):
        """
        Append a new 1-min candle and recompute features.
        candle keys: open, high, low, close, volume
        """
        if asset not in self.raw_buffers:
            self.raw_buffers[asset] = deque(maxlen=500)
            self.buffers[asset] = deque(maxlen=self.sequence_length + 50)

        self.raw_buffers[asset].append(candle)

        # Need at least ~25 raw candles for rolling stats
        if len(self.raw_buffers[asset]) < 25:
            self.ready[asset] = False
            return

        features = self._compute_features(asset)
        self.buffers[asset] = deque(features, maxlen=self.sequence_length + 50)
        self.ready[asset] = len(self.buffers[asset]) >= self.sequence_length

    # ------------------------------------------------------------------
    def get_sequence(self, asset: str) -> np.ndarray | None:
        """Return shape (SEQUENCE_LENGTH, NUM_FEATURES) or None."""
        if not self.ready.get(asset, False):
            return None
        buf = list(self.buffers[asset])
        return np.array(buf[-self.sequence_length:], dtype=np.float32)

    # ------------------------------------------------------------------
    def _compute_features(self, asset: str) -> list:
        """
        Replicates the exact feature engineering from train_model.py
        so that streaming input matches training input.
        """
        raw = list(self.raw_buffers[asset])
        df = pd.DataFrame(raw)

        # 1. Log return
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))
        # 2. Volatility
        df["volatility"] = (df["high"] - df["low"]) / df["close"]
        # 3. Volume change
        df["volume_change"] = np.log(
            df["volume"] / df["volume"].shift(1).replace(0, 1)
        )
        # 4. High-low range
        df["high_low_range"] = (df["high"] - df["low"]) / df["close"]

        # 5. Normalised OHLC vs previous close
        prev_close = df["close"].shift(1)
        df["open_norm"]  = (df["open"]  - prev_close) / prev_close
        df["high_norm"]  = (df["high"]  - prev_close) / prev_close
        df["low_norm"]   = (df["low"]   - prev_close) / prev_close
        df["close_norm"] = (df["close"] - prev_close) / prev_close

        # 6. Volume z-score (rolling 20)
        rolling_mean = df["volume"].rolling(window=20).mean()
        rolling_std  = df["volume"].rolling(window=20).std()
        df["volume_norm"] = (df["volume"] - rolling_mean) / rolling_std.replace(0, 1)

        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.dropna(inplace=True)

        return df[INPUT_FEATURES].values.tolist()


# ====================================================================
# 2. MODEL MANAGER — loads best .pth for each asset
# ====================================================================
class ModelManager:
    """Discovers and loads the best available model per asset."""

    def __init__(self):
        # Directories that may contain saved weights
        self.search_dirs = [
            os.path.join(BASE_DIR, "src", "models"),   # nhits weights
            os.path.join(BASE_DIR, "models"),           # lstm / tcn weights
        ]
        self.models: dict = {}
        self.model_types: dict = {}

    def load_all(self):
        """Prefer N-HiTS > TCN > LSTM for each asset."""
        for asset in ASSETS:
            loaded = False
            for prefix, ModelClass, mtype, kwargs in [
                ("nhits", NHiTS,      "N-HiTS", dict(input_size=NUM_FEATURES, seq_length=SEQUENCE_LENGTH)),
                ("tcn",   CryptoTCN,  "TCN",    dict(input_size=NUM_FEATURES)),
                ("lstm",  CryptoLSTM, "LSTM",   dict(input_size=NUM_FEATURES)),
            ]:
                if loaded:
                    break
                fname = f"{prefix}_{asset}_best.pth"
                for d in self.search_dirs:
                    path = os.path.join(d, fname)
                    if os.path.exists(path):
                        model = ModelClass(**kwargs).to(DEVICE)
                        model.load_state_dict(
                            torch.load(path, map_location=DEVICE, weights_only=True)
                        )
                        model.eval()
                        self.models[asset] = model
                        self.model_types[asset] = mtype
                        print(f"  [OK]   {mtype:6s} loaded for {asset}  ({path})")
                        loaded = True
                        break

            if not loaded:
                print(f"  [WARN] No model found for {asset}")

        print(f"\n  Total models loaded: {len(self.models)}/{len(ASSETS)}")

    def predict(self, asset: str, sequence: np.ndarray) -> float | None:
        """Run inference; returns predicted log-return (scalar)."""
        if asset not in self.models:
            return None
        with torch.no_grad():
            x = torch.FloatTensor(sequence).unsqueeze(0).to(DEVICE)
            pred = self.models[asset](x).cpu().numpy().flat[0]
        return float(pred)


# ====================================================================
# 3. PARQUET STREAM SIMULATOR
# ====================================================================
class ParquetStreamSimulator:
    """Replays the tail of each asset's Parquet file candle-by-candle."""

    def __init__(self, speed_multiplier: int = 60):
        self.speed_multiplier = speed_multiplier
        self.data: dict = {}
        self.cursors: dict = {}

    def load(self, assets=ASSETS, tail_rows: int = 5000):
        for asset in assets:
            fp = os.path.join(DATA_DIR, f"{asset}.parquet")
            if os.path.exists(fp):
                df = pd.read_parquet(fp).iloc[-tail_rows:].reset_index(drop=True)
                self.data[asset] = df
                self.cursors[asset] = 0
                print(f"  [OK]   {len(df)} candles loaded for {asset} replay")

    def next_candle(self, asset: str) -> dict | None:
        if asset not in self.data:
            return None
        idx = self.cursors[asset]
        if idx >= len(self.data[asset]):
            return None
        row = self.data[asset].iloc[idx]
        self.cursors[asset] += 1
        return {
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
            "timestamp": datetime.now(),
        }

    def has_data(self, asset: str) -> bool:
        return self.cursors.get(asset, 0) < len(self.data.get(asset, []))


# ====================================================================
# 4. BINANCE WEBSOCKET STREAM (optional, live mode)
# ====================================================================
class BinanceWebSocketStream:
    """
    Connects to Binance's public WebSocket for real-time 1-min klines.
    Requires: pip install websocket-client
    """

    def __init__(self):
        self.callbacks: list = []
        self._stop = Event()

    def subscribe(self, callback):
        """callback signature: callback(asset: str, candle: dict)"""
        self.callbacks.append(callback)

    def start(self, assets=ASSETS):
        try:
            import websocket  # noqa: F401
        except ImportError:
            print("  [ERR]  websocket-client not installed.  pip install websocket-client")
            return

        for asset in assets:
            symbol = asset.replace("-", "").lower()
            url = f"wss://stream.binance.com:9443/ws/{symbol}@kline_1m"
            t = Thread(target=self._ws_loop, args=(asset, url), daemon=True)
            t.start()
            print(f"  [OK]   WebSocket started for {asset}")

    def _ws_loop(self, asset, url):
        import websocket

        def on_message(ws, message):
            data = json.loads(message)
            k = data.get("k", {})
            if k.get("x", False):  # candle closed
                candle = {
                    "open": float(k["o"]),
                    "high": float(k["h"]),
                    "low": float(k["l"]),
                    "close": float(k["c"]),
                    "volume": float(k["v"]),
                    "timestamp": datetime.fromtimestamp(k["T"] / 1000),
                }
                for cb in self.callbacks:
                    cb(asset, candle)

        def on_error(ws, error):
            print(f"  [ERR]  WS error {asset}: {error}")

        ws = websocket.WebSocketApp(url, on_message=on_message, on_error=on_error)
        while not self._stop.is_set():
            ws.run_forever()
            time.sleep(5)

    def stop(self):
        self._stop.set()


# ====================================================================
# 5. STREAMING ENGINE — orchestrator
# ====================================================================
class StreamingEngine:
    """
    Central engine that wires together:
      buffer  →  model inference  →  prediction callbacks
    """

    def __init__(self, mode: str = "simulate"):
        self.buffer = StreamBuffer()
        self.model_mgr = ModelManager()
        self.mode = mode
        self.prediction_callbacks: list = []
        self.prediction_log: list = []
        self._stop = Event()

    def on_prediction(self, callback):
        """Register callback(asset, prediction_dict)."""
        self.prediction_callbacks.append(callback)

    # ------------------------------------------------------------------
    def initialize(self):
        print("\n" + "=" * 60)
        print("STREAMING ENGINE — INITIALISATION")
        print("=" * 60)

        print("\n[1/2] Loading models …")
        self.model_mgr.load_all()

        print("\n[2/2] Warming up stream buffers …")
        for asset in ASSETS:
            self.buffer.initialize_from_parquet(asset, warmup_rows=200)

        print("\n" + "=" * 60)
        print("Streaming engine READY.  Window = 60 × 1-min candles")
        print("=" * 60)

    # ------------------------------------------------------------------
    def process_candle(self, asset: str, candle: dict) -> dict | None:
        """Ingest one candle, run prediction, fire callbacks."""
        self.buffer.add_candle(asset, candle)

        seq = self.buffer.get_sequence(asset)
        if seq is None:
            return None

        pred_lr = self.model_mgr.predict(asset, seq)
        if pred_lr is None:
            return None

        prediction = {
            "asset": asset,
            "timestamp": candle.get("timestamp", datetime.now()),
            "current_price": candle["close"],
            "predicted_log_return": pred_lr,
            "predicted_direction": "UP" if pred_lr > 0 else "DOWN",
            "signal_strength": abs(pred_lr),
            "model_type": self.model_mgr.model_types.get(asset, "unknown"),
        }
        self.prediction_log.append(prediction)

        for cb in self.prediction_callbacks:
            cb(asset, prediction)

        return prediction

    # ------------------------------------------------------------------
    def run_simulation(self, num_candles: int = 1000, speed: int = 100):
        """Replay parquet data as a simulated live stream."""
        print(f"\n>> Simulation: {num_candles} candles, speed={speed}x")
        print("-" * 60)

        sim = ParquetStreamSimulator(speed_multiplier=speed)
        sim.load(tail_rows=num_candles + 300)

        count = 0
        while count < num_candles and not self._stop.is_set():
            for asset in ASSETS:
                candle = sim.next_candle(asset)
                if candle is None:
                    continue
                pred = self.process_candle(asset, candle)
                if pred:
                    count += 1
                    if count % 100 == 0:
                        print(
                            f"  [{count:>5}/{num_candles}] {asset:10s} "
                            f"price=${pred['current_price']:>10.2f}  "
                            f"dir={pred['predicted_direction']:4s}  "
                            f"log_ret={pred['predicted_log_return']:+.6f}"
                        )
            time.sleep(1.0 / speed)

        print(f"\nSimulation complete — {count} predictions generated.")
        return self.prediction_log

    # ------------------------------------------------------------------
    def run_live(self):
        """Stream from Binance WebSocket (real-time)."""
        print("\n>> LIVE STREAMING MODE")
        print("-" * 60)

        ws = BinanceWebSocketStream()
        ws.subscribe(lambda asset, candle: self.process_candle(asset, candle))
        ws.start(ASSETS)

        try:
            while not self._stop.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping live stream …")
            ws.stop()

    def stop(self):
        self._stop.set()


# ====================================================================
# 6. STANDALONE ENTRY POINT
# ====================================================================
if __name__ == "__main__":
    engine = StreamingEngine(mode="simulate")
    engine.initialize()

    # Try to attach the agent if available
    try:
        from agent import AgenticDecisionSystem
        agent = AgenticDecisionSystem()
        engine.on_prediction(lambda asset, pred: agent.process(asset, pred))
        print("\nAgentic decision system connected.\n")
    except ImportError:
        print("\nRunning without agentic decision system.\n")

    engine.run_simulation(num_candles=500, speed=100)
