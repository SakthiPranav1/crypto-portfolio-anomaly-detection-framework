"""
Entry point: run the streaming pipeline + agentic decision system.

Usage:
    python run_streaming.py                  # simulated replay (default)
    python run_streaming.py --simulate       # simulated replay
    python run_streaming.py --live           # live Binance WebSocket
    python run_streaming.py --candles 2000   # number of candles to replay
"""

import sys
import os
import json
import argparse

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from streaming import StreamingEngine
from agent import AgenticDecisionSystem


def main():
    parser = argparse.ArgumentParser(description="Crypto Streaming + Agent")
    parser.add_argument("--live", action="store_true", help="Use live Binance WebSocket")
    parser.add_argument("--simulate", action="store_true", default=True,
                        help="Replay parquet data (default)")
    parser.add_argument("--candles", type=int, default=1000,
                        help="Number of candles to replay in simulation")
    parser.add_argument("--speed", type=int, default=100,
                        help="Simulation speed multiplier")
    args = parser.parse_args()

    mode = "live" if args.live else "simulate"

    print("=" * 60)
    print("CRYPTO PORTFOLIO — STREAMING + AGENTIC DECISIONS")
    print(f"  Mode         : {mode.upper()}")
    print(f"  Window size  : 60 timesteps  (60 × 1-min candles)")
    print(f"  Candles      : {args.candles}")
    print("=" * 60)

    # ---- Streaming engine ----
    engine = StreamingEngine(mode=mode)
    engine.initialize()

    # ---- Agent ----
    agent = AgenticDecisionSystem(config={
        "initial_portfolio": 100_000.0,
        "max_position_pct": 0.20,
        "stop_loss_pct": -3.0,
        "take_profit_pct": 5.0,
        "min_signal_strength": 0.0003,
        "volatility_threshold": 0.003,
        "bullish_threshold": 0.0005,
        "bearish_threshold": -0.0005,
        # Sharpe Ratio Optimization
        "sharpe_threshold": 0.5,            # trade only if |Sharpe| >= 0.5
        "risk_free_rate_per_min": 0.0,      # risk-free rate per minute
    })

    # Connect streaming → agent
    engine.on_prediction(lambda asset, pred: agent.process(asset, pred))
    print("\nAgent connected to streaming pipeline.\n")

    # ---- Run ----
    if mode == "simulate":
        engine.run_simulation(num_candles=args.candles, speed=args.speed)
    else:
        engine.run_live()

    # ---- Final report ----
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    report = agent.full_report()
    print(json.dumps(report["portfolio"], indent=2))
    print(f"\nAction distribution:\n{json.dumps(report['action_distribution'], indent=2)}")
    print(f"\nAsset breakdown:\n{json.dumps(report['asset_breakdown'], indent=2)}")
    agent.save_report()
    print("=" * 60)


if __name__ == "__main__":
    main()
