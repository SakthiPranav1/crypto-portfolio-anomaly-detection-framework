"""
Phase 5: Agentic Decision Subsystem for Crypto Portfolio

An autonomous agent that operates on a perception-reasoning-planning-action
loop over streaming model predictions.

Core Decision Logic: **Sharpe Ratio Optimization**
  Trades are executed ONLY when the predicted return outweighs the
  calculated volatility, i.e. the rolling Sharpe Ratio exceeds a
  configurable threshold (default >= 0.5).

  Sharpe Ratio = (mean_predicted_return - risk_free_rate) / volatility

Architecture
------------
  PERCEIVE  — ingest predictions, update internal asset states
  REASON    — detect market regime, assess risk, compute Sharpe Ratio
  PLAN      — execute trades only if Sharpe Ratio >= threshold
  ACT       — execute actions (paper-trading simulation)

Author: Team D07
"""

import os
import json
import logging
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from collections import deque
from enum import Enum

# --------------- logging setup ---------------
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/agent_decisions.log", mode="a"),
    ],
)
logger = logging.getLogger("Agent")


# ============================================================
# 1.  ENUMS & VALUE OBJECTS
# ============================================================
class MarketRegime(Enum):
    BULLISH  = "bullish"
    BEARISH  = "bearish"
    SIDEWAYS = "sideways"
    VOLATILE = "volatile"
    UNKNOWN  = "unknown"


class RiskLevel(Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class ActionType(Enum):
    BUY               = "BUY"
    SELL              = "SELL"
    HOLD              = "HOLD"
    REDUCE_EXPOSURE   = "REDUCE_EXPOSURE"
    INCREASE_EXPOSURE = "INCREASE_EXPOSURE"
    STOP_LOSS         = "STOP_LOSS"
    TAKE_PROFIT       = "TAKE_PROFIT"
    ALERT             = "ALERT"
    REBALANCE         = "REBALANCE"


@dataclass
class Prediction:
    asset: str
    timestamp: datetime
    current_price: float
    predicted_log_return: float
    predicted_direction: str
    signal_strength: float
    model_type: str


@dataclass
class AssetState:
    """The agent's internal representation for one asset."""
    asset: str
    predictions: deque        = field(default_factory=lambda: deque(maxlen=200))
    prices: deque             = field(default_factory=lambda: deque(maxlen=200))
    regime: MarketRegime      = MarketRegime.UNKNOWN
    risk_level: RiskLevel     = RiskLevel.LOW
    position: float           = 0.0
    entry_price: float        = 0.0
    unrealized_pnl: float     = 0.0
    realized_pnl: float       = 0.0
    consecutive_ups: int      = 0
    consecutive_downs: int    = 0
    volatility_60: float      = 0.0
    avg_signal_strength: float = 0.0
    anomaly_score: float      = 0.0
    sharpe_ratio: float       = 0.0       # Rolling Sharpe Ratio
    mean_predicted_return: float = 0.0    # Rolling mean of predicted log returns
    last_action: Optional[str]       = None
    last_action_time: Optional[datetime] = None


@dataclass
class AgentAction:
    action_type: ActionType
    asset: str
    reason: str
    confidence: float
    parameters: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime        = field(default_factory=datetime.now)
    priority: int              = 5


# ============================================================
# 2.  PERCEPTION LAYER
# ============================================================
class PerceptionLayer:
    """Converts raw prediction dicts into structured AssetState updates."""

    def __init__(self):
        self.asset_states: Dict[str, AssetState] = {}

    def _state(self, asset: str) -> AssetState:
        if asset not in self.asset_states:
            self.asset_states[asset] = AssetState(asset=asset)
        return self.asset_states[asset]

    def perceive(self, asset: str, prediction: dict) -> AssetState:
        state = self._state(asset)

        pred = Prediction(
            asset=prediction["asset"],
            timestamp=prediction.get("timestamp", datetime.now()),
            current_price=prediction["current_price"],
            predicted_log_return=prediction["predicted_log_return"],
            predicted_direction=prediction["predicted_direction"],
            signal_strength=prediction["signal_strength"],
            model_type=prediction.get("model_type", "unknown"),
        )

        state.predictions.append(pred)
        state.prices.append(pred.current_price)

        # Consecutive direction streaks
        if pred.predicted_direction == "UP":
            state.consecutive_ups += 1
            state.consecutive_downs = 0
        else:
            state.consecutive_downs += 1
            state.consecutive_ups = 0

        # 60-candle realised volatility (annualised for 1-min bars)
        if len(state.prices) >= 60:
            prices = list(state.prices)[-60:]
            lr = [np.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
            state.volatility_60 = float(np.std(lr)) * np.sqrt(60)

        # Rolling average signal strength (last 20)
        recent = list(state.predictions)[-20:]
        state.avg_signal_strength = float(np.mean([p.signal_strength for p in recent]))

        # Update unrealised PnL
        if state.position != 0 and state.entry_price > 0:
            pnl_sign = 1.0 if state.position > 0 else -1.0
            state.unrealized_pnl = (
                pnl_sign
                * (pred.current_price - state.entry_price)
                / state.entry_price
                * 100
            )

        return state


# ============================================================
# 3.  REASONING LAYER
# ============================================================
class ReasoningLayer:

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    # ---------- regime ----------
    def detect_regime(self, state: AssetState) -> MarketRegime:
        if len(state.predictions) < 20:
            return MarketRegime.UNKNOWN

        recent = list(state.predictions)[-20:]
        lr = [p.predicted_log_return for p in recent]
        mu, sigma = float(np.mean(lr)), float(np.std(lr))

        if sigma > self.cfg.get("volatility_threshold", 0.003):
            state.regime = MarketRegime.VOLATILE
        elif mu > self.cfg.get("bullish_threshold", 0.0005):
            state.regime = MarketRegime.BULLISH
        elif mu < self.cfg.get("bearish_threshold", -0.0005):
            state.regime = MarketRegime.BEARISH
        else:
            state.regime = MarketRegime.SIDEWAYS
        return state.regime

    # ---------- risk ----------
    def assess_risk(self, state: AssetState) -> RiskLevel:
        score = 0.0

        if state.volatility_60 > 0.05:
            score += 3.0
        elif state.volatility_60 > 0.03:
            score += 2.0
        elif state.volatility_60 > 0.015:
            score += 1.0

        if state.unrealized_pnl < -5.0:
            score += 3.0
        elif state.unrealized_pnl < -2.0:
            score += 2.0

        if state.consecutive_downs >= 5 or state.consecutive_ups >= 5:
            score += 1.5

        # Z-score anomaly on signal strength
        if len(state.predictions) >= 30:
            strengths = [p.signal_strength for p in list(state.predictions)[-30:]]
            mu_s = float(np.mean(strengths))
            sd_s = float(np.std(strengths))
            if sd_s > 0:
                z = abs(state.predictions[-1].signal_strength - mu_s) / sd_s
                state.anomaly_score = z
                if z > 3.0:
                    score += 2.0
                elif z > 2.0:
                    score += 1.0

        if score >= 6:
            state.risk_level = RiskLevel.CRITICAL
        elif score >= 4:
            state.risk_level = RiskLevel.HIGH
        elif score >= 2:
            state.risk_level = RiskLevel.MEDIUM
        else:
            state.risk_level = RiskLevel.LOW
        return state.risk_level

    # ---------- trend ----------
    def compute_trend_strength(self, state: AssetState) -> Tuple[str, float]:
        if len(state.predictions) < 10:
            return ("neutral", 0.0)
        recent = list(state.predictions)[-10:]
        up = sum(1 for p in recent if p.predicted_direction == "UP")
        dn = 10 - up

        if up >= 7:
            return ("strong_up", up / 10)
        if up >= 6:
            return ("moderate_up", up / 10)
        if dn >= 7:
            return ("strong_down", dn / 10)
        if dn >= 6:
            return ("moderate_down", dn / 10)
        return ("neutral", 0.5)

    # ---------- Sharpe Ratio ----------
    def compute_sharpe_ratio(self, state: AssetState,
                             lookback: int = 20) -> Dict[str, Any]:
        """
        Compute the rolling Sharpe Ratio from the last `lookback` predicted
        log returns and realised price volatility.

        Sharpe = (mean_predicted_return - risk_free_rate) / volatility

        The agent will only trade when Sharpe >= sharpe_threshold.
        This ensures predicted return outweighs calculated volatility.
        """
        risk_free_rate = self.cfg.get("risk_free_rate_per_min", 0.0)

        if len(state.predictions) < lookback:
            return {"sharpe": 0.0, "mean_return": 0.0, "volatility": 0.0,
                    "sufficient_data": False}

        recent = list(state.predictions)[-lookback:]
        pred_returns = [p.predicted_log_return for p in recent]

        mean_ret = float(np.mean(pred_returns))
        std_ret  = float(np.std(pred_returns))

        # Also incorporate realised price volatility if available
        if len(state.prices) >= lookback:
            prices = list(state.prices)[-lookback:]
            realised_lr = [np.log(prices[i] / prices[i - 1])
                           for i in range(1, len(prices))]
            realised_vol = float(np.std(realised_lr)) if realised_lr else 0.0
        else:
            realised_vol = std_ret  # fallback

        # Use the greater of predicted std and realised volatility
        # (conservative estimate)
        vol = max(std_ret, realised_vol, 1e-10)

        sharpe = (mean_ret - risk_free_rate) / vol

        state.sharpe_ratio = sharpe
        state.mean_predicted_return = mean_ret

        return {
            "sharpe": sharpe,
            "mean_return": mean_ret,
            "predicted_vol": std_ret,
            "realised_vol": realised_vol,
            "vol_used": vol,
            "sufficient_data": True,
        }

    # ---------- consensus ----------
    def check_consensus(self, state: AssetState, lookback: int = 5) -> Dict[str, Any]:
        if len(state.predictions) < lookback:
            return {"consensus": False, "direction": None, "agreement_pct": 0.0}
        recent = list(state.predictions)[-lookback:]
        ups = sum(1 for p in recent if p.predicted_direction == "UP")
        downs = lookback - ups
        if ups == lookback:
            return {"consensus": True, "direction": "UP", "agreement_pct": 1.0}
        if downs == lookback:
            return {"consensus": True, "direction": "DOWN", "agreement_pct": 1.0}
        majority = "UP" if ups > downs else "DOWN"
        pct = max(ups, downs) / lookback
        return {"consensus": pct >= 0.8, "direction": majority, "agreement_pct": pct}


# ============================================================
# 4.  PLANNING LAYER
# ============================================================
class PlanningLayer:
    """
    Sharpe Ratio Optimization Planning.

    Core rule: a trade is executed ONLY when the predicted return
    outweighs the calculated volatility, measured as:

        Sharpe = (mean_predicted_return - risk_free) / volatility

    If Sharpe >= sharpe_threshold  →  trade is allowed.
    If Sharpe <  sharpe_threshold  →  HOLD (return not worth the risk).
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.max_pos_pct     = cfg.get("max_position_pct", 0.20)
        self.stop_loss_pct   = cfg.get("stop_loss_pct", -3.0)
        self.take_profit_pct = cfg.get("take_profit_pct", 5.0)
        self.min_signal      = cfg.get("min_signal_strength", 0.0003)
        self.sharpe_threshold = cfg.get("sharpe_threshold", 0.5)

    def plan(
        self,
        state: AssetState,
        regime: MarketRegime,
        risk: RiskLevel,
        trend: Tuple[str, float],
        consensus: Dict[str, Any],
        sharpe_info: Dict[str, Any],
    ) -> List[AgentAction]:
        actions: List[AgentAction] = []
        latest = state.predictions[-1] if state.predictions else None
        if not latest:
            return actions

        sharpe  = sharpe_info.get("sharpe", 0.0)
        vol_used = sharpe_info.get("vol_used", 0.0)

        # ---- STOP LOSS (highest priority) ----
        if state.position != 0 and state.unrealized_pnl <= self.stop_loss_pct:
            actions.append(AgentAction(
                ActionType.STOP_LOSS, state.asset,
                f"Stop-loss: PnL={state.unrealized_pnl:.2f}%",
                0.95,
                {"unrealized_pnl": state.unrealized_pnl, "position": state.position},
                priority=10,
            ))
            return actions

        # ---- TAKE PROFIT ----
        if state.position != 0 and state.unrealized_pnl >= self.take_profit_pct:
            actions.append(AgentAction(
                ActionType.TAKE_PROFIT, state.asset,
                f"Take-profit: PnL={state.unrealized_pnl:.2f}%",
                0.90,
                {"unrealized_pnl": state.unrealized_pnl},
                priority=9,
            ))
            return actions

        # ---- CRITICAL RISK ----
        if risk == RiskLevel.CRITICAL:
            actions.append(AgentAction(
                ActionType.REDUCE_EXPOSURE, state.asset,
                f"Critical risk — regime={regime.value}, vol={state.volatility_60:.4f}",
                0.85,
                {"reduce_by_pct": 50, "risk": risk.value},
                priority=8,
            ))
            return actions

        # ---- ANOMALY ALERT ----
        if state.anomaly_score > 2.5:
            actions.append(AgentAction(
                ActionType.ALERT, state.asset,
                f"Anomaly z={state.anomaly_score:.2f}",
                0.70,
                {"anomaly_score": state.anomaly_score},
                priority=7,
            ))

        # ===============================================================
        # SHARPE RATIO OPTIMIZATION GATE
        # Trade ONLY if predicted return outweighs volatility.
        # ===============================================================
        sig   = latest.predicted_log_return
        dirn  = latest.predicted_direction
        stren = latest.signal_strength

        # Not enough data for Sharpe computation → HOLD
        if not sharpe_info.get("sufficient_data", False):
            actions.append(AgentAction(
                ActionType.HOLD, state.asset,
                "Insufficient data for Sharpe calculation", 0.40, priority=1,
            ))
            return actions

        # Sharpe too low → predicted return does NOT outweigh volatility
        abs_sharpe = abs(sharpe)
        if abs_sharpe < self.sharpe_threshold:
            actions.append(AgentAction(
                ActionType.HOLD, state.asset,
                f"Sharpe={sharpe:.3f} < threshold={self.sharpe_threshold} "
                f"(return does not outweigh volatility)",
                0.55, priority=1,
            ))
            return actions

        # --- Sharpe threshold met → evaluate trade direction ---
        # Confidence is proportional to Sharpe magnitude (capped at 0.95)
        sharpe_conf = min(0.95, 0.5 + abs_sharpe * 0.15)

        # Also factor in consensus and trend for final confidence
        trend_dir, trend_str = trend
        agree_pct = consensus.get("agreement_pct", 0.5)
        conf = min(0.95, sharpe_conf * 0.6 + agree_pct * 0.25 + trend_str * 0.15)

        # Position sizing scales with Sharpe Ratio
        # Higher Sharpe → more confident → larger position
        size_factor = min(1.0, abs_sharpe / 2.0)  # full size at Sharpe=2.0
        suggested_size = self.max_pos_pct * size_factor

        # BUY: Sharpe > 0 (positive expected excess return) + UP prediction
        if (sharpe > self.sharpe_threshold
                and dirn == "UP"
                and state.position <= 0
                and risk in (RiskLevel.LOW, RiskLevel.MEDIUM)):
            actions.append(AgentAction(
                ActionType.BUY, state.asset,
                f"BUY [Sharpe={sharpe:.3f}]: return={state.mean_predicted_return:.6f} "
                f"outweighs vol={vol_used:.6f}, regime={regime.value}",
                conf,
                {"sharpe_ratio": sharpe, "predicted_log_return": sig,
                 "signal_strength": stren, "volatility": vol_used,
                 "suggested_size_pct": suggested_size},
                priority=6,
            ))

        # SELL: Sharpe < -threshold (strong negative excess return) + DOWN
        elif (sharpe < -self.sharpe_threshold
              and dirn == "DOWN"
              and state.position >= 0
              and risk in (RiskLevel.LOW, RiskLevel.MEDIUM)):
            actions.append(AgentAction(
                ActionType.SELL, state.asset,
                f"SELL [Sharpe={sharpe:.3f}]: return={state.mean_predicted_return:.6f} "
                f"outweighs vol={vol_used:.6f}, regime={regime.value}",
                conf,
                {"sharpe_ratio": sharpe, "predicted_log_return": sig,
                 "signal_strength": stren, "volatility": vol_used},
                priority=6,
            ))

        # ---- VOLATILE REGIME: reduce even if Sharpe is OK ----
        if regime == MarketRegime.VOLATILE and state.position != 0:
            actions.append(AgentAction(
                ActionType.REDUCE_EXPOSURE, state.asset,
                f"Volatile regime — reducing position (Sharpe={sharpe:.3f})",
                0.65,
                {"reduce_by_pct": 25, "sharpe_ratio": sharpe},
                priority=5,
            ))

        # Default HOLD
        if not actions:
            actions.append(AgentAction(
                ActionType.HOLD, state.asset,
                f"Sharpe={sharpe:.3f} — no actionable signal",
                0.50, priority=1,
            ))

        return actions


# ============================================================
# 5.  EXECUTION LAYER (paper trading)
# ============================================================
class ExecutionLayer:

    def __init__(self, initial_capital: float = 100_000.0):
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.positions: Dict[str, float]    = {}   # asset → qty
        self.entry_prices: Dict[str, float] = {}
        self.trade_history: List[Dict]      = []

    def execute(self, action: AgentAction, price: float, state: AssetState) -> bool:
        asset = action.asset
        at = action.action_type

        if at == ActionType.BUY:
            pct = action.parameters.get("suggested_size_pct", 0.10)
            amt = self.capital * pct
            qty = amt / price
            self.positions[asset] = self.positions.get(asset, 0) + qty
            self.entry_prices[asset] = price
            self.capital -= amt
            state.position = self.positions[asset]
            state.entry_price = price
            self._log(action, price, qty, amt)
            return True

        if at == ActionType.SELL:
            qty = self.positions.get(asset, 0)
            if qty > 0:
                amt = qty * price
                pnl = (price - self.entry_prices.get(asset, price)) * qty
                self.capital += amt
                state.realized_pnl += pnl / self.initial_capital * 100
                self.positions[asset] = 0
                state.position = 0
                state.unrealized_pnl = 0
                self._log(action, price, qty, amt, pnl)
                return True
            return False

        if at in (ActionType.STOP_LOSS, ActionType.TAKE_PROFIT):
            qty = abs(self.positions.get(asset, 0))
            if qty > 0:
                amt = qty * price
                entry = self.entry_prices.get(asset, price)
                pnl = (price - entry) * qty
                self.capital += amt
                state.realized_pnl += pnl / self.initial_capital * 100
                self.positions[asset] = 0
                state.position = 0
                state.unrealized_pnl = 0
                self._log(action, price, qty, amt, pnl)
                return True
            return False

        if at == ActionType.REDUCE_EXPOSURE:
            qty = self.positions.get(asset, 0)
            reduce_frac = action.parameters.get("reduce_by_pct", 50) / 100
            reduce_qty = qty * reduce_frac
            if reduce_qty > 0:
                amt = reduce_qty * price
                self.capital += amt
                self.positions[asset] -= reduce_qty
                state.position = self.positions[asset]
                self._log(action, price, reduce_qty, amt)
                return True
            return False

        # HOLD / ALERT — no-op
        return True

    def _log(self, action, price, qty=0, amount=0, pnl=0):
        self.trade_history.append({
            "timestamp": datetime.now().isoformat(),
            "action": action.action_type.value,
            "asset": action.asset,
            "price": price,
            "quantity": qty,
            "amount": amount,
            "pnl": pnl,
            "reason": action.reason,
            "confidence": action.confidence,
            "capital_after": self.capital,
        })

    def portfolio_value(self, prices: Dict[str, float]) -> float:
        total = self.capital
        for asset, qty in self.positions.items():
            if qty > 0 and asset in prices:
                total += qty * prices[asset]
        return total

    def summary(self, prices: Dict[str, float]) -> Dict[str, Any]:
        pv = self.portfolio_value(prices)
        return {
            "capital": round(self.capital, 2),
            "portfolio_value": round(pv, 2),
            "total_return_pct": round((pv - self.initial_capital) / self.initial_capital * 100, 4),
            "positions": {k: round(v, 6) for k, v in self.positions.items() if v != 0},
            "total_trades": len(self.trade_history),
            "buys": sum(1 for t in self.trade_history if t["action"] == "BUY"),
            "sells": sum(1 for t in self.trade_history
                         if t["action"] in ("SELL", "STOP_LOSS", "TAKE_PROFIT")),
        }


# ============================================================
# 6.  AGENTIC DECISION SYSTEM — main orchestrator
# ============================================================
class AgenticDecisionSystem:
    """
    Full autonomous agent loop:
      for each streaming prediction →
        PERCEIVE  →  REASON  →  PLAN  →  ACT
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.cfg = config or self._defaults()
        self.perception = PerceptionLayer()
        self.reasoning  = ReasoningLayer(self.cfg)
        self.planning   = PlanningLayer(self.cfg)
        self.execution  = ExecutionLayer(self.cfg.get("initial_portfolio", 100_000.0))

        self.decision_count = 0
        self.action_history: List[Dict] = []
        self.current_prices: Dict[str, float] = {}

        logger.info("=" * 60)
        logger.info("AGENTIC DECISION SUBSYSTEM INITIALISED")
        logger.info("  Capital      : $%s", f"{self.cfg['initial_portfolio']:,.2f}")
        logger.info("  Max position : %s%% per asset", self.cfg["max_position_pct"] * 100)
        logger.info("  Stop-loss    : %s%%", self.cfg["stop_loss_pct"])
        logger.info("  Take-profit  : %s%%", self.cfg["take_profit_pct"])
        logger.info("  Sharpe gate  : >= %s", self.cfg.get("sharpe_threshold", 0.5))
        logger.info("=" * 60)

    @staticmethod
    def _defaults() -> Dict[str, Any]:
        return {
            "initial_portfolio": 100_000.0,
            "max_position_pct": 0.20,
            "stop_loss_pct": -3.0,
            "take_profit_pct": 5.0,
            "min_signal_strength": 0.0003,
            "volatility_threshold": 0.003,
            "bullish_threshold": 0.0005,
            "bearish_threshold": -0.0005,
            # Sharpe Ratio Optimization
            "sharpe_threshold": 0.5,             # min |Sharpe| to trade
            "risk_free_rate_per_min": 0.0,        # risk-free rate per minute (≈0)
        }

    # ------------------------------------------------------------------
    def process(self, asset: str, prediction: dict) -> Dict[str, Any]:
        """Called once per streaming prediction event."""
        self.current_prices[asset] = prediction["current_price"]

        # 1. PERCEIVE
        state = self.perception.perceive(asset, prediction)
        if len(state.predictions) < 10:
            return {"action": "WARMING_UP", "observations": len(state.predictions)}

        # 2. REASON
        regime      = self.reasoning.detect_regime(state)
        risk        = self.reasoning.assess_risk(state)
        trend       = self.reasoning.compute_trend_strength(state)
        consensus   = self.reasoning.check_consensus(state)
        sharpe_info = self.reasoning.compute_sharpe_ratio(state)

        # 3. PLAN  (Sharpe Ratio Optimization: trade only if return > risk)
        actions = self.planning.plan(state, regime, risk, trend, consensus, sharpe_info)
        actions.sort(key=lambda a: a.priority, reverse=True)
        primary = actions[0]

        # 4. ACT
        self.execution.execute(primary, prediction["current_price"], state)
        self.decision_count += 1

        # Update state metadata
        state.last_action = primary.action_type.value
        state.last_action_time = datetime.now()

        # Log non-trivial actions
        if primary.action_type not in (ActionType.HOLD,):
            logger.info(
                "%s %s | $%.2f | conf=%.0f%% | regime=%s | risk=%s | %s",
                primary.action_type.value, asset,
                prediction["current_price"],
                primary.confidence * 100,
                regime.value, risk.value,
                primary.reason,
            )

        result = {
            "asset": asset,
            "action": primary.action_type.value,
            "confidence": primary.confidence,
            "reason": primary.reason,
            "regime": regime.value,
            "risk_level": risk.value,
            "trend": trend[0],
            "trend_strength": trend[1],
            "sharpe_ratio": state.sharpe_ratio,
            "mean_predicted_return": state.mean_predicted_return,
            "volatility": state.volatility_60,
            "anomaly_score": state.anomaly_score,
            "position": state.position,
            "unrealized_pnl": state.unrealized_pnl,
            "realized_pnl": state.realized_pnl,
            "portfolio_value": self.execution.portfolio_value(self.current_prices),
            "decision_number": self.decision_count,
        }
        self.action_history.append(result)

        if self.decision_count % 100 == 0:
            self._periodic_summary()

        return result

    # ------------------------------------------------------------------
    def _periodic_summary(self):
        s = self.execution.summary(self.current_prices)
        logger.info("=" * 60)
        logger.info("PORTFOLIO SUMMARY  (decision #%d)", self.decision_count)
        logger.info("  Value  : $%s", f"{s['portfolio_value']:,.2f}")
        logger.info("  Return : %s%%", f"{s['total_return_pct']:.2f}")
        logger.info("  Cash   : $%s", f"{s['capital']:,.2f}")
        logger.info("  Trades : %d  (buys=%d, sells=%d)", s["total_trades"], s["buys"], s["sells"])
        logger.info("=" * 60)

    # ------------------------------------------------------------------
    def full_report(self) -> Dict[str, Any]:
        action_dist = {}
        for e in self.action_history:
            a = e["action"]
            action_dist[a] = action_dist.get(a, 0) + 1

        asset_info = {}
        for asset, st in self.perception.asset_states.items():
            asset_info[asset] = {
                "regime": st.regime.value,
                "risk": st.risk_level.value,
                "sharpe_ratio": round(st.sharpe_ratio, 4),
                "mean_predicted_return": round(st.mean_predicted_return, 8),
                "position": st.position,
                "realized_pnl_pct": round(st.realized_pnl, 4),
                "unrealized_pnl_pct": round(st.unrealized_pnl, 4),
                "volatility_60": round(st.volatility_60, 6),
                "predictions_seen": len(st.predictions),
            }

        return {
            "portfolio": self.execution.summary(self.current_prices),
            "action_distribution": action_dist,
            "total_decisions": self.decision_count,
            "asset_breakdown": asset_info,
            "recent_trades": self.execution.trade_history[-20:],
        }

    def save_report(self, path: str = "logs/agent_report.json"):
        report = self.full_report()
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("Report saved to %s", path)


# ============================================================
# 7.  STANDALONE TEST
# ============================================================
if __name__ == "__main__":
    import random

    print("=" * 60)
    print("AGENTIC DECISION SUBSYSTEM — standalone test")
    print("=" * 60)

    agent = AgenticDecisionSystem()

    test_assets = ["BTC-USDT", "ETH-USDT", "SOL-USDT"]
    base_prices = {"BTC-USDT": 65_000, "ETH-USDT": 3_500, "SOL-USDT": 150}

    for i in range(300):
        asset = test_assets[i % len(test_assets)]
        price = base_prices[asset]

        # Simulate price walk
        if i > 200:
            price *= 1 + 0.001 * (i - 200) + random.gauss(0, 0.002)
        elif i > 150:
            price *= 1 + random.gauss(0, 0.01)
        else:
            price *= 1 + random.gauss(0, 0.003)

        base_prices[asset] = price
        lr = random.gauss(0.0001 if i > 200 else 0, 0.002)

        pred = {
            "asset": asset,
            "timestamp": datetime.now(),
            "current_price": price,
            "predicted_log_return": lr,
            "predicted_direction": "UP" if lr > 0 else "DOWN",
            "signal_strength": abs(lr),
            "model_type": "N-HiTS",
        }

        result = agent.process(asset, pred)

        if result.get("action") not in ("HOLD", "WARMING_UP"):
            print(
                f"  #{i:3d}  {result['action']:18s} {asset:10s} "
                f"@ ${price:>10,.2f}  conf={result.get('confidence', 0):.0%}  "
                f"{result.get('reason', '')[:55]}"
            )

    print("\n" + "=" * 60)
    report = agent.full_report()
    print(json.dumps(report["portfolio"], indent=2))
    print(f"\nActions: {json.dumps(report['action_distribution'], indent=2)}")
    agent.save_report()
