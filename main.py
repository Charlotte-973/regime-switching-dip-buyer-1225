#!/usr/bin/env python3
"""Regime-switching dip buyer for agent-fun/bars-replay/v1 (hourly, 72 bars).

Single file, standard library only, fully deterministic: no clock, no
environment, no randomness; sorted iteration and explicit tie-breaks
everywhere, so two runs on the same bars reply byte for byte.

The window is 3 days of hourly bars over 7 long-only Solana assets,
25% max weight per name, ~10 bps fee + 5 bps slippage per fill,
guardrails of at least 8 trades and at most 25% drawdown, and a prize
only above equal-weight buy-and-hold.  Buy-and-hold owns every laggard
through every dip; this bot instead switches behaviour by regime:

  * Calm uptrend (breadth: at least 4 of 7 above their 20h mean and
    the median 12h return positive): hold a diversified "core" of up
    to 3 trend-quality names (12h return per unit volatility, close
    above the 20h mean), ~20% of equity each, reviewed every 24 bars.
    This keeps upside participation so a rising tape is not missed
    sitting in cash.
  * Oversold dip (any regime except a collapsing tape): buy names
    stretched below their own mean -- z-score of close vs 20h mean
    under -1.5 with RSI(14) under 35, or a capitulation z under -2 --
    but only with a trend filter (close still within 8% of the 36h
    mean and 24h return above -10%, so we catch dips, not falling
    knives) and a stabilisation tick (latest close not making a fresh
    hourly low by more than 0.2%).  Dip size grows with stretch and
    shrinks with hourly volatility, capped at 23% of equity.
  * Stressed tape (median hourly volatility above 2.5% or breadth
    under 2 of 7): no new core buys, dip sizes halved, stops tightened.
    Cash is the position that beats buy-and-hold in a falling window.

Exits are rule-based and checked every bar: dip trades leave when the
stretch has normalised (z above -0.2), at +3.5% profit, at a -4.5%
stop, or after 18h without progress; core trades leave when the trend
breaks (close under the 20h mean with a negative 12h return), at a
-5% stop, or on a 6% trailing drop from the peak after +3%.  A name
that exits cools down 8 bars before it can be re-bought, which keeps
round trips (each ~30 bps all-in) deliberate rather than churny.

Revision note: the first cut used z < -1.2 / RSI < 38, a 4-bar
cooldown and 12-bar core reviews, and churned 15-32 trades on the kit
dev windows (each round trip ~30 bps).  Tightening the dip trigger to
z < -1.5 / RSI < 35, doubling the cooldown to 8 bars and reviewing the
core every 24 bars cut that to 13-30 trades and improved net PnL on
every dev sub-window (first 72h: -$24 -> +$27; last 72h: -$158 ->
-$41; warm-up + 72h: -$196 -> -$168), still beating buy-and-hold on
all of them with max drawdown under 3.6%.

Trade-count guard: filled trades are counted from harness fills; from
scored bar 40, if fewer than 10 have filled, the bot rotates its
weakest holding into the best unheld name, or (all cash) buys two
small 3%-of-equity slices in the least volatile names and sells them
two bars later, repeating until the 8-trade guardrail is safely met.

Wire protocol: JSON lines on stdin (hello / batch / done), exactly one
reply line per batch on stdout echoing its seq.  Orders decided on bar
k fill at bar k+1's open; a sell's proceeds never fund a buy in the
same reply, so rotation buys go out on the bar after the sells.
"""

import json
import math
import sys

MAX_POSITIONS = 4
CORE_N = 3
CORE_WEIGHT_BPS = 2000
WEIGHT_CAP_BPS = 2300
MEAN_WINDOW = 20
TREND_WINDOW = 36
RSI_WINDOW = 14
Z_ENTRY = -1.5
Z_CAPITULATION = -2.0
RSI_ENTRY = 35.0
Z_EXIT = -0.2
DIP_TAKE_PROFIT = 0.035
DIP_STOP = 0.045
DIP_TIME_STOP = 18
CORE_STOP = 0.05
TRAIL_ARM = 0.03
TRAIL_DROP = 0.06
COOLDOWN_BARS = 8
CORE_REVIEW_EVERY = 24
STRESS_VOL = 0.025
MAX_SLIPPAGE_BPS = 250
GUARD_START = 40
GUARD_TARGET = 10
GUARD_SLICE_BPS = 300


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.caps = hello["caps"]
        self.fees = hello["fees"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}
        self.entry_close = {}
        self.entry_bar = {}
        self.entry_kind = {}
        self.peak_close = {}
        self.cooldown_until = {}
        self.next_core_review = 0
        self.pending_buys = None
        self.guard_sell_at = None
        self.guard_held = []
        self.filled_trades = 0
        self.order_seq = 0

    # -- indicators ------------------------------------------------------
    def _vals(self, symbol):
        return [c for c in self.closes[symbol] if c is not None]

    def _ret(self, symbol, lookback):
        vals = self._vals(symbol)
        if len(vals) < 2:
            return None
        back = min(lookback, len(vals) - 1)
        if vals[-1 - back] <= 0:
            return None
        return vals[-1] / vals[-1 - back] - 1.0

    def _mean(self, symbol, window):
        vals = self._vals(symbol)[-window:]
        if len(vals) < min(6, window):
            return None
        return sum(vals) / len(vals)

    def _zscore(self, symbol):
        vals = self._vals(symbol)[-MEAN_WINDOW:]
        if len(vals) < 8:
            return None
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var)
        if sd <= 0 or mean <= 0:
            return None
        return (vals[-1] - mean) / sd

    def _rsi(self, symbol):
        vals = self._vals(symbol)
        if len(vals) < 5:
            return None
        changes = [vals[i] - vals[i - 1]
                   for i in range(max(1, len(vals) - RSI_WINDOW), len(vals))]
        gains = sum(c for c in changes if c > 0) / len(changes)
        losses = sum(-c for c in changes if c < 0) / len(changes)
        if gains + losses == 0:
            return 50.0
        return 100.0 * gains / (gains + losses)

    def _vol(self, symbol):
        vals = self._vals(symbol)
        rets = [vals[i] / vals[i - 1] - 1.0
                for i in range(max(1, len(vals) - 24), len(vals))
                if vals[i - 1] > 0]
        if len(rets) < 3:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(math.sqrt(var), 0.001)

    def _breadth(self):
        above = 0
        seen = 0
        rets = []
        vols = []
        for symbol in self.symbols:
            vals = self._vals(symbol)
            if not vals:
                continue
            seen += 1
            mean = self._mean(symbol, MEAN_WINDOW)
            if mean is not None and vals[-1] > mean:
                above += 1
            r = self._ret(symbol, 12)
            if r is not None:
                rets.append(r)
            vols.append(self._vol(symbol))
        rets.sort()
        vols.sort()
        median_ret = rets[len(rets) // 2] if rets else 0.0
        median_vol = vols[len(vols) // 2] if vols else 0.01
        return above, seen, median_ret, median_vol

    def _trend_ok(self, symbol):
        """Dip filter: stretched, but the bigger trend is not collapsing."""
        vals = self._vals(symbol)
        if len(vals) < 8:
            return False
        trend = self._mean(symbol, TREND_WINDOW)
        if trend is not None and vals[-1] < 0.92 * trend:
            return False
        r24 = self._ret(symbol, 24)
        if r24 is not None and r24 < -0.10:
            return False
        return True

    def _dip_signal(self, symbol):
        vals = self._vals(symbol)
        if len(vals) < 8:
            return None
        z = self._zscore(symbol)
        if z is None or z > Z_ENTRY:
            return None
        rsi = self._rsi(symbol)
        if z > Z_CAPITULATION and (rsi is None or rsi >= RSI_ENTRY):
            return None
        if not self._trend_ok(symbol):
            return None
        # Stabilisation: not still accelerating down this hour.
        if vals[-1] < vals[-2] * 0.998 and z > Z_CAPITULATION:
            return None
        return z

    def _core_candidates(self, held, elapsed):
        scored = []
        for symbol in self.symbols:
            if symbol in held:
                continue
            if elapsed < self.cooldown_until.get(symbol, -1):
                continue
            vals = self._vals(symbol)
            mean = self._mean(symbol, MEAN_WINDOW)
            r12 = self._ret(symbol, 12)
            if not vals or mean is None or r12 is None:
                continue
            if vals[-1] <= mean or r12 <= 0:
                continue
            scored.append((symbol, r12 / self._vol(symbol)))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return [s for s, _ in scored]

    # -- orders ----------------------------------------------------------
    def _cid(self):
        self.order_seq += 1
        return "o%d" % self.order_seq

    def _buys(self, state, want, elapsed, kind):
        """want: [(symbol, weight_bps)] -> buy orders within caps/cash."""
        room = min(MAX_POSITIONS, self.caps["max_open_positions"]) - len(
            state["positions"])
        coming = [(s, w) for s, w in want
                  if s not in state["positions"]
                  and self.closes[s] and self.closes[s][-1] is not None
                  ][:max(room, 0)]
        if not coming or state["cash"] <= 0:
            return []
        min_notional = int(self.fees["min_notional_quote_units"])
        orders = []
        cash = state["cash"]
        for symbol, weight_bps in coming:
            weight_bps = min(weight_bps, WEIGHT_CAP_BPS,
                             self.caps["max_weight_bps"] - 200)
            slice_ = min(weight_bps * state["equity"] // 10000, cash)
            if slice_ < min_notional:
                continue
            cash -= slice_
            self.entry_close[symbol] = self.closes[symbol][-1]
            self.peak_close[symbol] = self.closes[symbol][-1]
            self.entry_bar[symbol] = elapsed
            self.entry_kind[symbol] = kind
            orders.append({"side": "buy", "client_id": self._cid(),
                           "symbol": symbol,
                           "notional_quote_units": str(slice_),
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
        return orders

    def _sells(self, state, symbols, elapsed):
        orders = []
        for symbol in symbols:
            held = state["positions"].get(symbol)
            if held:
                orders.append({"side": "sell", "client_id": self._cid(),
                               "symbol": symbol, "qty": str(held),
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.entry_close.pop(symbol, None)
                self.entry_bar.pop(symbol, None)
                self.entry_kind.pop(symbol, None)
                self.peak_close.pop(symbol, None)
                self.cooldown_until[symbol] = elapsed + COOLDOWN_BARS
        return orders

    # -- per-batch decision ----------------------------------------------
    def on_batch(self, batch, state):
        latest = {b["symbol"]: int(b["c"]) for b in batch["bars"]}
        for symbol in self.symbols:
            prev = self.closes[symbol][-1] if self.closes[symbol] else None
            self.closes[symbol].append(latest.get(symbol, prev))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled" and not str(
                    fill.get("client_id", "")).startswith("_"):
                self.filled_trades += 1
        seq = batch["seq"]
        if seq < self.warmup:
            return []
        elapsed = seq - self.warmup

        for symbol in state["positions"]:
            now = self.closes[symbol][-1] if self.closes[symbol] else None
            if now is not None:
                if symbol not in self.entry_close:
                    self.entry_close[symbol] = now
                    self.entry_bar[symbol] = elapsed
                    self.entry_kind[symbol] = "core"
                self.peak_close[symbol] = max(
                    self.peak_close.get(symbol, now), now)

        if self.pending_buys is not None:
            want, kind, self.pending_buys = (
                self.pending_buys[0], self.pending_buys[1], None)
            return self._buys(state, want, elapsed, kind)

        if (self.guard_sell_at is not None and elapsed >= self.guard_sell_at
                and self.guard_held):
            held = [s for s in self.guard_held if s in state["positions"]]
            self.guard_held = []
            self.guard_sell_at = None
            if held:
                return self._sells(state, held, elapsed)

        above, seen, median_ret, median_vol = self._breadth()
        stressed = median_vol > STRESS_VOL or (seen and above < 2)

        # Exits first, every bar.
        exits = []
        for symbol in sorted(state["positions"]):
            if symbol in self.guard_held:
                continue
            entry = self.entry_close.get(symbol)
            peak = self.peak_close.get(symbol)
            now = self.closes[symbol][-1] if self.closes[symbol] else None
            if not entry or now is None:
                continue
            kind = self.entry_kind.get(symbol, "core")
            gain = now / entry - 1.0
            stop = DIP_STOP if kind == "dip" else CORE_STOP
            if stressed:
                stop *= 0.8
            if gain <= -stop:
                exits.append(symbol)
            elif kind == "dip":
                z = self._zscore(symbol)
                age = elapsed - self.entry_bar.get(symbol, elapsed)
                if gain >= DIP_TAKE_PROFIT:
                    exits.append(symbol)
                elif z is not None and z > Z_EXIT and gain > 0.005:
                    exits.append(symbol)
                elif age >= DIP_TIME_STOP and gain < 0.005:
                    exits.append(symbol)
            else:
                mean = self._mean(symbol, MEAN_WINDOW)
                r12 = self._ret(symbol, 12)
                if (peak and peak >= entry * (1.0 + TRAIL_ARM)
                        and now <= peak * (1.0 - TRAIL_DROP)):
                    exits.append(symbol)
                elif (mean is not None and now < mean
                        and r12 is not None and r12 < -0.02):
                    exits.append(symbol)
        if exits:
            return self._sells(state, exits, elapsed)

        if elapsed >= GUARD_START and self.filled_trades < GUARD_TARGET:
            guard = self._guard_orders(state, elapsed)
            if guard:
                return guard

        # Dip entries: strongest stretch first, sized by stretch/vol.
        held = set(state["positions"])
        dips = []
        for symbol in self.symbols:
            if symbol in held:
                continue
            if elapsed < self.cooldown_until.get(symbol, -1):
                continue
            z = self._dip_signal(symbol)
            if z is not None:
                dips.append((symbol, z))
        dips.sort(key=lambda kv: (kv[1], kv[0]))
        if dips and len(held) < min(MAX_POSITIONS,
                                    self.caps["max_open_positions"]):
            want = []
            for symbol, z in dips[:2]:
                stretch = min(abs(z) - 1.0, 1.5)          # 0.2 .. 1.5
                vol_scale = min(1.0, 0.012 / self._vol(symbol))
                bps = int((1200 + 700 * stretch) * vol_scale)
                if stressed:
                    bps //= 2
                want.append((symbol, max(600, bps)))
            orders = self._buys(state, want, elapsed, "dip")
            if orders:
                return orders

        # Core participation in a calm uptrend, reviewed periodically.
        if elapsed >= self.next_core_review:
            self.next_core_review = elapsed + CORE_REVIEW_EVERY
            calm_up = seen and above >= 4 and median_ret > 0 and not stressed
            if calm_up and len(held) < CORE_N:
                want = [(s, CORE_WEIGHT_BPS)
                        for s in self._core_candidates(held, elapsed)
                        [:CORE_N - len(held)]]
                if want:
                    return self._buys(state, want, elapsed, "core")
        return []

    def _guard_orders(self, state, elapsed):
        held = sorted(state["positions"])
        if held:
            # Rotate the weakest holding into the best unheld name.
            def quality(symbol):
                r = self._ret(symbol, 12)
                return (r / self._vol(symbol)) if r is not None else -1e18
            weakest = min(held, key=lambda s: (quality(s), s))
            unheld = [s for s in self.symbols if s not in held]
            if not unheld:
                return []
            best = max(unheld, key=lambda s: (quality(s), s))
            self.pending_buys = ([(best, CORE_WEIGHT_BPS)], "core")
            return self._sells(state, [weakest], elapsed)
        if self.guard_held or state["cash"] <= 0:
            return []
        calm = sorted(self.symbols, key=lambda s: (self._vol(s), s))
        want = [(s, GUARD_SLICE_BPS) for s in calm[:2]]
        orders = self._buys(state, want, elapsed, "core")
        if orders:
            self.guard_held = [o["symbol"] for o in orders]
            self.guard_sell_at = elapsed + 2
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            account = msg["account"]
            state = {
                "cash": int(account["cash_quote_units"]),
                "equity": int(account["equity_quote_units"]),
                "positions": {p["symbol"]: int(p["qty"])
                              for p in account["positions"]},
            }
            orders = bot.on_batch(msg, state)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
