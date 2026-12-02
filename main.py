"""Atlas Breakout v1 -- a breakout + pyramid bot for tokenized US stocks.

The bot trades the four xStocks (NVDAX, QQQX, SPYX, TSLAX) against USDC on
one-minute bars, speaking the agent-fun/bars-replay/v1 protocol through the
vendored ``makefun_bars`` shim.  The harness sends one ``hello`` message and
then one ``batch`` per minute; the bot answers every batch with exactly one
reply that echoes the batch ``seq`` and carries the orders decided on that
batch.  Orders decided on a batch fill at the next bar's open, so every
decision here is made only from bars already closed.

Strategy, in one paragraph: a symbol is bought when its close prints a new
60-bar high, sized at 12.5% of equity.  While the trade is in profit the bot
pyramids into further new highs -- a first add of 7.5% of equity once the
floating profit reaches +0.4%, a second add of 5% once it reaches +0.8% --
so a full position is at most 25% of equity.  The whole position is sold
when the close falls 1.0% below the highest close seen since the entry bar.
There is no take-profit, no trend filter and no cross-symbol regime gate:
the offline scan over the dev window showed each of those either loses
money or churns the account through the roughly 42 bps a full round trip
costs in fees, slippage and price impact.

Determinism is a first-class requirement, because the grader executes the
bot twice and the two action logs must match byte for byte.  The bot never
reads the wall clock, never touches the network, never reads the
environment, and never uses unseeded randomness -- in fact it uses no
randomness at all.  All money is integer quote units (1 USDC = 1,000,000
units); every price comparison and every size is integer arithmetic, so
there is no floating-point drift to diverge between runs.  Symbols are
always iterated in the order ``hello`` lists them, never in hash or dict
order, and per-symbol state lives in plain lists and dicts keyed by symbol
that are only ever walked in that same order.

Money and scale conventions, taken from the hello message rather than
assumed: prices arrive scaled by the symbol's ``price_scale`` (7 here),
quantities by its ``qty_scale`` (8 here) and quote amounts by the capital's
``quote_scale`` (6 here).  The value of a quantity at a price is therefore
``qty * price // 10 ** (qty_scale + price_scale - quote_scale)`` in quote
units; the shim's ``state.value`` already does exactly that, and this file
uses it instead of re-deriving the conversion.  A buy order names a
notional in quote units, so sizing a buy never needs a quantity at all; a
sell order names a raw quantity, which is always the full holding quantity
taken straight from the account the batch carries.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars


# ---------------------------------------------------------------------------
# Strategy parameters.
#
# Every number below is a deliberate choice from the offline scan of the dev
# window.  They are kept in one place so a later tuning pass can change a
# single constant and re-grade, instead of hunting literals through the
# decision code.  All sizes are basis points of equity (10,000 bps = 100%).
# ---------------------------------------------------------------------------

#: How many prior bars of highs define a breakout: the close must beat the
#: highest high of these bars, not counting the current bar.
LOOKBACK_BARS = 60

#: Entry size as a share of equity at decision time.
ENTRY_BPS = 1250

#: Pyramid rungs, in order.  Each rung is (minimum floating profit in bps
#: on the position's cost, cumulative target position size in bps of
#: equity).  Rung 0 adds 7.5% of equity (12.5% -> 20.0%); rung 1 adds 5%
#: (20.0% -> 25.0%).  A rung fires only once per position, only on a fresh
#: 60-bar high, and only while the profit condition holds.
PYRAMID_RUNGS = ((40, 2000), (80, 2500))

#: Hard cap on one symbol's total position, as a share of equity.  This is
#: half the harness cap (50%), so the harness weight check can never bind
#: on a position this bot builds, even if equity drifts between batches.
MAX_SYMBOL_BPS = 2500

#: Trailing stop: sell the whole position when the close falls this far
#: below the highest close seen since the entry bar.
TRAIL_BPS = 100

#: Slippage allowance on every order, in bps from the latest close the bot
#: was sent.  200 bps is far above the modelled 5 bps slippage plus the
#: few bps of price impact a 12.5%-of-equity order causes, so a normal fill
#: is never rejected for it, while a violent gap open still protects the
#: bot from filling absurdly far from the price it decided on.
MAX_SLIPPAGE_BPS = 200

#: The smallest spend a buy may carry, in quote units.  Read from the hello
#: message at runtime; the value here (1 USDC) is only a fallback for the
#: offline unit tests that build a fake hello without a fees block.
MIN_NOTIONAL_FALLBACK = 1_000_000

#: The harness refuses any reply carrying more than this many orders.  The
#: bot sends at most one order per symbol per batch, so with four symbols
#: it can never approach the cap; the constant is still enforced in the
#: order assembly as a belt-and-braces check.
MAX_ORDERS_PER_REPLY = 16

#: Basis points in one whole unit; the denominator of every bps fraction.
BPS = 10_000

#: How many past highs to keep per symbol.  Only the last LOOKBACK_BARS
#: matter for a signal, but a little slack keeps the history readable in
#: diagnostics and costs nothing at four symbols and 1,440 bars.
HISTORY_KEEP = 128


# ---------------------------------------------------------------------------
# Small integer helpers.
#
# Everything here is exact integer arithmetic.  Basis-point comparisons are
# always written as a cross-multiplied integer comparison (``a * BPS`` on
# one side, ``b * (BPS + x)`` on the other) so that no ratio is ever formed
# in floating point and no rounding mode can differ between runs.
# ---------------------------------------------------------------------------


def bps_of(numerator, denominator):
    """Return ``numerator / denominator`` in basis points, truncated.

    Used only for diagnostics and for the profit test's readable form; the
    hot decision paths use the cross-multiplied comparisons below, which
    avoid even this truncation.  A zero denominator yields zero rather
    than raising, because a zero-cost position cannot exist in practice
    and must never crash the bot mid-window.
    """
    if denominator <= 0:
        return 0
    return numerator * BPS // denominator


def below_trailing_stop(close, peak_close, trail_bps):
    """True when ``close`` has fallen ``trail_bps`` below ``peak_close``.

    The comparison is ``close * BPS < peak_close * (BPS - trail_bps)``,
    i.e. ``close < peak_close * (1 - trail_bps / BPS)`` in integers.  A
    close exactly on the stop line does not trigger; the stop fires only
    on a close strictly below it, which keeps a flat bar at the line from
    churning the position out and straight back in.
    """
    if peak_close <= 0:
        return False
    return close * BPS < peak_close * (BPS - trail_bps)


def is_new_high(close, prior_highs):
    """True when ``close`` beats every high in ``prior_highs``.

    ``prior_highs`` must hold only bars strictly before the current bar;
    the caller appends the current bar's high only after this test.  An
    empty history never counts as a new high, because there is nothing to
    beat yet, and a close exactly equal to the old high is not a breakout
    -- the price has to actually print above the old extreme.
    """
    if not prior_highs:
        return False
    return close > max(prior_highs)


def clamp_spend(spend, cash_left, weight_room):
    """Clamp a buy's spend to what the account can actually fund.

    ``spend`` is the desired notional, ``cash_left`` the cash still
    unspent by earlier buys of this same reply, and ``weight_room`` the
    headroom under the harness weight cap for this symbol.  The result is
    never negative; a zero result means "do not send this buy".
    """
    if spend <= 0:
        return 0
    if spend > cash_left:
        spend = cash_left
    if spend > weight_room:
        spend = weight_room
    return spend if spend > 0 else 0


# ---------------------------------------------------------------------------
# Per-symbol state.
#
# Two small classes hold everything the strategy remembers between batches.
# History is the raw material for signals; a position record is the memory
# of one open trade (its entry bar, its running peak, how many pyramid
# rungs have already fired).  Both are deliberately boring containers: all
# decisions live in the strategy class further down, so each signal can be
# read, tested and changed in exactly one place.
# ---------------------------------------------------------------------------


class SymbolHistory:
    """The rolling bar history of one symbol, used only for signals.

    Only highs are stored, because the breakout test compares the close
    against past highs and nothing else in the strategy needs past closes:
    the trailing peak lives on the position record, and the latest close
    always comes from ``state.latest``.  Highs are appended in batch order,
    so the list is chronological; ``prior_highs`` returns the last
    ``LOOKBACK_BARS`` of them, which is exactly the window the breakout
    test must beat.  A batch with no bar for the symbol appends nothing,
    so a gap minute leaves the history untouched instead of inventing a
    flat bar.
    """

    __slots__ = ("symbol", "highs", "bars_seen")

    def __init__(self, symbol):
        self.symbol = symbol
        self.highs = []
        self.bars_seen = 0

    def add_bar(self, bar):
        """Record one closed bar's high.  Call after the signal tests."""
        self.highs.append(int(bar["h"]))
        self.bars_seen += 1
        if len(self.highs) > HISTORY_KEEP:
            del self.highs[: len(self.highs) - HISTORY_KEEP]

    def prior_highs(self):
        """The highs of the last LOOKBACK_BARS bars, oldest first."""
        if len(self.highs) <= LOOKBACK_BARS:
            return list(self.highs)
        return self.highs[-LOOKBACK_BARS:]

    def ready(self):
        """True once a full lookback of prior bars exists to break out of."""
        return len(self.highs) >= LOOKBACK_BARS


class PositionRecord:
    """The memory of one open trade in one symbol.

    The harness account tells the bot what it holds (quantity and cost),
    but it does not remember *when* the trade started or how high the
    price has been since.  Those two facts drive the trailing stop, and
    the pyramid rung count drives the adds, so the bot keeps them here.
    The record is created when an entry buy's fill is reported, updated
    on every bar the symbol prints, and dropped when a sell fill is
    reported (or when the account shows the position gone).
    """

    __slots__ = ("symbol", "entry_close", "entry_seq", "peak_close", "rungs_filled")

    def __init__(self, symbol, entry_close, entry_seq):
        self.symbol = symbol
        # The close of the bar on which the entry was decided.  The fill
        # itself happens at the next bar's open, but the breakout close is
        # the meaningful anchor: the trade is "in" from the moment the
        # signal printed, and the trailing peak starts there.
        self.entry_close = entry_close
        self.entry_seq = entry_seq
        # Highest close since the entry bar, inclusive of the entry close.
        self.peak_close = entry_close
        # How many pyramid rungs have already been filled for this trade.
        self.rungs_filled = 0

    def note_close(self, close):
        """Fold a new close into the running peak since entry."""
        if close > self.peak_close:
            self.peak_close = close

    def next_rung(self):
        """The next pyramid rung (profit threshold, target size), or None."""
        if self.rungs_filled >= len(PYRAMID_RUNGS):
            return None
        return PYRAMID_RUNGS[self.rungs_filled]

    def __repr__(self):
        return (
            "PositionRecord(symbol=%r, entry_close=%d, entry_seq=%d, "
            "peak_close=%d, rungs_filled=%d)"
            % (self.symbol, self.entry_close, self.entry_seq,
               self.peak_close, self.rungs_filled)
        )


class PendingOrder:
    """An order sent on a previous batch, awaiting its fill report.

    Fills are reported one batch later, so the bot cannot know from the
    account alone whether a fresh position came from an entry buy or from
    a pyramid add, nor which close anchored the trade.  The pending note
    carries exactly that: the decision bar's close and seq, the kind of
    order ("entry" or "pyramid"), and the client id it was sent under.
    The note is consumed when the fill (or rejection) for that client id
    arrives; a stale note never survives more than one batch, because a
    fill or a rejection for every sent order is always reported next.
    """

    __slots__ = ("symbol", "kind", "close", "seq", "client_id")

    def __init__(self, symbol, kind, close, seq, client_id):
        self.symbol = symbol
        self.kind = kind
        self.close = close
        self.seq = seq
        self.client_id = client_id


# ---------------------------------------------------------------------------
# The strategy.
#
# One instance lives for the whole run.  ``on_batch`` is the only entry
# point the protocol shim calls; it runs, in order: fill reconciliation
# (turn last batch's orders into position records), history and peak
# updates for this batch's bars, then one decision per symbol in hello
# order.  Sells are decided before buys inside each symbol, and buys are
# assembled against a running cash balance, so the buys of one reply can
# never spend more than the cash held when the reply was decided -- the
# proceeds of a sell in the same reply never fund a buy of that reply,
# exactly as the harness requires.
# ---------------------------------------------------------------------------


class AtlasBreakout:
    """Breakout entries with a two-rung pyramid and a 1% trailing stop."""

    def __init__(self, state):
        # Symbol order is hello's order, kept as a plain list and used for
        # every iteration, so the reply's order list is deterministic.
        self.symbols = [entry["symbol"] for entry in state.hello["symbols"]]
        self.histories = {name: SymbolHistory(name) for name in self.symbols}
        # Open trades, by symbol.  At most one record per symbol: the bot
        # never holds two separate trades in the same symbol.
        self.records = {}
        # Orders sent last batch, keyed by client id, awaiting their fill.
        self.pending = {}
        # The minimum notional for a buy, from the hello fees block.
        fees = state.hello.get("fees") or {}
        raw_min = fees.get("min_notional_quote_units")
        try:
            self.min_notional = int(raw_min) if raw_min is not None else MIN_NOTIONAL_FALLBACK
        except (TypeError, ValueError):
            self.min_notional = MIN_NOTIONAL_FALLBACK
        if self.min_notional <= 0:
            self.min_notional = MIN_NOTIONAL_FALLBACK

    # -- fills ------------------------------------------------------------

    def reconcile_fills(self, state, batch):
        """Fold the fills this batch reports into records and pending notes.

        The shim has already applied the batch's account to ``state``, so
        ``state.positions`` is current.  This method only maintains the
        bot's own memory: entry fills open records, pyramid fills count
        their rung, sell fills close records, and rejections drop the
        pending note so the same trade can be retried on the next bar.
        Unknown client ids (including the harness's own ``_flatten_``
        closes, which never appear in a batch) are ignored.
        """
        for fill in batch.get("fills") or []:
            client_id = fill.get("client_id")
            if not isinstance(client_id, str):
                continue
            note = self.pending.pop(client_id, None)
            if note is None:
                continue
            symbol = note.symbol
            if fill.get("status") != "filled":
                # Rejected: the order never happened.  Drop the note; the
                # decision code may try again on a later bar if the
                # signal still holds.
                continue
            if note.kind == "sell":
                self.records.pop(symbol, None)
            elif note.kind == "entry":
                if symbol not in self.records:
                    record = PositionRecord(symbol, note.close, note.seq)
                    self.records[symbol] = record
            elif note.kind == "pyramid":
                record = self.records.get(symbol)
                if record is not None:
                    record.rungs_filled += 1
        # Safety net: a record whose position the account no longer shows
        # is dead -- the trade is closed whatever the fills said.  This
        # can only trigger if a fill report were ever missed, but a stale
        # record left standing would block re-entry in the symbol forever.
        held = set(state.positions)
        for symbol in [name for name in self.records if name not in held]:
            del self.records[symbol]

    def repair_missing_record(self, state, symbol, close, seq):
        """Rebuild a record for a position the account shows but memory lost.

        This is a defensive path that should never fire when fills are
        reconciled correctly.  The rebuilt record anchors on the current
        close with its peak equal to it, and marks both pyramid rungs as
        already filled, so the bot manages the orphan conservatively: it
        can still exit on the trailing stop, but it will not pyramid into
        a trade whose entry it cannot prove.
        """
        record = PositionRecord(symbol, close, seq)
        record.rungs_filled = len(PYRAMID_RUNGS)
        self.records[symbol] = record
        return record

    # -- history and peaks -------------------------------------------------

    def note_bar(self, symbol, bar):
        """Fold one bar into the symbol's history and its open peak."""
        self.histories[symbol].add_bar(bar)
        record = self.records.get(symbol)
        if record is not None:
            record.note_close(int(bar["c"]))

    # -- signals ------------------------------------------------------------
    #
    # Each signal is a small pure function of the current bar, the prior
    # history and the open record.  Keeping them separate matters: the
    # breakout, the pyramid and the stop each have their own failure mode,
    # and each can be reasoned about -- and unit-tested -- on its own.

    def breakout_now(self, symbol, close):
        """True when the close prints a new 60-bar high.

        Needs a full lookback of prior bars; during the first 60 bars of
        the window the symbol cannot break out, which is the correct
        behaviour -- a high with no history behind it is not a breakout.
        """
        history = self.histories[symbol]
        if not history.ready():
            return False
        return is_new_high(close, history.prior_highs())

    def trailing_stop_hit(self, symbol, close):
        """True when the close has fallen 1% below the trade's peak close."""
        record = self.records.get(symbol)
        if record is None:
            return False
        return below_trailing_stop(close, record.peak_close, TRAIL_BPS)

    def pyramid_rung_now(self, state, symbol, close):
        """The pyramid rung to fire this bar, or None.

        All three conditions must hold at once: the trade is in profit by
        at least the rung's threshold, the close prints a fresh 60-bar
        high, and a rung is still unfired.  Profit is measured on price
        against the entry close the position record anchors on -- the
        close of the bar that printed the breakout -- not against the
        harness cost: the entry fee and slippage are already paid and
        sunk, and the pyramid is a price-structure decision (a higher
        high while the trade is in the money), so the threshold is a
        clean move from where the trade started.
        """
        record = self.records.get(symbol)
        if record is None:
            return None
        rung = record.next_rung()
        if rung is None:
            return None
        threshold_bps, _target_bps = rung
        holding = state.positions.get(symbol)
        if holding is None or holding.qty <= 0:
            return None
        if close * BPS < record.entry_close * (BPS + threshold_bps):
            return None
        if not self.breakout_now(symbol, close):
            return None
        return rung

    # -- sizing ---------------------------------------------------------------

    def buy_spend_for_target(self, state, symbol, target_bps, cash_left):
        """The spend, in quote units, to lift a position to ``target_bps``.

        The target is a share of equity at decision time.  The spend is
        the gap between that target value and the position's current value
        at the latest close, clamped to the cash still unspent in this
        reply and to the harness weight room, and floored at the minimum
        notional: a spend below the minimum is dropped to zero (no order)
        rather than rounded up, because rounding up would spend cash the
        sizing did not intend.  The bot's own 25% cap is enforced by the
        caller through the target itself, which never exceeds
        MAX_SYMBOL_BPS.
        """
        equity = state.equity
        if equity <= 0:
            return 0
        target_value = target_bps * equity // BPS
        holding = state.positions.get(symbol)
        current_value = 0
        if holding is not None and holding.qty > 0:
            current_value = state.value(symbol, holding.qty)
        spend = target_value - current_value
        spend = clamp_spend(spend, cash_left, state.weight_room(symbol))
        if spend < self.min_notional:
            return 0
        return spend


    # -- per-symbol decision -------------------------------------------------

    def decide_symbol(self, state, symbol, bar, cash_left):
        """Decide the (at most one) order for one symbol on this batch.

        Returns ``(orders, cash_left)``: a list with zero or one order
        dict in the shim's shape, and the cash left after it.  The caller
        walks symbols in hello order and threads ``cash_left`` through, so
        the buys of one reply are funded in a fixed, deterministic order
        and can never overspend the cash held at decision time.

        Decision order inside a symbol matters.  The trailing stop is
        checked first: if it fires, the whole position is sold and no buy
        is considered for the symbol on this bar.  Otherwise, with no open
        position, a fresh breakout buys the entry size; with an open
        position, a qualifying pyramid rung adds to it.  A symbol whose
        position exists in the account but has no record (the defensive
        path) gets its record rebuilt before any of this, so the stop can
        still protect it.
        """
        close = int(bar["c"])
        orders = []
        holding = state.positions.get(symbol)

        if holding is not None and holding.qty > 0 and symbol not in self.records:
            self.repair_missing_record(state, symbol, close, state.seq)

        if self.trailing_stop_hit(symbol, close):
            if holding is not None and holding.qty > 0:
                client_id = "x%d-%s" % (state.seq, symbol)
                orders.append({
                    "side": "sell",
                    "client_id": client_id,
                    "symbol": symbol,
                    "qty": str(holding.qty),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                self.pending[client_id] = PendingOrder(
                    symbol, "sell", close, state.seq, client_id)
            return orders, cash_left

        if holding is None or holding.qty <= 0:
            if self.breakout_now(symbol, close):
                spend = self.buy_spend_for_target(
                    state, symbol, ENTRY_BPS, cash_left)
                if spend > 0:
                    client_id = "e%d-%s" % (state.seq, symbol)
                    orders.append({
                        "side": "buy",
                        "client_id": client_id,
                        "symbol": symbol,
                        "notional_quote_units": str(spend),
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    })
                    self.pending[client_id] = PendingOrder(
                        symbol, "entry", close, state.seq, client_id)
                    cash_left -= spend
            return orders, cash_left

        rung = self.pyramid_rung_now(state, symbol, close)
        if rung is not None:
            _threshold_bps, target_bps = rung
            if target_bps > MAX_SYMBOL_BPS:
                target_bps = MAX_SYMBOL_BPS
            spend = self.buy_spend_for_target(
                state, symbol, target_bps, cash_left)
            if spend > 0:
                record = self.records[symbol]
                client_id = "p%d-%d-%s" % (record.rungs_filled, state.seq, symbol)
                orders.append({
                    "side": "buy",
                    "client_id": client_id,
                    "symbol": symbol,
                    "notional_quote_units": str(spend),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                self.pending[client_id] = PendingOrder(
                    symbol, "pyramid", close, state.seq, client_id)
                cash_left -= spend
        return orders, cash_left

    # -- batch entry point ----------------------------------------------------

    def on_batch(self, state, batch):
        """Answer one batch: reconcile fills, update history, decide orders.

        This is the callback the shim invokes for every batch the harness
        sends, after it has folded the batch's bars and account into
        ``state``.  The returned list becomes the reply's orders, in
        hello symbol order, sells before buys within a symbol (the
        decision code emits at most one order per symbol, and a sell
        always replaces a buy for that symbol on the same bar).  During
        warm-up batches the history is still accumulated -- those bars
        are real price history the breakout needs -- but no order is
        ever sent, because the harness would reject it as warmup anyway.
        A batch with no bar for a symbol leaves that symbol alone: its
        history is not extended, its peak is not moved, and no order for
        it is decided.
        """
        self.reconcile_fills(state, batch)

        bars_by_symbol = {}
        for bar in batch.get("bars") or []:
            name = bar.get("symbol")
            if name in self.histories:
                bars_by_symbol[name] = bar

        # History first, signals second: the breakout test must see only
        # prior bars, so the current bar's high is appended after the
        # decision for its symbol, not before.  The peak, by contrast,
        # must include the current close, so it is folded in before the
        # stop is tested.  Both updates happen here, in two passes, to
        # keep that ordering explicit instead of accidental.
        for name in self.symbols:
            bar = bars_by_symbol.get(name)
            if bar is None:
                continue
            record = self.records.get(name)
            if record is not None:
                record.note_close(int(bar["c"]))

        if state.warming_up:
            for name in self.symbols:
                bar = bars_by_symbol.get(name)
                if bar is not None:
                    self.histories[name].add_bar(bar)
            return []

        orders = []
        cash_left = state.cash
        for name in self.symbols:
            bar = bars_by_symbol.get(name)
            if bar is None:
                continue
            symbol_orders, cash_left = self.decide_symbol(
                state, name, bar, cash_left)
            orders.extend(symbol_orders)
            # The current bar's high joins the history only now, after
            # its own breakout test has run against prior bars alone.
            self.histories[name].add_bar(bar)

        if len(orders) > MAX_ORDERS_PER_REPLY:
            orders = orders[:MAX_ORDERS_PER_REPLY]
        return orders


# ---------------------------------------------------------------------------
# Protocol wiring.
#
# The shim owns the wire: it reads hello, then one batch after another,
# and writes exactly one reply per batch echoing its seq.  These callbacks
# only plug the strategy into it.  ``on_hello`` builds the strategy from
# the universe the hello message names; ``on_batch`` delegates to it;
# ``on_done`` does nothing but exist, because the harness flattens any
# open position itself after done and there is nothing left to decide.
# The module keeps the strategy in one global so the callbacks, which the
# shim calls without a context object, can reach it.
# ---------------------------------------------------------------------------

_STRATEGY = None


def on_hello(state):
    """Build the strategy from the hello message's universe and caps."""
    global _STRATEGY
    _STRATEGY = AtlasBreakout(state)


def on_batch(state, batch):
    """Answer one batch with the orders the strategy decides on its bars."""
    if _STRATEGY is None:
        # A batch before hello cannot happen under the protocol; if it
        # ever did, answering with no orders is the only safe reply.
        return []
    return _STRATEGY.on_batch(state, batch)


def on_done(state, done):
    """The window is over; the harness flattens positions itself."""
    return None


def main():
    """Run the bot: speak bars-replay/v1 on stdin/stdout until done."""
    makefun_bars.run(on_batch, on_hello=on_hello, on_done=on_done)


if __name__ == "__main__":
    main()
