"""
DEUS GOLD MARKET SCANNER V11
FINAL STABLE BUILD

XAU/USD
Timeframes: 15M / 1H / 4H / 1D

Architecture:
Analyze -> Bias -> Setup -> Location -> Momentum ->
Confirmation -> Trade Levels -> R:R -> Decision

IMPORTANT:
BIAS is not a trade.
A countertrend setup can exist while the primary bias remains bearish/bullish.
No score alone can create a trade.
"""

import os
import traceback
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv


# ============================================================
# CONFIG
# ============================================================

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")
SYMBOL = "XAU/USD"
BASE_URL = "https://api.twelvedata.com/time_series"

TIMEFRAMES = {
    "15M": "15min",
    "1H": "1h",
    "4H": "4h",
    "1D": "1day",
}

MIN_RR = 1.80

# Anything smaller than this is treated as basically flat.
MOMENTUM_FLAT_PCT = 0.03

SUPPORT_ZONE_ATR = 1.25
RESISTANCE_ZONE_ATR = 1.25

# Minimum room to the opposing HTF level.
MIN_TARGET_ROOM_ATR = 1.00

EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14

LOOKBACK = 120


# ============================================================
# BASIC INDICATORS
# ============================================================

def calculate_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(50)


def calculate_atr(df, period=14):
    previous_close = df["close"].shift(1)

    tr1 = df["high"] - df["low"]

    tr2 = (
        df["high"] - previous_close
    ).abs()

    tr3 = (
        df["low"] - previous_close
    ).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()


# ============================================================
# MARKET DATA
# ============================================================

def get_market_data(interval, outputsize=LOOKBACK):

    if not API_KEY:
        raise ValueError(
            "TWELVE_DATA_API_KEY is missing from .env"
        )

    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
        "format": "JSON",
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if "values" not in data:

        message = data.get(
            "message",
            "No market data returned"
        )

        raise RuntimeError(
            f"Twelve Data error: {message}"
        )

    df = pd.DataFrame(data["values"])

    required_columns = [
        "open",
        "high",
        "low",
        "close"
    ]

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if "datetime" in df.columns:

        df["datetime"] = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        df = df.sort_values("datetime")

    df = df.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if len(df) < 60:

        raise RuntimeError(
            f"Not enough candles for {interval}: {len(df)}"
        )

    return df


# ============================================================
# SWING DETECTION
# ============================================================

def find_swings(df, window=3):

    highs = []
    lows = []

    high_values = df["high"].values
    low_values = df["low"].values

    for i in range(
        window,
        len(df) - window
    ):

        current_high = high_values[i]
        current_low = low_values[i]

        surrounding_highs = high_values[
            i - window:i + window + 1
        ]

        surrounding_lows = low_values[
            i - window:i + window + 1
        ]

        if current_high == max(
            surrounding_highs
        ):
            highs.append(
                (i, current_high)
            )

        if current_low == min(
            surrounding_lows
        ):
            lows.append(
                (i, current_low)
            )

    return highs, lows


# ============================================================
# MARKET STRUCTURE
# ============================================================

def calculate_structure(df):

    highs, lows = find_swings(df)

    if len(highs) < 2 or len(lows) < 2:

        return {
            "structure": "MIXED",
            "higher_high": False,
            "higher_low": False,
            "lower_high": False,
            "lower_low": False,
            "last_swing_high": None,
            "last_swing_low": None,
        }

    previous_high = highs[-2][1]
    latest_high = highs[-1][1]

    previous_low = lows[-2][1]
    latest_low = lows[-1][1]

    higher_high = latest_high > previous_high
    higher_low = latest_low > previous_low

    lower_high = latest_high < previous_high
    lower_low = latest_low < previous_low

    if higher_high and higher_low:

        structure = "BULLISH"

    elif lower_high and lower_low:

        structure = "BEARISH"

    else:

        structure = "MIXED"

    return {
        "structure": structure,
        "higher_high": higher_high,
        "higher_low": higher_low,
        "lower_high": lower_high,
        "lower_low": lower_low,
        "last_swing_high": latest_high,
        "last_swing_low": latest_low,
    }


def detect_structure_break(df, direction):

    structure = calculate_structure(df)

    price = float(
        df["close"].iloc[-1]
    )

    swing_high = structure.get(
        "last_swing_high"
    )

    swing_low = structure.get(
        "last_swing_low"
    )

    if direction == "BUY":

        return bool(
            swing_high is not None
            and price > swing_high
        )

    if direction == "SELL":

        return bool(
            swing_low is not None
            and price < swing_low
        )

    return False


# ============================================================
# SUPPORT / RESISTANCE
# ============================================================

def calculate_levels(df):

    highs, lows = find_swings(df)

    price = float(
        df["close"].iloc[-1]
    )

    supports = [
        value
        for _, value in lows
        if value < price
    ]

    resistances = [
        value
        for _, value in highs
        if value > price
    ]

    if supports:

        support = max(supports)

    else:

        support = float(
            df["low"].tail(30).min()
        )

    if resistances:

        resistance = min(resistances)

    else:

        resistance = float(
            df["high"].tail(30).max()
        )

    return (
        float(support),
        float(resistance)
    )


# ============================================================
# TIMEFRAME ANALYSIS
# ============================================================

def analyze_timeframe(df, name):

    close = df["close"]

    ema20 = calculate_ema(
        close,
        EMA_FAST
    )

    ema50 = calculate_ema(
        close,
        EMA_SLOW
    )

    rsi = calculate_rsi(
        close,
        RSI_PERIOD
    )

    atr = calculate_atr(
        df,
        ATR_PERIOD
    )

    price = float(
        close.iloc[-1]
    )

    ema20_value = float(
        ema20.iloc[-1]
    )

    ema50_value = float(
        ema50.iloc[-1]
    )

    rsi_value = float(
        rsi.iloc[-1]
    )

    atr_value = max(
        float(atr.iloc[-1]),
        0.000001
    )

    # --------------------------------------------------------
    # TREND
    # --------------------------------------------------------

    if ema20_value > ema50_value * 1.0001:

        trend = "BULLISH"

    elif ema20_value < ema50_value * 0.9999:

        trend = "BEARISH"

    else:

        trend = "NEUTRAL"

    # --------------------------------------------------------
    # STRUCTURE
    # --------------------------------------------------------

    structure_info = calculate_structure(df)

    structure = structure_info[
        "structure"
    ]

    # --------------------------------------------------------
    # SUPPORT / RESISTANCE
    # --------------------------------------------------------

    support, resistance = calculate_levels(df)

    range_size = max(
        resistance - support,
        0.000001
    )

    range_position = (
        price - support
    ) / range_size

    if range_position <= 0.33:

        range_zone = "LOWER RANGE"

    elif range_position >= 0.67:

        range_zone = "UPPER RANGE"

    else:

        range_zone = "MIDDLE RANGE"

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    momentum_pct = 0.0

    if len(close) >= 6:

        old_price = float(
            close.iloc[-6]
        )

        if old_price != 0:

            momentum_pct = (
                (price - old_price)
                / old_price
            ) * 100

    if momentum_pct > MOMENTUM_FLAT_PCT:

        momentum_state = "IMPROVING BULLISH"

    elif momentum_pct < -MOMENTUM_FLAT_PCT:

        momentum_state = "IMPROVING BEARISH"

    else:

        momentum_state = "FLAT"

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    if rsi_value >= 55:

        rsi_state = "BULLISH"

    elif rsi_value <= 45:

        rsi_state = "BEARISH"

    else:

        rsi_state = "NEUTRAL"

    # --------------------------------------------------------
    # CANDLE
    # --------------------------------------------------------

    candle_open = float(
        df["open"].iloc[-1]
    )

    candle_high = float(
        df["high"].iloc[-1]
    )

    candle_low = float(
        df["low"].iloc[-1]
    )

    if price > candle_open:

        candle_direction = "BULLISH"

    elif price < candle_open:

        candle_direction = "BEARISH"

    else:

        candle_direction = "DOJI"

    candle_range = max(
        candle_high - candle_low,
        0.000001
    )

    body = abs(
        price - candle_open
    )

    body_ratio = (
        body / candle_range
    )

    if body_ratio < 0.25:

        candle_strength = "WEAK"

    elif body_ratio > 0.60:

        candle_strength = "STRONG"

    else:

        candle_strength = "NORMAL"

    # --------------------------------------------------------
    # STRUCTURE BREAK
    # --------------------------------------------------------

    bullish_break = detect_structure_break(
        df,
        "BUY"
    )

    bearish_break = detect_structure_break(
        df,
        "SELL"
    )

    if bullish_break:

        structure_break = "BULLISH"

    elif bearish_break:

        structure_break = "BEARISH"

    else:

        structure_break = "NONE"

    return {

        "name": name,

        "price": price,

        "trend": trend,

        "structure": structure,

        "ema20": ema20_value,

        "ema50": ema50_value,

        "rsi": rsi_value,

        "rsi_state": rsi_state,

        "atr": atr_value,

        "support": support,

        "resistance": resistance,

        "range_zone": range_zone,

        "range_position": range_position,

        "momentum_pct": momentum_pct,

        "momentum_state": momentum_state,

        "structure_break": structure_break,

        "bullish_break": bullish_break,

        "bearish_break": bearish_break,

        "candle_direction": candle_direction,

        "candle_strength": candle_strength,
    }


# ============================================================
# HIGHER TIMEFRAME DIRECTION
# ============================================================

def determine_higher_tf_direction(timeframes):

    daily = timeframes["1D"]
    four_h = timeframes["4H"]

    daily_trend = daily["trend"]
    four_h_trend = four_h["trend"]

    # 4H is the stronger execution-level HTF.
    #
    # Example:
    # Daily = NEUTRAL
    # 4H = BEARISH
    #
    # Result:
    # BEARISH
    #
    # This prevents a neutral Daily chart from cancelling
    # a clear 4H trend.

    if (
        four_h_trend == "BEARISH"
        and daily_trend != "BULLISH"
    ):

        return "BEARISH"

    if (
        four_h_trend == "BULLISH"
        and daily_trend != "BEARISH"
    ):

        return "BULLISH"

    if (
        daily_trend == "BEARISH"
        and four_h_trend == "BEARISH"
    ):

        return "BEARISH"

    if (
        daily_trend == "BULLISH"
        and four_h_trend == "BULLISH"
    ):

        return "BULLISH"

    return "NEUTRAL"


# ============================================================
# PRIMARY BIAS
# ============================================================

def determine_bias(timeframes):

    daily = timeframes["1D"]
    four_h = timeframes["4H"]
    one_h = timeframes["1H"]

    higher_tf = determine_higher_tf_direction(
        timeframes
    )

    bullish_score = 0
    bearish_score = 0

    # --------------------------------------------------------
    # DAILY
    # --------------------------------------------------------

    if daily["trend"] == "BULLISH":

        bullish_score += 3

    elif daily["trend"] == "BEARISH":

        bearish_score += 3

    if daily["structure"] == "BULLISH":

        bullish_score += 2

    elif daily["structure"] == "BEARISH":

        bearish_score += 2

    # --------------------------------------------------------
    # 4H
    # --------------------------------------------------------

    if four_h["trend"] == "BULLISH":

        bullish_score += 4

    elif four_h["trend"] == "BEARISH":

        bearish_score += 4

    if four_h["structure"] == "BULLISH":

        bullish_score += 2

    elif four_h["structure"] == "BEARISH":

        bearish_score += 2

    # --------------------------------------------------------
    # 1H
    # --------------------------------------------------------

    if one_h["trend"] == "BULLISH":

        bullish_score += 1

    elif one_h["trend"] == "BEARISH":

        bearish_score += 1

    # --------------------------------------------------------
    # PRIMARY BIAS
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # Scores are descriptive.
    # They do NOT override the HTF direction.
    #
    # A market can therefore be:
    #
    # PRIMARY BIAS: BEARISH
    # SETUP DIRECTION: BUY
    #
    # That means a bullish reversal attempt inside a bearish
    # environment.

    if higher_tf == "BULLISH":

        primary_bias = "BULLISH"

    elif higher_tf == "BEARISH":

        primary_bias = "BEARISH"

    else:

        if bullish_score >= bearish_score + 3:

            primary_bias = "BULLISH"

        elif bearish_score >= bullish_score + 3:

            primary_bias = "BEARISH"

        else:

            primary_bias = "NEUTRAL"

    return {

        "bias": primary_bias,

        "higher_tf_direction": higher_tf,

        "bullish_score": bullish_score,

        "bearish_score": bearish_score,
    }


# ============================================================
# MARKET REGIME
# ============================================================

def determine_market_regime(timeframes):

    four_h = timeframes["4H"]
    one_h = timeframes["1H"]

    if four_h["trend"] == "BEARISH":

        if (
            four_h["structure"] == "BULLISH"
            or one_h["structure"] == "BULLISH"
        ):

            return "BEARISH TREND / PULLBACK"

        return "BEARISH TREND"

    if four_h["trend"] == "BULLISH":

        if (
            four_h["structure"] == "BEARISH"
            or one_h["structure"] == "BEARISH"
        ):

            return "BULLISH TREND / PULLBACK"

        return "BULLISH TREND"

    return "RANGE / TRANSITION"


# ============================================================
# MARKET STATE
# ============================================================

def determine_market_state(timeframes):

    four_h = timeframes["4H"]
    one_h = timeframes["1H"]

    if four_h["trend"] == "BEARISH":

        if (
            four_h["structure"] == "BULLISH"
            or one_h["structure"] == "BULLISH"
        ):

            return "BEARISH PULLBACK"

        return "BEARISH TREND"

    if four_h["trend"] == "BULLISH":

        if (
            four_h["structure"] == "BEARISH"
            or one_h["structure"] == "BEARISH"
        ):

            return "BULLISH PULLBACK"

        return "BULLISH TREND"

    return "UNCLEAR"


# ============================================================
# SETUP DIRECTION
# ============================================================

def determine_setup_direction(
    timeframes,
    primary_bias
):

    four_h = timeframes["4H"]
    one_h = timeframes["1H"]
    fifteen = timeframes["15M"]

    bullish_evidence = 0
    bearish_evidence = 0

    # --------------------------------------------------------
    # BULLISH STRUCTURE
    # --------------------------------------------------------

    if four_h["structure"] == "BULLISH":

        bullish_evidence += 2

    if one_h["structure"] == "BULLISH":

        bullish_evidence += 2

    if fifteen["structure"] == "BULLISH":

        bullish_evidence += 1

    if four_h["bullish_break"]:

        bullish_evidence += 2

    # --------------------------------------------------------
    # BEARISH STRUCTURE
    # --------------------------------------------------------

    if four_h["structure"] == "BEARISH":

        bearish_evidence += 2

    if one_h["structure"] == "BEARISH":

        bearish_evidence += 2

    if fifteen["structure"] == "BEARISH":

        bearish_evidence += 1

    if four_h["bearish_break"]:

        bearish_evidence += 2

    # --------------------------------------------------------
    # SETUP DIRECTION
    # --------------------------------------------------------

    if bullish_evidence >= bearish_evidence + 2:

        direction = "BUY"

    elif bearish_evidence >= bullish_evidence + 2:

        direction = "SELL"

    else:

        if primary_bias == "BULLISH":

            direction = "BUY"

        elif primary_bias == "BEARISH":

            direction = "SELL"

        else:

            direction = "WAIT"

    # --------------------------------------------------------
    # BIAS TYPE
    # --------------------------------------------------------

    if (
        primary_bias == "BEARISH"
        and direction == "BUY"
    ):

        bias_type = "COUNTERTREND REVERSAL ATTEMPT"

    elif (
        primary_bias == "BULLISH"
        and direction == "SELL"
    ):

        bias_type = "COUNTERTREND REVERSAL ATTEMPT"

    elif direction == primary_bias:

        bias_type = "WITH-TREND SETUP"

    else:

        bias_type = "UNCONFIRMED"

    return {

        "direction": direction,

        "bias_type": bias_type,

        "bullish_evidence": bullish_evidence,

        "bearish_evidence": bearish_evidence,
    }


# ============================================================
# LOCATION ENGINE
# ============================================================

def evaluate_location(timeframes, direction):
    """V11 location engine.

    V10 only accepted a narrow support/resistance entry. V11 also accepts
    a confirmed breakout/retest path, while still requiring target room.
    """
    four_h = timeframes["4H"]
    one_h = timeframes["1H"]
    fifteen = timeframes["15M"]

    price = four_h["price"]
    support = four_h["support"]
    resistance = four_h["resistance"]
    atr = max(four_h["atr"], 0.000001)

    support_distance = abs(price - support) / atr
    resistance_distance = abs(resistance - price) / atr
    reasons = []

    if direction not in ("BUY", "SELL"):
        return {
            "valid": False,
            "zone": "UNKNOWN",
            "support_distance_atr": support_distance,
            "resistance_distance_atr": resistance_distance,
            "mode": "NONE",
            "reasons": ["No valid setup direction."],
        }

    if direction == "BUY":
        near_support = support_distance <= SUPPORT_ZONE_ATR
        breakout = bool(
            four_h["bullish_break"] or
            one_h["bullish_break"] or
            fifteen["bullish_break"]
        )
        target_room = resistance_distance >= MIN_TARGET_ROOM_ATR
        not_at_resistance = resistance_distance >= 0.50

        if near_support and target_room and not_at_resistance:
            valid = True
            mode = "SUPPORT"
            reasons.append("Price is near 4H support with sufficient target room.")
        elif breakout and target_room and not_at_resistance:
            valid = True
            mode = "BREAKOUT / RETEST"
            reasons.append("Bullish structure break provides a breakout/retest location.")
        else:
            valid = False
            mode = "NONE"
            if not target_room:
                reasons.append(
                    f"4H resistance is only {resistance_distance:.2f} ATR away; "
                    f"minimum target room is {MIN_TARGET_ROOM_ATR:.2f} ATR."
                )
            if not near_support and not breakout:
                reasons.append(
                    f"Price is {support_distance:.2f} ATR from support and no valid "
                    "bullish breakout location is detected."
                )
            if not_at_resistance is False:
                reasons.append("Immediate 4H resistance is too close.")

        zone = four_h["range_zone"]

    else:
        near_resistance = resistance_distance <= RESISTANCE_ZONE_ATR
        breakout = bool(
            four_h["bearish_break"] or
            one_h["bearish_break"] or
            fifteen["bearish_break"]
        )
        target_room = support_distance >= MIN_TARGET_ROOM_ATR
        not_at_support = support_distance >= 0.50

        if near_resistance and target_room and not_at_support:
            valid = True
            mode = "RESISTANCE"
            reasons.append("Price is near 4H resistance with sufficient target room.")
        elif breakout and target_room and not_at_support:
            valid = True
            mode = "BREAKOUT / RETEST"
            reasons.append("Bearish structure break provides a breakout/retest location.")
        else:
            valid = False
            mode = "NONE"
            if not target_room:
                reasons.append(
                    f"4H support is only {support_distance:.2f} ATR away; "
                    f"minimum target room is {MIN_TARGET_ROOM_ATR:.2f} ATR."
                )
            if not near_resistance and not breakout:
                reasons.append(
                    f"Price is {resistance_distance:.2f} ATR from resistance and no valid "
                    "bearish breakout location is detected."
                )
            if not_at_support is False:
                reasons.append("Immediate 4H support is too close.")

        zone = four_h["range_zone"]

    return {
        "valid": valid,
        "zone": zone,
        "mode": mode,
        "support_distance_atr": support_distance,
        "resistance_distance_atr": resistance_distance,
        "reasons": reasons,
    }


# ============================================================
# MOMENTUM ENGINE
# ============================================================

def evaluate_momentum(timeframes, direction):
    """V11 momentum engine: confirms direction without demanding every TF move."""
    one_h = timeframes["1H"]
    fifteen = timeframes["15M"]
    four_h = timeframes["4H"]
    reasons = []

    h1 = one_h["momentum_pct"]
    m15 = fifteen["momentum_pct"]
    h1_rsi = one_h["rsi"]

    if direction == "BUY":
        h1_positive = h1 > MOMENTUM_FLAT_PCT
        m15_positive = m15 > MOMENTUM_FLAT_PCT
        rsi_ok = h1_rsi >= 48
        structure_ok = (
            one_h["trend"] == "BULLISH" or
            one_h["structure"] == "BULLISH" or
            fifteen["bullish_break"]
        )
        improving = h1_positive or m15_positive
        valid = (h1_positive or m15_positive) and rsi_ok and structure_ok

        if h1_positive or m15_positive:
            reasons.append("At least one execution timeframe has positive momentum.")
        else:
            reasons.append(f"Momentum is flat/negative (1H {h1:.3f}%, 15M {m15:.3f}%).")
        if rsi_ok:
            reasons.append(f"1H RSI {h1_rsi:.2f} is not strongly bearish.")
        else:
            reasons.append(f"1H RSI {h1_rsi:.2f} is too weak for BUY momentum.")
        if structure_ok:
            reasons.append("1H/15M structure supports bullish momentum.")
        else:
            reasons.append("No supporting bullish 1H/15M structure signal.")

    elif direction == "SELL":
        h1_negative = h1 < -MOMENTUM_FLAT_PCT
        m15_negative = m15 < -MOMENTUM_FLAT_PCT
        rsi_ok = h1_rsi <= 52
        structure_ok = (
            one_h["trend"] == "BEARISH" or
            one_h["structure"] == "BEARISH" or
            fifteen["bearish_break"]
        )
        improving = h1_negative or m15_negative
        valid = (h1_negative or m15_negative) and rsi_ok and structure_ok

        if h1_negative or m15_negative:
            reasons.append("At least one execution timeframe has negative momentum.")
        else:
            reasons.append(f"Momentum is flat/positive (1H {h1:.3f}%, 15M {m15:.3f}%).")
        if rsi_ok:
            reasons.append(f"1H RSI {h1_rsi:.2f} is not strongly bullish.")
        else:
            reasons.append(f"1H RSI {h1_rsi:.2f} is too strong for SELL momentum.")
        if structure_ok:
            reasons.append("1H/15M structure supports bearish momentum.")
        else:
            reasons.append("No supporting bearish 1H/15M structure signal.")
    else:
        valid = False
        improving = False
        reasons.append("No valid setup direction.")

    return {"valid": valid, "improving": improving, "reasons": reasons}


# ============================================================
# CONFIRMATION ENGINE
# ============================================================

def evaluate_confirmation(timeframes, direction, higher_tf_direction):
    """V11 confirmation engine.

    Uses a core confirmation count rather than requiring every individual
    condition. Countertrend trades remain stricter than with-trend trades.
    """
    four_h = timeframes["4H"]
    one_h = timeframes["1H"]
    fifteen = timeframes["15M"]
    reasons = []

    if direction not in ("BUY", "SELL"):
        return {"valid": False, "score": 0, "required_score": 3,
                "higher_ok": False, "reasons": ["No valid setup direction."]}

    if direction == "BUY":
        higher_ok = higher_tf_direction == "BULLISH"
        htf_ok = four_h["trend"] == "BULLISH" or four_h["structure"] == "BULLISH"
        h1_ok = (
            one_h["trend"] == "BULLISH" or
            one_h["structure"] == "BULLISH" or
            one_h["rsi"] >= 55
        )
        trigger_ok = fifteen["bullish_break"] or one_h["bullish_break"]
        countertrend = not higher_ok
    else:
        higher_ok = higher_tf_direction == "BEARISH"
        htf_ok = four_h["trend"] == "BEARISH" or four_h["structure"] == "BEARISH"
        h1_ok = (
            one_h["trend"] == "BEARISH" or
            one_h["structure"] == "BEARISH" or
            one_h["rsi"] <= 45
        )
        trigger_ok = fifteen["bearish_break"] or one_h["bearish_break"]
        countertrend = not higher_ok

    score = sum([htf_ok, h1_ok, trigger_ok])
    required_score = 3 if countertrend else 2
    valid = score >= required_score

    reasons.append(f"Confirmation score: {score}/3; required: {required_score}/3.")
    reasons.append("Higher-timeframe context supports the setup." if higher_ok
                   else "Higher-timeframe context is opposite; this is countertrend.")
    reasons.append("4H directional context confirmed." if htf_ok
                   else "4H directional context is not confirmed.")
    reasons.append("1H confirmation condition passed." if h1_ok
                   else "1H confirmation condition is missing.")
    reasons.append("Break trigger detected on 1H/15M." if trigger_ok
                   else "No fresh 1H/15M structure-break trigger yet.")

    return {
        "valid": valid,
        "score": score,
        "required_score": required_score,
        "higher_ok": higher_ok,
        "reasons": reasons,
    }


# ============================================================
# TRADE LEVELS
# ============================================================

def calculate_trade_levels(
    timeframes,
    direction
):

    fifteen = timeframes["15M"]

    four_h = timeframes["4H"]

    entry = float(
        fifteen["price"]
    )

    atr4 = max(
        four_h["atr"],
        0.000001
    )

    # --------------------------------------------------------
    # BUY
    # --------------------------------------------------------

    if direction == "BUY":

        structural_support = min(
            fifteen["support"],
            four_h["support"]
        )

        stop = (
            structural_support
            - (0.10 * atr4)
        )

        target = four_h["resistance"]

        risk = entry - stop

        reward = target - entry

    # --------------------------------------------------------
    # SELL
    # --------------------------------------------------------

    elif direction == "SELL":

        structural_resistance = max(
            fifteen["resistance"],
            four_h["resistance"]
        )

        stop = (
            structural_resistance
            + (0.10 * atr4)
        )

        target = four_h["support"]

        risk = stop - entry

        reward = entry - target

    else:

        return {

            "entry": entry,

            "stop_loss": None,

            "take_profit": None,

            "risk_reward": 0.0,

            "valid": False,

            "reason":
                "No trade direction.",
        }

    if risk <= 0 or reward <= 0:

        rr = 0.0

    else:

        rr = reward / risk

    valid = (
        rr >= MIN_RR
    )

    if valid:

        reason = (
            f"R:R {rr:.2f} meets "
            f"minimum {MIN_RR:.2f}."
        )

    else:

        reason = (
            f"R:R {rr:.2f} is below "
            f"minimum {MIN_RR:.2f}."
        )

    return {

        "entry": entry,

        "stop_loss": float(stop),

        "take_profit": float(target),

        "risk_reward": float(rr),

        "valid": valid,

        "reason": reason,
    }


# ============================================================
# SETUP TYPE
# ============================================================

def determine_setup_type(
    primary_bias,
    setup_direction,
    regime
):

    if setup_direction == "WAIT":

        return "NO CLEAR SETUP"

    if (
        primary_bias == "BEARISH"
        and setup_direction == "BUY"
    ):

        if "PULLBACK" in regime:

            return (
                "BULLISH REVERSAL / "
                "PULLBACK ATTEMPT"
            )

        return (
            "POTENTIAL BULLISH REVERSAL"
        )

    if (
        primary_bias == "BULLISH"
        and setup_direction == "SELL"
    ):

        if "PULLBACK" in regime:

            return (
                "BEARISH REVERSAL / "
                "PULLBACK ATTEMPT"
            )

        return (
            "POTENTIAL BEARISH REVERSAL"
        )

    if setup_direction == primary_bias:

        return (
            f"{setup_direction} "
            "WITH-TREND SETUP"
        )

    return (
        f"POTENTIAL "
        f"{setup_direction} SETUP"
    )


# ============================================================
# SETUP STRENGTH
# ============================================================

def determine_setup_strength(location, momentum, confirmation, levels):
    gates = [
        bool(location.get("valid", False)),
        bool(momentum.get("valid", False)),
        bool(confirmation.get("valid", False)),
        bool(levels.get("valid", False)),
    ]
    passed = sum(gates)
    if passed == 4:
        return "STRONG"
    if passed == 3:
        return "MODERATE"
    if passed == 2:
        return "DEVELOPING"
    return "WEAK"


# ============================================================
# DECISION ENGINE
# ============================================================

def decision_engine(primary_bias, setup_direction, location, momentum, confirmation, levels):
    """V11 decision engine with TRADE/WATCH/NO TRADE states."""
    if setup_direction not in ("BUY", "SELL"):
        return {
            "signal": "NO TRADE", "status": "WAIT",
            "reason": "No actionable setup direction.",
            "rejections": ["No actionable setup direction."]
        }

    checks = {
        "location": bool(location.get("valid", False)),
        "momentum": bool(momentum.get("valid", False)),
        "confirmation": bool(confirmation.get("valid", False)),
        "risk_reward": bool(levels.get("valid", False)),
    }
    missing = [name for name, ok in checks.items() if not ok]
    rejections = []
    for name in missing:
        if name == "risk_reward":
            rejections.append(levels.get("reason", "R:R requirement not met."))
        elif name == "location":
            rejections.extend(location.get("reasons", []))
        elif name == "momentum":
            rejections.extend(momentum.get("reasons", []))
        elif name == "confirmation":
            rejections.extend(confirmation.get("reasons", []))

    passed = sum(checks.values())

    if passed == 4:
        return {
            "signal": setup_direction,
            "status": "TRADE",
            "reason": "All V11 trade gates passed.",
            "rejections": []
        }

    # WATCH means the setup is real enough to monitor, but not enough to enter.
    # We only use it when exactly one gate is missing and the remaining gates pass.
    if passed == 3:
        return {
            "signal": "NO TRADE",
            "status": "WATCH",
            "reason": f"{setup_direction} setup is developing; one gate is still missing.",
            "rejections": rejections
        }

    return {
        "signal": "NO TRADE",
        "status": "WAIT",
        "reason": "Multiple required gates are incomplete.",
        "rejections": rejections
    }


# ============================================================
# REASONING
# ============================================================

def build_reasons(
    primary_bias,
    setup_direction,
    bias_type,
    regime,
    location,
    momentum,
    confirmation,
    levels,
    decision
):

    reasons = []

    reasons.append(
        f"Primary bias is {primary_bias}."
    )

    reasons.append(
        f"Market regime is {regime}."
    )

    if (
        bias_type
        == "COUNTERTREND REVERSAL ATTEMPT"
    ):

        reasons.append(
            f"{setup_direction} is a "
            "countertrend reversal attempt, "
            "so confirmation must be strict."
        )

    for reason in location.get(
        "reasons",
        []
    ):

        reasons.append(reason)

    for reason in momentum.get(
        "reasons",
        []
    ):

        reasons.append(reason)

    for reason in confirmation.get(
        "reasons",
        []
    ):

        reasons.append(reason)

    reasons.append(
        f"Potential R:R is "
        f"{levels.get('risk_reward', 0.0):.2f}; "
        f"minimum required is {MIN_RR:.2f}."
    )

    if decision.get("status") == "WATCH":
        reasons.append("Setup is on WATCH: one required gate remains incomplete; no entry is authorized yet.")
    elif decision.get("signal", "NO TRADE") == "NO TRADE":
        reasons.append("Scanner refuses to force a trade because required gates are incomplete.")

    return reasons


# ============================================================
# DISPLAY HELPERS
# ============================================================

def print_section(title):

    print(
        "\n"
        + "=" * 70
    )

    print(title)

    print(
        "=" * 70
    )


def print_timeframe(
    name,
    data
):

    print(
        f"\n{name}"
    )

    print(
        "-" * 70
    )

    print(
        f"PRICE: "
        f"{data['price']:.2f}"
    )

    print(
        f"TREND: "
        f"{data['trend']}"
    )

    print(
        f"STRUCTURE: "
        f"{data['structure']}"
    )

    print(
        f"EMA20: "
        f"{data['ema20']:.2f}"
    )

    print(
        f"EMA50: "
        f"{data['ema50']:.2f}"
    )

    print(
        f"RSI: "
        f"{data['rsi']:.2f} "
        f"({data['rsi_state']})"
    )

    print(
        f"SUPPORT: "
        f"{data['support']:.2f}"
    )

    print(
        f"RESISTANCE: "
        f"{data['resistance']:.2f}"
    )

    print(
        f"RANGE: "
        f"{data['range_zone']}"
    )

    print(
        f"MOMENTUM: "
        f"{data['momentum_pct']:.3f}%"
    )

    print(
        f"MOMENTUM STATE: "
        f"{data['momentum_state']}"
    )

    print(
        f"STRUCTURE BREAK: "
        f"{data['structure_break']}"
    )

    print(
        f"CANDLE: "
        f"{data['candle_direction']} / "
        f"{data['candle_strength']}"
    )


# ============================================================
# MAIN SCANNER
# ============================================================

def scan_gold():

    timeframes = {}

    # --------------------------------------------------------
    # LOAD ALL TIMEFRAMES
    # --------------------------------------------------------

    for name, interval in TIMEFRAMES.items():

        df = get_market_data(
            interval
        )

        timeframes[name] = (
            analyze_timeframe(
                df,
                name
            )
        )

    # --------------------------------------------------------
    # PRIMARY BIAS
    # --------------------------------------------------------

    bias_info = determine_bias(
        timeframes
    )

    primary_bias = bias_info[
        "bias"
    ]

    higher_tf_direction = (
        bias_info[
            "higher_tf_direction"
        ]
    )

    # --------------------------------------------------------
    # REGIME
    # --------------------------------------------------------

    regime = determine_market_regime(
        timeframes
    )

    state = determine_market_state(
        timeframes
    )

    # --------------------------------------------------------
    # SETUP
    # --------------------------------------------------------

    setup_info = (
        determine_setup_direction(
            timeframes,
            primary_bias
        )
    )

    setup_direction = setup_info[
        "direction"
    ]

    bias_type = setup_info[
        "bias_type"
    ]

    setup_type = determine_setup_type(
        primary_bias,
        setup_direction,
        regime
    )

    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    location = evaluate_location(
        timeframes,
        setup_direction
    )

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    momentum = evaluate_momentum(
        timeframes,
        setup_direction
    )

    # --------------------------------------------------------
    # CONFIRMATION
    # --------------------------------------------------------

    confirmation = (
        evaluate_confirmation(
            timeframes,
            setup_direction,
            higher_tf_direction
        )
    )

    # --------------------------------------------------------
    # TRADE LEVELS
    # --------------------------------------------------------

    levels = calculate_trade_levels(
        timeframes,
        setup_direction
    )

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    decision = decision_engine(

        primary_bias,

        setup_direction,

        location,

        momentum,

        confirmation,

        levels
    )

    # --------------------------------------------------------
    # SIGNAL SAFETY
    # --------------------------------------------------------

    signal = decision.get(
        "signal",
        "NO TRADE"
    )

    if signal not in (
        "BUY",
        "SELL",
        "NO TRADE"
    ):

        signal = "NO TRADE"

    # --------------------------------------------------------
    # STRENGTH
    # --------------------------------------------------------

    setup_strength = (
        determine_setup_strength(

            location,

            momentum,

            confirmation,

            levels
        )
    )

    # --------------------------------------------------------
    # REASONING
    # --------------------------------------------------------

    reasons = build_reasons(

        primary_bias,

        setup_direction,

        bias_type,

        regime,

        location,

        momentum,

        confirmation,

        levels,

        decision
    )

    # --------------------------------------------------------
    # REQUIRED CONDITIONS
    # --------------------------------------------------------

    if setup_direction == "BUY":

        required = [

            "Price must hold meaningful 4H support OR provide a valid bullish breakout/retest.",

            "Execution momentum must support BUY direction.",

            "A valid 1H/15M trigger is preferred and required for countertrend BUY setups.",

            "Confirmation score must meet the V11 threshold.",

            f"Minimum R:R must be {MIN_RR:.2f}.",
        ]

    elif setup_direction == "SELL":

        required = [

            "Price must hold meaningful 4H resistance OR provide a valid bearish breakout/retest.",

            "Execution momentum must support SELL direction.",

            "A valid 1H/15M trigger is preferred and required for countertrend SELL setups.",

            "Confirmation score must meet the V11 threshold.",

            f"Minimum R:R must be {MIN_RR:.2f}.",
        ]

    else:

        required = [

            "A valid directional setup "
            "must first appear."
        ]

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    return {

        # Compatibility keys
        "signal": signal,

        "bias": primary_bias,

        "market_regime": regime,

        "market_state": state,

        "setup_type": setup_type,

        "setup_strength": setup_strength,

        "status": decision.get(
            "status",
            "WAIT"
        ),

        "bullish_score":
            bias_info[
                "bullish_score"
            ],

        "bearish_score":
            bias_info[
                "bearish_score"
            ],

        # V11 architecture
        "primary_bias": primary_bias,

        "setup_direction":
            setup_direction,

        "bias_type":
            bias_type,

        "higher_tf_direction":
            higher_tf_direction,

        "timeframes":
            timeframes,

        "location":
            location,

        "momentum":
            momentum,

        "confirmation":
            confirmation,

        "levels":
            levels,

        "entry":
            levels.get(
                "entry"
            ),

        "stop_loss":
            levels.get(
                "stop_loss"
            ),

        "take_profit":
            levels.get(
                "take_profit"
            ),

        "risk_reward":
            levels.get(
                "risk_reward",
                0.0
            ),

        "required":
            required,

        "rejections":
            decision.get(
                "rejections",
                []
            ),

        "reasons":
            reasons,

        "decision":
            decision,
    }


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(result):

    # IMPORTANT:
    # Never use result["signal"] directly.
    # This prevents the old KeyError.
    signal = result.get(
        "signal",
        "NO TRADE"
    )

    print_section(
        "🤖 DEUS GOLD MARKET SCANNER V11"
    )

    print(
        f"MARKET: {SYMBOL}"
    )

    print(
        f"SIGNAL: {signal}"
    )

    print(
        "PRIMARY BIAS: "
        f"{result.get('primary_bias', 'NEUTRAL')}"
    )

    print(
        "SETUP DIRECTION: "
        f"{result.get('setup_direction', 'WAIT')}"
    )

    print(
        "BIAS TYPE: "
        f"{result.get('bias_type', 'UNCONFIRMED')}"
    )

    print(
        "HIGHER-TF DIRECTION: "
        f"{result.get('higher_tf_direction', 'NEUTRAL')}"
    )

    print(
        "MARKET REGIME: "
        f"{result.get('market_regime', 'UNKNOWN')}"
    )

    print(
        "MARKET STATE: "
        f"{result.get('market_state', 'UNKNOWN')}"
    )

    print(
        "SETUP: "
        f"{result.get('setup_type', 'NO CLEAR SETUP')}"
    )

    print(
        "SETUP STRENGTH: "
        f"{result.get('setup_strength', 'WEAK')}"
    )

    print(
        "STATUS: "
        f"{result.get('status', 'WAIT')}"
    )

    # --------------------------------------------------------
    # SCORES
    # --------------------------------------------------------

    print_section(
        "SCORES"
    )

    print(
        "BULLISH SCORE: "
        f"{result.get('bullish_score', 0)}"
    )

    print(
        "BEARISH SCORE: "
        f"{result.get('bearish_score', 0)}"
    )

    # --------------------------------------------------------
    # TIMEFRAMES
    # --------------------------------------------------------

    print_section(
        "TIMEFRAME ANALYSIS"
    )

    for name in (
        "15M",
        "1H",
        "4H",
        "1D"
    ):

        if name in result.get(
            "timeframes",
            {}
        ):

            print_timeframe(
                name,
                result["timeframes"][name]
            )

    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    location = result.get(
        "location",
        {}
    )

    print_section(
        "LOCATION"
    )

    print(
        "VALID: "
        f"{location.get('valid', False)}"
    )

    print(
        "ZONE: "
        f"{location.get('zone', 'UNKNOWN')}"
    )

    print(
        "LOCATION MODE: "
        f"{location.get('mode', 'NONE')}"
    )

    print(
        "DISTANCE TO SUPPORT: "
        f"{location.get('support_distance_atr', 0):.2f} ATR"
    )

    print(
        "DISTANCE TO RESISTANCE: "
        f"{location.get('resistance_distance_atr', 0):.2f} ATR"
    )

    for reason in location.get(
        "reasons",
        []
    ):

        print(
            f"- {reason}"
        )

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    momentum = result.get(
        "momentum",
        {}
    )

    print_section(
        "MOMENTUM"
    )

    print(
        "VALID: "
        f"{momentum.get('valid', False)}"
    )

    print(
        "IMPROVING: "
        f"{momentum.get('improving', False)}"
    )

    for reason in momentum.get(
        "reasons",
        []
    ):

        print(
            f"- {reason}"
        )

    # --------------------------------------------------------
    # CONFIRMATION
    # --------------------------------------------------------

    confirmation = result.get(
        "confirmation",
        {}
    )

    print_section(
        "CONFIRMATION"
    )

    print(
        "VALID: "
        f"{confirmation.get('valid', False)}"
    )

    print(
        "SCORE: "
        f"{confirmation.get('score', 0)}/{confirmation.get('required_score', 3)}"
    )

    for reason in confirmation.get(
        "reasons",
        []
    ):

        print(
            f"- {reason}"
        )

    # --------------------------------------------------------
    # TRADE LEVELS
    # --------------------------------------------------------

    levels = result.get(
        "levels",
        {}
    )

    print_section(
        "TRADE LEVELS"
    )

    entry = levels.get(
        "entry"
    )

    stop = levels.get(
        "stop_loss"
    )

    target = levels.get(
        "take_profit"
    )

    rr = levels.get(
        "risk_reward",
        0.0
    )

    if entry is not None:

        print(
            f"POTENTIAL ENTRY: "
            f"{entry:.2f}"
        )

    else:

        print(
            "POTENTIAL ENTRY: N/A"
        )

    if stop is not None:

        print(
            f"POTENTIAL STOP: "
            f"{stop:.2f}"
        )

    else:

        print(
            "POTENTIAL STOP: N/A"
        )

    if target is not None:

        print(
            f"POTENTIAL TARGET: "
            f"{target:.2f}"
        )

    else:

        print(
            "POTENTIAL TARGET: N/A"
        )

    print(
        f"POTENTIAL R:R: "
        f"{rr:.2f}"
    )

    print(
        "LEVEL STATUS: "
        f"{levels.get('reason', 'N/A')}"
    )

    # --------------------------------------------------------
    # REQUIRED
    # --------------------------------------------------------

    print_section(
        "REQUIRED BEFORE TRADE"
    )

    for item in result.get(
        "required",
        []
    ):

        print(
            f"- {item}"
        )

    # --------------------------------------------------------
    # REJECTIONS
    # --------------------------------------------------------

    print_section(
        "REJECTIONS / BLOCKERS"
    )

    rejections = result.get(
        "rejections",
        []
    )

    if rejections:

        for item in rejections:

            print(
                f"- {item}"
            )

    else:

        print(
            "- None"
        )

    # --------------------------------------------------------
    # REASONING
    # --------------------------------------------------------

    print_section(
        "FINAL REASONING"
    )

    for item in result.get(
        "reasons",
        []
    ):

        print(
            f"- {item}"
        )

    # --------------------------------------------------------
    # FINAL VERDICT
    # --------------------------------------------------------

    print_section(
        "FINAL VERDICT"
    )

    print(
        f"TRADE: {signal}"
    )

    if signal == "BUY":

        print(
            "🟢 BUY conditions passed."
        )

    elif signal == "SELL":

        print(
            "🔴 SELL conditions passed."
        )

    else:

        if result.get("status") == "WATCH":
            print("🟡 WATCH — setup developing; do not enter yet.")
        else:
            print("🟡 WAIT — NO TRADE. Conditions are not sufficiently confirmed.")


# ============================================================
# PROGRAM ENTRY
# ============================================================

def main():

    try:

        result = scan_gold()

        display_result(
            result
        )

    except KeyboardInterrupt:

        print(
            "\nScanner stopped by user."
        )

    except Exception as error:

        print_section(
            "❌ SCANNER ERROR"
        )

        print(
            str(error)
        )

        print(
            "\nFULL ERROR DETAILS:"
        )

        traceback.print_exc()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()