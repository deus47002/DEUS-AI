import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")

SYMBOL = "XAU/USD"

TIMEFRAMES = {
    "15min": "15min",
    "1h": "1h",
    "4h": "4h",
    "1day": "1day",
}


# ============================================================
# DATA
# ============================================================

def get_market_data(interval, outputsize=250):

    if not API_KEY:
        raise ValueError("TWELVE_DATA_API_KEY is missing from .env")

    url = "https://api.twelvedata.com/time_series"

    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
        "format": "JSON"
    }

    response = requests.get(url, params=params, timeout=20)

    if response.status_code != 200:
        raise RuntimeError(
            f"Twelve Data HTTP error: {response.status_code}"
        )

    data = response.json()

    if "status" in data and data["status"] == "error":
        raise RuntimeError(
            data.get("message", "Twelve Data error")
        )

    values = data.get("values")

    if not values:
        raise RuntimeError(
            f"No market data returned for {interval}"
        )

    df = pd.DataFrame(values)

    required = [
        "datetime",
        "open",
        "high",
        "low",
        "close"
    ]

    for column in required:
        if column not in df.columns:
            raise RuntimeError(
                f"Missing column: {column}"
            )

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "datetime",
            "open",
            "high",
            "low",
            "close"
        ]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    if len(df) < 80:
        raise RuntimeError(
            f"Not enough data for {interval}: {len(df)} candles"
        )

    return df


# ============================================================
# INDICATORS
# ============================================================

def calculate_ema(series, period):
    return series.ewm(
        span=period,
        adjust=False
    ).mean()


def calculate_rsi(series, period=14):

    delta = series.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, pd.NA)

    rsi = 100 - (
        100 / (1 + rs)
    )

    rsi = rsi.fillna(50)

    return rsi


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

    return true_range.rolling(
        period
    ).mean()


# ============================================================
# DATA QUALITY
# ============================================================

def calculate_data_quality(df):

    candles = len(df)

    missing = df[
        ["open", "high", "low", "close"]
    ].isna().sum().sum()

    duplicate_times = df[
        "datetime"
    ].duplicated().sum()

    if candles < 80:
        return "POOR"

    if missing > 0:
        return "POOR"

    if duplicate_times > 0:
        return "FAIR"

    if candles >= 200:
        return "GOOD"

    return "FAIR"


# ============================================================
# SWINGS
# ============================================================

def find_swing_highs(df, left=3, right=3):

    highs = []

    for i in range(
        left,
        len(df) - right
    ):

        current = df["high"].iloc[i]

        left_values = df[
            "high"
        ].iloc[
            i - left:i
        ]

        right_values = df[
            "high"
        ].iloc[
            i + 1:i + right + 1
        ]

        if (
            current > left_values.max()
            and current >= right_values.max()
        ):
            highs.append(
                (i, float(current))
            )

    return highs


def find_swing_lows(df, left=3, right=3):

    lows = []

    for i in range(
        left,
        len(df) - right
    ):

        current = df["low"].iloc[i]

        left_values = df[
            "low"
        ].iloc[
            i - left:i
        ]

        right_values = df[
            "low"
        ].iloc[
            i + 1:i + right + 1
        ]

        if (
            current < left_values.min()
            and current <= right_values.min()
        ):
            lows.append(
                (i, float(current))
            )

    return lows


# ============================================================
# MARKET STRUCTURE
# ============================================================

def calculate_structure(df):

    highs = find_swing_highs(df)
    lows = find_swing_lows(df)

    if len(highs) < 2 or len(lows) < 2:
        return "MIXED", highs, lows

    previous_high = highs[-2][1]
    latest_high = highs[-1][1]

    previous_low = lows[-2][1]
    latest_low = lows[-1][1]

    higher_high = latest_high > previous_high
    higher_low = latest_low > previous_low

    lower_high = latest_high < previous_high
    lower_low = latest_low < previous_low

    if higher_high and higher_low:
        return "BULLISH", highs, lows

    if lower_high and lower_low:
        return "BEARISH", highs, lows

    return "MIXED", highs, lows


# ============================================================
# SUPPORT / RESISTANCE
# ============================================================

def calculate_major_levels(
    df,
    swings_high,
    swings_low,
    atr
):

    price = float(df["close"].iloc[-1])

    supports = [
        value
        for _, value in swings_low
        if value < price
    ]

    resistances = [
        value
        for _, value in swings_high
        if value > price
    ]

    if supports:
        support = max(supports)
    else:
        support = float(
            df["low"].tail(50).min()
        )

    if resistances:
        resistance = min(resistances)
    else:
        resistance = float(
            df["high"].tail(50).max()
        )

    # Prevent obviously broken levels
    if support >= price:
        support = price - atr

    if resistance <= price:
        resistance = price + atr

    return round(support, 2), round(resistance, 2)


# ============================================================
# TREND
# ============================================================

def calculate_trend(
    price,
    ema20,
    ema50
):

    if (
        price > ema20
        and ema20 > ema50
    ):
        return "BULLISH"

    if (
        price < ema20
        and ema20 < ema50
    ):
        return "BEARISH"

    return "NEUTRAL"


# ============================================================
# RSI STATE
# ============================================================

def calculate_rsi_state(rsi):

    if rsi >= 70:
        return "OVERBOUGHT"

    if rsi >= 55:
        return "BULLISH"

    if rsi <= 30:
        return "OVERSOLD"

    if rsi <= 45:
        return "BEARISH"

    return "NEUTRAL"


# ============================================================
# MOMENTUM
# ============================================================

def calculate_momentum(df):

    if len(df) < 11:
        return 0.0

    old_price = float(
        df["close"].iloc[-11]
    )

    current_price = float(
        df["close"].iloc[-1]
    )

    if old_price == 0:
        return 0.0

    return (
        (current_price - old_price)
        / old_price
    ) * 100


def calculate_movement(momentum):

    if abs(momentum) < 0.03:
        return "LIMITED"

    return "MOVING"


# ============================================================
# STRUCTURE BREAK
# ============================================================

def detect_structure_break(
    df,
    swing_highs,
    swing_lows
):

    if len(df) < 2:
        return "NO BREAK"

    previous_close = float(
        df["close"].iloc[-2]
    )

    current_close = float(
        df["close"].iloc[-1]
    )

    if swing_highs:

        latest_high = swing_highs[-1][1]

        if (
            previous_close <= latest_high
            and current_close > latest_high
        ):
            return "BULLISH BREAK"

    if swing_lows:

        latest_low = swing_lows[-1][1]

        if (
            previous_close >= latest_low
            and current_close < latest_low
        ):
            return "BEARISH BREAK"

    return "NO BREAK"


# ============================================================
# BREAKOUT
# ============================================================

def detect_breakout(
    df,
    support,
    resistance
):

    previous_close = float(
        df["close"].iloc[-2]
    )

    current_close = float(
        df["close"].iloc[-1]
    )

    if (
        previous_close <= resistance
        and current_close > resistance
    ):
        return "BULLISH BREAKOUT"

    if (
        previous_close >= support
        and current_close < support
    ):
        return "BEARISH BREAKOUT"

    return "NO BREAKOUT"


# ============================================================
# PULLBACK
# ============================================================

def detect_pullback(
    trend,
    structure,
    price,
    ema20
):

    if (
        trend == "BEARISH"
        and structure == "BULLISH"
    ):

        if price > ema20:
            return "BEARISH PULLBACK ABOVE EMA20"

        return "BEARISH PULLBACK"

    if (
        trend == "BULLISH"
        and structure == "BEARISH"
    ):

        if price < ema20:
            return "BULLISH PULLBACK BELOW EMA20"

        return "BULLISH PULLBACK"

    return "NO CLEAR PULLBACK"


# ============================================================
# TIMEFRAME ANALYSIS
# ============================================================

def analyze_timeframe(
    name,
    interval
):

    df = get_market_data(interval)

    data_quality = calculate_data_quality(df)

    df["ema20"] = calculate_ema(
        df["close"],
        20
    )

    df["ema50"] = calculate_ema(
        df["close"],
        50
    )

    df["rsi"] = calculate_rsi(
        df["close"]
    )

    df["atr"] = calculate_atr(df)

    price = float(
        df["close"].iloc[-1]
    )

    ema20 = float(
        df["ema20"].iloc[-1]
    )

    ema50 = float(
        df["ema50"].iloc[-1]
    )

    rsi = float(
        df["rsi"].iloc[-1]
    )

    atr = float(
        df["atr"].iloc[-1]
    )

    if pd.isna(atr) or atr <= 0:
        atr = max(
            float(
                (df["high"] - df["low"])
                .tail(20)
                .mean()
            ),
            0.01
        )

    structure, swing_highs, swing_lows = (
        calculate_structure(df)
    )

    support, resistance = (
        calculate_major_levels(
            df,
            swing_highs,
            swing_lows,
            atr
        )
    )

    trend = calculate_trend(
        price,
        ema20,
        ema50
    )

    rsi_state = calculate_rsi_state(
        rsi
    )

    momentum = calculate_momentum(df)

    movement = calculate_movement(
        momentum
    )

    structure_break = detect_structure_break(
        df,
        swing_highs,
        swing_lows
    )

    breakout = detect_breakout(
        df,
        support,
        resistance
    )

    pullback = detect_pullback(
        trend,
        structure,
        price,
        ema20
    )

    if pullback.startswith("BEARISH"):
        state = "PULLBACK"

    elif pullback.startswith("BULLISH"):
        state = "PULLBACK"

    elif structure_break == "BULLISH BREAK":
        state = "BULLISH BREAK"

    elif structure_break == "BEARISH BREAK":
        state = "BEARISH BREAK"

    elif breakout == "BULLISH BREAKOUT":
        state = "BULLISH BREAKOUT"

    elif breakout == "BEARISH BREAKOUT":
        state = "BEARISH BREAKOUT"

    else:
        state = "UNCLEAR"

    support_atr = (
        (price - support) / atr
    )

    resistance_atr = (
        (resistance - price) / atr
    )

    return {

        "timeframe": name,

        "price": round(price, 2),

        "ema20": round(ema20, 2),

        "ema50": round(ema50, 2),

        "rsi": round(rsi, 2),

        "rsi_state": rsi_state,

        "atr": round(atr, 2),

        "trend": trend,

        "structure": structure,

        "state": state,

        "support": support,

        "resistance": resistance,

        "support_atr": round(
            support_atr,
            2
        ),

        "resistance_atr": round(
            resistance_atr,
            2
        ),

        "momentum": round(
            momentum,
            3
        ),

        "movement": movement,

        "pullback": pullback,

        "breakout": breakout,

        "structure_break": structure_break,

        "data_quality": data_quality,

        "last_candle": (
            df["datetime"]
            .iloc[-1]
            .isoformat()
        )
    }


# ============================================================
# MARKET REGIME
# ============================================================

def determine_market_regime(tf):

    daily = tf["1day"]
    four_h = tf["4h"]
    one_h = tf["1h"]

    if (
        daily["trend"] == "BULLISH"
        and four_h["trend"] == "BULLISH"
        and one_h["trend"] == "BULLISH"
    ):
        return "BULLISH TREND"

    if (
        daily["trend"] == "BEARISH"
        and four_h["trend"] == "BEARISH"
        and one_h["trend"] == "BEARISH"
    ):
        return "BEARISH TREND"

    if (
        four_h["trend"] == "BEARISH"
        and four_h["structure"] == "BULLISH"
    ):
        return "BEARISH TREND / PULLBACK"

    if (
        four_h["trend"] == "BULLISH"
        and four_h["structure"] == "BEARISH"
    ):
        return "BULLISH TREND / PULLBACK"

    if (
        four_h["structure"] == "BULLISH"
        and one_h["structure"] == "BULLISH"
        and daily["trend"] == "BEARISH"
    ):
        return "POSSIBLE BULLISH REVERSAL"

    if (
        four_h["structure"] == "BEARISH"
        and one_h["structure"] == "BEARISH"
        and daily["trend"] == "BULLISH"
    ):
        return "POSSIBLE BEARISH REVERSAL"

    return "MIXED MARKET"


# ============================================================
# CONFIRMATION ENGINE
# ============================================================

def confirmation_engine(tf):

    buy = 0
    sell = 0

    buy_checks = []
    sell_checks = []

    daily = tf["1day"]
    four_h = tf["4h"]
    one_h = tf["1h"]
    fifteen = tf["15min"]

    # ---------------- BUY ----------------

    if daily["trend"] == "BULLISH":
        buy += 2
        buy_checks.append(
            "Daily trend bullish +2"
        )

    if four_h["trend"] == "BULLISH":
        buy += 2
        buy_checks.append(
            "4H trend bullish +2"
        )

    if four_h["structure"] == "BULLISH":
        buy += 2
        buy_checks.append(
            "4H structure bullish +2"
        )

    if one_h["structure"] == "BULLISH":
        buy += 2
        buy_checks.append(
            "1H structure bullish +2"
        )

    if fifteen["trend"] == "BULLISH":
        buy += 1
        buy_checks.append(
            "15M trend bullish +1"
        )

    if fifteen["structure_break"] == "BULLISH BREAK":
        buy += 2
        buy_checks.append(
            "15M bullish structure break +2"
        )

    if 50 <= one_h["rsi"] <= 70:
        buy += 1
        buy_checks.append(
            "1H RSI supports bullish momentum +1"
        )

    # ---------------- SELL ----------------

    if daily["trend"] == "BEARISH":
        sell += 2
        sell_checks.append(
            "Daily trend bearish +2"
        )

    if four_h["trend"] == "BEARISH":
        sell += 2
        sell_checks.append(
            "4H trend bearish +2"
        )

    if four_h["structure"] == "BEARISH":
        sell += 2
        sell_checks.append(
            "4H structure bearish +2"
        )

    if one_h["structure"] == "BEARISH":
        sell += 2
        sell_checks.append(
            "1H structure bearish +2"
        )

    if fifteen["trend"] == "BEARISH":
        sell += 1
        sell_checks.append(
            "15M trend bearish +1"
        )

    if fifteen["structure_break"] == "BEARISH BREAK":
        sell += 2
        sell_checks.append(
            "15M bearish structure break +2"
        )

    if 30 <= one_h["rsi"] <= 50:
        sell += 1
        sell_checks.append(
            "1H RSI supports bearish momentum +1"
        )

    if buy > sell:
        bias = "BUY"

    elif sell > buy:
        bias = "SELL"

    else:
        bias = "NEUTRAL"

    confirmed_buy = (
        buy >= 8
        and four_h["structure"] == "BULLISH"
        and one_h["structure"] == "BULLISH"
        and (
            fifteen["trend"] == "BULLISH"
            or fifteen["structure_break"]
            == "BULLISH BREAK"
        )
    )

    confirmed_sell = (
        sell >= 8
        and four_h["trend"] == "BEARISH"
        and four_h["structure"] == "BEARISH"
        and one_h["structure"] == "BEARISH"
        and (
            fifteen["trend"] == "BEARISH"
            or fifteen["structure_break"]
            == "BEARISH BREAK"
        )
    )

    if confirmed_buy:
        confirmation = "BUY CONFIRMED"

    elif confirmed_sell:
        confirmation = "SELL CONFIRMED"

    elif bias == "BUY":
        confirmation = "WAIT FOR BULLISH CONFIRMATION"

    elif bias == "SELL":
        confirmation = "WAIT FOR BEARISH CONFIRMATION"

    else:
        confirmation = "WAIT"

    return {
        "bullish_score": buy,
        "bearish_score": sell,
        "bias": bias,
        "confirmed_buy": confirmed_buy,
        "confirmed_sell": confirmed_sell,
        "confirmation": confirmation,
        "buy_checks": buy_checks,
        "sell_checks": sell_checks
    }


# ============================================================
# SETUP STRENGTH
# ============================================================

def calculate_setup_strength(
    confirmation
):

    buy = confirmation["bullish_score"]
    sell = confirmation["bearish_score"]

    highest = max(
        buy,
        sell
    )

    difference = abs(
        buy - sell
    )

    confirmed = (
        confirmation["confirmed_buy"]
        or confirmation["confirmed_sell"]
    )

    if (
        confirmed
        and highest >= 10
        and difference >= 4
    ):
        return "STRONG"

    if (
        highest >= 7
        and difference >= 3
    ):
        return "MODERATE"

    return "WEAK"


# ============================================================
# TRADE LEVELS
# ============================================================

def calculate_trade_levels(
    signal,
    tf
):

    four_h = tf["4h"]

    entry = float(
        four_h["price"]
    )

    atr = float(
        four_h["atr"]
    )

    support = float(
        four_h["support"]
    )

    resistance = float(
        four_h["resistance"]
    )

    if signal == "BUY":

        stop_loss = min(
            support,
            entry - (1.2 * atr)
        )

        risk = entry - stop_loss

        take_profit = (
            entry + (risk * 2)
        )

    elif signal == "SELL":

        stop_loss = max(
            resistance,
            entry + (1.2 * atr)
        )

        risk = stop_loss - entry

        take_profit = (
            entry - (risk * 2)
        )

    else:

        return {
            "entry": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "risk": None
        }

    if risk <= 0:
        return {
            "entry": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "risk": None
        }

    return {
        "entry": round(entry, 2),
        "stop_loss": round(
            stop_loss,
            2
        ),
        "take_profit": round(
            take_profit,
            2
        ),
        "risk_reward": 2.0,
        "risk": round(
            risk,
            2
        )
    }


# ============================================================
# MARKET STATE
# ============================================================

def determine_market_state(
    regime,
    tf
):

    four_h = tf["4h"]
    fifteen = tf["15min"]

    if "POSSIBLE" in regime:
        return "POSSIBLE REVERSAL"

    if "PULLBACK" in regime:

        if four_h["structure"] == "BULLISH":
            return "BEARISH PULLBACK"

        if four_h["structure"] == "BEARISH":
            return "BULLISH PULLBACK"

    if (
        fifteen["structure_break"]
        == "BULLISH BREAK"
    ):
        return "BULLISH MOMENTUM"

    if (
        fifteen["structure_break"]
        == "BEARISH BREAK"
    ):
        return "BEARISH MOMENTUM"

    if "BULLISH" in regime:
        return "BULLISH TREND"

    if "BEARISH" in regime:
        return "BEARISH TREND"

    return "MIXED / UNCLEAR"


# ============================================================
# MAIN SCANNER
# ============================================================

def scan_gold():

    timeframes = {}

    for name, interval in TIMEFRAMES.items():

        timeframes[name] = analyze_timeframe(
            name,
            interval
        )

    regime = determine_market_regime(
        timeframes
    )

    confirmation = confirmation_engine(
        timeframes
    )

    setup_strength = calculate_setup_strength(
        confirmation
    )

    if (
        confirmation["confirmed_buy"]
        and setup_strength == "STRONG"
    ):
        signal = "BUY"

    elif (
        confirmation["confirmed_sell"]
        and setup_strength == "STRONG"
    ):
        signal = "SELL"

    else:
        signal = "NO TRADE"

    bias = confirmation["bias"]

    market_state = determine_market_state(
        regime,
        timeframes
    )

    if signal == "BUY":
        setup_type = "CONFIRMED BUY"

    elif signal == "SELL":
        setup_type = "CONFIRMED SELL"

    elif "PULLBACK" in regime:
        setup_type = "PULLBACK / WAIT"

    elif "REVERSAL" in regime:
        setup_type = "REVERSAL / WAIT"

    else:
        setup_type = "WAIT"

    levels = calculate_trade_levels(
        signal,
        timeframes
    )

    reasons = []

    if bias == "BUY":
        reasons.append(
            "Bullish score is higher than bearish score."
        )

    elif bias == "SELL":
        reasons.append(
            "Bearish score is higher than bullish score."
        )

    else:
        reasons.append(
            "Bullish and bearish scores are balanced."
        )

    if "PULLBACK" in regime:
        reasons.append(
            f"Market is showing {regime.lower()}."
        )

    if signal == "BUY":
        reasons.append(
            "Strong bullish confirmation detected."
        )

    elif signal == "SELL":
        reasons.append(
            "Strong bearish confirmation detected."
        )

    else:
        reasons.append(
            "Confirmation requirements are not strong enough."
        )

        reasons.append(
            "DEUS will not force a trade when conditions conflict."
        )

    for name, data in timeframes.items():

        if data["data_quality"] == "POOR":
            reasons.append(
                f"{name} data quality is poor."
            )

    return {

        "symbol": SYMBOL,

        "signal": signal,

        "bias": bias,

        "market_regime": regime,

        "market_state": market_state,

        "setup_type": setup_type,

        "setup_strength": setup_strength,

        "confirmation": confirmation[
            "confirmation"
        ],

        "score": max(
            confirmation["bullish_score"],
            confirmation["bearish_score"]
        ),

        "bullish_score":
            confirmation["bullish_score"],

        "bearish_score":
            confirmation["bearish_score"],

        "entry":
            levels["entry"],

        "stop_loss":
            levels["stop_loss"],

        "take_profit":
            levels["take_profit"],

        "risk_reward":
            levels["risk_reward"],

        "risk":
            levels["risk"],

        "reasons":
            reasons,

        "buy_checks":
            confirmation["buy_checks"],

        "sell_checks":
            confirmation["sell_checks"],

        "timeframes":
            timeframes
    }


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    try:

        result = scan_gold()

        print()
        print("=" * 60)
        print("🤖 DEUS GOLD MARKET SCANNER V9")
        print("=" * 60)

        print(
            "MARKET:",
            result["symbol"]
        )

        print(
            "SIGNAL:",
            result["signal"]
        )

        print(
            "BIAS:",
            result["bias"]
        )

        print(
            "MARKET REGIME:",
            result["market_regime"]
        )

        print(
            "MARKET STATE:",
            result["market_state"]
        )

        print(
            "SETUP:",
            result["setup_type"]
        )

        print(
            "SETUP STRENGTH:",
            result["setup_strength"]
        )

        print(
            "CONFIRMATION:",
            result["confirmation"]
        )

        print()
        print(
            "SCORE:",
            result["score"]
        )

        print(
            "BULLISH SCORE:",
            result["bullish_score"]
        )

        print(
            "BEARISH SCORE:",
            result["bearish_score"]
        )

        print()
        print("------------- TIMEFRAMES ----------------")

        for name, data in result[
            "timeframes"
        ].items():

            print()

            print(
                f"{name} | "
                f"Price: {data['price']} | "
                f"Trend: {data['trend']} | "
                f"Structure: {data['structure']} | "
                f"RSI: {data['rsi']}"
            )

            print(
                f"   Support: {data['support']} | "
                f"Resistance: {data['resistance']}"
            )

            print(
                f"   Momentum: {data['momentum']} | "
                f"Movement: {data['movement']}"
            )

            print(
                f"   Breakout: {data['breakout']} | "
                f"Data: {data['data_quality']}"
            )

            print(
                f"   State: {data['state']}"
            )

        print()
        print("------------- LEVELS --------------------")

        if result["signal"] in [
            "BUY",
            "SELL"
        ]:

            print(
                "ENTRY:",
                result["entry"]
            )

            print(
                "STOP LOSS:",
                result["stop_loss"]
            )

            print(
                "TAKE PROFIT:",
                result["take_profit"]
            )

            print(
                "RISK/REWARD:",
                result["risk_reward"]
            )

        else:

            print("🚫 NO TRADE")

        print()
        print("------------- REASONS -------------------")

        for reason in result["reasons"]:
            print("•", reason)

        print()
        print("=" * 60)

    except Exception as error:

        print()
        print("❌ SCANNER ERROR")
        print(error)
        print()
        print("=" * 60)