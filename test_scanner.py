from deus_scanner_v10 import scan_gold


if __name__ == "__main__":
    try:
        result = scan_gold()

        print("\n" + "=" * 70)
        print("🤖 DEUS V10 TEST")
        print("=" * 70)

        print("MARKET:", result["symbol"])
        print("SIGNAL:", result["signal"])
        print("BIAS:", result["bias"])
        print("HIGHER-TF:", result["higher_tf_direction"])
        print("REGIME:", result["market_regime"])
        print("STATE:", result["market_state"])
        print("SETUP:", result["setup_type"])
        print("STRENGTH:", result["setup_strength"])
        print("STATUS:", result["status"])

        print("\n--- SCORES ---")
        print("BULLISH:", result["bullish_score"])
        print("BEARISH:", result["bearish_score"])

        print("\n--- LEVELS ---")
        print("ENTRY:", result["entry"])
        print("STOP LOSS:", result["stop_loss"])
        print("TAKE PROFIT:", result["take_profit"])
        print("R:R:", result["risk_reward"])

        print("\n--- REQUIRED ---")
        for item in result["required"]:
            print("•", item)

        print("\n--- REJECTIONS ---")
        for item in result["rejections"]:
            print("•", item)

        print("\n" + "=" * 70)

    except Exception as error:
        print("\n❌ V10 TEST ERROR")
        print(error)