import pandas as pd
import config

scores = pd.read_csv(config.DATA / "scores.csv", parse_dates=["date"]).sort_values("date")
prices = pd.read_csv(config.DATA / "prices.csv", parse_dates=["date"]).set_index("date")

use_llm = "llm_score" in scores.columns and scores["llm_score"].notna().any()
scores["tone"] = scores["llm_score"] if use_llm else scores["dict_score"]
print(f"Using {'LLM' if use_llm else 'dictionary'} scores as tone.")

# Drop speeches the LLM said are not about monetary policy (they add noise).
if use_llm and "is_monetary_policy" in scores.columns:
    before = len(scores)
    scores = scores[scores["is_monetary_policy"].astype(str).str.lower() == "true"]
    print(f"Kept {len(scores)}/{before} monetary-policy speeches.")
scores = scores.dropna(subset=["tone"])

# Previous-N average. shift(1) is what prevents lookahead: today's speech is NOT in its own baseline.
scores["recent_tone"] = scores["tone"].rolling(config.SURPRISE_WINDOW, min_periods=2).mean().shift(1)
scores["surprise"] = scores["tone"] - scores["recent_tone"]

# Map each speech to day 0 (weekend speeches -> Monday).
trading_days = prices.index
pos = trading_days.searchsorted(scores["date"])
scores = scores[pos < len(trading_days)]
scores["day0"] = trading_days[pos[pos < len(trading_days)]]

# Several speeches on one day -> average them.
daily = (scores.groupby("day0")
         .agg(tone=("tone", "mean"), surprise=("surprise", "mean"), n_speeches=("tone", "size"))
         .reset_index())
daily.to_csv(config.DATA / "signals.csv", index=False)
print(f"Saved {len(daily)} signal days to data/signals.csv")
