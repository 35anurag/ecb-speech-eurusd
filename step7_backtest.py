import numpy as np
import pandas as pd
import config

r = pd.read_csv(config.DATA / "reactions.csv", parse_dates=["day0"])
prices = pd.read_csv(config.DATA / "prices.csv", parse_dates=["date"]).set_index("date")["close"]
idx = {d: i for i, d in enumerate(prices.index)}
close = prices.values

trades = []
for _, s in r.iterrows():
    if abs(s.surprise) < config.THRESHOLD:
        continue
    i = idx[s.day0]
    if i + config.HOLD_DAYS >= len(close):
        continue
    side = 1 if s.surprise > 0 else -1              # +1 buy, -1 sell
    entry, exit_ = close[i], close[i + config.HOLD_DAYS]
    pips = side * (exit_ - entry) / config.PIP - config.COST_PIPS
    trades.append({"date": s.day0.date(), "side": "BUY" if side == 1 else "SELL",
                   "surprise": round(s.surprise, 2), "entry": entry, "exit": exit_, "pips": round(pips, 1)})
t = pd.DataFrame(trades)
t.to_csv(config.DATA / "trades.csv", index=False)

if t.empty:
    print("No trades - lower THRESHOLD in config.py.")
    raise SystemExit

# Random comparison: same days, same costs, random direction.
gross = (t["exit"] - t["entry"]).values / config.PIP
rng = np.random.default_rng(config.SEED)
random_totals = np.array([(rng.choice([-1, 1], len(gross)) * gross - config.COST_PIPS).sum()
                          for _ in range(config.N_RANDOM)])

total = t["pips"].sum()
equity = t["pips"].cumsum()
max_dd = (equity - equity.cummax()).min()
beat = (random_totals < total).mean()

lines = [
    f"Trades:                 {len(t)}",
    f"Win rate:               {(t['pips'] > 0).mean():.1%}",
    f"Average per trade:      {t['pips'].mean():+.1f} pips (after {config.COST_PIPS} pip cost)",
    f"Total:                  {total:+.0f} pips",
    f"Max drawdown:           {max_dd:.0f} pips",
    f"Beats random strategies: {beat:.1%} of {config.N_RANDOM}",
    "",
    "How to read: beating random ~50% = no edge. Above 95% = interesting, then test on NEW data.",
]
print("\n".join(lines))
(config.RESULTS / "backtest.txt").write_text("\n".join(lines) + "\n")
np.save(config.DATA / "random_totals.npy", random_totals)
