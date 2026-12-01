import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
signals = pd.read_csv(config.DATA / "signals.csv", parse_dates=["day0"])
prices = pd.read_csv(config.DATA / "prices.csv", parse_dates=["date"]).set_index("date")["close"]

# 1. Tone index vs price
fig, ax1 = plt.subplots(figsize=(10, 4.5))
ax1.plot(prices.index, prices.values, color="#444", lw=1)
ax1.set_ylabel("EUR/USD")
ax2 = ax1.twinx()
smooth = signals.set_index("day0")["tone"].rolling(10, min_periods=3).mean()
ax2.plot(smooth.index, smooth.values, color="#d9534f", lw=2)
ax2.axhline(0, color="#d9534f", lw=0.5, ls="--")
ax2.set_ylabel("ECB tone (10-speech average)", color="#d9534f")
ax1.set_title("ECB speech tone vs EUR/USD (above 0 = hawkish)")
fig.tight_layout()
fig.savefig(config.RESULTS / "1_tone_vs_price.png")

# 2. Is it priced in?
res = pd.read_csv(config.RESULTS / "reaction_test.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = {"ret_day0": "Speech day", "ret_next1": "Next 1 day", "ret_next5": "Next 5 days"}
x = np.arange(3)
for k, sig in enumerate(["tone", "surprise"]):
    sub = res[res["signal"] == sig]
    bars = ax.bar(x + (k - 0.5) * 0.38, sub["correlation"], 0.38, label=sig.capitalize(),
                  color=["#5b8def", "#f0a33a"][k])
    for b, p in zip(bars, sub["p_value"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"p={p:.2f}", ha="center",
                va="bottom" if b.get_height() >= 0 else "top", fontsize=8)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, [labels[w] for w in res["window"].unique()])
ax.set_ylabel("Correlation with EUR/USD return")
ax.set_title("Does speech tone predict EUR/USD? (by time window)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(config.RESULTS / "2_priced_in.png")

# 3. Backtest vs random
trades_path, rand_path = config.DATA / "trades.csv", config.DATA / "random_totals.npy"
if trades_path.exists() and rand_path.exists():
    total = pd.read_csv(trades_path)["pips"].sum()
    rand = np.load(rand_path)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(rand, bins=40, color="#bbb", label="1,000 random strategies")
    ax.axvline(total, color="#d9534f", lw=2.5, label=f"Speech strategy ({total:+.0f} pips)")
    ax.set_xlabel("Total pips after costs")
    ax.set_title("Is the strategy better than luck?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "3_backtest_vs_random.png")

print("Charts saved in results/")
