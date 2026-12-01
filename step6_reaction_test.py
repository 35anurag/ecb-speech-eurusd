import numpy as np
import pandas as pd
import config

signals = pd.read_csv(config.DATA / "signals.csv", parse_dates=["day0"])
prices = pd.read_csv(config.DATA / "prices.csv", parse_dates=["date"]).set_index("date")["close"]
idx = {d: i for i, d in enumerate(prices.index)}
close = prices.values

rows = []
for _, s in signals.iterrows():
    i = idx[s.day0]
    if i == 0 or i + 5 >= len(close):
        continue
    rows.append({**s.to_dict(),
                 "ret_day0": close[i] / close[i - 1] - 1,
                 "ret_next1": close[i + 1] / close[i] - 1,
                 "ret_next5": close[i + 5] / close[i] - 1})
r = pd.DataFrame(rows).dropna(subset=["surprise"])
r.to_csv(config.DATA / "reactions.csv", index=False)


def perm_pvalue(x, y, n=5000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    real = np.corrcoef(x, y)[0, 1]
    fake = np.array([np.corrcoef(rng.permutation(x), y)[0, 1] for _ in range(n)])
    return real, (np.abs(fake) >= abs(real)).mean()


results = []
for sig in ["tone", "surprise"]:
    for ret in ["ret_day0", "ret_next1", "ret_next5"]:
        corr, p = perm_pvalue(r[sig].values, r[ret].values)
        hit = (np.sign(r[sig]) == np.sign(r[ret])).mean()
        results.append({"signal": sig, "window": ret, "correlation": round(corr, 3),
                        "p_value": round(p, 3), "direction_hit_rate": round(hit, 3), "n": len(r)})

res = pd.DataFrame(results)
res.to_csv(config.RESULTS / "reaction_test.csv", index=False)
print(res.to_string(index=False))
print("\nHow to read: p_value < 0.05 = unlikely to be luck. hit_rate 0.5 = coin flip.")
