import numpy as np
import pandas as pd
import config

rng = np.random.default_rng(config.SEED)
days = pd.bdate_range("2019-01-01", "2024-12-31")
prices = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.004, len(days))))
pd.DataFrame({"date": days, "close": prices}).to_csv(config.DATA / "prices.csv", index=False)

hawk = ["Inflation is too high and we remain vigilant.", "We are determined to keep policy restrictive.",
        "Upside risks to inflation persist, and price pressures remain strong."]
dove = ["Policy remains accommodative to support the economy.", "Downside risks to growth have increased.",
        "Inflation is below target and we must be patient."]
filler = "The euro area economy continues to evolve in a complex global environment. " * 25

rows = []
for i, d in enumerate(sorted(rng.choice(days, 200, replace=False))):
    k = rng.integers(0, 4)
    text = filler + " ".join(rng.choice(hawk, k)) + " " + " ".join(rng.choice(dove, 3 - k))
    rows.append({"speech_id": i, "date": d, "speaker": rng.choice(["Christine Lagarde", "Philip R. Lane", "Isabel Schnabel"]),
                 "title": f"Demo speech {i}", "text": text})
pd.DataFrame(rows).to_csv(config.DATA / "speeches.csv", index=False)
print(f"Demo data written: {len(rows)} speeches, {len(days)} price days.")
