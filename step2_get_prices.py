import pandas as pd
import yfinance as yf
import config

speeches = pd.read_csv(config.DATA / "speeches.csv", parse_dates=["date"])
start = (speeches["date"].min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

print(f"Downloading {config.PRICE_TICKER} daily prices from {start}...")
px = yf.download(config.PRICE_TICKER, start=start, interval="1d", progress=False, auto_adjust=False)

# Newer yfinance versions return multi-level columns; flatten them.
if isinstance(px.columns, pd.MultiIndex):
    px.columns = px.columns.get_level_values(0)

px = px[["Close"]].rename(columns={"Close": "close"}).dropna()
px.index.name = "date"
px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
px.to_csv(config.DATA / "prices.csv")
print(f"Saved {len(px)} trading days. Last close: {px['close'].iloc[-1]:.5f}")
