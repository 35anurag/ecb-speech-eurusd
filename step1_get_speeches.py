import pandas as pd
import requests
import config

raw_path = config.DATA / "all_ECB_speeches.csv"

if not raw_path.exists():
    print("Downloading ECB speeches dataset...")
    r = requests.get(config.ECB_CSV_URL, timeout=120)
    r.raise_for_status()
    raw_path.write_bytes(r.content)

# The ECB file uses "|" as the separator (not a comma).
df = pd.read_csv(raw_path, sep="|", encoding="utf-8", on_bad_lines="skip")
print(f"Raw speeches: {len(df)}  columns: {list(df.columns)}")

df = df.rename(columns={"speakers": "speaker", "contents": "text"})
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date", "text"])
df = df[df["date"] >= config.START_DATE]

# Drop slide-only or very short entries - nothing to score.
df = df[df["text"].str.len() > 1500]

# Keep the most recent N speeches so the first run is cheap.
df = df.sort_values("date").tail(config.MAX_SPEECHES).reset_index(drop=True)
df["speech_id"] = range(len(df))

df[["speech_id", "date", "speaker", "title", "text"]].to_csv(config.DATA / "speeches.csv", index=False)
print(f"Saved {len(df)} speeches from {df['date'].min().date()} to {df['date'].max().date()}")
