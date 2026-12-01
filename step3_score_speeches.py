import json
import os
import re
import pandas as pd
import config

# ---------------------------------------------------------------- dictionary
HAWKISH = [
    "inflation is too high", "upside risks to inflation", "tighten", "tightening",
    "raise interest rates", "rate increase", "restrictive", "vigilant", "determined",
    "persistent inflation", "price pressures", "wage growth", "overheating",
    "further action", "normalisation", "normalization", "reduce the balance sheet",
]
DOVISH = [
    "accommodative", "accommodation", "easing", "rate cut", "lower interest rates",
    "downside risks", "weak growth", "slowdown", "recession", "patient", "patience",
    "support the economy", "asset purchases", "below target", "subdued", "slack",
    "uncertainty", "deflation",
]


def dictionary_score(text: str) -> float:
    t = text.lower()
    h = sum(t.count(w) for w in HAWKISH)
    d = sum(t.count(w) for w in DOVISH)
    return 0.0 if h + d == 0 else (h - d) / (h + d)


# ---------------------------------------------------------------- LLM
PROMPT = """You are an expert analyst of central bank communication.

Read this European Central Bank speech and judge its MONETARY POLICY stance.

- score: a number from -1.0 (very dovish: wants lower rates / more support) to
  +1.0 (very hawkish: wants higher rates / fight inflation). 0 = neutral.
- is_monetary_policy: false if the speech is mostly about another topic
  (e.g. payments, digital euro, banking supervision, history, climate).
- evidence: copy ONE sentence EXACTLY as written in the speech that best supports your score.
- reason: one short sentence explaining your score.

Reply with ONLY a JSON object, no other text:
{{"score": <number>, "is_monetary_policy": <true/false>, "evidence": "<sentence>", "reason": "<sentence>"}}

Speaker: {speaker}
Date: {date}
Title: {title}

Speech:
{text}"""


def parse_json(reply: str) -> dict:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in reply: {reply[:200]}")
    out = json.loads(match.group(0))
    out["score"] = max(-1.0, min(1.0, float(out["score"])))
    return out


def llm_score_all(speeches: pd.DataFrame) -> pd.DataFrame:
    from openai import OpenAI  # standard client used by most LLM providers

    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=config.LLM_BASE_URL)
    cache_path = config.DATA / "llm_cache.jsonl"
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            done[row["speech_id"]] = row

    with cache_path.open("a") as cache:
        for i, s in speeches.iterrows():
            if s.speech_id in done:
                continue
            prompt = PROMPT.format(speaker=s.speaker, date=s.date.date(), title=s.title,
                                   text=s.text[: config.MAX_CHARS])
            try:
                resp = client.chat.completions.create(model=config.LLM_MODEL, max_tokens=400, temperature=0,
                                                      messages=[{"role": "user", "content": prompt}])
                result = parse_json(resp.choices[0].message.content)
            except Exception as e:  # keep going if one speech fails
                print(f"  speech {s.speech_id} failed: {e}")
                continue
            row = {"speech_id": int(s.speech_id), **result}
            cache.write(json.dumps(row) + "\n")
            cache.flush()
            done[s.speech_id] = row
            print(f"  [{len(done)}/{len(speeches)}] {s.date.date()} {s.speaker[:25]:25} score={result['score']:+.2f}")

    return pd.DataFrame(done.values()).rename(columns={"score": "llm_score"})


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    speeches = pd.read_csv(config.DATA / "speeches.csv", parse_dates=["date"])
    speeches["dict_score"] = speeches["text"].apply(dictionary_score)
    print("Dictionary scoring done.")

    if os.environ.get("LLM_API_KEY") and not config.LLM_MODEL:
        raise SystemExit("Set LLM_MODEL (and LLM_BASE_URL if needed) in config.py first.")
    if os.environ.get("LLM_API_KEY"):
        print(f"LLM scoring with {config.LLM_MODEL}...")
        llm = llm_score_all(speeches)
        speeches = speeches.merge(llm, on="speech_id", how="left")
    else:
        print("No LLM_API_KEY set - skipping LLM scoring (dictionary only).")

    speeches.drop(columns=["text"]).to_csv(config.DATA / "scores.csv", index=False)
    print(f"Saved data/scores.csv ({len(speeches)} rows)")
