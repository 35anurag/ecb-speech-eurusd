import pandas as pd
import config

labels_path = config.DATA / "human_labels.csv"
scores = pd.read_csv(config.DATA / "scores.csv", parse_dates=["date"])
speeches = pd.read_csv(config.DATA / "speeches.csv", parse_dates=["date"])
report = []

# --- 1. Hallucination check (no human work needed) ---
if "evidence" in scores.columns:
    merged = scores.merge(speeches[["speech_id", "text"]], on="speech_id")
    norm = lambda s: " ".join(str(s).lower().split())
    merged["evidence_found"] = [norm(e)[:80] in norm(t) for e, t in zip(merged["evidence"], merged["text"])]
    rate = merged["evidence_found"].mean()
    report.append(f"Evidence quote found word-for-word in the speech: {rate:.0%} of speeches")
    report.append(f"Speeches the LLM marked as NOT about monetary policy: {(~merged['is_monetary_policy'].astype(bool)).mean():.0%}")

# --- 2. Human labels ---
if not labels_path.exists():
    sample = speeches.sample(min(20, len(speeches)), random_state=config.SEED)
    sample = sample.assign(excerpt=sample["text"].str[:800].str.replace("\n", " "), my_label="")
    sample[["speech_id", "date", "speaker", "title", "excerpt", "my_label"]].to_csv(labels_path, index=False)
    print(f"Created {labels_path}. Fill in `my_label` (-1 to 1), save, then run this step again.")
else:
    labels = pd.read_csv(labels_path).dropna(subset=["my_label"])
    if len(labels) < 5:
        print("Please label at least 5 speeches in data/human_labels.csv first.")
    else:
        m = labels[["speech_id", "my_label"]].merge(scores, on="speech_id")
        for col in ["dict_score", "llm_score"]:
            if col in m.columns and m[col].notna().any():
                corr = m["my_label"].corr(m[col])
                same_sign = ((m["my_label"] > 0) == (m[col] > 0)).mean()
                report.append(f"{col}: correlation with you = {corr:+.2f}, same direction = {same_sign:.0%} (n={len(m)})")

if "llm_score" in scores.columns:
    report.append(f"Dictionary vs LLM correlation (all speeches): {scores['dict_score'].corr(scores['llm_score']):+.2f}")

text = "\n".join(report)
print(text)
(config.RESULTS / "validation.txt").write_text(text + "\n")
