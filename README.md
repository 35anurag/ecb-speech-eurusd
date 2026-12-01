# ECB Speech Tone vs EUR/USD

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Type](https://img.shields.io/badge/type-research-orange)

I wanted to know whether European Central Bank speeches still move EUR/USD once they're public, or whether the market has already priced them in.

<p align="center">
  <img src="results/2_priced_in.png" width="600" alt="Speech tone vs EUR/USD returns by time window">
</p>

## What I did

- Scored [N] ECB speeches from dovish (−1) to hawkish (+1) with an LLM, using a simple word list as a baseline.
- Checked the scores against 20 speeches I labelled myself, and verified that the LLM's evidence quotes really appear in the speeches.
- Tested whether tone and surprise (tone vs. recent speeches) predict EUR/USD on the speech day, the next day and the next 5 days, using permutation tests.
- Backtested a simple rule with trading costs against 1,000 random strategies, with no lookahead.


## Run it

```bash
pip install -r requirements.txt
```

Set `LLM_BASE_URL` and `LLM_MODEL` in `config.py` and your key in `LLM_API_KEY`, then run `step1` to `step8` in order. To test offline without a key, run `make_demo_data.py` instead of steps 1–2.

## Limitations

I used daily prices and only ECB speeches.
