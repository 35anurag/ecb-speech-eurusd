Do ECB Speeches Move EUR/USD?

I wanted to know whether central bank speeches still move the euro once they're public, or whether the market has already priced them in by the time anyone can act.

To find out, I used an LLM to score European Central Bank speeches from dovish (−1) to hawkish (+1), checked those scores against my own labels, and tested whether the tone predicts EUR/USD returns.


How I did it
Data: [N] ECB speeches ([start] to [end]) from the ECB's speeches dataset, plus daily EUR/USD prices from Yahoo Finance.
Scoring: I scored each speech two ways: a simple hawkish/dovish word list as a baseline, and an LLM that returns a score, whether the speech is about monetary policy, and an exact quote as evidence.
Checking the scores: I labelled 20 speeches myself to see how well each method agreed with me, and checked automatically whether the LLM's quotes actually appear in the speeches.
Signals: I used tone, plus surprise (tone minus the average of the previous 5 speeches), since markets react to what they didn't expect.
Testing: I measured how tone relates to returns on the speech day, the next day and the next 5 days, using permutation tests for p-values. I also backtested a simple rule against 1,000 random strategies, with trading costs included.
Avoiding lookahead: the surprise baseline only uses earlier speeches, trades enter after the speech, and I fixed all settings before looking at results.

Limitations

I used daily data because the speech times aren't in the dataset, so I can't see reactions within the day. I only looked at the ECB, not the Fed, and my eval is based on just 20 labels and one model.

Run it yourself
bash
pip install -r requirements.txt

Set LLM_BASE_URL and LLM_MODEL in config.py and your key in the LLM_API_KEY environment variable, then run the steps in order:

bash
python step1_get_speeches.py
python step2_get_prices.py
python step3_score_speeches.py
python step4_validate_scores.py   # creates data/human_labels.csv to fill in, then run again
python step5_build_signals.py
python step6_reaction_test.py
python step7_backtest.py
python step8_charts.py