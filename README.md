# forecast-bot

A bot that forecasts questions in Metaculus's bot-only tournaments (the FutureEval season and
MiniBench) without anyone watching. It looks for new questions, researches each one on the web,
makes several independent forecasts with free AI models, combines them, and submits one forecast
with a private comment.

It costs nothing to run: free model tiers, free data sources and GitHub's free runners.

## Set it up (about 12 minutes)

You need an email address, a Google account and a personal GitHub account. No card is needed anywhere.

**1. Make the bot account (4 minutes)**
1. Open <https://www.metaculus.com/futureeval/participate/> and click **Create an account**, or log in. Pick a neutral
   user name and add no photo: under Metaculus's terms it may keep using what stands on a profile for good.
2. Open <https://www.metaculus.com/accounts/settings/bots/#create>, click **Create Bot**, type a **Bot username** and click **Submit**.
3. Click **Copy API Token**. The same page can show it again later. Make only one bot: just the first can win prizes.

**2. Fill in the participation form (2 minutes)**
1. Open <https://forms.gle/aQdYMq9Pisrf1v7d8>. It has three required questions.
2. This has to be done before the bot starts, and again every season.

**3. Get the free model key (2 minutes)**
1. Open <https://aistudio.google.com/apikey> and choose **Create API key**. Copy the key.
2. Do **not** switch on billing for that Google project. Without billing, Google refuses requests over
   the free quota. With billing, it charges for them.

**4. Give both keys to GitHub (3 minutes)**
1. Put this folder in a new **public** repository named `forecast-bot` (reasons are under "Good to know").
2. In the repository open **Settings > Secrets and variables > Actions > New repository secret**.
3. Add these two. The names must match exactly:
   - `METACULUS_TOKEN`: the bot's token from step 1
   - `GEMINI_API_KEY`: the key from step 3

**5. Try it (1 minute, then wait)**
1. Open **Actions > Test run > Run workflow > Run workflow**.
2. After 10 to 40 minutes there is a green tick. The run first checks both keys, then forecasts one
   practice question of each type, where nothing counts. A red cross shows a line starting with `PROBLEM` that says what to fix.

That is all. **Forecast** now runs by itself several times an hour. To pause it, open
**Actions > Forecast > ... > Disable workflow**. To see its forecasts on Metaculus, open
**Settings > My Forecasting Bots** there and click **Switch to bot account**; they do not show under your own.

### Optional extras

| Secret | What it adds | Where to get it |
|---|---|---|
| `ASKNEWS_API_KEY` | Better news search, free for registered bot makers | Make an account at asknews.app with the bot's email address, then write to contact@asknews.app. Renew it every season |
| `OPENROUTER_API_KEY` | Free models from other makers | openrouter.ai, then add models ending in `:free` to `config.toml` |
| `KEENABLE_API_KEY` | A higher limit for the backup web search | keenable.ai |

### If runs come too rarely

GitHub skips many scheduled runs. Another bot maker measured that only about 22% arrived, with gaps of up
to 3.5 hours, and tournament questions stay open for about 3 hours. In five simulated fortnights at that rate,
2 to 12 of 112 questions were never seen; with a reliable timer it was none. If the **Actions** page shows long gaps,
set up the timer in `dispatcher/` (about 10 minutes). It runs on Cloudflare's free plan and starts the same workflow on time:

1. On GitHub, open **Settings > Developer settings > Fine-grained tokens** and create a token for this one
   repository with **Actions: Read and write** and nothing else.
2. Put your GitHub name into `dispatcher/wrangler.toml`.
3. In that folder run `npx wrangler secret put GITHUB_TOKEN`, then `npx wrangler deploy`.

## Every new season

Seasons start in January, May and September. Fill in the form again, and change the first `slug` and
`project_id` in `config.toml`. MiniBench needs no change, because `minibench` always means the current round.

## If it wins

Metaculus asks for a survey, proof of identity, nationality and residency, and either the code or a
description of the bot (this file can serve as one). It pays by bank transfer through Ramp. Prizes under
$50 are not paid out.

## How it works

1. **Find.** Lists the open questions of the contests in `config.toml` and drops those already done.
2. **Plan.** Chooses how much work a question gets from the free quota left today, and keeps some back for
   questions that have not opened yet.
3. **Research.** Reads the pages the question names and runs a first search. Then a model decides what else to
   look up: web search, news, Wikipedia, prediction markets, data series with their usual movement, single pages and a calculator.
4. **Forecast.** The researcher forecasts at the end of its own investigation. Other models read everything it
   found and forecast on their own, without seeing any other answer. For numbers and dates, about half of them
   may first calculate in Python, in Google's sandbox.
5. **Combine.** Takes the plain mean, inside limits that rule out extreme values.
6. **Submit.** Checks that the question is still open and not yet forecast, then sends forecast and comment together.
7. **Look back.** Once a week the bot's own forecasts and official scores on resolved questions are saved in
   `track_record/`, without any text of the questions.

### What stops it from doing harm

- **Money:** the limit is $0. Models that are not free are refused, and any reported cost stops the bot until a person changes `max_usd`.
- **Quota:** limits per minute, per day and per run. A model that reports a used-up daily quota is left alone until midnight Pacific.
- **Duplicates:** a saved list, the site's own record, a fresh check right before sending, and a check after any unclear answer. Only one run works at a time.
- **Weak forecasts:** without usable sources, or with fewer than 3 of 5 usable forecasts, it stays out and tries again later.
- **Leaks:** the logs of a public repository show no forecasts and no keys. Comments stay private until Metaculus opens them.
- **Hostile web pages:** page text is marked as untrusted, private network addresses are blocked, and the models can only look things up. Code that a model writes runs in Google's sandbox without internet access, never here, and no model can send anything.
- **Tournament rules:** it never reads other forecasts of the question, and it refuses to preview open tournament questions (`--dry-run`) unless told otherwise.

## Why it is built this way

**M** is Metaculus's own [bot template](https://github.com/Metaculus/metac-bot-template). **N** is the public
notebook of another bot maker, [No-Stream/metaculus-bot](https://github.com/No-Stream/metaculus-bot), read on
24 Dec 2026; that bot stood 15th of 277 in Summer 2026. Points are peer score points per question. The overall shape,
one research loop with numbered sources and a limit on lookups, is also what Metaculus's own
[guide for agentic bots](https://github.com/Metaculus/metac-bot-template/blob/main/docs/agentic_bot_spec.md) of 23 Dec 2026 advises.

| Choice | Reason |
|---|---|
| A research loop, not one prompt | Metaculus runs reference bots both ways. On the same 85 questions of Fall 2026, Gemini 3.8 Flash scored 12.1 points as an agent and -4.1 with one prompt and a news search, and the other six models showed the same gap (N, plan of 3 Dec 2026). The intervals are wide, and Metaculus's agent is not public and may have better tools |
| The researcher forecasts too, others only read | N moved to this layout in December 2026. One of the reasons was a heavy loss in which its researcher had read the right figure but passed on only part of it (decision 41) |
| Five forecasts per question | The template's own number (M). One bad answer then moves the result by a fifth at most |
| Mean, not the template's median | Each outcome keeps at least a fifth of what any of the five gave it, so one member that saw it coming limits the loss. A median can ignore the one that did the research. Published comparisons: level with the median on average, better on the worst tenth of numeric questions (N, decisions 40 and 42) |
| About half the forecasters calculate distributions in Python | The guide advises it over typed percentiles but gives no figures. So the other half still types them, and every comment shows who did what. If a model refuses the tool, it is asked without it |
| Yes/no kept within 2% and 98%, options at 1% or more | Being wrong at 0.1% costs about 300 points more than being wrong at 2%, while being right at 99.9% earns only about 2 points more than being right at 98%. N uses the same limits and took them from Preseen-Atlas, one of the best bots of Spring 2026 |
| At least 2% beyond each open bound | Going from 1% to 2% costs about 1 point when the answer lies inside the range and gains about 35 when it does not. That pays off if more than 1.4% of answers fall beyond a bound, and 1.3% to 3.7% did (all figures from N) |
| No fitted recalibration | On yes/no questions, corrections learned on past seasons lost 3.1 points per question on later ones, because the direction of the error keeps changing (N, decision 1) |
| No discussion between the models | A test on 58 resolved questions found no gain (N, decision 39) |
| Prices from thin markets are marked as weak | In a backtest by Mantic of 29 Sep 2026, a strong model beat market prices with less than about $10,000 traded (reported in N) |
| Staying out when research fails | A question without a forecast scores 0, while five of the seven one-prompt bots in the first row scored below 0 |

## What has been tested, and what has not

Run the tests with `pip install -r requirements-dev.lock && python -m pytest`. They use local stand-ins for
Metaculus and the model services, real recorded Metaculus, Polymarket and Manifold answers, and a separate copy of the
rules from Metaculus's published server code. The stand-in for Metaculus also hides the fields and refuses the requests
that its [API documentation](https://www.metaculus.com/api/) says the real gateway does. `tests/test_official_validators.py`
compares the results with Metaculus's own Python package when `forecasting-tools==0.3.8` is installed.

Twenty simulated fortnights with lost runs and small quotas gave 2,095 forecasts for 2,240 questions, with no duplicate
and no missing comment. With a reliable timer, 20 free requests per model and day were enough for 102 to 107 of 112
questions, and 50 were enough for all.

**Never run for real yet:** any call to Metaculus, Google (including the Python step), a search or data service, and the
GitHub workflows themselves. The place where this was built has no access to those sites. The first **Test run** is the real test.
The free quotas are not published either, so the numbers in `config.toml` are cautious guesses that the bot corrects as it goes.

No test can show how good this bot's forecasts are. Only resolved questions will.

## Good to know

- **Why public:** GitHub's free runners are unlimited for public repositories, while the free allowance for private ones is too small for this schedule. Nothing secret is in the code.
- **What leaves the bot:** question texts and public web pages go to Google, which may use free-tier requests to
  improve its products. The bot puts nothing about you into them.
- **Metaculus's data:** its terms allow automated access only through its API, which is all this bot uses. They also forbid
  using its questions, forecasts or scores to develop or evaluate models and algorithms without written permission. Ask first,
  with the form linked on the [API page](https://www.metaculus.com/api/), before building any such analysis.
- **Better models later:** Metaculus gives free credits for top models to bots with a track record, for example a top 5% MiniBench rank. New bots should not expect any.
- **Commands:** `python -m forecast_bot check`, `test`, `run`, `review`. Add `--dry-run` to `test` to see forecasts without sending them.
- **Mantic Crucible** (`series-2` in `config.toml`) uses the same interface but is switched off. Its entry terms have not been checked. If they turn out fine, it needs the secret `MANTIC_TOKEN` and `enabled = true`.

## Credits

MIT License. The interface and the idea of standardising distributions come from
[Metaculus's bot template](https://github.com/Metaculus/metac-bot-template) (MIT). The test fixtures come from
[forecasting-tools](https://github.com/Metaculus/forecasting-tools) and
[No-Stream/metaculus-bot](https://github.com/No-Stream/metaculus-bot) (both MIT). The server rules in the tests follow
[Metaculus's platform code](https://github.com/Metaculus/metaculus) (BSD 2-Clause).
