# Local MLX lottery research

Run in Terminal from this folder on an Apple Silicon Mac with Metal access. Create a virtual environment with Python 3.13 and the pinned requirements.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_local.py
```

Open Dashboard.html in your browser. Setup uses the bundled research snapshot and generates local launch agent definitions without installing them. Training dates in the UI use file modification times, which may reflect checkout time on a new Mac. The training cutoff dates come from the checkpoint folders.

The repository contains numerical checkpoints, draw records and source code. The [oMLX chat release](https://huggingface.co/curia007/lotto-mlx) is hosted separately. Llama and Qwen chat weights, credentials, machine-specific settings and publishing state are excluded. The Hub release scripts are owner-specific. Do not run them to set up a fresh checkout. Run the optional local Llama assistant with `.venv/bin/python -m research.language_agent` after caching mlx-community/Llama-3.2-3B-Instruct-4bit. Without it, the local HTML dashboard supports keyword lookup.

## Run an experiment

Choose a new output directory each time. Omit the input path to generate synthetic draws. Omit --explain to skip the local LLM.

```sh
.venv/bin/python -m research --out experiment01 --explain --trials 2500
.venv/bin/python -m research history.csv --n 69 --k 5 --out experiment02 --explain
.venv/bin/python -m unittest -v
```

Use a UTF-8 CSV like demo/synthetic.csv. Append one row per date in strictly increasing order. Each row must contain k different integers from 1 through n. Exclude bonus balls. Keep game rules constant within each file. Defaults require at least 77 draws.

```csv
Date,N1,N2,N3,N4,N5,N6
2024-01-01,3,12,18,24,37,45
2024-01-03,5,11,21,29,33,42
```

## Six modules in research/

1. data.py validates dates and numbers and encodes unordered draws as binary vectors.
2. stats.py measures variance across ball counts and absolute deviation of total adjacent overlaps from the fair expectation. The two Monte Carlo p-values use upper tails with a plus-one correction. They are exploratory, unadjusted for multiple testing, and cannot establish randomness or predictive skill.
3. models.py trains an MLX LSTM and Transformer from scratch with binary cross entropy. A shared logit offset makes marginal probabilities sum to k. Weights are temporary.
4. simulation.py samples independent uniform subsets without replacement within each draw. Each trial matches the input history length. The demo uses 2,500 trials of 400 draws.
5. backtest.py splits the final --holdout 60 draws into --folds 3 consecutive blocks. Each network trains for --epochs 5 before each block using only earlier rows. Every prediction uses the previous --window 16 observed draws, including earlier results in the same block. The rolling baseline adds 20 uniform pseudo-draws. Reserve fresh data after tuning.
6. assistant.py uses the locally cached MLX Llama 3.2 3B Instruct 4-bit model offline. Pass --model /path/to/local/chat-model for another MLX chat checkpoint. Python writes the numeric comparisons. Review generated commentary independently.

## Outputs

report.json records settings, counts, tests and mean per-ball Brier and binary log loss. Lower is better for both. These scores evaluate marginal probabilities only. predictions.npz stores dates, actual, uniform, rolling, lstm and transformer arrays. Column zero represents ball 1. interpretation.md contains the optional research note. The demo uses seed 42. Fair independent draws have constant inclusion probability k/n.

## Powerball historical runs

[New York State Open Data](https://data.ny.gov/resource/d6yy-54nr.csv?$limit=5000) supplied sources/ny.csv. The snapshot includes older formats. prepare_history.py selects the 1,452 regular draws from October 7, 2015 through December 28, 2026, checks Wednesday and Saturday plus Monday from August 23, 2021, and separates the five white balls and one red ball. Power Play and Double Play are excluded. To rebuild, run .venv/bin/python prepare_history.py with both output CSVs absent.

Run both models with fresh output directories. The initial results are in powerball_white and powerball_red.

```sh
.venv/bin/python -m research history.csv --n 69 --k 5 --out white_repeat --explain
.venv/bin/python -m research powerball_red.csv --n 26 --k 1 --out red_repeat --explain
```

## Canada Lotto 6/49 historical run

Run from the project directory with a fresh output name.

```sh
.venv/bin/python -m research canada649/history.csv --out canada649_repeat --explain
```

The canada649 folder contains the initial historical run. Omitting canada649/history.csv still runs a synthetic experiment.

The 4,480 regular draws in canada649/history.csv cover June 12, 1982 through December 26, 2026. [Mark Kruger's unofficial archive](https://github.com/MarkKruger12/lotto-649-historical-dataset) supplied sources/canada.csv through December 12. [Lottery Post](https://www.lotterypost.com/results/wc/lotto649) supplied the four later draws in sources/december.csv. December 12 matched across both sources. Seven dates from July through September 2025 matched the [WCLC archive](https://www.wclc.com/display-on/display-on-downloads/lotto-649-since-inception.htm). Other outcomes have not been independently verified.

prepare_canada.py rebuilds canada649/history.csv from these local snapshots only when the output is absent. It checks all Saturdays plus Wednesdays starting September 11, 1985, validates the bonus and main balls, rejects conflicting duplicates and exports sorted main balls only. This is a fixed snapshot. No automatic updates are scheduled.

## Automatic Powerball updates

The per-user macOS LaunchAgent local.powerball.mlx starts at login and at minutes 05, 20, 35 and 50 each hour. It checks the due date in Eastern time after 11 pm Monday, Wednesday and Saturday. If current, it skips network and training. Keep this folder and its virtual environment in place. A sleeping or offline Mac catches up on a later run, combining missed draws in one training run.

The job downloads NY Open Data into staging, validates the draw schedule and historical prefix, and trains six fresh MLX checkpoints on the full data (16 draws, 5 epochs, seed 42). It saves dated versions under updates/ and points updates/latest to the current set. The original backtests remain fixed. Inspect powerball-update.log for errors. Historical corrections require manual review. To check manually run .venv/bin/python update_powerball.py.

To suspend until next login, run launchctl bootout gui/$(id -u)/local.powerball.mlx. To resume, run launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.powerball.mlx.plist.

## Live forecast tracking

After each successful refresh, the job saves the next scheduled draw's forecasts in updates/YYYY-MM-DD/forecast.json (folder date is the last training draw). Each network contributes its five highest white probabilities and highest red probability. Forecasts are timestamped and retained. If the next draw has already reached 10:59 PM Eastern, it is skipped. Missed predictions are never backfilled.

updates/predictions.csv pairs forecasts with results by draw date. Pending rows have blank scores. updates/accuracy.csv summarizes scored draws per network. White matches range from 0 to 5, red hit rate from 0 to 1. All-six counts require both. Brier scores average squared error across all balls of each color, lower is better. Uniform reference scores are 0.067213 white and 0.036982 red. Retain dated forecast folders to preserve the track record.

## Dashboard

Open Powerball.html in a browser. The updater rebuilds this standalone page when predictions.csv changes. The open page reloads every minute. The historical charts use the original 60 holdout draws and stay separate from live tracking. The default switches to live after the first scored draw. Use .venv/bin/python -m research.dashboard to rebuild manually.

### Ensemble

Each forecast also includes a 50/50 arithmetic mean of the LSTM and Transformer marginal probabilities, calculated separately for each white and red ball before ranking. Ties favor lower numbers. The same calculation uses saved out-of-sample probabilities for the historical dashboard. Identical picks can have different Brier scores. The ensemble requires no additional checkpoint.

### Dynamic ensemble

For each color independently, use the last 20 available paired forecasts with known results. Historical walk-forward scoring starts at 50/50 and uses only earlier outcomes. Live forecasts initially use the saved historical holdout, replacing it with actual live forecasts as they settle. For LSTM probabilities A, Transformer probabilities B and outcomes Y, minimize squared error for B + w(A-B), shrink the fitted weight toward 0.5 by multiplying its displacement by n/(n+10), then clip to [0.2, 0.8]. Identical probabilities default to equal weights. Each dated forecast stores dynamic_lstm_weights. Transformer receives the remainder. The dashboard comparison shows dynamic minus fixed, with red hit rate differences in percentage points.

The weight charts share the Live results and Historical backtest controls with the accuracy charts. Hover over a draw to inspect both weights. The last live point can be pending. Only scored draws contribute to accuracy. Historical weights are reconstructed using prior results and live weights come from the saved forecast for each draw.

### Powerball MLP

The updater saves white_mlp.safetensors and red_mlp.safetensors alongside the LSTM and Transformer in updates/latest. Each MLP uses 16 flattened draws, two hidden layers (64 and 32 ReLU units), and one logit per number. The MLP is tracked separately. Both blends still use LSTM and Transformer only. The dashboard loads its three-fold 60-draw MLP holdout from powerball_white/mlp_holdout.npz and powerball_red/mlp_holdout.npz. All 25 white balls are distinct per draw. Red picks are also unique per draw. First choices are reserved and later duplicates take the highest-ranked free red number in display order.

For Powerball, the Hungarian algorithm assigns five white balls per model with no repeats across all 25 slots, maximizing the combined model scores. This selection rule applies to live picks and historical match counts. The original probabilities still determine Brier scores and dynamic weights.

## Latest model folders

Models/Powerball, Models/Idaho Pick 3 Day and Models/Idaho Pick 3 Night contain relative symbolic links to the latest trained weights. Each job switches its own latest pointer after training. Dated archives remain in place. Treat the links as read-only because editing a linked file changes the archived weights. To export standalone copies, use cp -RL Models /path/to/new-folder.

## Combined dashboard

Open [Dashboard.html](Dashboard.html) locally. Powerball and Idaho publish summaries to updates/overview.json under a shared lock and rebuild the page whenever either detail dashboard updates. The browser reloads every minute. The accuracy selector switches between settled live forecasts and historical holdouts. Training time is the checkpoint modification time in America/Boise. The training cutoff comes from the dated checkpoint folder. To rebuild both summaries offline, run .venv/bin/python -m research.dashboard followed by .venv/bin/python -m idaho.run --local from this folder.

## Plain-English prediction assistant

Open http://127.0.0.1:18743/ on this Mac. The local.drawtracker.assistant login job runs research.language_agent. The cached MLX Llama 3.2 3B Instruct 4-bit model loads on first question and classifies the requested action offline. The dashboard grammar selects games, sessions, models and accuracy scope. Answers use only the current dashboard snapshot. Questions do not trigger new draws, training or ticket purchases. The standalone HTML falls back to keyword matching if the browser blocks local requests.

Try “Show all Powerball predictions”, “What about Idaho Night?”, “When was the Powerball MLP trained?” and “Show Idaho Day live accuracy”. Use Clear to reset the game context. Backtest is the initial accuracy scope. The assistant supports latest forecasts and results, not arbitrary date queries.

## Hugging Face MLX snapshot

Run .venv/bin/python -B export_hf.py from the project root after retraining to rebuild Models/lotto-mlx and the portable Models/lotto-mlx.zip. This standalone export is separate from the automatically updated checkpoint links. It includes example inputs and no assistant weights. Run .venv/bin/python -B Models/lotto-mlx/example.py for offline inference.

## oMLX Chat

Select lotto-mlx in oMLX and start a new chat. Local model files are at ~/.omlx/models/curia007/lotto-mlx. The Qwen3 chat template includes a snapshot of the published results and active predictions from updates/overview.json. The model is a language interface, not a live database. Use the dashboard for date queries and check numbers against the saved picks. If the model stays loaded across updates, unload and reload it and start a fresh chat. Other machines must refresh their local download. The chat and numerical weights use different architectures. Do not import the standalone numerical ZIP as a chat model.

## Public Hugging Face updates

The local.lotto.mlx.sync LaunchAgent watches the two prediction CSVs and checks every five minutes while logged in. It compares the dates and content of 12 checkpoints with updates/hf-sync.json. When they change it rebuilds the combined model and verifies local inference before updating forecast/weights.safetensors, forecast/params.json, example_inputs.json and the two Qwen3 template files at https://huggingface.co/curia007/lotto-mlx. It uses the signed-in Hugging Face account. No token is stored in the project. Network outages and busy trainers can delay sync until the next check. While offline multiple changes can be combined into one snapshot.

The sync stops on an unexpected account, non-public repository, or unrecognized remote commit. Review updates/hf-sync.log for errors. Keep updates/hf-sync.json for revision tracking. Changes to the Python loader or model card require a separate reviewed release. To manually check for changes run .venv/bin/python -B sync_hf.py. To pause until next login run launchctl bootout gui/$(id -u)/local.lotto.mlx.sync. To resume run launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.lotto.mlx.sync.plist.
