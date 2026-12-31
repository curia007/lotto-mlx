# Idaho Pick 3

Open [Idaho.html](Idaho.html) in a browser. Choose Day or Night and historical or live results. The page reloads every minute. Each session trains from its own daily series starting January 1, 2025. history.csv separates the three digit positions. Read Pick and Actual in predictions.csv as text to retain leading zeros.

The [Idaho Lottery archive](https://www.idaholottery.com/drawgame/history/pick-3) supplies results. Repeated identical rows are collapsed. Missing or ambiguous entries on October 10–12 and November 9–10, 2026 use the [Lottery Post calendar](https://www.lotterypost.com/results/id/pick3/calendar). The importer rejects new gaps, conflicts and revisions. See update.log if updates stop.

The launch agent local.idaho.pick3 runs at login and at minutes 02, 17, 32 and 47. It checks the archive only when an Idaho draw is due. The Mac must be logged in, awake and online. After downtime it catches up to the newest results and skips forecasts past the cutoff. Run from the parent project with .venv/bin/python -m idaho.run or add --local to rebuild from the cached archive. Stop with launchctl bootout gui/$(id -u)/local.idaho.pick3 and resume with launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.idaho.pick3.plist.

## Evaluation

The LSTM and Transformer use 16 prior same-session draws, 30 one-hot inputs, three independent ten-way softmax outputs and five training epochs. Each session's original 60-draw holdout uses networks trained before the holdout and observed prior draws as inputs. The fixed blend averages probabilities. The dynamic blend fits a separate weight for each position using up to 20 earlier scored draws, initially from the backtest. The fit shrinks toward equal weights and limits each component to 20–80%.

The forecast uses the highest probability digit per position. Exact hits require all three in order. Position accuracy counts individual digits in the right place. Brier scores average squared errors over 30 indicators (uniform 0.09). Results are descriptive. The dated Day and Night directories contain model checkpoints and eligible next-draw forecasts. Keep these directories for live tracking.

## Day vs Night

The comparison view opens by default. Use the session buttons for individual forecasts. The comparison tables show first, second and third digit accuracy, overall position accuracy, and exact matches divided by scored draws. Paired charts share date ranges and vertical scales. Hover for model values on overlapping lines. Pending draws appear only in the weight charts. Choose Live results for prospective records or Historical backtest for the original holdouts.

## Fifth predictor

MLP replaces the Frequency rule. Day and Night each have a separately trained DigitMLP in mlp.py. A flattened 16-draw input feeds 64 and 32 ReLU units and 30 logits. Training uses five epochs of Adam and three categorical cross-entropy targets per draw. The updater reloads each dated mlp.safetensors checkpoint and verifies its output before saving mlp.json. For inference use idaho.mlp.infer(checkpoint, idaho.run.encode(values)) with chronological three-character strings for the same session.

The dashboard uses a separate holdout fit for each session, with the final 60 draws excluded from training. The original Night Frequency forecast and selection are archived. forecast_mlp.json preserves the first four picks and records the pre-draw replacement of the fifth. Subsequent forecasts use forecast.json. All five picks must be distinct. For duplicates, later models use their highest-ranked available combination. Brier scores use unmodified probabilities.
