---
library_name: mlx
tags:
- mlx
- time-series
- model_hub_mixin
- safetensors
---

# Lotto MLX

A custom MLX time-series model for research on Powerball and Idaho Pick 3. A single Safetensors file contains twelve neural networks. See config.json for the training cutoff of each series and the exported ensemble weights. This is a local snapshot. It does not retrieve new results or update itself.

## Run locally

Use an Apple Silicon Mac with Metal available. Tested with Python 3.13. From the extracted model folder, run

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python example.py
```

## Python API

Use the included custom class from this folder. It implements Hugging Face ModelHubMixin. It is a numerical model and requires its own loader, independent of Transformers AutoModel or mlx-lm text generation.

```python
import json
from pathlib import Path
from lotto_mlx import LottoMLX

model = LottoMLX.from_pretrained(".", local_files_only=True)
inputs = json.loads(Path("example_inputs.json").read_text())
print(model.powerball(inputs["powerball"])["mlp"]["white"]["picks"])
print(model.pick3("night", inputs["night"])["dynamic"]["pick"])
print(model.pick3("day", inputs["day"])["lstm"]["pick"])
```

If you later host these files on the Hub, import the included code locally and pass the repository ID and a pinned revision to LottoMLX.from_pretrained. Only the weights and configuration are fetched by the loader. Keep the Python modules from the same version.

## Inputs and outputs

Supply at least 16 consecutive draws in chronological order. Only the last 16 are used. For Powerball, pass rows of five distinct integers from 1 to 69 followed by one red integer from 1 to 26. For Pick 3, pass strings such as "007" from one session only. The included example contains the final training windows. Outputs describe the next step after those windows. They are not timestamped live forecasts.

Each series has an LSTM, Transformer and MLP. Training used five epochs with Adam. Powerball models use binary cross-entropy and a shared logit adjustment for the expected ball count. Idaho networks use categorical cross-entropy per position. Fixed and dynamic blends combine LSTM and Transformer probabilities. The dynamic weights are frozen at export. Override them using weights={"white": 0.5, "red": 0.5} or a list of three LSTM weights for Idaho.

Powerball returns per-model white and red picks and marginal probabilities. Assignment produces 25 distinct white balls and five distinct red balls across the five outputs. Pick 3 returns five distinct sequences and per-position probabilities. Uniqueness can change individual selections. No training runs during inference.

## Provenance and limitations

The local training pipeline uses [New York State Powerball records](https://data.ny.gov/Government-Finance/Lottery-Powerball-Winning-Numbers-Beginning-2010/d6yy-54nr/about_data) from October 2015 and [Idaho Lottery records](https://www.idaholottery.com/drawgame/history/pick-3) from January 2025 with selected gaps checked against the [Lottery Post calendar](https://www.lotterypost.com/results/id/pick3/calendar). Neither training nor evaluation establishes a reliable advantage over chance. Do not treat the probabilities as calibrated betting advice. This package does not include the dashboard, historical archive, scheduled training jobs or the separate Llama language assistant.
