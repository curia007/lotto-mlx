---
library_name: mlx
pipeline_tag: text-generation
license: apache-2.0
base_model: curia007/lottery-chat
tags:
- mlx
- qwen3
- time-series
---

# Lotto MLX for oMLX Chat

The repository root contains a genuine Qwen3-4B 4-bit MLX chat model from [curia007/lottery-chat](https://huggingface.co/curia007/lottery-chat), based on [mlx-community/Qwen3-4B-4bit](https://huggingface.co/mlx-community/Qwen3-4B-4bit). The modified chat template provides the latest saved forecasts and published results for Powerball and Idaho Pick 3 Day and Night. The language model weights are unchanged. This release uses the Apache 2.0 license for the Qwen3 files.

## oMLX

Download the current main revision into a fresh model folder and load lotto-mlx. Start a new conversation using the bundled chat template. Try “Show the five Powerball predictions” or “What are the Idaho Pick 3 Night picks?”

The prompt contains a dated snapshot. Refresh the download and reload the model for new results. This chat model cannot fetch live data, run the numerical models, or access your dashboard. It can miscopy or invent numbers. Check the snapshot and draw date. Forecasts have no demonstrated advantage over chance.

## Numerical inference

The original twelve MLX networks are preserved separately under forecast/ with a Python loader at the root. Run example.py from the complete repository with requirements.txt installed on Apple Silicon. The original numerical-only release is available at revision dd878420db2bbcee9055564a4dbbe8779e245a72. See FORECAST.md for training details and data sources. The example windows are historical inputs, not proof of predictive skill.
