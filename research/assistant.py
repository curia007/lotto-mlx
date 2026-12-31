import os
from pathlib import Path


def explain(report, model_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    if model_path is None:
        root = Path.home()/".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots"
        model_path = next(root.glob("*/model.safetensors"), root).parent
    if not (model_path/"config.json").is_file():
        raise ValueError("Supply --model pointing to a local MLX chat model directory")
    from mlx_lm import load, generate
    model, tokenizer = load(str(model_path.resolve()))
    scores = report["scores"]
    baseline = scores["uniform"]["brier"]
    lines = [f'# {report["source"].capitalize()} research note',
             f'Uniform Brier score {baseline:.6f}. Lower scores are better.', '']
    for name in ("rolling", "lstm", "transformer"):
        value = scores[name]["brier"]
        lines.append(f"- {name} scored {value:.6f} ({value-baseline:+.6f} versus uniform).")
    lines.extend(["", "These differences are descriptive. The simulations test draw properties, not model skill.",
                  "", "## Local model commentary", ""])
    prompt = tokenizer.apply_chat_template([{"role":"user","content":
        f"Data source {report['source']}, holdout {report['settings']['holdout']} draws. In two sentences explain why this lottery backtest cannot guarantee "
        "future predictive skill and how to check generalization. No headings or figures."}],
        tokenize=False, add_generation_prompt=True)
    lines.append(generate(model, tokenizer, prompt=prompt, max_tokens=180))
    return "\n".join(lines)
