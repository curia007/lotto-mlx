"""Trainable position classifier for a 16-draw Pick 3 window."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np


class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(480,64), nn.ReLU(),
                                    nn.Linear(64,32), nn.ReLU(), nn.Linear(32,30))

    def __call__(self, x):
        return self.layers(x.reshape(-1,480))


def infer(checkpoint, history):
    if len(history)<16:
        raise ValueError("Need 16 encoded draws")
    model=DigitMLP()
    model.load_weights(str(checkpoint))
    model.eval()
    logits=model(mx.array(history[-16:])).reshape(3,10)
    return np.array(mx.softmax(logits,axis=-1))
