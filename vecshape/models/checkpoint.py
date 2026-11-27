import json

import torch
from safetensors.torch import load_file


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(model_type, config, path):
    with torch.device("meta"):
        model = model_type(**config)
    weights = load_file(path)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)
