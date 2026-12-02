"""Inspect the installed YOLO26n graph in pretrained and two-class form."""
import argparse
import json
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import get_flops


def shapes(value):
    if torch.is_tensor(value):
        return list(value.shape)
    if isinstance(value, dict):
        return {key: shapes(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [shapes(item) for item in value]
    return type(value).__name__


def inspect(model, size):
    features = {}
    hooks = [
        layer.register_forward_hook(lambda _, inputs, output, index=index:
                                    features.update({index: shapes(output)}))
        for index, layer in enumerate(model.model[:-1])
    ]
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.args = DEFAULT_CFG
    model.end2end = True
    with torch.inference_mode():
        model.train()
        training = shapes(model(torch.zeros(1, 3, size, size)))
        model.eval()
        inference = shapes(model(torch.zeros(1, 3, size, size)))
    for hook in hooks:
        hook.remove()
    criterion = model.init_criterion()
    return {
        "input": [1, 3, size, size],
        "classes": model.model[-1].nc,
        "end_to_end": model.model[-1].end2end,
        "reg_max": model.model[-1].reg_max,
        "top_level_blocks": len(model.model),
        "all_modules_including_root": len(list(model.modules())),
        "leaf_modules": sum(not list(m.children()) for m in model.modules()),
        "conv2d": sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()),
        "parameters": parameters, "trainable_parameters": trainable,
        "gflops": get_flops(model, size),
        "criterion": type(criterion).__name__,
        "loss_names": getattr(criterion.one2one, "loss_names", None),
        "training_output": training, "inference_output": inference,
        "blocks": [{"index": i, "from": layer.f, "type": type(layer).__name__,
                    "feature_shape": features.get(i)} for i, layer in enumerate(model.model)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("data/yolo26n.pt"))
    parser.add_argument("--data", type=Path, default=Path("results/audit_curated/dataset.yaml"))
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--out", type=Path, default=Path("results/architecture.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    pretrained = YOLO(args.weights).model.float()
    # The loader freezes checkpoint parameters for inference. Training rebuilds the graph.
    pretrained.requires_grad_(True)
    names = yaml.safe_load(args.data.read_text())["names"]
    transfer = DetectionModel(pretrained.yaml, nc=len(names), verbose=False)
    transfer.names = dict(enumerate(names)) if isinstance(names, list) else names
    transfer.load(pretrained, verbose=False)
    data = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "transfer_names": transfer.names, "pretrained": inspect(pretrained, args.imgsz), "transfer": inspect(transfer, args.imgsz)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
