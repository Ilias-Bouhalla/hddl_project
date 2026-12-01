"""
Ce script charge les focntions de Refined Bias, et teste sur
Resnet50 pour vérifier que les résultats obtenue correspondent
aux résultats annoncés dans le papier.

"""


import os
import sys
from pathlib import Path

import torch

RB_DIR = Path(__file__).resolve().parent.parent / "third_party" / "refined-bias" / "refined_bias"
sys.path.insert(0, str(RB_DIR))
os.chdir(RB_DIR)

from utils import load_dataset, load_model, mrr_acc, set_class_mappings


def get_model_list(target="arch"):
    return ["resnet50"]


def eval_dataset(dataset_name, device, batch_size=32, num_workers=4):
    id_to_class, class_mapping = set_class_mappings(dataset_name)
    model_names = get_model_list(target="arch")
    data_loader = load_dataset(
        dataset=dataset_name,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    gt_label = []
    model_prediction_ranks = {}

    for model_name in model_names:
        model = load_model(model_name, "torchvision", device=device)
        model_prediction_ranks[model_name] = []

        for images, targets, _ in data_loader:
            with torch.no_grad():
                logits = model(images.to(device))
                probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                if model_name == model_names[0]:
                    gt_label.extend(targets)
            model_prediction_ranks[model_name].extend(class_mapping(probs))

    model_prediction_ranks = {
        name: [[id_to_class.get(item, item) for item in arr] for arr in ranks]
        for name, ranks in model_prediction_ranks.items()
    }
    return mrr_acc(model_prediction_ranks, gt_label)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for dataset_name in ("refined_bias_shape", "refined_bias_texture"):
        scores = eval_dataset(dataset_name, device)
        print(f"{dataset_name} | resnet50 : {scores['resnet50']['score']:.4f}")


if __name__ == "__main__":
    main()
