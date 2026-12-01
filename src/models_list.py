"""Liste des modèles CNN du papier REFINED-BIAS (Table C / Annexe D.1)
et leurs URLs exactes de téléchargement des poids pré-entraînés ImageNet-1k.
"""

from __future__ import annotations

PAPER_CNN_MODELS: dict[str, dict[str, object]] = {
    # --- BagNet (RF borné par construction : 9, 17, 33 px) ---
    "bagnet9": {
        "url": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet8-34f4ccd2.pth.tar",
        "source": "bagnet",
        "timm_name": None,
        "family": "bagnet",
        "recipe": "official",
        "paper_rf": 9,
    },
    "bagnet17": {
        "url": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet16-105524de.pth.tar",
        "source": "bagnet",
        "timm_name": None,
        "family": "bagnet",
        "recipe": "official",
        "paper_rf": 17,
    },
    "bagnet33": {
        "url": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet32-2ddd53ed.pth.tar",
        "source": "bagnet",
        "timm_name": None,
        "family": "bagnet",
        "recipe": "official",
        "paper_rf": 33,
    },
    # --- AlexNet (RF moyen, grands noyaux initiaux 11x11 / 5x5) ---
    "alexnet": {
        "url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "source": "torchvision",
        "timm_name": None,
        "family": "alexnet",
        "recipe": "tv1",
        "paper_rf": 167,
    },
    # --- VGG (empilement de 3x3 sans skip-connections) ---
    "vgg11_bn": {
        "url": "https://download.pytorch.org/models/vgg11_bn-6002323d.pth",
        "source": "torchvision",
        "timm_name": "vgg11_bn.tv_in1k",
        "family": "vgg",
        "recipe": "tv1",
        "paper_rf": 150,
    },
    "vgg16": {
        "url": "https://download.pytorch.org/models/vgg16-397923af.pth",
        "source": "torchvision",
        "timm_name": "vgg16.tv_in1k",
        "family": "vgg",
        "recipe": "tv1",
        "paper_rf": 212,
    },
    "vgg16_bn": {
        "url": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth",
        "source": "torchvision",
        "timm_name": "vgg16_bn.tv_in1k",
        "family": "vgg",
        "recipe": "tv1",
        "paper_rf": 212,
    },
    "vgg19_bn": {
        "url": "https://download.pytorch.org/models/vgg19_bn-c79401a0.pth",
        "source": "torchvision",
        "timm_name": "vgg19_bn.tv_in1k",
        "family": "vgg",
        "recipe": "tv1",
        "paper_rf": 268,
    },
    # --- ResNet (ancrage du papier, variation de profondeur et de RF) ---
    "resnet18": {
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "source": "torchvision",
        "timm_name": "resnet18.tv_in1k",
        "family": "resnet",
        "recipe": "tv1",
        "paper_rf": 435,
    },
    "resnet34": {
        "url": "https://download.pytorch.org/models/resnet34-b627a593.pth",
        "source": "torchvision",
        "timm_name": "resnet34.tv_in1k",
        "family": "resnet",
        "recipe": "tv1",
        "paper_rf": 899,
    },
    "resnet50": {
        "url": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "source": "torchvision",
        "timm_name": "resnet50.tv_in1k",
        "family": "resnet",
        "recipe": "tv1",
        "paper_rf": 427,
    },
    "resnet101": {
        "url": "https://download.pytorch.org/models/resnet101-63fe2227.pth",
        "source": "torchvision",
        "timm_name": "resnet101.tv_in1k",
        "family": "resnet",
        "recipe": "tv1",
        "paper_rf": 971,
    },
    "resnet152": {
        "url": "https://download.pytorch.org/models/resnet152-394f9c45.pth",
        "source": "torchvision",
        "timm_name": "resnet152.tv_in1k",
        "family": "resnet",
        "recipe": "tv1",
        "paper_rf": 1451,
    },
    # --- InceptionV3 (multi-échelles, RF très large, plus fort Shape-Sens des CNN du papier) ---
    "inception_v3": {
        "url": "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth",
        "source": "torchvision",
        "timm_name": "inception_v3.tv_in1k",
        "family": "inception",
        "recipe": "tv1",
        "paper_rf": 1311,
    },
}

# Dictionnaire simple {nom_du_modele: url_de_telechargement}
MODEL_URLS: dict[str, str] = {
    name: str(info["url"]) for name, info in PAPER_CNN_MODELS.items()
}
