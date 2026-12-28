from pathlib import Path

DATA_DIR = Path("data/PlantVillage-Dataset/raw/color")
SPLITS = Path("data/splits.csv")
MODELS = Path("models")
REPORTS = Path("reports")
ARCHS = ("mobilenet_v3", "efficientnet_b0", "resnet50")
PLANT_THRESHOLD = 0.80
DISEASE_THRESHOLD = 0.70
BLUR_THRESHOLD = 40.0  # tune on your own phone photos


def plant_of(label: str) -> str:
    """'Corn_(maize)___Common_rust_' -> 'Corn'."""
    return label.split("___")[0].split("_(")[0].split(",")[0]
