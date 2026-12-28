"""Unpack all dataset parts in this folder. Run from the project root: python extract_data.py"""
import zipfile
from pathlib import Path

for part in sorted(Path(".").rglob("*_part*.zip")):
    zipfile.ZipFile(part).extractall("data/PlantVillage-Dataset")
    print("Extracted", part.name)
