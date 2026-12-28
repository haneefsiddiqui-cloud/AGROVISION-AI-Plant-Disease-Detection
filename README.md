# 🌿 AgroVision AI

Upload a leaf photo to identify the plant, check for disease and get farmer guidance.

```
photo -> blur check -> plant model -> confidence gate -> crop disease model -> advisor
```

## Features
- Plant identification and crop-specific disease classifiers (PyTorch transfer learning)
- Comparison of MobileNetV3, EfficientNetB0 and ResNet50
- Confidence thresholds for unknown or uncertain predictions
- AI advisor with built-in offline fallback
- Streamlit app with report download and consent-based history saving

## Dataset
A balanced subset of the public PlantVillage dataset: 14 plants, 38 classes, 150 images per class in each of three versions (17,100 JPG files). Training uses the **color** images only.

**Download the color images:** [Part 1](color_part01.zip) · [Part 2](color_part02.zip) · [Part 3](color_part03.zip) · [Part 4](color_part04.zip) · [Part 5](color_part05.zip)14 plants, 38 classes, 150 images per class in each of three versions (17,100 JPG files).
Training uses the **color** images only.

| Item | Color images |
|---|---|
| Scanned | 5,700 |
| Corrupt | 0 |
| Exact duplicates removed | 1 |
| Train / validation / test | 3,989 / 855 / 855 |
| Image size | 256 × 256, resized to 224 × 224 |

| Plant | Classes |
|---|---|
| Tomato | 10 |
| Apple, Corn, Grape | 4 each |
| Potato | 3 |
| Cherry, Peach, Pepper, Strawberry | 2 each |
| Blueberry, Orange, Raspberry, Soybean, Squash | 1 each |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
The dataset is stored as zip parts. After installing, unpack them with:
```bash
python extract_data.py
```
Images are placed in `data/PlantVillage-Dataset/raw/`.

## Train and run
```bash
python -m agrovision.data                   # analysis, cleaning, split
python -m agrovision.train --task plant
python -m agrovision.train --task crops
python -m agrovision.train --task benchmark --arch mobilenet_v3
python -m agrovision.train --task benchmark --arch efficientnet_b0
python -m agrovision.train --task benchmark --arch resnet50
python -m agrovision.compare
streamlit run app.py
```
A GPU is recommended. For AI advice, copy `.env.example` to `.env` and add your API key.

## Project structure
```
agrovision/   data, models, training, comparison, routing, advisor
app.py        Streamlit app
tests/        unit tests (run: python -m pytest)
```

## Results
Models have not been trained yet. Results will be added from `reports/comparison.csv`.


- Plants have unequal image totals (Tomato 1,500, Blueberry 150), which may bias plant identification.
- Unknown plants are caught only by a confidence threshold, which can fail.
- The split groups images by visual hash and does not guarantee leaf-level separation.
- Images are mostly lab-style, so accuracy on field photos will likely be lower.

## Disclaimer
An image-based prediction is not a substitute for professional agricultural diagnosis.
