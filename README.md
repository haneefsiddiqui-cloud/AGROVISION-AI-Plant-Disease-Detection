# AgroVision AI

Plant identification, crop-specific disease diagnosis and farmer guidance from a leaf photo.

```
photo -> blur check -> plant model -> confidence gate -> crop disease model -> advisor
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/PlantVillage-Dataset
```

## Train and run
```bash
python -m agrovision.data --per-class 500   # EDA, cleaning, subset, split
python -m agrovision.train --task plant
python -m agrovision.train --task crops
for a in mobilenet_v3 efficientnet_b0 resnet50; do
  python -m agrovision.train --task benchmark --arch $a
done
python -m agrovision.compare
streamlit run app.py
```
A GPU is strongly recommended (Google Colab works). For AI advice, copy `.env.example`
to `.env` and add your API key. Without a key, built-in general guidance is used.

## Results
Not yet measured. Add your own numbers from `reports/comparison.csv`.

## Limitations
- Blueberry, Orange, Raspberry, Soybean and Squash have only one class in PlantVillage,
  so the app identifies them but gives no diagnosis.
- Unknown plants are caught only by a confidence threshold, which can fail.
- The split groups images by visual hash; it does not guarantee leaf-level separation.
- PlantVillage is mostly lab-style photos, so accuracy on field photos will likely be lower.

## Still to do
Deployment URL, field testing, Grad-CAM, multilingual and voice support, farmer feedback.
