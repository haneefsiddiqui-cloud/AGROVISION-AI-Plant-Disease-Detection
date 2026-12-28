"""Three-model table and accuracy chart from real results."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from .config import ARCHS, REPORTS

rows = [json.loads((REPORTS / f"benchmark_{a}_metrics.json").read_text()) for a in ARCHS]
df = pd.DataFrame(rows).drop(columns=["history", "name"]).set_index("arch")
df.to_csv(REPORTS / "comparison.csv")
ax = (df.accuracy * 100).plot.bar(rot=0, figsize=(8, 5))
ax.bar_label(ax.containers[0], fmt="%.2f%%")
ax.set(title="Accuracy Comparison of Three Fine-Tuned Pretrained Models",
       xlabel="Model architecture", ylabel="Test accuracy (%)", ylim=(0, 105))
plt.tight_layout()
plt.savefig(REPORTS / "accuracy_comparison.png")
print(df.round(4).to_string(), "\nHighest accuracy:", df.accuracy.idxmax())
