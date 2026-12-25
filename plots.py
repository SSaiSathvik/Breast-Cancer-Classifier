"""Regenerate the evaluation figure from the archived numerical outputs."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from dataset import RESULTS

plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "wdbc", "font.size": 10,
                     "text.color": "#152942", "axes.labelcolor": "#344960",
                     "xtick.color": "#405266", "ytick.color": "#405266"})
report = json.loads((RESULTS / "metrics.json").read_text())
p = np.loadtxt(RESULTS / "predictions.csv", delimiter=",", skiprows=1)
h = np.loadtxt(RESULTS / "history.csv", delimiter=",", skiprows=1)
fig, panels = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
fig.set_constrained_layout_pads(wspace=.07, hspace=.07)
colors = ["#006e77", "#99470e"]
for ax in panels.flat:
    ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
    ax.grid(color="#e1e8ee", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
cm, loss, roc, pr = panels.flat
m = report["keras"]
cm.grid(False)
cm.set(xlim=(0, 2), ylim=(2, 0), xlabel="Predicted class", ylabel="Actual class")
cm.set_xticks([.5, 1.5], ["Benign", "Malignant"])
cm.set_yticks([.5, 1.5], ["Benign", "Malignant"])
for k, key in enumerate(["tn", "fp", "fn", "tp"]):
    row, col = divmod(k, 2)
    color = "#006e77" if row == col else "#fae9dd"
    cm.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=color, ec="white", lw=3))
    cm.text(col+.5, row+.5, str(m[key]), ha="center", va="center", fontsize=23,
            weight="bold", color="white" if row == col else "#853907")
for i, label in enumerate(["Training", "Validation"]):
    loss.plot(h[:, 0], h[:, i+1], color=colors[i], label=label, lw=2)
loss.axvline(report["best_epoch"], ls=":", color="#47576b", label="Selected epoch")
loss.set(xlabel="Epoch", ylabel="Binary cross-entropy")
roc.plot([0, 1], [0, 1], ":", color="#96a0ab")
for i, (name, key) in enumerate([("Keras", "keras"), ("Logistic", "logistic")]):
    fpr, tpr, _ = roc_curve(p[:, 1], p[:, i+2])
    precision, recall, _ = precision_recall_curve(p[:, 1], p[:, i+2])
    style = dict(color=colors[i], lw=2, ls=["-", "--"][i])
    roc.plot(fpr, tpr, label=f"{name} AUC {report[key]['roc_auc']:.4f}", **style)
    pr.step(recall, precision, where="pre",
            label=f"{name} AP {report[key]['average_precision']:.4f}", **style)
roc.set(xlabel="False positive rate", ylabel="True positive rate")
pr.set(xlabel="Recall", ylabel="Precision")
for ax, title in zip(panels.flat, ["Keras predictions · 114 test cases", "Loss by epoch",
                                    "ROC curve", "Precision–recall curve"]):
    ax.set_title(title, loc="left", weight="bold", pad=12)
    if ax is not cm:
        ax.legend(frameon=False, loc="upper right" if ax is loss else ("lower right" if ax is roc else "lower left"))
fig.savefig(RESULTS / "evaluation.svg", metadata={"Date": None})
