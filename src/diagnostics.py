"""
Diagnostic script: Feature-Target relationship analysis for TempSense.
Answers: Is there a linear signal in the sensor data, or is the model
correctly converging to a mean predictor because the data has no signal?
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── Load & split (same logic as main.py) ──────────────────────────────
data = np.genfromtxt("data/raw/Data.csv", delimiter=",", skip_header=1)
np.random.seed(42)
np.random.shuffle(data)

y = data[:, 0]
X = data[:, 1:]
feature_names = [f"Sensor{i}" for i in range(1, X.shape[1] + 1)]

# ── 1. Correlation matrix ─────────────────────────────────────────────
corr_matrix = np.corrcoef(data.T)  # includes Temperature as row/col 0
labels = ["Temperature"] + feature_names

print("=" * 60)
print("DIAGNOSTIC REPORT – Feature / Target Relationships")
print("=" * 60)

print("\n▸ Pearson Correlation Matrix:")
header = f"{'':>12}" + "".join(f"{l:>12}" for l in labels)
print(header)
for i, row_label in enumerate(labels):
    row = f"{row_label:>12}" + "".join(f"{corr_matrix[i, j]:>12.4f}" for j in range(len(labels)))
    print(row)

# ── 2. Per-feature statistics ─────────────────────────────────────────
print("\n▸ Per-Feature Correlation with Temperature:")
correlations = []
for i, name in enumerate(feature_names):
    r = np.corrcoef(X[:, i], y)[0, 1]
    correlations.append(r)
    signal = "WEAK" if abs(r) < 0.1 else ("MODERATE" if abs(r) < 0.5 else "STRONG")
    print(f"  {name}: r = {r:+.6f}  [{signal}]")

max_r = max(abs(c) for c in correlations)
print(f"\n  ⚠  Maximum |r| = {max_r:.6f}")
if max_r < 0.05:
    print("  ⚠  VERDICT: Sensors are effectively RANDOM NOISE w.r.t. Temperature.")
    print("     No linear model can extract signal from this data.")
    print("     R² ≈ 0 is the CORRECT result, not a bug.")

# ── 3. OLS ground truth ──────────────────────────────────────────────
X_aug = np.column_stack([np.ones(X.shape[0]), X])
w_ols, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
y_pred = X_aug @ w_ols
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2_ols = 1 - ss_res / ss_tot

print(f"\n▸ OLS Closed-Form Solution (upper bound for linear R²):")
print(f"  R² = {r2_ols:.6f}")
print(f"  Weights: bias={w_ols[0]:.4f}, " + ", ".join(f"{n}={w:.4f}" for n, w in zip(feature_names, w_ols[1:])))

# ── 4. Visualization ─────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10), constrained_layout=True)
fig.suptitle("TempSense – Feature vs Target Diagnostic", fontsize=14, fontweight="bold")
gs = GridSpec(2, 3, figure=fig)

# Scatter plots: each sensor vs Temperature
for i, name in enumerate(feature_names):
    ax = fig.add_subplot(gs[i // 3, i % 3])
    ax.scatter(X[:, i], y, s=3, alpha=0.3, color="steelblue")

    # OLS fit line for this single feature
    m, b = np.polyfit(X[:, i], y, 1)
    xs = np.linspace(X[:, i].min(), X[:, i].max(), 100)
    ax.plot(xs, m * xs + b, color="red", linewidth=2,
            label=f"fit: y={m:.2f}x+{b:.1f}")

    r = correlations[i]
    ax.set_title(f"{name}  (r = {r:+.4f})", fontsize=11)
    ax.set_xlabel(name)
    ax.set_ylabel("Temperature (°C)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Correlation bar chart in the remaining subplot
ax_bar = fig.add_subplot(gs[1, 2])
colors = ["#e74c3c" if abs(c) > 0.1 else "#95a5a6" for c in correlations]
bars = ax_bar.barh(feature_names, correlations, color=colors, edgecolor="black", linewidth=0.5)
ax_bar.axvline(0, color="black", linewidth=0.8)
ax_bar.set_xlabel("Pearson r")
ax_bar.set_title("Correlation with Temperature", fontsize=11)
ax_bar.set_xlim(-0.15, 0.15)
ax_bar.grid(True, axis="x", alpha=0.3)

for bar, r_val in zip(bars, correlations):
    ax_bar.text(bar.get_width() + 0.005 * np.sign(bar.get_width()),
                bar.get_y() + bar.get_height() / 2,
                f"{r_val:+.4f}", va="center", fontsize=9)

plt.savefig("data/processed/feature_diagnostic.png", dpi=150)
print(f"\n▸ Diagnostic plot saved to: data/processed/feature_diagnostic.png")
plt.show()
