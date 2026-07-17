import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

df = pd.read_csv("merged_data.csv")

# Correlation and scatter plot for each year
for year in [2021, 2024]:
    sub = df[df["year"] == year]
    r, p = pearsonr(sub["ai_adoption_rate"], sub["working_hours"])
    print(f"{year}: r = {r:.3f}, p = {p:.4f}")

    plt.figure(figsize=(9, 6.5))
    plt.scatter(sub["ai_adoption_rate"], sub["working_hours"])
    for _, row in sub.iterrows():
        plt.annotate(row["country"], (row["ai_adoption_rate"], row["working_hours"]))
    m, b = np.polyfit(sub["ai_adoption_rate"], sub["working_hours"], 1)
    x = np.linspace(sub["ai_adoption_rate"].min(), sub["ai_adoption_rate"].max(), 100)
    plt.plot(x, m * x + b, "--", color="tomato")
    plt.xlabel("AI Adoption Rate among Firms (%)")
    plt.ylabel("Average Annual Working Hours (hours/year)")
    plt.savefig(f"scatter_{year}.png", dpi=300)

# Change between 2021 and 2024
d21 = df[df["year"] == 2021].set_index("country")
d24 = df[df["year"] == 2024].set_index("country")
d_ai = d24["ai_adoption_rate"] - d21["ai_adoption_rate"]
d_wh = d24["working_hours"] - d21["working_hours"]
r, p = pearsonr(d_ai, d_wh)
print(f"Change: r = {r:.3f}, p = {p:.4f}")

plt.figure(figsize=(9, 6.5))
plt.scatter(d_ai, d_wh)
for country in d_ai.index:
    plt.annotate(country, (d_ai[country], d_wh[country]))
m, b = np.polyfit(d_ai, d_wh, 1)
x = np.linspace(d_ai.min(), d_ai.max(), 100)
plt.plot(x, m * x + b, "--", color="tomato")
plt.xlabel("Change in AI Adoption Rate, 2021-2024 (percentage points)")
plt.ylabel("Change in Working Hours, 2021-2024 (hours/year)")
plt.savefig("scatter_change.png", dpi=300)
