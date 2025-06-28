import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the CSV file
df = pd.read_csv("comparison.csv")  

# Convert to long format for seaborn
df_melted = pd.melt(
    df,
    id_vars="Model",
    var_name="Metric",
    value_name="Value"
)

# Create the boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_melted, x="Metric", y="Value", hue="Model")

# Optional enhancements
plt.title("Distribution of Metrics per Model")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.legend(title="Model")
plt.grid(True, linestyle='--', alpha=0.3)

# Display the plot
plt.show()
# Or save it: plt.savefig("metric_boxplot.png", dpi=300)
