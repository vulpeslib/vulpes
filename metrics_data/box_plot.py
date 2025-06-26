import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO


filename = "C:\\Users\\anast\Desktop\\vulpes_repos\\vulpes\\metrics_data\\metrics.csv"

# Read the CSV data
data = pd.read_csv(filename)

# Melt the DataFrame for Seaborn
data_long = data.melt(var_name="Metric", value_name="Value")

# Create violin plot
plt.figure(figsize=(10, 6))
sns.violinplot(x="Metric", y="Value", data=data_long, inner="quartile")
plt.title("Violin Plots of Cell Metrics")
plt.xticks(rotation=15)
plt.grid(True)
plt.tight_layout()
plt.show()

# Create box plot
plt.figure(figsize=(10, 6))
sns.boxplot(x="Metric", y="Value", data=data_long)
plt.title("Box Plots of Cell Metrics")
plt.xticks(rotation=15)
plt.grid(True)
plt.tight_layout()
plt.show()