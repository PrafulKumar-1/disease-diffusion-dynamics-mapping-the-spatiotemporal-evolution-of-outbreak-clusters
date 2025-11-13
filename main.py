import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.cluster import DBSCAN
import folium
from folium.plugins import HeatMap
from statsmodels.stats.weightstats import ztest

# Generate synthetic disease outbreak data
np.random.seed(42)
n_regions = 20
data = {
    'Region': [f'Region_{i}' for i in range(n_regions)],
    'Latitude': np.random.uniform(30, 50, n_regions),
    'Longitude': np.random.uniform(-100, -80, n_regions),
    'Cases_Week1': np.random.randint(0, 50, n_regions),
    'Cases_Week2': np.random.randint(0, 75, n_regions),
    'Cases_Week3': np.random.randint(0, 100, n_regions)
}
df = pd.DataFrame(data)

# Calculate total cases and growth rate
df['Total_Cases'] = df[['Cases_Week1', 'Cases_Week2', 'Cases_Week3']].sum(axis=1)
df['Growth_Rate'] = (df['Cases_Week3'] - df['Cases_Week1']) / df['Cases_Week1']
df['Growth_Rate'] = df['Growth_Rate'].replace([np.inf, -np.inf], 0) # Handle division by zero

# Spatial Clustering using DBSCAN
coords = df[['Latitude', 'Longitude']].values
epsilon = 1  # Adjust based on your data's spatial scale
min_samples = 3
dbscan = DBSCAN(eps=epsilon, min_samples=min_samples)
df['Cluster'] = dbscan.fit_predict(coords)

# Identify statistically significant clusters (simplified example using total cases)
cluster_means = df.groupby('Cluster')['Total_Cases'].mean()
overall_mean = df['Total_Cases'].mean()

significant_clusters = []
for cluster, mean_cases in cluster_means.items():
    if cluster != -1: # Exclude noise points
        zstat, pvalue = ztest(df[df['Cluster'] == cluster]['Total_Cases'], value=overall_mean)
        if pvalue < 0.05: # Significance level
            significant_clusters.append(cluster)

print("Significant Clusters:", significant_clusters)

# Visualization using Folium
m = folium.Map(location=[df['Latitude'].mean(), df['Longitude'].mean()], zoom_start=6)

# Heatmap of total cases
heat_data = [[row['Latitude'], row['Longitude'], row['Total_Cases']] for index, row in df.iterrows()]
HeatMap(heat_data).add_to(m)

# Mark significant clusters
for index, row in df.iterrows():
    if row['Cluster'] in significant_clusters:
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=5,
            color='red',
            fill=True,
            fill_color='red',
            popup=f"Region: {row['Region']}, Cases: {row['Total_Cases']}"
        ).add_to(m)

# Save the map
m.save("disease_outbreak_map.html")

print("Map saved to disease_outbreak_map.html")

# Basic Plotting of Growth Rate
plt.figure(figsize=(10, 6))
plt.bar(df['Region'], df['Growth_Rate'])
plt.xlabel("Region")
plt.ylabel("Growth Rate")
plt.title("Disease Growth Rate by Region")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("growth_rate_plot.png")
print("Growth rate plot saved to growth_rate_plot.png")
plt.close()