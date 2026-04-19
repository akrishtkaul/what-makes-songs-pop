import pandas as pd
import sqlite3
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        print("Data loaded successfully.")
        return data
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None


df = load_data("music_dataset.csv")

if df is not None:
    print("First 5 rows of the dataset:")
    print(df.head())

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# -- SQL queries --------------------------------------------------------------
conn = sqlite3.connect("music_database.db")
df.to_sql("music_dataset", conn, if_exists="replace", index=False)

q1 = pd.read_sql("""
    SELECT track_name
    FROM music_dataset
    ORDER BY popularity DESC
    LIMIT 10
""", conn)
print("Top 10 most popular tracks:")
print(q1)

q2 = pd.read_sql("""
    SELECT track_genre, AVG(danceability) AS avg_danceability
    FROM music_dataset
    GROUP BY track_genre
    ORDER BY avg_danceability DESC
""", conn)
print("Average danceability by genre:")
print(q2)

conn.close()

# -- Features: dropped energy (r=0.001) and liveness (r=-0.005) as noise -----
features = [
    'danceability', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'valence'
]

energy_pop_corr = df['energy'].corr(df['popularity'])
print(f"\nCorrelation between energy and popularity: {energy_pop_corr:.4f} (dropped - noise)")

# -- Heatmap: refined features vs popularity ----------------------------------
correlation_matrix = df[features + ['popularity']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation between Audio Features and Popularity')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()
print("Saved: correlation_heatmap.png")

# -- Linear regression with R2 ------------------------------------------------
X = df[features]
y = df['popularity']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = np.mean((y_test - y_pred) ** 2)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Squared Error: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# -- K-means clustering (4 clusters) -----------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

cluster_labels = {0: 'Chill', 1: 'Energetic', 2: 'Acoustic', 3: 'Danceable'}
df['cluster_label'] = df['cluster'].map(cluster_labels)

plt.figure(figsize=(10, 6))
for label in cluster_labels.values():
    subset = df[df['cluster_label'] == label]
    plt.scatter(subset['instrumentalness'], subset['danceability'], label=label, alpha=0.4, s=10)
plt.xlabel('Instrumentalness')
plt.ylabel('Danceability')
plt.title('K-Means Clusters: Instrumentalness vs Danceability')
plt.legend()
plt.tight_layout()
plt.savefig('clusters_scatter.png')
plt.close()
print("Saved: clusters_scatter.png")

cluster_summary = df.groupby('cluster_label')[features + ['popularity']].mean().round(3)
print("\nCluster summary (mean values):")
print(cluster_summary)

# -- Top genres bar chart -----------------------------------------------------
top_genres = df['track_genre'].value_counts().head(15)
plt.figure(figsize=(12, 5))
top_genres.plot(kind='bar', color='steelblue')
plt.title('Top 15 Genres by Track Count')
plt.xlabel('Genre')
plt.ylabel('Track Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('top_genres.png')
plt.close()
print("Saved: top_genres.png")

# -- Popularity distribution --------------------------------------------------
plt.figure(figsize=(10, 5))
plt.hist(df['popularity'], bins=50, color='coral', edgecolor='white')
plt.title('Popularity Distribution')
plt.xlabel('Popularity Score')
plt.ylabel('Number of Tracks')
plt.tight_layout()
plt.savefig('popularity_distribution.png')
plt.close()
print("Saved: popularity_distribution.png")

# -- Stats for report ---------------------------------------------------------
print("\n--- Stats for report ---")
print(f"Total tracks: {len(df)}")
print(f"Unique genres: {df['track_genre'].nunique()}")
print(f"Mean popularity: {df['popularity'].mean():.1f}")

corr_series = df[features].corrwith(df['popularity']).sort_values(key=abs, ascending=False)
print("\nFeature correlations with popularity:")
print(corr_series.round(4))

top100 = df[df['popularity'] >= df['popularity'].quantile(0.99)]
top100_clusters = top100['cluster_label'].value_counts()
print("\nCluster distribution in top 1% by popularity:")
print(top100_clusters)
