# Spotify Music Analysis

Exploratory analysis of a Spotify track dataset covering 114 genres and 113,999 tracks, examining audio features, popularity patterns, and genre characteristics.

## Tools & Libraries

- **Python 3** — pandas, numpy, sqlite3, scikit-learn, seaborn, matplotlib

## Project Structure

```
spotify-analysis/
├── data_analysis.py              # Main analysis script
├── music_dataset.csv             # Source data
├── music_database.db             # SQLite database (generated)
├── correlation_heatmap.png       # Audio features vs popularity heatmap
├── clusters_scatter.png          # K-means cluster scatter plot
├── top_genres.png                # Top 15 genres by track count
├── popularity_distribution.png  # Popularity score histogram
├── findings_report.md            # Insights for product team
└── README.md
```

## How to Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
python data_analysis.py
```

## What the Script Does

1. Loads and cleans the dataset (dedup + null removal)
2. Runs SQL queries via SQLite for top tracks and danceability by genre
3. Computes feature correlations with popularity
4. Trains a linear regression model (R² = 0.019) with MSE and R² output
5. Runs K-means clustering (4 clusters) and saves a scatter plot
6. Saves 4 chart PNGs: heatmap, clusters, genre bar chart, popularity histogram

## Key Findings

- Audio features explain **<2% of popularity variance** (R² = 0.019) — audio alone cannot predict hits
- **Energy and liveness** were dropped as noise (r = 0.001 and r = -0.005 respectively); removing them changed R² by zero
- **Instrumentalness** is the strongest predictor (r = -0.095) — vocal tracks consistently outscore instrumental ones
- The **Danceable cluster** has the highest average popularity (35.2); the **Energetic cluster** produces the most top-1% tracks (687 of 1,140)
- `kids`, `chicago-house`, and `reggaeton` lead in average danceability; `sleep` and `grindcore` trail far behind

See [findings_report.md](findings_report.md) for full analysis and product recommendations.
