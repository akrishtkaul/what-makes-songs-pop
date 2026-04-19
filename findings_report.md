# Music Dataset — Findings Report

**Audience:** Music Streaming Product Team  
**Dataset:** 114 genres, 113,999 tracks after deduplication  
**Mean popularity score:** 33.2 / 100  
**Model:** Linear regression on 6 audio features (energy and liveness dropped as noise)

---

## Key Insights

### 1. Audio features cannot predict popularity
The final model (6 features) achieved R² = **0.019** — audio features explain less than 2% of popularity variance. Dropping `energy` (r = 0.001) and `liveness` (r = -0.005) as noise made zero difference to R² (486.51 MSE either way). This is a data ceiling, not a feature selection problem. Popularity is driven by extrinsic factors — artist following, playlist placement, release recency — none of which are in this dataset.

### 2. Instrumentalness is the only feature worth watching (negatively)
Across all 6 remaining features, `instrumentalness` has the strongest correlation with popularity at **-0.095**. Tracks with vocals consistently outscore purely instrumental ones. The next strongest signals are `loudness` (0.050) and `speechiness` (-0.045) — both weak. For any ranking or discovery surface, penalising high-instrumentalness tracks is the one audio-based lever that has data support.

### 3. Energy is confirmed noise — do not use it as a signal
`energy` correlation with popularity = **0.001**. Removing it from the model changed MSE by less than 0.001. Any product feature or editorial rule that boosts high-energy tracks based on assumed popularity is unsupported by this data.

### 4. The Energetic cluster dominates the top 1% — but Danceable is close behind
K-means (4 clusters, 6 features) shows the top 1% of tracks (by popularity) break down as:

| Cluster | Top-1% tracks | Avg popularity |
|---|---|---|
| Energetic (high valence, high danceability) | 687 | 32.8 |
| Danceable (high danceability, loud) | 399 | 35.2 |
| Chill (moderate danceability) | 67 | 32.4 |
| Acoustic (low loudness, low danceability) | 48 | 30.3 |

Notably, the **Danceable** cluster has the highest mean popularity (35.2) across all tracks, even though Energetic dominates raw hit count. Danceable tracks punch above their weight.

### 5. Genre is a more reliable proxy for audio characteristics than individual features
`kids` (0.779), `chicago-house` (0.766), and `reggaeton` (0.758) lead on average danceability. `sleep` (0.168) and `grindcore` (0.272) trail at the bottom. The spread across genres is far larger than the feature-level signal, meaning genre pre-filtering is a more reliable tool for editorial surfaces than audio feature thresholds.

---

## Recommendations

| Signal | Action |
|---|---|
| R² = 0.019 | Do not use audio features as a popularity proxy in ranking |
| Instrumentalness (r = -0.095) | Down-rank high-instrumentalness tracks on mainstream discovery surfaces |
| Energy (r = 0.001) | Remove from any existing ranking or scoring logic |
| Danceable cluster has highest avg popularity | Use cluster membership as a lightweight hit-potential flag |
| Genre spread > feature spread | Use genre tags for editorial filtering before audio feature scoring |
| Behavioural data absent | Invest in stream counts, save rate, and skip rate as primary popularity signals |
