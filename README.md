# data-mining-dashboard
Interactive data preprocessing and clustering app built with Python &amp; Streamlit

---

## ✨ Features

### Preprocessing
- Import CSV and Excel datasets (auto-detect separator & encoding)
- Explore dataset: types, statistics, missing values
- Handle missing values by column type:
  - Numeric: mean, median, or drop rows
  - Categorical: mode, "Unknown" value, or drop rows
- Normalize numeric columns: Z-score or Min-Max Scaling
- Visualize data: Boxplot, Histogram, Scatter plot

### Clustering
- 5 algorithms: K-Means, K-Medoids, DBSCAN, AGNES, DIANA
- Elbow curve with automatic best-k detection
- k-distance graph to help choose epsilon (DBSCAN)
- Dendrogram for hierarchical methods (AGNES & DIANA)
- Evaluation: Silhouette score + 2D PCA projection
- Export results as CSV

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/clustering-dashboard.git
cd clustering-dashboard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
clustering-dashboard/
├── app.py
├── assets/
│   └── style.css
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── clustering.py
├── requirements.txt
└── README.md
```

---

## 🧠 Algorithms

| Algorithm | Type | Key Parameters |
|-----------|------|----------------|
| K-Means | Partitioning | k (number of clusters) |
| K-Medoids | Partitioning | k (number of clusters) |
| DBSCAN | Density-based | eps, minPts |
| AGNES | Hierarchical (agglomerative) | Distance threshold, linkage |
| DIANA | Hierarchical (divisive) | Distance threshold |

---

## 🛠️ Tech Stack

| Tool | Usage |
|------|-------|
| Python 3.x | Core language |
| Streamlit | Web interface |
| Pandas | Data manipulation |
| Scikit-learn | Clustering algorithms |
| Matplotlib / Seaborn | Visualization |
| SciPy | Dendrogram (hierarchical) |
| NumPy | Numerical computations |

---

## 📖 How to Use

### Step 1 — Import your dataset
- Click on **"Importer un dataset CSV ou Excel"** in the left sidebar
- Supported formats: `.csv`, `.xlsx`, `.xls`
- The app automatically detects the separator and encoding
- Once loaded, a summary card shows: file name, number of rows, columns and missing values

### Step 2 — Explore your data
- Go to the **Exploration** tab
- View the full dataset table
- Check column types (numeric / categorical)
- Analyze descriptive statistics: mean, std, min, max, quartiles

### Step 3 — Clean missing values
- Go to the **Nettoyage** tab
- Choose a strategy for **numeric columns**: mean, median, or drop rows
- Choose a strategy for **categorical columns**: mode, "Unknown" value, or drop rows
- Click **"Appliquer le nettoyage"**
- The table updates showing remaining missing values per column

### Step 4 — Normalize your data
- Go to the **Normalisation** tab
- Select the numeric columns to normalize
- Choose a method:
  - **Standardisation (Z-score)**: centers data around 0 with std = 1
  - **Min-Max Scaling**: rescales values between 0 and 1
- Click **"Appliquer la normalisation"**
> ⚠️ Normalization is strongly recommended before clustering — distance-based algorithms (K-Means, DBSCAN) are sensitive to different scales.

### Step 5 — Visualize your data
- Go to the **Visualisation** tab
- Choose a chart type:
  - **Boxplot**: distribution, quartiles, outliers — compare by category
  - **Histogram**: value distribution with KDE curve
  - **Scatter plot**: correlation between two variables with trend line

### Step 6 — Choose a clustering algorithm
- Switch to the **Clustering** panel from the sidebar
- Select the numeric columns to use
- Choose an algorithm:

| Algorithm | When to use |
|-----------|-------------|
| K-Means | General purpose, large datasets |
| K-Medoids | When outliers are present |
| DBSCAN | Unknown number of clusters, irregular shapes |
| AGNES | When you want a hierarchy (bottom-up) |
| DIANA | When you want a hierarchy (top-down) |

### Step 7 — Tune parameters

**K-Means / K-Medoids:**
- Click **"Lancer la courbe Elbow"** to find the best k automatically
- The k slider updates automatically with the suggested value
- Adjust manually if needed

**DBSCAN:**
- Click **"Afficher le graphe k-distance"** to find the best epsilon
- The elbow of the curve indicates a good eps value
- Adjust `minPts` based on dataset density

**AGNES / DIANA:**
- Click **"Afficher le Dendrogramme"** to visualize the hierarchy
- The red line shows the current threshold
- Adjust the threshold slider: lower = more clusters, higher = fewer clusters

### Step 8 — Run clustering
- Click **"🚀 Lancer le clustering"**
- Results displayed:
  - **Silhouette score**: between -1 and 1, closer to 1 = better clustering
  - **Cluster summary**: size and percentage per cluster
  - **Cluster representatives**: centroids, medoids or cluster means
  - **PCA 2D projection**: visual map of clusters
  - **Detailed table**: each row with its cluster, individual silhouette score and PCA coordinates

### Step 9 — Export results
- Scroll to the bottom of the Clustering panel
- Click **"⬇️ Télécharger les résultats (CSV)"**
- The file contains all original columns + Cluster, Silhouette, PCA_Axe_1, PCA_Axe_2

### 🔄 Reset
- Click **"🔴 Réinitialiser le dataset"** in the sidebar to restore the original dataset
- A confirmation dialog appears to prevent accidental resets
---

