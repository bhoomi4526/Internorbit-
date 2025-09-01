# movie_rating_prediction.py
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# ===========================
# 1. Generate Synthetic Dataset
# ===========================
random.seed(42)
np.random.seed(42)

n_movies = 3000
genres_list = ["Action","Comedy","Drama","Thriller","Romance",
               "Sci-Fi","Horror","Documentary","Adventure","Animation"]
n_directors = 200
n_actors = 800

directors = [f"Director_{i}" for i in range(n_directors)]
actors = [f"Actor_{i}" for i in range(n_actors)]

data = []
# Probability skew (last 5 directors slightly more likely)
base_prob = np.repeat(1.0/n_directors, n_directors)
extra = np.zeros(n_directors)
extra[-5:] = 0.02
probs = base_prob + extra
probs = probs / probs.sum()

# Genre and actor "effects" lookup
genre_effect_lookup = {g: (hash(g) % 100)/200.0 - 0.25 for g in genres_list}
actor_effects_lookup = {a: ((int(a.split("_")[1]) % 20) - 10)/30.0 for a in actors}

for i in range(n_movies):
    title = f"Movie_{i}"
    year = np.random.randint(1980, 2024)
    n_gen = np.random.choice([1,1,2,2,3])
    genres = list(np.random.choice(genres_list, size=n_gen, replace=False))
    director = np.random.choice(directors, p=probs)
    n_cast = np.random.choice([2,3,3,4])
    cast = list(np.random.choice(actors, size=n_cast, replace=False))

    # Contributions
    base = 6.0
    ge = sum(genre_effect_lookup[g] for g in genres) / len(genres)
    dir_idx = int(director.split("_")[1])
    dir_skill = ((dir_idx % 15) - 7)/10.0
    actor_effect = np.mean([actor_effects_lookup[a] for a in cast])
    year_effect = (year - 1980)/44 * 0.5
    noise = np.random.normal(0, 0.6)

    rating = base + ge + dir_skill + actor_effect + year_effect + noise
    rating = max(1.0, min(10.0, rating))  # clamp 1–10

    data.append({
        "title": title,
        "year": year,
        "genres": genres,
        "director": director,
        "actors": cast,
        "rating": round(rating, 2)
    })

df = pd.DataFrame(data)

print("✅ Dataset created!")
print(df.head())

# ===========================
# 2. Exploratory Data Analysis
# ===========================
plt.figure(figsize=(8,4))
plt.hist(df["rating"], bins=30)
plt.title("Distribution of Ratings")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.show()

# ===========================
# 3. Feature Engineering
# ===========================
mlb = MultiLabelBinarizer()
genres_encoded = mlb.fit_transform(df["genres"])
genres_df = pd.DataFrame(genres_encoded, columns=[f"genre_{g}" for g in mlb.classes_])

# Director average rating
dir_avg = df.groupby("director")["rating"].mean().to_dict()
df["director_avg_rating"] = df["director"].map(dir_avg)

# Actor average rating
actor_ratings = {}
for _, row in df.iterrows():
    for a in row["actors"]:
        actor_ratings.setdefault(a, []).append(row["rating"])
actor_avg = {a: np.mean(ratings) for a, ratings in actor_ratings.items()}
df["actors_avg_rating"] = df["actors"].apply(lambda cast: np.mean([actor_avg[a] for a in cast]))

# Final features
features = pd.concat([
    genres_df,
    df[["director_avg_rating","actors_avg_rating","year"]].reset_index(drop=True)
], axis=1)
target = df["rating"]

# Scale numeric columns
scaler = StandardScaler()
features[["director_avg_rating","actors_avg_rating","year"]] = scaler.fit_transform(
    features[["director_avg_rating","actors_avg_rating","year"]]
)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# ===========================
# 4. Modeling
# ===========================
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.01, max_iter=2000),
    "RandomForest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results.append({"Model": name, "MSE": mse, "MAE": mae, "R2": r2})
    print(f"🔹 {name}: R2={r2:.3f}, MSE={mse:.3f}, MAE={mae:.3f}")

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print("\n📊 Model Evaluation Results:")
print(results_df)

# ===========================
# 5. Feature Importance (Tree Models)
# ===========================
def plot_feature_importance(model, title):
    importances = model.feature_importances_
    feat_names = list(features.columns)
    imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False).head(15)

    plt.figure(figsize=(8,5))
    plt.barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1])
    plt.title(title)
    plt.xlabel("Importance")
    plt.show()

    return imp_df

plot_feature_importance(models["RandomForest"], "Random Forest Feature Importances")
plot_feature_importance(models["GradientBoosting"], "Gradient Boosting Feature Importances")

print("\n✅ Task Completed. You can now interpret results and modify pipeline for real data.")
