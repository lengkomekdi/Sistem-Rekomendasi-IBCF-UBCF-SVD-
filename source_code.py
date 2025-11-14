# %%
# STEP 1: Install dan import library

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from math import sqrt
from tqdm import tqdm
from surprise import Dataset, Reader, SVD
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import ndcg_score
from surprise import Dataset, Reader, SVD

# %%
# STEP 2: Load Dataset
anime = pd.read_csv("anime.csv")
rating = pd.read_csv("rating.csv")

print("Data anime:", anime.shape)
print("Data rating:", rating.shape)
print(anime.head())
print(rating.head())
print("\nKolom rating:", list(rating.columns))

rating.rename(columns={
    'userId': 'user_id',
    'animeId': 'anime_id',
    'Anime_ID': 'anime_id',
    'User_ID': 'user_id'
}, inplace=True)


# %%
# STEP 3: Data Cleaning
if 'rating' in rating.columns:
    rating = rating[rating["rating"] != -1]

rating_small = rating.sample(min(200000, len(rating)), random_state=42)

assert {'user_id', 'anime_id', 'rating'}.issubset(rating_small.columns), "Kolom tidak lengkap!"


# %%
# STEP 4: Split Data (Train-Test)
train, test = train_test_split(rating_small, test_size=0.2, random_state=42)

# %%
# STEP 5: User-Based Collaborative Filtering (UBCF)
print("\n=== [1️⃣ User-Based Collaborative Filtering - Subset 1000 User] ===")

subset_users = train['user_id'].drop_duplicates().sample(min(1000, train['user_id'].nunique()), random_state=42)
train_small_ubcf = train[train['user_id'].isin(subset_users)]

user_item_matrix = train_small_ubcf.pivot_table(index='user_id', columns='anime_id', values='rating')
user_item_matrix_filled = user_item_matrix.fillna(0)

user_similarity = cosine_similarity(user_item_matrix_filled)
user_similarity_df = pd.DataFrame(
    user_similarity, 
    index=user_item_matrix.index, 
    columns=user_item_matrix.index
)

def predict_user_based(user_id, anime_id, k=5):
    if anime_id not in user_item_matrix.columns or user_id not in user_item_matrix.index:
        return np.nan
    sim_users = user_similarity_df[user_id].drop(user_id, errors='ignore')
    sim_users = sim_users.sort_values(ascending=False)[:k]
    ratings = user_item_matrix.loc[sim_users.index, anime_id]
    valid_ratings = ratings[ratings > 0]

    if valid_ratings.empty:
        return np.nan

    weights = sim_users.loc[valid_ratings.index]
    denominator = weights.sum()
    if denominator == 0: 
        return np.nan

    return np.dot(valid_ratings, weights) / denominator

pred_found = 0
max_pred = 5
users_list = list(user_item_matrix.index)

for uid in users_list:
    user_pred_count = 0  
    for aid in user_item_matrix.columns:
        pred = predict_user_based(uid, aid)
        if not np.isnan(pred):
            print(f"Contoh prediksi rating (UBCF): user={uid}, anime={aid}, pred={pred:.2f}")
            pred_found += 1
            user_pred_count += 1
        if user_pred_count >= 1:  
            break
    if pred_found >= max_pred:
        break

# %%  
# STEP 6: Item-Based Collaborative Filtering (IBCF - Subset 1000 User)
print("\n=== [2️⃣ Item-Based Collaborative Filtering - Subset 1000 User] ===")

train_small_ibcf = train[train['user_id'].isin(subset_users)]

user_item_matrix = train_small_ibcf.pivot_table(index='user_id', columns='anime_id', values='rating')
user_item_matrix_filled = user_item_matrix.fillna(0)

item_user_matrix = user_item_matrix_filled.T

item_similarity = cosine_similarity(item_user_matrix)
item_similarity_df = pd.DataFrame(
    item_similarity, 
    index=item_user_matrix.index, 
    columns=item_user_matrix.index
)

def predict_item_based(user_id, anime_id, k=5):
    if anime_id not in item_user_matrix.index or user_id not in user_item_matrix.index:
        return np.nan
    user_ratings = user_item_matrix.loc[user_id].dropna()
    if user_ratings.empty:
        return np.nan
    sim_items = item_similarity_df[anime_id].drop(anime_id, errors='ignore')
    sim_items = sim_items.sort_values(ascending=False)[:k]
    common_items = user_ratings.index.intersection(sim_items.index)
    if len(common_items) == 0:
        return np.nan
    weights = sim_items.loc[common_items]
    denominator = weights.sum()
    if denominator == 0:
        return np.nan
    return np.dot(user_ratings.loc[common_items], weights) / denominator

pred_found = 0
max_pred = 5
used_users = set()

for uid in user_item_matrix.index:
    if uid in used_users:
        continue
    for aid in user_item_matrix.columns:
        pred = predict_item_based(uid, aid)
        if not np.isnan(pred):
            print(f"Contoh prediksi rating (IBCF): user={uid}, anime={aid}, pred={pred:.2f}")
            pred_found += 1
            used_users.add(uid)
            break  
    if pred_found >= max_pred:
        break

# %%
# STEP 7: Matrix Factorization (SVD)
print("\n=== [3️⃣ Matrix Factorization - SVD] ===")

reader = Reader(rating_scale=(1, 10))
data = Dataset.load_from_df(train[['user_id', 'anime_id', 'rating']], reader)

svd = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, verbose=False)
trainset = data.build_full_trainset()
svd.fit(trainset)

predictions = [svd.predict(uid=row.user_id, iid=row.anime_id).est for _, row in test.iterrows()]
true_ratings = test['rating'].values

# %%
# STEP 8: Evaluasi Kinerja
def nmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) / np.var(y_true)

def rmse(y_true, y_pred):
    return sqrt(mean_squared_error(y_true, y_pred))

print("\n=== [🔍 Evaluasi Matrix Factorization] ===")
print("MAE :", mean_absolute_error(true_ratings, predictions))
print("MSE :", mean_squared_error(true_ratings, predictions))
print("RMSE:", rmse(true_ratings, predictions))
print("NMSE:", nmse(true_ratings, predictions))

# %%
# STEP 9: Evaluasi Ranking (NDCG)
ndcg_test = test.sample(100)
pred_scores = [svd.predict(uid=row.user_id, iid=row.anime_id).est for _, row in ndcg_test.iterrows()]
true_scores = ndcg_test['rating'].values

ndcg = ndcg_score([true_scores], [pred_scores], k=10)
print("NDCG@10:", ndcg)

# %%
