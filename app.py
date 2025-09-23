import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data.csv")
    importances = np.load("importances.npy")
    predictor_cols = ['SR_TO','SR_AWA','SR_COG','SR_COM','SR_MOT','SR_RRB','SR_SCI','VA_COM','VA_DL','VA_SOC','VA_ABC']
    d_columns = [col for col in df.columns if col.startswith('D') and col[1:].isdigit()]
    return df, importances, predictor_cols, d_columns

df, importances, predictor_cols, d_columns = load_data()

st.title("📋 문항 추천기 (Difficulty-based Item Recommender)")
st.write("입력한 점수에 따라 예상되는 어려운 문항 상위 20개를 추천합니다.")

user_input = {}
cols = st.columns(3)
for idx, var in enumerate(predictor_cols):
    with cols[idx % 3]:
        user_input[var] = st.slider(var, 0, 100, 50)

if st.button("🔍 문항 추천"):
    weights = importances / importances.sum()
    weighted_score = sum(user_input[k] * w for k, w in zip(predictor_cols, weights))

    scaler = StandardScaler()
    X = scaler.fit_transform(df[predictor_cols])
    user_vector = scaler.transform([list(user_input.values())])

    nbrs = NearestNeighbors(n_neighbors=30)
    nbrs.fit(X)
    _, indices = nbrs.kneighbors(user_vector)

    neighbor_df = df.iloc[indices[0]]
    item_means = neighbor_df[d_columns].mean().sort_values().head(20)

    st.subheader("📌 추천된 어려운 문항 Top-20")
    st.dataframe(pd.DataFrame({
        "문항": item_means.index,
        "예상 평균 점수": item_means.values.round(3)
    }))
    st.bar_chart(item_means)
