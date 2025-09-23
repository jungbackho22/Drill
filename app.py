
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
    d_columns = [c for c in df.columns if c.startswith('D') and c[1:].isdigit()]
    return df, importances, predictor_cols, d_columns

def recommend_items_for_vector(df, user_scores, predictors, item_cols, k_neighbors=30, top_n=10):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[predictors].values)
    user_vec = np.array([user_scores[p] for p in predictors], dtype=float).reshape(1, -1)
    user_z = scaler.transform(user_vec)
    nbrs = NearestNeighbors(n_neighbors=min(k_neighbors, len(df)))
    nbrs.fit(X)
    _, idx = nbrs.kneighbors(user_z)
    neighbor_df = df.iloc[idx[0]]
    return neighbor_df[item_cols].mean().sort_values().head(top_n)

df, importances, predictor_cols, d_columns = load_data()

st.title("📋 문항 추천기 (Top-10)")
st.write("11개 점수를 입력하면 유사 집단 기반으로 **Top-10 어려운 문항**을 추천합니다.")

cols = st.columns(3)
user_input = {}
for i, var in enumerate(predictor_cols):
    with cols[i % 3]:
        user_input[var] = st.slider(var, 0.0, 100.0, 50.0)

top_n = st.slider("Top-N", 5, 20, 10, step=1)
k_neighbors = st.slider("이웃 수 (k)", 10, 100, 30, step=5)

if st.button("🔍 추천 받기"):
    # 입력지표 시각화
    st.subheader("입력지표 검사결과")
    chart_df = pd.DataFrame({'지표': predictor_cols, '점수': [user_input[p] for p in predictor_cols]})
    chart_df = chart_df.set_index('지표')
    st.bar_chart(chart_df)

    rec = recommend_items_for_vector(df, user_input, predictor_cols, d_columns, k_neighbors=k_neighbors, top_n=top_n)
    st.subheader(f"📌 Top-{top_n} 추천 어려운 문항")
    st.dataframe(pd.DataFrame({'문항': rec.index, '이웃 평균 점수': rec.values.round(3)}))
    st.bar_chart(rec)
