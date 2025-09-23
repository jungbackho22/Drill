
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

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

def plot_zscore_bar(z_scores, labels):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, z_scores)
    ax.set_ylabel("Z-score (vs. group mean)")
    ax.set_title("입력지표 Z-score 비교")
    plt.xticks(rotation=45)
    st.pyplot(fig)

# --- 앱 시작 ---
df, importances, predictor_cols, d_columns = load_data()
st.set_page_config(page_title="문항 추천기", layout="wide")

# 로고 + 제목
st.image("https://upload.wikimedia.org/wikipedia/commons/0/05/Brain_icon_2.svg", width=50)
st.title("🧠 문항 추천기 v2.0")
st.markdown("""
이 앱은 참가자의 입력지표(11개 점수)를 바탕으로, 유사한 사람들과 비교하여 **Top-10 어려운 문항**을 추천합니다.  
입력지표는 집단 평균 대비 Z-score로 시각화됩니다.
""")

# 참가자 ID 입력
id_input = st.text_input("🔎 참가자 ID를 입력하세요:", placeholder="예: ATUHE9X").strip()

if id_input:
    row = df[df['ID'] == id_input]
    if row.empty:
        st.warning(f"'{id_input}' 라는 ID를 찾을 수 없습니다.")
    else:
        row = row.iloc[0]
        user_input = {p: float(row[p]) for p in predictor_cols}

        # Z-score 계산
        z_df = df[predictor_cols].copy()
        z_scores = ((row[predictor_cols] - z_df.mean()) / z_df.std()).values

        # Z-score 바차트
        st.subheader("📊 입력지표 vs 집단 평균 (Z-score)")
        plot_zscore_bar(z_scores, predictor_cols)

        # 추천 문항 도출
        rec = recommend_items_for_vector(df, user_input, predictor_cols, d_columns, k_neighbors=30, top_n=10)

        st.subheader(f"📌 Top-10 추천 어려운 문항 (ID: {id_input})")
        st.dataframe(pd.DataFrame({'문항': rec.index, '이웃 평균 점수': rec.values.round(3)}))
        st.bar_chart(rec)

# footer
st.markdown("---")
st.caption("© 2025 문항추천기 연구팀 | Powered by Streamlit + scikit-learn | Version 2.0")
