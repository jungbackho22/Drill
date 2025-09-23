
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from io import BytesIO
import base64

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data.csv")
    importances = np.load("importances.npy")
    predictor_cols = ['SR_TO','SR_AWA','SR_COG','SR_COM','SR_MOT','SR_RRB','SR_SCI','VA_COM','VA_DL','VA_SOC','VA_ABC']
    d_columns = [col for col in df.columns if col.startswith('D') and col[1:].isdigit()]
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

def radar_chart(z_scores, labels, title):
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    z_scores = np.concatenate((z_scores, [z_scores[0]]))
    angles += [angles[0]]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, z_scores, 'o-', linewidth=2)
    ax.fill(angles, z_scores, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_title(title)
    ax.grid(True)
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode()

def cluster_items(item_series, all_items):
    cluster_map = {}
    for i, d in enumerate(all_items):
        group = f"Cluster_{i // 30 + 1}"
        cluster_map[d] = group
    df_items = pd.DataFrame({'문항': item_series.index, '평균 점수': item_series.values})
    df_items['유형 클러스터'] = df_items['문항'].map(cluster_map)
    return df_items

def generate_html_report(user_input, z_scores, radar_b64, top_items, cluster_df):
    html = f'''
    <html><body><h2>입력 기반 문항 추천 리포트</h2>
    <h3>1. Z-score 레이더 차트</h3>
    <img src="data:image/png;base64,{radar_b64}" alt="Radar Chart"/>
    <table><tr><th>지표</th><th>입력값</th><th>Z-score</th></tr>
    {''.join(f"<tr><td>{p}</td><td>{user_input[p]}</td><td>{z:.2f}</td></tr>" for p, z in zip(user_input.keys(), z_scores))}
    </table>
    <h3>2. Top-10 추천 문항</h3><ul>
    {''.join(f"<li>{k}: {v:.2f}</li>" for k, v in top_items.items())}</ul>
    <h3>3. 문항 클러스터링</h3>
    <ul>{''.join(f"<li>{r['문항']} → {r['유형 클러스터']}</li>" for _, r in cluster_df.iterrows())}</ul>
    </body></html>
    '''
    return html

df, importances, predictor_cols, d_columns = load_data()

st.title("📋 문항 추천기 (Difficulty-based + Z-score + Report)")
st.write("점수를 입력하면 Z-score 기반 레이더 차트, Top-10 추천 문항, 클러스터, 보고서 다운로드까지 제공합니다.")

user_input = {}
cols = st.columns(3)
for idx, var in enumerate(predictor_cols):
    with cols[idx % 3]:
        user_input[var] = st.slider(var, 0, 100, 50)

if st.button("🔍 문항 추천"):
    # Z-score 계산
    z_scores = ((np.array([user_input[p] for p in predictor_cols]) - df[predictor_cols].mean()) / df[predictor_cols].std()).values
    radar_b64 = radar_chart(z_scores, predictor_cols, "Z-score Radar Chart")

    # 추천 문항
    top_items = recommend_items_for_vector(df, user_input, predictor_cols, d_columns, k_neighbors=30, top_n=10)
    st.subheader("📌 추천된 어려운 문항 Top-10")
    st.dataframe(pd.DataFrame({"문항": top_items.index, "예상 평균 점수": top_items.values.round(2)}))
    st.bar_chart(top_items)

    # 클러스터링
    cluster_df = cluster_items(top_items, d_columns)

    # Z-score 시각화
    st.subheader("📊 Z-score 기반 입력지표 (vs 전체 평균)")
    fig = plt.figure(figsize=(8, 4))
    plt.bar(predictor_cols, z_scores)
    plt.xticks(rotation=45)
    plt.ylabel("Z-score")
    plt.title("입력 Z-score (vs 집단 평균)")
    st.pyplot(fig)

    # 보고서 생성 및 다운로드
    st.subheader("📄 리포트 다운로드")
    html_report = generate_html_report(user_input, z_scores, radar_b64, top_items, cluster_df)
    b64 = base64.b64encode(html_report.encode()).decode()
    href = f'<a href="data:text/html;base64,{b64}" download="report_from_input.html">📥 HTML 리포트 다운로드</a>'
    st.markdown(href, unsafe_allow_html=True)
