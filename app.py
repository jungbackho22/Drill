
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

def generate_html_report(participant_id, row, df_base, predictors, item_cols):
    user_input = {p: float(row[p]) for p in predictors}
    top_items = recommend_items_for_vector(df_base, user_input, predictors, item_cols)
    z_df = df_base[predictors].copy()
    z_scores = ((row[predictors] - z_df.mean()) / z_df.std()).values
    z_chart_b64 = radar_chart(z_scores, predictors, "입력지표 Z-score (vs 평균)")
    cluster_df = cluster_items(top_items, item_cols)

    html = f'''
    <html><body><h2>참가자 {participant_id} 맞춤형 문항 리포트</h2>
    <h3>1. Z-score 차트</h3>
    <img src="data:image/png;base64,{z_chart_b64}" alt="Z-score Radar"/>
    <h3>2. 추천 문항</h3><ul>
    {''.join(f"<li>{k}: {v:.2f}</li>" for k, v in top_items.items())}</ul>
    <h3>3. 클러스터</h3>
    <ul>{''.join(f"<li>{r['문항']} → {r['유형 클러스터']}</li>" for _, r in cluster_df.iterrows())}</ul>
    <p>© 2025 문항추천기 연구팀</p></body></html>
    '''
    return html

# 앱 시작
df, importances, predictor_cols, d_columns = load_data()
st.set_page_config(page_title="문항 추천기", layout="wide")
st.title("📄 참가자별 문항 추천기 (HTML 다운로드 포함)")

id_input = st.text_input("🔍 참가자 ID를 입력하세요:", placeholder="예: ATUHE9X").strip()

if id_input:
    row = df[df["ID"] == id_input]
    if row.empty:
        st.warning(f"ID '{id_input}' 를 찾을 수 없습니다.")
    else:
        row = row.iloc[0]
        html_report = generate_html_report(id_input, row, df, predictor_cols, d_columns)
        b64 = base64.b64encode(html_report.encode()).decode()
        href = f'<a href="data:text/html;base64,{b64}" download="report_{id_input}.html">📥 HTML 보고서 다운로드</a>'
        st.markdown(href, unsafe_allow_html=True)
