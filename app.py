import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="ML Model Arena", page_icon="⚡", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&family=JetBrains+Mono:wght@400;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;color:#f1f5f9!important;}
.stApp{background:linear-gradient(160deg,#0a0a1a 0%,#0d1033 40%,#1a0a2e 70%,#0a0a1a 100%);}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d0d2b,#1a103d);border-right:1px solid rgba(139,92,246,.2);}
section[data-testid="stSidebar"] *{color:#e2e8f0!important;}
h1,h2,h3{background:linear-gradient(135deg,#c084fc,#818cf8,#6366f1);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-weight:900!important;}
p,li,span,div,label{color:#e2e8f0!important;}
.stMarkdown p{color:#e2e8f0!important;}
.stCaption p{color:#cbd5e1!important;}
.rank-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:20px;padding:1.8rem;text-align:center;backdrop-filter:blur(16px);transition:all .35s;}
.rank-card:hover{transform:translateY(-6px);border-color:rgba(139,92,246,.4);box-shadow:0 16px 48px rgba(99,102,241,.25);}
.gold-card{border:2px solid #f59e0b!important;background:linear-gradient(135deg,rgba(245,158,11,.1),rgba(251,191,36,.05))!important;box-shadow:0 0 30px rgba(245,158,11,.15);}
.rank-model{font-size:1.15rem;font-weight:700;margin:.4rem 0;}
.rank-acc{font-family:'JetBrains Mono';font-size:.9rem;color:#cbd5e1!important;}
.badge{display:inline-block;padding:5px 16px;border-radius:20px;font-size:.8rem;font-weight:700;margin-top:.5rem;}
.bg-gold{background:rgba(245,158,11,.15);color:#fbbf24!important;border:1px solid rgba(245,158,11,.3);}
.bg-silver{background:rgba(148,163,184,.12);color:#e2e8f0!important;border:1px solid rgba(148,163,184,.25);}
.bg-bronze{background:rgba(251,146,60,.12);color:#fb923c!important;border:1px solid rgba(251,146,60,.25);}
.bg-std{background:rgba(99,102,241,.1);color:#c4b5fd!important;border:1px solid rgba(99,102,241,.2);}
.trophy{background:linear-gradient(135deg,rgba(245,158,11,.12),rgba(251,191,36,.06));border:2px solid rgba(245,158,11,.35);border-radius:24px;padding:2.5rem;text-align:center;margin:1rem 0;}
.pill{display:inline-block;background:rgba(139,92,246,.15);border:1px solid rgba(139,92,246,.3);border-radius:12px;padding:8px 18px;margin:4px;font-family:'JetBrains Mono';font-size:.85rem;color:#e0d5ff!important;}
.reason-box{background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.2);border-radius:14px;padding:1rem 1.3rem;margin-top:.8rem;color:#cbd5e1!important;font-size:.9rem;line-height:1.6;}
.reason-box b{color:#a78bfa!important;}
div[data-testid="stMetricValue"]{font-family:'JetBrains Mono'!important;color:#f1f5f9!important;}
div[data-testid="stMetricLabel"]{color:#a5b4fc!important;}
</style>""", unsafe_allow_html=True)

# ── Model Data with Ranking Reasons ──
models_data = [
    {"Model":"XGBoost","Accuracy":0.7022,"Macro F1":0.49,"Weighted F1":0.73,"C1 Prec":0.12,"C1 Rec":0.22,"C1 F1":0.16,"C0 Prec":0.87,"C0 Rec":0.77,"C0 F1":0.82,"Author":"Jagath",
     "Desc":"Optimized gradient boosting with L1/L2 regularisation. learning_rate=0.03, max_depth=8, n_estimators=500.",
     "Pros":["Best balanced accuracy-F1 trade-off","Built-in regularisation prevents overfitting","Strong majority-class recall (0.77)"],
     "Cons":["Low minority precision (0.12)","Many hyperparameters to tune"],
     "Reason":"Achieves the second-highest accuracy (70.2%) while maintaining a competitive Macro F1 of 0.49. Its balanced performance across both classes — without collapsing into a majority-only predictor — makes it one of the most reliable models in this comparison."},
    {"Model":"Decision Tree","Accuracy":0.8692,"Macro F1":0.47,"Weighted F1":0.81,"C1 Prec":0.10,"C1 Rec":0.00,"C1 F1":0.01,"C0 Prec":0.87,"C0 Rec":1.00,"C0 F1":0.93,"Author":"Koushik",
     "Desc":"Sklearn DecisionTreeClassifier without SMOTE. Predicts almost exclusively the majority class.",
     "Pros":["Highest raw accuracy (86.9%)","Perfect majority recall (1.00)","Extremely fast inference"],
     "Cons":["Zero minority-class detection","Essentially a constant predictor","Misleading accuracy"],
     "Reason":"Despite having the highest raw accuracy (86.9%), it ranks very low because it completely fails to detect readmitted patients (minority recall = 0.00). It essentially predicts 'No' for every patient, making its accuracy misleading in this imbalanced dataset."},
    {"Model":"Gradient Boosting","Accuracy":0.6640,"Macro F1":0.48,"Weighted F1":0.71,"C1 Prec":0.12,"C1 Rec":0.27,"C1 F1":0.17,"C0 Prec":0.87,"C0 Rec":0.72,"C0 F1":0.79,"Author":"Jagath",
     "Desc":"Sklearn GradientBoostingClassifier with SMOTE oversampling for balanced training.",
     "Pros":["Good generalisation ability","Handles mixed feature types","Moderate minority recall (0.27)"],
     "Cons":["Slower than XGBoost","Sequential training only"],
     "Reason":"Earns a strong position thanks to a solid Macro F1 (0.48) and decent minority recall (0.27). Its ensemble approach with SMOTE balancing gives it meaningful predictive power on both classes, though it trails KNN and CatBoost on minority detection."},
    {"Model":"Random Forest","Accuracy":0.6177,"Macro F1":0.46,"Weighted F1":0.68,"C1 Prec":0.12,"C1 Rec":0.30,"C1 F1":0.17,"C0 Prec":0.87,"C0 Rec":0.66,"C0 F1":0.75,"Author":"Koushik",
     "Desc":"Ensemble of decision trees with bagging and SMOTE balancing.",
     "Pros":["Reduces overfitting vs single tree","Feature importance ranking","Good minority recall (0.30)"],
     "Cons":["Lower overall accuracy","High memory usage"],
     "Reason":"While accuracy is moderate (61.8%), Random Forest benefits from SMOTE balancing to achieve a reasonable minority recall (0.30). Its bagging approach avoids the Decision Tree's majority-bias problem, but it doesn't match the boosting models on Macro F1."},
    {"Model":"K-Nearest Neighbors","Accuracy":0.6005,"Macro F1":0.46,"Weighted F1":0.66,"C1 Prec":0.13,"C1 Rec":0.36,"C1 F1":0.19,"C0 Prec":0.87,"C0 Rec":0.64,"C0 F1":0.74,"Author":"Yashash",
     "Desc":"Instance-based learner with SMOTE + StandardScaler. k=5, Minkowski distance.",
     "Pros":["Best minority precision (0.13)","Good minority recall (0.36)","Simple and intuitive"],
     "Cons":["Slow at prediction time","Sensitive to feature scaling"],
     "Reason":"Ranks highly because of its strong minority-class performance — the best minority precision (0.13) and second-highest minority recall (0.36). Its composite score is boosted by these critical metrics despite having lower raw accuracy (60.1%)."},
    {"Model":"CatBoost","Accuracy":0.5165,"Macro F1":0.42,"Weighted F1":0.60,"C1 Prec":0.12,"C1 Rec":0.45,"C1 F1":0.19,"C0 Prec":0.87,"C0 Rec":0.53,"C0 F1":0.66,"Author":"Yashash",
     "Desc":"Gradient boosting with native categorical support and SMOTE balancing.",
     "Pros":["Highest minority recall (0.45)","Native categorical handling","Ordered boosting reduces overfitting"],
     "Cons":["Lowest overall accuracy (51.6%)","Very high false-positive rate"],
     "Reason":"Has the best minority recall of all models (0.45), meaning it catches the most readmitted patients. However, its very low accuracy (51.6%) and worst Macro F1 (0.42) drag it down — it over-predicts the positive class at the cost of massive false positives."},
]

for m in models_data:
    m["Composite"] = round(m["Accuracy"]*0.25 + m["Macro F1"]*0.30 + m["C1 Rec"]*0.25 + m["C1 F1"]*0.20, 4)
models_data.sort(key=lambda x: x["Composite"], reverse=True)
for i, m in enumerate(models_data): m["Rank"] = i + 1

df = pd.DataFrame(models_data)
winner = models_data[0]
rc = {1:"#fbbf24",2:"#e2e8f0",3:"#fb923c",4:"#c4b5fd",5:"#a5b4fc",6:"#818cf8"}
re = {1:"🥇",2:"🥈",3:"🥉",4:"4️⃣",5:"5️⃣",6:"6️⃣"}
bc = {1:"bg-gold",2:"bg-silver",3:"bg-bronze"}

with st.sidebar:
    st.markdown("## ⚡ ML Arena")
    st.markdown("*Model Performance Battle*")
    st.markdown("---")
    page = st.radio("Navigate", ["🏠 Dashboard","🏆 Rankings","🔬 Deep Dive","📊 Compare"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**📋 Dataset:** Hospital Readmissions 30K")
    st.markdown("**Target:** `readmitted_30_days`")
    st.markdown("**Samples:** 30,000 · **Features:** 11")
    st.markdown("**Class split:** 87% No / 13% Yes")
    st.markdown("---")
    st.markdown("**👥 Yashash** — KNN · CatBoost")
    st.markdown("**👤 Jagath** — XGBoost · Gradient Boosting")
    st.markdown("**👤 Koushik** — Decision Tree · Random Forest")

if page == "🏠 Dashboard":
    st.markdown("# ⚡ Machine Learning Model Arena")
    st.caption("Hospital Readmission Prediction — 6 Models Compared & Ranked")

    st.markdown(f"""<div class="trophy">
        <div style="font-size:3rem;">🏆</div>
        <div style="font-size:1.8rem;font-weight:900;color:#fbbf24!important;">{winner['Model']}</div>
        <div style="color:#fcd34d!important;font-size:1rem;">Best Overall Model · Composite Score: {winner['Composite']:.4f}</div>
        <div style="margin-top:.8rem;">
            <span class="pill">Accuracy {winner['Accuracy']*100:.1f}%</span>
            <span class="pill">Macro F1 {winner['Macro F1']:.2f}</span>
            <span class="pill">Minority Recall {winner['C1 Rec']:.2f}</span>
        </div>
    </div>""", unsafe_allow_html=True)
    st.markdown("")

    cols = st.columns(3)
    for i, m in enumerate(models_data[:3]):
        cls = "rank-card gold-card" if m["Rank"]==1 else "rank-card"
        b = bc.get(m["Rank"],"bg-std")
        with cols[i]:
            st.markdown(f"""<div class="{cls}">
                <div style="font-size:3rem;">{re[m['Rank']]}</div>
                <div class="rank-model" style="color:{rc[m['Rank']]}!important;">{m['Model']}</div>
                <div class="rank-acc">{m['Accuracy']*100:.1f}% accuracy · {m['Author']}</div>
                <div class="badge {b}">Score: {m['Composite']:.4f}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("")
    cols = st.columns(3)
    for i, m in enumerate(models_data[3:]):
        with cols[i]:
            st.markdown(f"""<div class="rank-card">
                <div style="font-size:3rem;">{re[m['Rank']]}</div>
                <div class="rank-model" style="color:{rc[m['Rank']]}!important;">{m['Model']}</div>
                <div class="rank-acc">{m['Accuracy']*100:.1f}% accuracy · {m['Author']}</div>
                <div class="badge bg-std">Score: {m['Composite']:.4f}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown(""); st.markdown("---")
    c1,c2 = st.columns(2)
    with c1:
        fig = px.bar(df.sort_values("Composite"), x="Composite", y="Model", orientation="h",
                     color="Composite", color_continuous_scale="Viridis",
                     text=df.sort_values("Composite")["Rank"].apply(lambda r:f"#{r}"))
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          height=380,title="Composite Score Ranking",coloraxis_showscale=False,font=dict(color="#e2e8f0"))
        fig.update_traces(textposition="outside",textfont_size=14,textfont_color="#fbbf24")
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig = go.Figure()
        mets = ["Accuracy","Macro F1","C1 Rec","C1 F1"]
        for i,m in enumerate(models_data[:3]):
            v = [m[k] for k in mets]+[m[mets[0]]]
            fig.add_trace(go.Scatterpolar(r=v,theta=mets+[mets[0]],fill="toself",
                          name=f"#{m['Rank']} {m['Model']}",line=dict(color=rc[m['Rank']],width=2)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",radialaxis=dict(visible=True,range=[0,1],gridcolor="rgba(255,255,255,.1)")),
                          template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=380,title="Top 3 Radar",
                          legend=dict(orientation="h",y=-0.15),font=dict(color="#e2e8f0"))
        st.plotly_chart(fig,use_container_width=True)

elif page == "🏆 Rankings":
    st.markdown("# 🏆 Official Model Rankings")
    st.caption("Composite = 25% Accuracy + 30% Macro F1 + 25% Minority Recall + 20% Minority F1")
    st.markdown("---")

    for m in models_data:
        b = bc.get(m["Rank"],"bg-std")
        cls = "rank-card gold-card" if m["Rank"]==1 else "rank-card"
        cols = st.columns([1,5])
        with cols[0]:
            st.markdown(f"""<div style="text-align:center;padding:1rem;">
                <div style="font-size:3rem;">{re[m['Rank']]}</div>
                <div style="font-family:'JetBrains Mono';font-size:2rem;font-weight:900;color:{rc[m['Rank']]}!important;">#{m['Rank']}</div>
            </div>""", unsafe_allow_html=True)
        with cols[1]:
            st.markdown(f"""<div class="{cls}" style="text-align:left;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                    <div>
                        <span style="font-size:1.4rem;font-weight:900;color:{rc[m['Rank']]}!important;">{m['Model']}</span>
                        <span style="color:#94a3b8!important;margin-left:12px;">by {m['Author']}</span>
                    </div>
                    <span class="badge {b}">Composite: {m['Composite']:.4f}</span>
                </div>
                <div style="margin-top:.8rem;">
                    <span class="pill">Acc {m['Accuracy']*100:.1f}%</span>
                    <span class="pill">Macro F1 {m['Macro F1']:.2f}</span>
                    <span class="pill">W-F1 {m['Weighted F1']:.2f}</span>
                    <span class="pill">Min Recall {m['C1 Rec']:.2f}</span>
                    <span class="pill">Min F1 {m['C1 F1']:.2f}</span>
                </div>
                <div style="color:#cbd5e1!important;font-size:.85rem;margin-top:.6rem;">{m['Desc']}</div>
                <div class="reason-box">💡 <b>Why Rank #{m['Rank']}:</b> {m['Reason']}</div>
            </div>""", unsafe_allow_html=True)
        st.markdown("")

    st.markdown("---")
    st.markdown("### 📋 Quick Reference Table")
    tbl = df[["Rank","Model","Accuracy","Macro F1","Weighted F1","C1 Rec","C1 F1","Composite","Author"]].sort_values("Rank")
    st.dataframe(tbl.style.highlight_max(subset=["Composite"],color="#6366f1")
                 .highlight_max(subset=["Accuracy"],color="#0ea5e9")
                 .highlight_max(subset=["C1 Rec"],color="#f59e0b")
                 .format(precision=4), use_container_width=True, height=260)

elif page == "🔬 Deep Dive":
    st.markdown("# 🔬 Model Deep Dive")
    sel = st.selectbox("Select model", [f"#{m['Rank']} — {m['Model']} ({m['Author']})" for m in models_data])
    idx = int(sel.split("#")[1].split(" ")[0]) - 1
    m = models_data[idx]
    st.markdown("---")

    b = bc.get(m["Rank"],"bg-std")
    st.markdown(f"""<div class="{'rank-card gold-card' if m['Rank']==1 else 'rank-card'}" style="text-align:left;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
            <div><span style="font-size:2rem;">{re[m['Rank']]}</span>
            <span style="font-size:1.5rem;font-weight:900;color:{rc[m['Rank']]}!important;margin-left:.5rem;">{m['Model']}</span></div>
            <span class="badge {b}">Rank #{m['Rank']} · Score {m['Composite']:.4f}</span>
        </div>
        <div style="color:#cbd5e1!important;margin-top:.5rem;">{m['Desc']}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Accuracy",f"{m['Accuracy']*100:.1f}%"); c2.metric("Macro F1",f"{m['Macro F1']:.2f}")
    c3.metric("Weighted F1",f"{m['Weighted F1']:.2f}"); c4.metric("Min Recall",f"{m['C1 Rec']:.2f}")
    c5.metric("Min F1",f"{m['C1 F1']:.2f}")

    col1,col2 = st.columns(2)
    with col1:
        cr = pd.DataFrame({"Metric":["Precision","Recall","F1-Score"],
                            "Class 0 (No)":[m["C0 Prec"],m["C0 Rec"],m["C0 F1"]],
                            "Class 1 (Yes)":[m["C1 Prec"],m["C1 Rec"],m["C1 F1"]]})
        fig = px.bar(cr.melt(id_vars="Metric"),x="Metric",y="value",color="variable",
                     barmode="group",color_discrete_sequence=["#6366f1","#f59e0b"],title="Per-Class Performance")
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=350,legend_title="",font=dict(color="#e2e8f0"))
        st.plotly_chart(fig,use_container_width=True)
    with col2:
        v = [m["Accuracy"],m["Macro F1"],m["C1 Rec"],m["C1 F1"],m["C0 F1"]]
        cats = ["Accuracy","Macro F1","Min Recall","Min F1","Maj F1"]
        fig = go.Figure(go.Scatterpolar(r=v+[v[0]],theta=cats+[cats[0]],fill="toself",line=dict(color=rc[m["Rank"]],width=3)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",radialaxis=dict(range=[0,1],gridcolor="rgba(255,255,255,.1)")),
                          template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=350,title="Model Radar",showlegend=False,font=dict(color="#e2e8f0"))
        st.plotly_chart(fig,use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### ✅ Strengths")
        for s in m["Pros"]: st.markdown(f"- {s}")
    with c2:
        st.markdown("#### ⚠️ Weaknesses")
        for w in m["Cons"]: st.markdown(f"- {w}")

    st.markdown("---")
    st.markdown(f"""<div class="reason-box" style="font-size:1rem;">
        💡 <b>Why this model is ranked #{m['Rank']}:</b> {m['Reason']}
    </div>""", unsafe_allow_html=True)

else:
    st.markdown("# 📊 Side-by-Side Comparison")
    st.markdown("---")
    metric = st.selectbox("Metric",["Accuracy","Macro F1","Weighted F1","C1 Prec","C1 Rec","C1 F1","Composite"])
    fig = px.bar(df.sort_values(metric,ascending=False),x="Model",y=metric,color="Model",
                 color_discrete_sequence=["#fbbf24","#e2e8f0","#fb923c","#c4b5fd","#a5b4fc","#818cf8"],text_auto=".3f")
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=420,showlegend=False,font=dict(color="#e2e8f0"))
    fig.update_traces(textposition="outside",textfont_size=13)
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("### 🕸 All Models Radar")
    rmets = ["Accuracy","Macro F1","C1 Rec","C1 F1","C0 F1"]
    fig = go.Figure()
    for i,m in enumerate(models_data):
        v = [m[k] for k in rmets]+[m[rmets[0]]]
        fig.add_trace(go.Scatterpolar(r=v,theta=rmets+[rmets[0]],fill="toself",name=f"#{m['Rank']} {m['Model']}",line=dict(color=rc[m['Rank']])))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",radialaxis=dict(range=[0,1],gridcolor="rgba(255,255,255,.08)")),
                      template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=500,legend=dict(orientation="h",y=-0.2),font=dict(color="#e2e8f0"))
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("### 🔥 Performance Heatmap")
    hm = df[["Model","Accuracy","Macro F1","Weighted F1","C1 Prec","C1 Rec","C1 F1","Composite"]].set_index("Model")
    fig = px.imshow(hm,color_continuous_scale="Viridis",aspect="auto",text_auto=".3f")
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=350,font=dict(color="#e2e8f0"))
    st.plotly_chart(fig,use_container_width=True)
