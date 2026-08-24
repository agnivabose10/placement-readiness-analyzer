from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from readiness import readiness_breakdown, recommendations

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "readiness_model.joblib"

st.set_page_config(page_title="CareerLens | Placement Readiness", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background:radial-gradient(circle at 80% 0%,rgba(124,58,237,.13),transparent 28rem),linear-gradient(180deg,#08111f 0%,#0b1324 100%); color:#eaf0ff; }
[data-testid="stSidebar"] { background:rgba(8,17,31,.97); border-right:1px solid rgba(148,163,184,.16); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1240px; padding-top:2rem; padding-bottom:4rem; }
.hero { padding:2.1rem 2.3rem; border:1px solid rgba(148,163,184,.18); border-radius:24px; background:linear-gradient(125deg,rgba(19,34,57,.96),rgba(34,26,65,.92)); box-shadow:0 24px 60px rgba(0,0,0,.24); margin-bottom:1.4rem; }
.eyebrow { color:#8b9cff; font-size:.76rem; font-weight:800; letter-spacing:.16em; }
.hero h1 { font-size:clamp(2rem,5vw,3.4rem); line-height:1.04; margin:.55rem 0 .75rem; }
.hero h1 span { background:linear-gradient(90deg,#8b9cff,#c68cff,#4ee1c1); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { color:#aab7ce; font-size:1.02rem; max-width:720px; margin:0; line-height:1.7; }
.notice { background:rgba(245,158,11,.08); border:1px solid rgba(245,158,11,.25); color:#f8d89a; padding:.85rem 1rem; border-radius:14px; font-size:.84rem; }
.metric-card { min-height:138px; padding:1.25rem; border-radius:19px; background:linear-gradient(145deg,rgba(22,36,60,.96),rgba(16,27,47,.96)); border:1px solid rgba(148,163,184,.16); box-shadow:0 14px 28px rgba(0,0,0,.16); }
.metric-label { color:#8fa0ba; font-size:.76rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
.metric-value { color:#f7f9ff; font-size:2.05rem; font-weight:800; margin:.35rem 0 .1rem; }
.metric-sub { color:#8fa0ba; font-size:.78rem; }
.section-title { font-size:1.15rem; font-weight:800; margin:1.8rem 0 .9rem; }
.skill-row { margin:.75rem 0 1rem; }
.skill-head { display:flex; justify-content:space-between; font-size:.86rem; margin-bottom:.38rem; }
.skill-name { color:#dce5f5; font-weight:600; } .skill-score { color:#93a4c2; }
.skill-track { height:10px; background:#17243a; border-radius:999px; overflow:hidden; }
.skill-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#776cff,#b26cff,#43d4b2); }
.action-card { padding:1rem 1.05rem; margin:.65rem 0; border-radius:15px; background:rgba(20,34,56,.88); border:1px solid rgba(148,163,184,.14); display:flex; gap:.85rem; align-items:flex-start; }
.action-number { flex:0 0 30px; height:30px; border-radius:10px; display:grid; place-items:center; color:white; font-weight:800; background:linear-gradient(135deg,#6c63ff,#a855f7); }
.action-text { color:#cbd6e8; line-height:1.55; padding-top:.2rem; }
.empty-card { text-align:center; padding:3.6rem 2rem; border-radius:22px; background:rgba(15,27,47,.65); border:1px dashed rgba(148,163,184,.26); }
.empty-icon { font-size:3rem; margin-bottom:.8rem; } .empty-card h3 { margin:.2rem 0 .45rem; }
.empty-card p { color:#91a0b9; max-width:510px; margin:auto; line-height:1.6; }
div.stButton>button { border:0; border-radius:13px; min-height:48px; font-weight:800; background:linear-gradient(90deg,#685cff,#a855f7); color:white; box-shadow:0 10px 24px rgba(104,92,255,.22); }
div.stButton>button:hover { color:white; border:0; transform:translateY(-1px); }
#MainMenu, footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def metric_card(label, value, subtitle):
    return f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-sub">{subtitle}</div></div>'

def skill_bar(name, score):
    score = max(0, min(100, score))
    return f'<div class="skill-row"><div class="skill-head"><span class="skill-name">{name}</span><span class="skill-score">{score:.0f}/100</span></div><div class="skill-track"><div class="skill-fill" style="width:{score}%"></div></div></div>'

st.markdown("""
<section class="hero"><div class="eyebrow">CAREERLENS · AI READINESS STUDIO</div>
<h1>Turn preparation into a<br><span>clear placement plan.</span></h1>
<p>Measure your current readiness, discover the skills holding you back, and leave with a focused action plan built around your profile.</p></section>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎯 Your profile")
    st.caption("Move the sliders to match your latest scores.")
    with st.expander("📚 Academics & coding", expanded=True):
        cgpa = st.slider("CGPA",4.0,10.0,7.5,.1)
        dsa = st.number_input("DSA problems solved",0,1000,150,10)
        coding = st.slider("Coding test score",0,100,60)
        aptitude = st.slider("Aptitude score",0,100,60)
        technical = st.slider("Technical score",0,100,60)
    with st.expander("🗣️ Profile & communication", expanded=True):
        communication = st.slider("Communication score",0.0,10.0,6.0,.5)
        resume = st.slider("Resume score",0.0,10.0,6.0,.5)
        projects = st.number_input("Projects",0,10,2)
        internships = st.number_input("Internships",0,5,0)
        certifications = st.number_input("Certifications",0,15,2)
    with st.expander("⚡ Practice & consistency"):
        mocks = st.number_input("Mock interviews",0,20,1)
        hours = st.slider("Study hours per week",0,60,15)
        consistency = st.slider("Consistency score",0.0,10.0,6.0,.5)
        backlogs = st.number_input("Active backlogs",0,10,0)
    assess = st.button("Analyze my readiness →",type="primary",use_container_width=True)

profile = {"cgpa":cgpa,"dsa_problems_solved":dsa,"coding_test_score":coding,"aptitude_score":aptitude,"communication_score":communication,"technical_score":technical,"resume_score":resume,"projects_count":projects,"internships_count":internships,"certifications_count":certifications,"mock_interviews":mocks,"study_hours_weekly":hours,"consistency_score":consistency,"backlogs":backlogs}

if not assess:
    st.markdown('<div class="empty-card"><div class="empty-icon">📊</div><h3>Your readiness report will appear here</h3><p>Complete the profile in the sidebar, then select <b>Analyze my readiness</b> to see your score, skill gaps and personalized plan.</p></div>',unsafe_allow_html=True)
else:
    result = readiness_breakdown(profile)
    bundle = load_model()
    probability = float(bundle["model"].predict_proba(pd.DataFrame([profile])[bundle["features"]])[0,1])*100
    notes = {"Job Ready":"Strong profile—focus on interview conversion.","Almost Ready":"Close to target—strengthen your lowest areas.","Developing":"Good foundation—consistency creates the biggest gain.","Not Ready":"Start with fundamentals and a repeatable routine."}
    cols = st.columns(3)
    cards = [("Readiness score",f"{result['score']}/100","Transparent weighted assessment"),("Current level",result["level"],notes[result["level"]]),("Model estimate",f"{probability:.1f}%","Experimental synthetic-data output")]
    for col, card in zip(cols,cards):
        with col: st.markdown(metric_card(*card),unsafe_allow_html=True)
    st.progress(int(result["score"])/100,text=f"Overall readiness · {result['score']}%")
    report_tab, plan_tab, method_tab = st.tabs(["📊 Skill report","🚀 Action plan","🧠 How scoring works"])
    with report_tab:
        st.markdown('<div class="section-title">Your preparation profile</div>',unsafe_allow_html=True)
        names = {"coding_test_score":"Coding","aptitude_score":"Aptitude","technical_score":"Technical fundamentals","communication_percent":"Communication","resume_percent":"Resume","consistency_percent":"Consistency"}
        left,right = st.columns(2,gap="large")
        for index,(key,score) in enumerate(result["skills"].items()):
            with (left if index%2==0 else right): st.markdown(skill_bar(names[key],score),unsafe_allow_html=True)
    with plan_tab:
        st.markdown('<div class="section-title">Your next four moves</div>',unsafe_allow_html=True)
        for index,item in enumerate(recommendations(profile,result["skills"]),1):
            st.markdown(f'<div class="action-card"><div class="action-number">{index}</div><div class="action-text">{item}</div></div>',unsafe_allow_html=True)
    with method_tab:
        st.markdown('<div class="section-title">A score you can understand</div>',unsafe_allow_html=True)
        st.write("The readiness score is rule-based and transparent. It is separate from the experimental machine-learning estimate.")
        weights = pd.DataFrame({"Area":["Coding","Aptitude","Technical","Communication","Resume","Consistency"],"Weight":[25,20,20,15,10,10]}).set_index("Area")
        st.bar_chart(weights,color="#8b7cff")
        st.markdown('<div class="notice">⚠️ The bundled model uses synthetic demonstration data. Treat its probability as a project feature—not as a real hiring guarantee.</div>',unsafe_allow_html=True)
