"""사내 직무 전환 매칭 — People Analytics 기말 프로젝트 (U2025004 김란)
모든 데이터는 가상데이터(시뮬레이션)입니다."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pa_core import build, candidates_for, PARTS, NEW_JOB, REQ, SKILLS, SKILL_KR

st.set_page_config(page_title="사내 직무 전환 매칭 분석", layout="wide")
BASE = Path(__file__).parent
R = json.loads((BASE / "data" / "results.json").read_text(encoding="utf-8"))
TEAL, ORANGE, PURPLE = "#008C9E", "#E36414", "#7B4FB0"


@st.cache_data
def load():
    emp, C, pred, mv = build(seed=2026)
    return emp, C, pred, mv


emp, C, pred, mv = load()

st.warning("이 앱의 모든 인물·수치는 가상데이터(시뮬레이션, 시드 2026)입니다. 실제 직원 정보가 아닙니다.")
st.title("사내 직무 전환, '매칭 점수'로 성과와 안착을 높일 수 있는가")
st.caption("AI기반 People Analytics 기말 개인프로젝트 · 리더십과 코칭 전공 U2025004 김란")

role = st.sidebar.radio("사용자 권한", ["충원 팀장", "HR 관리자"], help="팀장은 가명 ID·역량 갭만 봅니다. 이전 성과 등 원자료는 HR만 열람합니다.")
st.sidebar.markdown("**사용법**\n1. 요약 탭에서 결론 확인\n2. 매칭 추천 탭에서 공모 직무 선택\n3. 표본 시뮬레이터에서 우리 조직 규모 입력")

tabs = st.tabs(["① 요약", "② 매칭 추천", "③ 분석 결과", "④ 표본 시뮬레이터", "⑤ 이론·설명서"])
P = R["power_alt"]
H1 = R["H1_ancova"]["table"][1]

# ① 요약 ------------------------------------------------------------------
with tabs[0]:
    st.subheader("결론: 100명 본부 규모로는 '성과 효과'를 증명할 수 없다 — 측정 설계를 바꿔야 한다")
    c1, c2, c3 = st.columns(3)
    c1.metric("3년 누적 전환 표본", f"{R['n_moves']}건", f"이탈 {R['n_fail']}건 (EPV {R['H2_epv']})", delta_color="off")
    c2.metric("성과 총효과 검정력 (n=36)", f"{P['36']['h1']*100:.0f}%", "권장 80%", delta_color="off")
    c3.metric("매개경로 검정력 (n=200)", f"{P['200']['mediation']*100:.0f}%", "전사 약 550명 × 3년", delta_color="off")
    st.markdown(f"""
- **Q1 성과**: 이동 전 성과를 통제한 고적합군 차이 **{H1['b']:.1f}점** (95% CI {H1['ci_lo']:.1f} ~ +{H1['ci_hi']:.1f}, p={H1['p']:.2f}) → 이 표본으로는 판별 불가
- **Q2 안착**: 알고리즘 점수와 안착의 상관은 r={R['corr']['match_score']['retained_1yr']:.2f}, 6개월 체감 적합도와 안착은 r={R['corr']['fit_perceived']['retained_1yr']:.2f}
- **Q3 신규 직무**: 결과 데이터가 없으므로 ML 예측 대신 후보 좁히기 + 역량 갭 기반 육성 처방
""")
    st.info("**제언** ① 매칭 점수는 선발 기준이 아닌 면담·온보딩 보조로만 사용 ② 전환자 전원 6개월 체감 적합도 체크인 ③ 전사 확대 후 n≈200에서 경로모형 재검증 ④ 공모마다 공정성(AIR) 자동 점검")

# ② 매칭 추천 --------------------------------------------------------------
with tabs[1]:
    st.subheader("공모 직무를 고르면 상위 3명의 후보와 역량 갭을 보여줍니다")
    job = st.selectbox("공모 직무", PARTS + [NEW_JOB], index=len(PARTS))
    cand = candidates_for(emp, C, pred, job)
    top = cand.head(3)
    cols = st.columns(3)
    for col, (_, r) in zip(cols, top.iterrows()):
        with col:
            st.markdown(f"#### {r.emp_id} · 현 {r.cur_part}")
            st.metric("매칭 점수", f"{r.match_score:.2f}")
            fig = go.Figure()
            cats = [SKILL_KR[s] for s in SKILLS]
            fig.add_trace(go.Scatterpolar(r=[REQ[job][s] for s in SKILLS] + [REQ[job][SKILLS[0]]], theta=cats + cats[:1], name="직무 요구", line=dict(color=ORANGE)))
            fig.add_trace(go.Scatterpolar(r=[r[f"{s}_skill"] for s in SKILLS] + [r[f"{SKILLS[0]}_skill"]], theta=cats + cats[:1], name="보유 역량", line=dict(color=TEAL)))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 5])), height=300, margin=dict(l=30, r=30, t=20, b=20), legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)
            gaps = {SKILL_KR[s]: REQ[job][s] - r[f"{s}_skill"] for s in SKILLS}
            worst = max(gaps, key=gaps.get)
            if gaps[worst] > 0:
                st.write(f"처방: **{worst}** 역량이 요구치보다 {gaps[worst]:.1f}점 낮습니다. 배치 첫 달 관련 교육을 권장합니다.")
            else:
                st.write("처방: 요구 역량을 모두 충족합니다. 직무 맥락 온보딩에 집중하세요.")
    st.caption("점수는 후보 정렬용입니다. 탈락 사유로 쓰지 말고, 최종 결정은 면담으로 합니다.")
    if role == "HR 관리자":
        st.markdown("**HR 전용: 전체 후보 목록**")
        st.dataframe(cand.drop(columns=["gender"]).merge(emp[["emp_id", "pre_perf"]], on="emp_id").round(3), use_container_width=True)
        c = cand.copy(); c["top"] = c.index.isin(cand.head(int(len(cand) * .2)).index)
        rate = c.groupby("gender").top.mean()
        air = rate.min() / rate.max() if rate.max() > 0 else np.nan
        (st.error if air < 0.8 else st.success)(f"공정성 점검: 성별 상위 20% 선정비율 비(AIR) = {air:.2f} (기준 0.8)")
    else:
        st.caption("이전 성과·평가 원자료는 HR 관리자 권한에서만 표시됩니다.")

# ③ 분석 결과 --------------------------------------------------------------
with tabs[2]:
    st.subheader("분석 결과 (n=36, 통제: 이동 전 성과·근속·직무 난이도)")
    if role != "HR 관리자":
        st.info("분석 원자료는 HR 관리자 권한에서 볼 수 있습니다. 아래는 집계 결과입니다.")
    st.markdown("**H1 ANCOVA (Y = 1년 후 성과)**")
    st.dataframe(pd.DataFrame(R["H1_ancova"]["table"]), use_container_width=True)
    a = R["H1_assumptions"]
    st.caption(f"부분 η²={R['H1_ancova']['partial_eta2']} · 정규성 p={a['shapiro_p']} · 등분산 p={a['levene_p']} · 기울기 동질성 p={a['slopes_homog_p']} · VIF 최대 {max(a['vif']):.2f}")
    st.markdown("**H2 로지스틱 (Y = 1년 안착)**")
    st.dataframe(pd.DataFrame(R["H2_logit"]), use_container_width=True)
    st.caption(f"LOOCV AUC = {R['H2_loocv_auc']} · EPV = {R['H2_epv']} (권장 10 이상)")
    p3 = R["H3_path"]
    st.markdown("**H3 경로분석 (매칭 → 체감 적합도 → 성과)**")
    st.write(f"a경로 b={p3['a']['b']:.2f} (p={p3['a']['p']:.2f}), b경로 b={p3['b']['b']:.2f} (p={p3['b']['p']:.2f}), 간접효과 {p3['indirect']} (부트스트랩 95% CI {p3['ind_ci'][0]} ~ {p3['ind_ci'][1]})")
    if role == "HR 관리자":
        st.download_button("전환 데이터 CSV (Jamovi 교차확인용)", mv.drop(columns=["_ability", "_genuine", "_true_fit"]).to_csv(index=False).encode("utf-8-sig"), "moves.csv")

# ④ 표본 시뮬레이터 ---------------------------------------------------------
with tabs[3]:
    st.subheader("우리 조직 규모로 무엇을 검증할 수 있나")
    c1, c2, c3 = st.columns(3)
    hc = c1.number_input("대상 인원(명)", 50, 5000, 100, step=50)
    rate = c2.slider("연 이동률(%)", 5, 25, 12)
    yrs = c3.slider("누적 연수", 1, 5, 3)
    n = hc * rate / 100 * yrs
    ns = np.array([36, 60, 100, 200, 400])
    pm = np.array([P[str(k)]["mediation"] for k in ns]); ph = np.array([P[str(k)]["h1"] for k in ns])
    interp = lambda y: float(np.interp(np.log(max(n, 36)), np.log(ns), y)) if n <= 400 else float(y[-1])
    st.metric("예상 전환 표본", f"{n:.0f}건")
    c1, c2 = st.columns(2)
    c1.metric("매개경로 검정력", f"{interp(pm)*100:.0f}%" + ("+" if n > 400 else ""))
    c2.metric("성과 총효과 검정력", f"{interp(ph)*100:.0f}%" + ("+" if n > 400 else ""))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=pm * 100, name="매개경로", mode="lines+markers", line=dict(color=TEAL)))
    fig.add_trace(go.Scatter(x=ns, y=ph * 100, name="성과 총효과", mode="lines+markers", line=dict(color=ORANGE)))
    fig.add_hline(y=80, line_dash="dot", annotation_text="80%")
    fig.add_vline(x=min(max(n, 36), 400), line_color=PURPLE, annotation_text="우리 조직")
    fig.update_layout(xaxis_title="전환 표본 수 (로그)", xaxis_type="log", yaxis_title="검정력 (%)", yaxis_range=[0, 100], height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("검정력은 근거 기반 생성 규칙으로 몬테카를로 300회 반복한 결과를 보간한 값입니다. 효과를 0으로 넣은 경우 1종 오류는 3~5%였습니다.")

# ⑤ 이론·설명서 -------------------------------------------------------------
with tabs[4]:
    st.subheader("이론적 근거와 데이터 생성 규칙")
    st.markdown("""
**연구모형**: 매칭 점수(X) → 6개월 체감 적합도(M) → 1년 성과(Y1) / 1년 안착(Y2)

- 개인-직무 적합성(요구-능력 적합): PJ fit은 직무만족 ρ=.56, 이직의도 ρ=−.46과 강하게, 전반 성과 ρ=.20·실제 이직 ρ=−.08과 약하게 연관 (Kristof-Brown et al., 2005) → 체감 적합도를 매개로 설정
- 계획된 직무 순환과 인적자본 (Campion et al., 1994) → 직무 난이도 통제
- JD-R 모형 (Bakker & Demerouti, 2007): 직무 전환의 높은 요구를 역량 적합이라는 개인 자원이 완충 → 후속 설계에서 직무효능감·직무만족 이중 매개(각 4문항, CFA 후 잠재변수 SEM, n≥200)
- 성과의 1년 안정성 .67~.85 (Sturman et al., 2005) → 이동 전후 성과 상관 .60으로 하향 가정

| 항목 | 설정 | 근거 |
|---|---|---|
| 표본 | 100명, 연 이동률 12%, 3년 → 36건 | 가정 (민감도: 시뮬레이터 탭) |
| 체감 적합도 → 성과 | β=.20 | Kristof-Brown et al. (2005) |
| 매칭 → 체감 적합도 | β=.50 | 가정 |
| 안착 기준율 | 80%, 체감 1SD당 로짓 +0.5 | 가정 |
| JD 텍스트 | 요구역량 키워드로 작성한 가상 JD | 실제 크롤링 아님 |

**사용 원칙**: 점수는 정렬용, 탈락 사유 금지 · 팀장에게는 가명 ID와 역량 갭만 · 익명 게시판 작성자 식별 기능 없음 · 공모마다 AIR 점검

**AI 활용**: Claude(Anthropic)로 코드·문헌 수치 확인·초안 작성. 문헌 수치는 원문 표와 대조, 통계값은 재실행으로 검증.
""")
