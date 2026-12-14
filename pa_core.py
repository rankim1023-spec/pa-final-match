"""가상데이터 생성 + 매칭 점수 산출 (분석 스크립트와 Streamlit 앱이 함께 사용).
모든 데이터는 가상(시뮬레이션)이며, 생성 규칙의 근거는 PARAMS 주석에 기재."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

PARTS = ["브랜드", "퍼포먼스", "CRM·데이터", "콘텐츠"]
NEW_JOB = "AI마케팅"
SKILLS = ["data", "media", "content", "brand"]
SKILL_KR = {"data": "데이터분석", "media": "매체·광고운영", "content": "콘텐츠기획", "brand": "브랜드전략"}

# 직무 요구 역량(1~5) — 직무 간 차이를 드러내기 위한 설계값(가정)
REQ = {
    "브랜드":     {"data": 2.5, "media": 3.0, "content": 3.5, "brand": 4.5},
    "퍼포먼스":   {"data": 4.0, "media": 4.5, "content": 2.5, "brand": 2.5},
    "CRM·데이터": {"data": 4.5, "media": 3.0, "content": 2.5, "brand": 2.5},
    "콘텐츠":     {"data": 2.0, "media": 3.0, "content": 4.5, "brand": 3.5},
    "AI마케팅":   {"data": 4.5, "media": 3.5, "content": 3.5, "brand": 3.0},
}
COMPLEXITY = {"브랜드": 3, "퍼포먼스": 4, "CRM·데이터": 4, "콘텐츠": 3, "AI마케팅": 5}

# 가상 JD 텍스트: 채용공고에서 흔한 요구역량 키워드를 조합해 작성(실제 크롤링 아님)
JD = {
    "브랜드": "브랜드 아이덴티티 브랜드전략 포지셔닝 캠페인 기획 소비자 인사이트 브랜드 경험 톤앤매너 IMC 런칭 시장조사 컨셉 개발",
    "퍼포먼스": "퍼포먼스 마케팅 광고 운영 ROAS CPA 매체 운영 구글애즈 메타 광고 GA4 전환 최적화 AB테스트 입찰 예산 관리 대시보드",
    "CRM·데이터": "CRM 고객 세분화 리텐션 LTV SQL 데이터 분석 코호트 앱푸시 이메일 자동화 고객 여정 세그먼트 대시보드 파이썬",
    "콘텐츠": "콘텐츠 기획 숏폼 영상 카피라이팅 SNS 운영 크리에이터 협업 편집 스토리텔링 인스타그램 유튜브 트렌드 기획안",
    "AI마케팅": "생성형 AI 프롬프트 자동화 데이터 분석 파이썬 콘텐츠 생성 개인화 추천 실험 설계 LLM 활용 마케팅 자동화 대시보드",
}
ESCAPE_WORDS = "스트레스 새로운 환경 변화 필요 지침 현부서 어려움 분위기 쉬고 싶음 다른 일".split()

PARAMS = dict(
    n_emp=100, years=3, move_rate=0.12,   # 연 이동률 12% 가정(10~15% 민감도 분석)
    r_pre_post=0.60,  # Sturman et al.(2005) 1년 성과 안정성 .67~.85 → 직무 변경으로 하향 가정
    b_fit_perf=0.20,  # Kristof-Brown et al.(2005) PJ fit–overall performance ρ=.20
    a_match_m=0.50,   # 알고리즘 매칭 → 체감 적합도(6개월 설문) 경로(가정)
    retain_base=0.80, # 1년 안착 기준율(가정)
    b_m_retain=0.50,  # 체감 적합도 1SD당 안착 로짓(가정; 이직의도 ρ=-.46, 실제이직 ρ=-.08 사이)
)


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def make_employees(rng, n=100):
    cur = np.repeat(PARTS, n // len(PARTS))
    main = {"브랜드": "brand", "퍼포먼스": "media", "CRM·데이터": "data", "콘텐츠": "content"}
    sk = {}
    for s in SKILLS:
        base = 2.6 + rng.normal(0, 0.7, n)
        base += np.where([main[c] == s for c in cur], 1.2, 0)
        sk[s] = np.clip(np.round(base, 1), 1, 5)
    tenure = np.clip(np.round(rng.gamma(2.2, 2.6, n), 1), 0.5, 22)
    grade = np.clip(np.digitize(tenure, [3, 7, 12, 17]) + 1, 1, 5)
    ability = rng.normal(0, 1, n)
    pre = np.clip(70 + 10 * ability, 35, 100).round(1)
    gender = rng.choice(["F", "M"], n, p=[0.55, 0.45])  # 공정성 점검용(성과에 영향 없음)
    ai_affinity = np.clip(np.round(2.5 + 0.5 * _z(sk["data"]) + rng.normal(0, .8, n), 1), 1, 5)
    df = pd.DataFrame({"emp_id": [f"E{i+1:03d}" for i in range(n)], "cur_part": cur,
                       "tenure": tenure, "grade_num": grade, "gender": gender,
                       "pre_perf": pre, "ai_affinity": ai_affinity, **{f"{s}_skill": sk[s] for s in SKILLS}})
    df["_ability"] = ability
    df["_genuine"] = rng.normal(0, 1, n)  # 지원 동기 진정성(잠재, 관측 불가)
    return df


def skill_fit(row, job):
    """Demands-Abilities fit: 요구치 대비 부족분 평균(0=완전충족)."""
    gaps = [max(REQ[job][s] - row[f"{s}_skill"], 0) for s in SKILLS]
    return -float(np.mean(gaps))


def make_statement(rng, row, job):
    vocab = JD[job].split()
    p_kw = 1 / (1 + np.exp(-(0.9 * row["_genuine"] + 1.2 * (skill_fit(row, job) + 0.6))))
    words = []
    for _ in range(22):
        if rng.random() < p_kw:
            words.append(rng.choice(vocab))
        elif rng.random() < 0.5:
            words.append(rng.choice(ESCAPE_WORDS))
        else:
            words.append(rng.choice(JD[rng.choice(PARTS)].split()))
    return " ".join(words)


def collab_matrix(rng, emp):
    """과거 파트 간 협업 평점(1~5), 결측=협업 이력 없음."""
    M = np.full((len(emp), len(PARTS)), np.nan)
    for i, r in emp.iterrows():
        for j, p in enumerate(PARTS):
            if p == r.cur_part:
                continue
            if rng.random() < 0.45:
                M[i, j] = np.clip(round(3 + 1.6 * (skill_fit(r, p) + 0.6) + rng.normal(0, .7)), 1, 5)
    return M


def svd_scores(M, k=2):
    filled = np.where(np.isnan(M), np.nanmean(M), M)
    mu = filled.mean(axis=0)
    svd = TruncatedSVD(n_components=k, random_state=0)
    U = svd.fit_transform(filled - mu)
    return U @ svd.components_ + mu  # 예측 평점


def text_similarity(statements, jobs):
    """서술문×JD 코사인 유사도. 어휘(IDF)는 전체 서술문+전체 JD로 학습."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
    vec.fit(list(statements) + list(JD.values()))
    return cosine_similarity(vec.transform(statements), vec.transform([JD[j] for j in jobs]))


def hybrid(cf_pred, has_hist, txt):
    cf = (cf_pred - 1) / 4
    t = (txt - txt.min()) / (txt.max() - txt.min() + 1e-9)
    w_t = np.where(has_hist, 0.5, 0.8)  # 협업 이력 없으면 텍스트 가중 80%
    return np.clip(w_t * t + (1 - w_t) * np.clip(cf, 0, 1), 0, 1)


def build(seed=2026, params=None, n_movers=None):
    P = dict(PARAMS, **(params or {}))
    rng = np.random.default_rng(seed)
    emp = make_employees(rng, P["n_emp"])
    C = collab_matrix(rng, emp)
    pred = svd_scores(C)
    if n_movers is None:
        n_movers = int(round(P["n_emp"] * P["move_rate"] * P["years"]))
    # 관행적 이동: 성과 낮은 직원이 더 자주 이동(부서 이기주의·회색지대 반영)
    w = 1 / (1 + np.exp(-(-0.6 * _z(emp.pre_perf))))
    idx = rng.choice(len(emp), size=min(n_movers, len(emp)), replace=n_movers > len(emp), p=w / w.sum())
    rows = []
    for k, i in enumerate(idx):
        r = emp.iloc[i]
        opts = [p for p in PARTS if p != r.cur_part]
        target = rng.choice(opts)
        rows.append(dict(move_id=f"M{k+1:03d}", year=2023 + k % P["years"], emp_id=r.emp_id,
                         from_part=r.cur_part, target_part=target,
                         statement_text=make_statement(rng, r, target)))
    mv = pd.DataFrame(rows).merge(emp, on="emp_id")
    jcol = [PARTS.index(t) for t in mv.target_part]
    ei = [emp.index[emp.emp_id == e][0] for e in mv.emp_id]
    mv["cf_pred"] = pred[ei, jcol]
    mv["has_hist"] = ~np.isnan(C[ei, jcol])
    S = text_similarity(mv.statement_text.tolist(), PARTS)
    mv["text_sim"] = S[np.arange(len(mv)), jcol]
    mv["match_score"] = hybrid(mv.cf_pred.values, mv.has_hist.values, mv.text_sim.values).round(3)
    mv["job_complexity"] = mv.target_part.map(COMPLEXITY)
    # ---- 결과 생성(잠재 적합도 → 체감 적합도 → 성과·안착) ----
    sf = np.array([skill_fit(r, r.target_part) for _, r in mv.iterrows()])
    F = _z(0.65 * _z(sf) + 0.35 * mv._genuine.values) if len(mv) > 2 else sf
    m_z = P["a_match_m"] * F + np.sqrt(1 - P["a_match_m"] ** 2) * rng.normal(0, 1, len(mv))
    pre_z = (mv.pre_perf.values - 70) / 10
    comp_z = (mv.job_complexity.values - 3.5) / 0.5
    resid = np.sqrt(max(1 - P["r_pre_post"] ** 2 - P["b_fit_perf"] ** 2 - 0.1 ** 2, 0.05))
    post_z = P["r_pre_post"] * pre_z + P["b_fit_perf"] * m_z - 0.10 * comp_z + resid * rng.normal(0, 1, len(mv))
    mv["fit_perceived"] = np.clip(np.round(3.2 + 0.7 * m_z, 1), 1, 5)  # 6개월 체감 적합도(1~5)
    mv["post_perf"] = np.clip(70 + 10 * post_z, 30, 100).round(1)
    lo = np.log(P["retain_base"] / (1 - P["retain_base"])) + P["b_m_retain"] * m_z - 0.3 * comp_z
    mv["retained_1yr"] = (rng.random(len(mv)) < 1 / (1 + np.exp(-lo))).astype(int)
    mv["_true_fit"] = F
    return emp, C, pred, mv


def candidates_for(emp, C, pred, job, seed=7):
    """특정 공모 직무에 대한 전 직원 매칭 점수(앱의 팀장 화면)."""
    rng = np.random.default_rng(seed)
    stm = [make_statement(rng, r, job) for _, r in emp.iterrows()]
    txt = text_similarity(stm, [job])[:, 0]
    if job in PARTS:
        j = PARTS.index(job)
        cf, hist = pred[:, j], ~np.isnan(C[:, j])
    else:  # 신규 직무: 협업 이력 없음 → 텍스트 80% + 역량 적합 20%(콜드스타트)
        cf = np.array([4 * (skill_fit(r, job) + 2) / 2 + 1 for _, r in emp.iterrows()])
        hist = np.zeros(len(emp), bool)
    out = emp[["emp_id", "cur_part", "tenure", "grade_num", "gender", "ai_affinity"] + [f"{s}_skill" for s in SKILLS]].copy()
    out["text_sim"] = txt
    out["match_score"] = hybrid(cf, hist, txt).round(3)
    out["skill_fit"] = [skill_fit(r, job) for _, r in emp.iterrows()]
    out = out[out.cur_part != job]
    return out.sort_values("match_score", ascending=False)
