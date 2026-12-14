import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pa_core import build, candidates_for, PARAMS, NEW_JOB

OUT = str(__import__("pathlib").Path(__file__).parent / "data")


def ols(y, X, names):
    X = np.column_stack([np.ones(len(y)), X]); y = np.asarray(y, float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b; n, k = X.shape; df = n - k
    s2 = res @ res / df; cov = s2 * np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(cov))
    t = b / se; p = 2 * stats.t.sf(abs(t), df); tc = stats.t.ppf(.975, df)
    r2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
    tab = pd.DataFrame({"term": ["const"] + names, "b": b, "se": se, "t": t, "p": p,
                        "ci_lo": b - tc * se, "ci_hi": b + tc * se})
    return tab, res, r2, df


def logit(y, X, names):
    X = np.asarray(X, float)
    m = LogisticRegression(C=np.inf, max_iter=5000).fit(X, y)
    b = np.r_[m.intercept_, m.coef_[0]]; Xc = np.column_stack([np.ones(len(y)), X])
    p = 1 / (1 + np.exp(-Xc @ b)); W = p * (1 - p)
    cov = np.linalg.inv(Xc.T @ (Xc * W[:, None])); se = np.sqrt(np.diag(cov)); z = b / se
    return pd.DataFrame({"term": ["const"] + names, "b": b, "se": se, "z": z,
                         "p": 2 * stats.norm.sf(abs(z)), "OR": np.exp(b),
                         "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se)})


def vif(X):
    X = np.asarray(X, float); out = []
    for j in range(X.shape[1]):
        _, _, r2, _ = ols(X[:, j], np.delete(X, j, 1), ["x"] * (X.shape[1] - 1)); out.append(1 / (1 - r2))
    return out


def main_analysis(mv):
    R = {}
    mv = mv.copy()
    mv["high_match"] = (mv.match_score >= mv.match_score.median()).astype(int)
    ctrl = ["pre_perf", "tenure", "job_complexity"]
    R["n_moves"] = len(mv); R["n_fail"] = int((mv.retained_1yr == 0).sum())
    R["desc"] = mv[["match_score", "fit_perceived", "pre_perf", "post_perf", "tenure", "retained_1yr"]].describe().round(2).to_dict()
    R["corr"] = mv[["match_score", "fit_perceived", "pre_perf", "post_perf", "retained_1yr"]].corr().round(2).to_dict()
    R["validity_match_truefit"] = round(float(np.corrcoef(mv.match_score, mv._true_fit)[0, 1]), 2)
    # H1 ANCOVA (집단) ------------------------------------------------
    X = mv[["high_match"] + ctrl].values
    tab, res, r2, df = ols(mv.post_perf, X, ["high_match"] + ctrl)
    tab0, res0, _, _ = ols(mv.post_perf, mv[ctrl].values, ctrl)
    ss_eff = res0 @ res0 - res @ res; pe2 = ss_eff / (ss_eff + res @ res)
    adj = {g: float(tab.b[0] + tab.b[1] * g + sum(tab.b[i + 2] * mv[c].mean() for i, c in enumerate(ctrl))) for g in (0, 1)}
    d_adj = tab.b[1] / np.sqrt(res @ res / df)
    R["H1_ancova"] = dict(table=tab.round(3).to_dict("records"), r2=round(r2, 3), partial_eta2=round(pe2, 3),
                          adj_means={"저적합": round(adj[0], 1), "고적합": round(adj[1], 1)}, d_adj=round(d_adj, 2))
    # 가정 점검
    sw = stats.shapiro(res); lev = stats.levene(res[mv.high_match == 1], res[mv.high_match == 0])
    Xi = np.column_stack([X, mv.high_match * (mv.pre_perf - mv.pre_perf.mean())])
    tabi, *_ = ols(mv.post_perf, Xi, ["high_match"] + ctrl + ["hm_x_pre"])
    R["H1_assumptions"] = dict(shapiro_p=round(sw.pvalue, 3), levene_p=round(lev.pvalue, 3),
                               slopes_homog_p=round(float(tabi.p.iloc[-1]), 3),
                               vif=[round(v, 2) for v in vif(X)])
    # H1 강건성: 연속형 match / 변화점수
    tabc, _, r2c, _ = ols(mv.post_perf, mv[["match_score"] + ctrl].values, ["match_score"] + ctrl)
    tabd, *_ = ols(mv.post_perf - mv.pre_perf, mv[["match_score", "tenure", "job_complexity"]].values, ["match_score", "tenure", "job_complexity"])
    R["H1_robust_cont"] = tabc.round(3).to_dict("records"); R["H1_robust_change"] = tabd.round(3).to_dict("records")
    # H2 로지스틱 ----------------------------------------------------
    mv["match10"] = mv.match_score * 10
    lg = logit(mv.retained_1yr.values, mv[["match10", "pre_perf", "tenure"]].values, ["match_per_0.1", "pre_perf", "tenure"])
    R["H2_logit"] = lg.round(3).to_dict("records")
    R["H2_epv"] = round(R["n_fail"] / 3, 1)
    # LOOCV AUC
    probs = []
    Xl = mv[["match10", "pre_perf", "tenure"]].values; yl = mv.retained_1yr.values
    for i in range(len(mv)):
        tr = np.arange(len(mv)) != i
        m = LogisticRegression(C=np.inf, max_iter=5000).fit(Xl[tr], yl[tr]); probs.append(m.predict_proba(Xl[[i]])[0, 1])
    R["H2_loocv_auc"] = round(roc_auc_score(yl, probs), 3)
    # H3 경로분석(관측변수 SEM) + 부트스트랩 간접효과 ------------------
    def paths(d):
        a, *_ = ols(d.fit_perceived, d[["match_score"] + ctrl].values, ["match_score"] + ctrl)
        b, *_ = ols(d.post_perf, d[["fit_perceived", "match_score"] + ctrl].values, ["fit_perceived", "match_score"] + ctrl)
        return a, b
    a, b = paths(mv)
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(2000):
        d = mv.sample(len(mv), replace=True, random_state=int(rng.integers(1e9)))
        aa, bb = paths(d); boot.append(aa.b[1] * bb.b[1])
    boot = np.array(boot)
    R["H3_path"] = dict(a=a.round(3).iloc[1].to_dict(), b=b.round(3).iloc[1].to_dict(), c_direct=b.round(3).iloc[2].to_dict(),
                        indirect=round(a.b[1] * b.b[1], 2), ind_ci=[round(np.percentile(boot, 2.5), 2), round(np.percentile(boot, 97.5), 2)])
    lgm = logit(mv.retained_1yr.values, mv[["fit_perceived", "match10", "pre_perf"]].values, ["fit_perceived", "match_per_0.1", "pre_perf"])
    R["H3_retain_path"] = lgm.round(3).to_dict("records")
    # 공정성(전체 직원 × 4개 파트 추천 Top20%) ----------------------------
    R["mv_table"] = mv
    return R


def power_sim(ns=(36, 60, 100, 200, 400), reps=300, null=False):
    out = {}
    for n in ns:
        hits_h1 = hits_med = 0
        for r in range(reps):
            P = {"b_fit_perf": 0.0, "a_match_m": 0.0, "b_m_retain": 0.0} if null else {}
            _, _, _, mv = build(seed=10000 + r, params=dict(P, n_emp=max(100, n)), n_movers=n)
            ctrl = mv[["pre_perf", "tenure", "job_complexity"]].values
            t1, *_ = ols(mv.post_perf, np.column_stack([mv.match_score, ctrl]), ["m", "a", "b", "c"])
            hits_h1 += t1.p[1] < .05
            a, *_ = ols(mv.fit_perceived, np.column_stack([mv.match_score, ctrl]), ["m", "a", "b", "c"])
            b, *_ = ols(mv.post_perf, np.column_stack([mv.fit_perceived, mv.match_score, ctrl]), ["f", "m", "a", "b", "c"])
            hits_med += (a.p[1] < .05) and (b.p[1] < .05)
        out[n] = dict(h1=round(hits_h1 / reps, 3), mediation=round(hits_med / reps, 3))
        print("power", "null" if null else "alt", n, out[n], flush=True)
    return out


if __name__ == "__main__":
    emp, C, pred, mv = build(seed=2026)
    R = main_analysis(mv)
    mvt = R.pop("mv_table")
    emp.drop(columns=["_ability", "_genuine"]).to_csv(f"{OUT}/employees.csv", index=False, encoding="utf-8-sig")
    mvt.drop(columns=["_ability", "_genuine", "_true_fit"]).to_csv(f"{OUT}/moves.csv", index=False, encoding="utf-8-sig")
    # 공정성: 각 파트 공모 시 상위 20% 추천 비율(성별·연차)
    fair = []
    for job in ["브랜드", "퍼포먼스", "CRM·데이터", "콘텐츠", NEW_JOB]:
        c = candidates_for(emp, C, pred, job); top = c.head(int(len(c) * .2)).emp_id
        c["top"] = c.emp_id.isin(top)
        c["tenure_grp"] = np.where(c.tenure >= 7, "7년+", "7년 미만")
        for col in ["gender", "tenure_grp"]:
            rate = c.groupby(col).top.mean(); fair.append(dict(job=job, attr=col, **rate.round(3).to_dict(), AIR=round(rate.min() / rate.max(), 2)))
    R["fairness"] = fair
    ai = candidates_for(emp, C, pred, NEW_JOB).head(10)
    ai.to_csv(f"{OUT}/ai_job_top10.csv", index=False, encoding="utf-8-sig")
    R["ai_top5"] = ai.head(5)[["emp_id", "cur_part", "tenure", "match_score", "skill_fit", "ai_affinity"]].round(3).to_dict("records")
    if "--power" in sys.argv:
        R["power_alt"] = power_sim()
        R["power_null"] = power_sim(ns=(36, 200), null=True)
    json.dump(R, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in R.items() if k not in ("desc", "corr")}, ensure_ascii=False, indent=1, default=float))
