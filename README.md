# 사내 직무 전환 매칭 분석 (가상데이터) — U2025004 김란

## 파일
- `app.py` Streamlit 앱 (5개 탭: 요약 / 매칭 추천 / 분석 결과 / 표본 시뮬레이터 / 이론·설명서)
- `pa_core.py` 가상데이터 생성·매칭 점수 산출 (시드 2026, 생성 규칙과 근거는 주석에 기재)
- `analysis.py` 통계 분석 전체 (ANCOVA·로지스틱·경로분석·부트스트랩·검정력 시뮬레이션)
- `data/` 분석 결과(results.json)와 CSV (Jamovi 교차확인용)

## Streamlit Community Cloud 배포 (약 10분)
1. GitHub에서 새 저장소(Public) 생성 → 이 폴더의 파일 전체를 업로드 (`app.py`, `pa_core.py`, `requirements.txt`, `data/` 폴더 포함)
2. https://share.streamlit.io 접속 → GitHub 계정으로 로그인
3. **Create app** → 저장소 선택, Branch `main`, Main file path `app.py` → **Deploy**
4. 발급된 URL을 PPT 20쪽 "실행 링크"에 기입
5. 성적 공지 전까지 앱이 잠들지 않도록 주 1회 접속 (미접속 시 슬립 → 접속하면 다시 깨어남)

## 로컬 실행
```
pip install -r requirements.txt
streamlit run app.py
```

## 분석 재현
```
python analysis.py           # 본 분석
python analysis.py --power   # + 몬테카를로 검정력(약 3~4분)
```
