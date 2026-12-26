"""빠른 핵심 검사 — 커밋 전에 매번 돌리는 작은 묶음(전체 회귀 검사와 구분한다).

[무엇을 담나] 판단·주문·기록의 핵심 불변식과, 재발한 적 있는 결함을 막는 가드만 넣는다.
 시각·장 상태에 기대지 않고 네트워크 없이 도는 것만 고른다. 전체 스위트(python -m pytest)는 필요할 때 따로 돌린다 —
 장 밖과 장중에 한 번씩 돌려 보면 시각 의존이 되살아났는지 가릴 수 있다.
   · 채점: 구조화 결과·만점·가중치 범위·경계 원장
   · 판단 공통화: 청산 체인·청산 패리티·사이징 패리티·52주 창 패리티·단일 종목 엔진·화면 판정·동적 손절 캡 입력·리스크 배수 장중 래칫
   · 설정: 전역 임시 변경 금지·주기 스냅샷·폴백 리터럴·그룹 딕셔너리 대입·개별 룰 저장 왕복
   · 주문 상태: 결과 불명·중복 체결·재시작 미체결·부분체결 정책·DB 결과 불명·가상투자 가로채기·시험 모델
   · 구조: pyflakes 기준선·README 트리·import 부작용·계층 패키지 규약·AutoTrader 분리 연결부·주기 재생 기록·최저 Python 판(3.12) 호환·pandas 판 의미·실행 기록

[실행]
  python tools/core_checks.py            # 핵심 묶음
  python tools/core_checks.py -x -q      # pytest 인자를 그대로 넘긴다
 전체 회귀 검사는 `python -m pytest` 다(요청 시·릴리스 전 — [[testing-scope-preference]]).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CORE_TESTS = (
    # 채점
    "tests/test_score_breakdown.py",
    "tests/test_scoring_max_invariant.py",
    "tests/test_scoring_weight_bounds.py",
    "tests/test_scoring_weights_normalize.py",
    "tests/test_score_boundary_ledger.py",
    # 판단 공통화
    "tests/test_exit_rules.py",
    "tests/test_exit_parity.py",
    "tests/test_sizing_parity.py",
    "tests/test_w52_window_parity.py",
    "tests/test_single_engine_parity.py",
    "tests/test_screen_judgment_parity.py",
    "tests/test_live_vol_regime.py",
    "tests/test_risk_scale_intraday_floor.py",
    # 설정
    "tests/test_config_no_global_override.py",
    "tests/test_config_cycle_snapshot.py",
    "tests/test_config_fallback_literals.py",
    "tests/test_config_dict_fallback_literals.py",
    "tests/test_config_group_aliasing.py",
    "tests/test_rule_persistence.py",
    # 주문 상태
    "tests/test_order_outcome_unclear.py",
    "tests/test_order_outcome_unknown.py",
    "tests/test_duplicate_fill_guard.py",
    "tests/test_pending_order_restart.py",
    "tests/test_partial_fill_policy.py",
    "tests/test_db_queue_timeout_unknown.py",
    "tests/test_paper_interception_contract.py",
    "tests/test_paper_fault_model.py",
    "tests/test_performance_report.py",
    # 구조
    "tests/test_pyflakes_baseline.py",
    "tests/test_readme_tree_sync.py",
    "tests/test_import_side_effects.py",
    "tests/test_layer_packages.py",
    "tests/test_trader_split_parity.py",
    "tests/test_judgment_split.py",
    "tests/test_cycle_replay.py",
    "tests/test_python_min_compat.py",
    "tests/test_pandas_version_semantics.py",
    "tests/test_run_manifest.py",
    "tests/test_db_schema.py",
    # 감사 도구 규약(씨드 안내·공통 구간 분할)과 경계 실험 도구
    "tests/test_audit_seed_notice.py",
    "tests/test_audit_common_conventions.py",
    "tests/test_audit_synergy_boundary.py",
    # 회귀 가드 (52주 양수봉 파리티·0원 매수여력·시간청산/포트폴리오 백테스트)
    "tests/test_round5_bugfixes.py",
    # 보안 회귀
    "tests/test_telegram_notify_security.py",
    "tests/test_webchart_ci_and_audit_security.py",
    "tests/test_webchart_reorder_delete.py",
    # 회귀 가드 (계좌 마스킹·국내 ETF 세제/호가 파리티·buy_price<=0 prev_row)
    "tests/test_round6_bugfixes.py",
    # 회귀 가드 (마스킹 보강·토스 거래소 정규화/폴백·벤치마크 ETF 세제·파일럿 ro 조회)
    "tests/test_round7_bugfixes.py",
    # 회귀 가드 (일지 인증오류 보존·백필 페이지네이션·가상계좌 개설/주문 원자성)
    "tests/test_round8_bugfixes.py",
    # 회귀 가드 (메모리 토큰 앱키 지문·모드 전환 시 메모리 토큰 초기화)
    "tests/test_round9_bugfixes.py",
    # 보안 감사 회귀 가드 (PR #10/#11/#12 후속: 세션 락/지문 fail-closed, 마스킹 보강, outbox 에러 마스킹)
    "tests/test_sec_r10_12_fixes.py",
    # 회귀 가드 (하트비트 토큰 가림·실시간 피드 모드전환·지수 NETERR 재시도·TR 로그·해외잔고 retries·봇 재기동·로그꼬리 마스킹·cost_amt 재큐잉)
    "tests/test_round10_bugfixes.py",
)


def main(argv=None):
    import pytest
    os.chdir(ROOT)
    missing = [t for t in CORE_TESTS if not os.path.exists(os.path.join(ROOT, t))]
    if missing:
        print(f"[핵심 검사] 목록에 있는데 파일이 없다: {missing}")
        return 2
    return pytest.main(list(CORE_TESTS) + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
