# tests/test_round4_bugfixes.py
"""Round 4 감사 회귀 — CCI 'mad==0' 규약 파리티.

[결함] get_cci_full_series 는 창 안 모든 전형가(typical price)가 같은(=변동 0, mad==0) 구간에서
  (tp - sma)/(0.015*mad) = 0/0 → **NaN** 을 낸다. 그런데 실매매 지표 경로인
  calculate_indicators 는 같은 모양에서 `mask = mad != 0` 으로 **0.0** 을 쓴다('모름=0' 규약).
  이 함수를 직접 부르는 백테스트(compute_price_indicators 의 CCI 열)·차트(modules/chart)·
  판단 보정 경로(modules/judgment 의 prev_cci)는 NaN 을 보고, 실매매는 0.0 을 본다 —
  점수 입력의 '결측' 상태, 화면의 'nan' 표기, 과매도/반등 라벨이 갈린다.
  (is_missing(NaN)=True · is_missing(0.0)=False 라 ScoreItem 상태까지 갈린다.)

[규약] mad==0 → 0.0(창이 찼는데 변동이 없음 = '0'), 워밍업(mad/ sma 미형성) → NaN(모름).
  모든 순수 함수 테스트라 stdin/네트워크/스로틀 훅이 없다.
"""
import numpy as np
import pandas as pd

from core import indicators
from modules import judgment
from modules import backtest as _bt


def _flat_df(n=30, price=100.0):
    """창(기본 20봉) 내내 전형가가 같은 봉 — mad==0 을 만든다."""
    return pd.DataFrame({
        'date': [f'2025{1 + i // 28:02d}{1 + i % 28:02d}' for i in range(n)],
        'open': price, 'high': price, 'low': price, 'close': price,
        'volume': 1000.0,
    })


def _moving_df(n=40):
    """변동이 있는 봉 — 실값 경로가 그대로인지 대조한다."""
    closes = 100.0 + np.cumsum(np.sin(np.arange(n)) * 2.0)
    return pd.DataFrame({
        'date': [f'2025{1 + i // 28:02d}{1 + i % 28:02d}' for i in range(n)],
        'open': closes * 0.998, 'high': closes * 1.015, 'low': closes * 0.985,
        'close': closes, 'volume': [1000.0 + j * 10 for j in range(n)],
    })


def test_cci_flat_window_series_matches_indicators():
    """평평한 창: 시리즈 경로(백테스트·차트·판단)가 실매매 지표와 같은 0.0 을 낸다."""
    df = _flat_df()
    ind = indicators.calculate_indicators(df)
    series = indicators.get_cci_full_series(df)

    assert ind['cci'] == 0.0                      # 실매매 규약(기대값 — 이미 성립)
    assert not np.isnan(series.iloc[-1])          # 종전 결함: NaN
    assert series.iloc[-1] == 0.0
    assert series.iloc[-2] == ind['prev_cci']     # prev_cci 도 같은 값
    assert series.iloc[-2] == 0.0


def test_cci_flat_window_after_rise_prev_parity():
    """오른 뒤 평평해진 창: prev_cci 도 0.0 파리티(탈출 판정 입력)."""
    df = _flat_df(30)
    df.loc[10:, ['open', 'high', 'low', 'close']] = 110.0   # 끝 20봉(=마지막 창)만 평평하게
    ind = indicators.calculate_indicators(df)
    series = indicators.get_cci_full_series(df)
    assert ind['cci'] == 0.0
    assert series.iloc[-1] == 0.0
    assert series.iloc[-2] == ind['prev_cci']               # 직전 창(변동 있음)도 같은 값


def test_cci_warmup_stays_nan_not_zero():
    """워밍업(창 못 채움)은 '모름' — 0 이 아니라 NaN(지표 경로는 None) 이 남아야 한다."""
    df = _flat_df(10)                               # CCI 창(20) 미만
    ind = indicators.calculate_indicators(df)
    series = indicators.get_cci_full_series(df)
    assert ind['cci'] is None
    assert np.isnan(series.iloc[-1])
    assert np.isnan(series.iloc[-2])


def test_cci_moving_window_unchanged():
    """변동이 있는 창은 종전 실값 그대로 — 두 경로가 비트 단위로 같은지."""
    df = _moving_df()
    ind = indicators.calculate_indicators(df)
    series = indicators.get_cci_full_series(df)
    assert series.iloc[-1] == ind['cci']
    assert series.iloc[-2] == ind['prev_cci']
    assert series.iloc[-1] != 0.0


def test_backtest_cci_column_parity():
    """백테스트 사전계산 열(backtest.compute_price_indicators)도 같은 규약."""
    df = _flat_df()
    bdf = _bt.compute_price_indicators(df.copy())
    assert bdf['CCI'].iloc[-1] == 0.0
    assert not np.isnan(bdf['CCI'].iloc[-1])


def test_judgment_df_path_prev_cci_parity():
    """판단 경로(score_breakdown 의 df→prev_cci)도 0.0 을 받는다(결측으로 안 번짐)."""
    df = _flat_df()
    res = judgment.score_breakdown(df=df, ind={})
    prev = res.inputs['prev_cci']
    assert prev is not None and not np.isnan(prev)
    assert prev == 0.0