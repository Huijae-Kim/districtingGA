# -*- coding: utf-8 -*-
"""
MOEA_functions_v3_redistrict.py
================================

선거구(또는 일반적인 구획/구역화) 문제를 MOEA(예: NSGA2 / NSGA3 / MOEA/D 등)로 풀기 위한
Problem(목적함수/제약식) + 데이터 로딩 + 실험 러너(run_same_seed 스타일) 모음입니다.

이 파일은 사용자가 기존에 사용하던 `MOEA_functions_v3.py`(진료권 구획) 구조를 참고해
**node / tree / edge 3가지 representation**에 대해 Problem을 분리하여 제공합니다.

------------------------------------------------------------
기본 문제 정의(이 파일의 디폴트)
------------------------------------------------------------
- 노드(tract/precinct) 집합 V 를 K개의 선거구로 분할.
- 목적함수 2개 (모두 "최소화"로 정의):

    f1: 인구 편차 최소화
        f1 = sum_{d=1..K} | Pop(d) - ideal_pop |
        ideal_pop = total_pop / K

    f2: compactness 최소화 (unary_union 기반)
        district geometry = unary_union( tract_geoms_in_district )
        f2 = sum_{d=1..K}  P(d)^2 / A(d)
        - P(d): union geometry의 boundary length (외곽 + hole 경계 모두 포함)
        - A(d): union geometry area
        ※ 이것은 Polsby-Popper(4πA/P^2) 최대화와 단조 동치인 형태(상수/역수 차이)입니다.

- 제약식(기본, 모두 G <= 0 형태로 사용):
    g1: contiguity(연결성) 위반량
        g1 = sum_{d=1..K} max(0, (#components(d) - 1))
        (각 선거구가 연결이면 g1=0)

    g2: 선거구 개수 제약
        - node: 비어있는 선거구 개수 (0이어야 함)
        - edge/tree: |현재 생성된 컴포넌트 수 - K| (0이어야 함)

------------------------------------------------------------
주의/권장사항
------------------------------------------------------------
1) 면적/둘레 기반 compactness는 반드시 **투영 좌표계(미터 단위)**에서 계산해야 합니다.
   본 파일의 데이터 로더는 기본으로 EPSG:5070(미국 본토 Albers)로 투영을 시도합니다.

2) adjacency(인접성) 생성:
   - libpysal이 있으면 그것을 써도 되지만, 이 파일은 의존성을 줄이기 위해
     shapely.STRtree 기반으로 rook adjacency(경계선 길이>0 공유)를 계산하는 함수를 제공합니다.
   - tract/precinct 수가 매우 큰 경우 adjacency 계산이 오래 걸릴 수 있으니,
     캐시(npz)로 저장해 두고 재사용하는 방식을 권장합니다.

3) 본 파일은 "알고리즘/오퍼레이터를 MOEA_functions_v3.py에서 그대로 가져오고 싶다"는 요구를
   최대한 반영하되,
   - `MOEA_functions_v3.py`가 import 시점에 데이터 로딩/무거운 패키지(gurobipy 등)를 실행하면
     redistricting 실험에 방해가 될 수 있습니다.
   - 따라서 여기서는 redistricting에 필요한 operator/sampling의 핵심 부분만 **동일 로직으로 재구현**
     해 두었습니다(=기존 파일의 operator를 복사/정리한 버전).

작성: ChatGPT (GPT-5.2 Pro)
"""

from __future__ import annotations

import os
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

import networkx as nx

# ---- pymoo (사용자가 쓰는 환경에 설치되어 있어야 합니다) --------------------
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair

# 알고리즘 러너
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.algorithm import LoopwiseAlgorithm
from pymoo.algorithms.base.genetic import GeneticAlgorithm

# MOEA/D를 쓰고 싶다면 아래를 사용(선택)
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.util.ref_dirs import get_reference_directions

# scipy는 있으면 사용 (MOEA/D 이웃 계산 등)
from scipy.spatial.distance import cdist

# ============================================================
# 1) Geometry / Compactness utilities
# ============================================================

def _make_geom_valid(g: BaseGeometry) -> BaseGeometry:
    """
    Shapely 1.x 환경에서 가장 흔한 invalid geometry 문제를 완화하기 위한 유틸.

    - buffer(0) 트릭은 많은 self-intersection을 고치지만 모든 경우를 해결하진 않습니다.
    - invalid가 심하면 unary_union 단계에서 예외가 나거나, 면적이 0으로 튈 수 있습니다.

    Notes
    -----
    * Shapely 2.x의 make_valid를 쓸 수 있으면 그게 더 안전합니다.
    """
    try:
        # 이미 유효하면 그대로
        if g.is_valid:
            return g
    except Exception:
        pass

    # fallback: buffer(0)
    try:
        fixed = g.buffer(0)
        return fixed
    except Exception:
        # 최후의 방어: 원본 반환
        return g


def compute_compactness_uu(
    geoms: List[BaseGeometry],
    district_nodes: Iterable[int],
    *,
    empty_penalty: float = 1e18,
    area_eps: float = 1e-12
) -> float:
    """
    unary_union 기반 compactness (최소화 목적함수 형태).

    compactness(d) = P(d)^2 / A(d)
      - P(d): union geometry boundary length (외곽 + hole 경계 포함)
      - A(d): union geometry area
    최종은 district별 값을 합산한 형태로 쓰는 경우가 많습니다.

    Parameters
    ----------
    geoms:
        노드(precinct/tract)별 geometry 리스트 (길이 n)
    district_nodes:
        해당 district에 포함된 노드 인덱스(iterable)
    empty_penalty:
        district가 비어있거나 면적이 0에 가까우면 반환할 큰 패널티 값
    area_eps:
        0 division 방지를 위한 최소 면적

    Returns
    -------
    float
        P^2 / A (작을수록 더 compact)
    """
    nodes = list(district_nodes)
    if len(nodes) == 0:
        return float(empty_penalty)

    try:
        parts = [_make_geom_valid(geoms[i]) for i in nodes]
        merged = unary_union(parts)
    except Exception:
        # union이 실패하면 큰 패널티
        return float(empty_penalty)

    area = float(getattr(merged, "area", 0.0))
    if not np.isfinite(area) or area <= area_eps:
        return float(empty_penalty)

    perim = float(getattr(merged, "length", 0.0))
    if not np.isfinite(perim) or perim <= 0.0:
        return float(empty_penalty)

    return (perim * perim) / area


# ============================================================
# 2) Adjacency utilities (rook adjacency via STRtree)
# ============================================================

def build_rook_adjacency_strtree(
    geoms: List[BaseGeometry],
    *,
    touch_length_eps: float = 1e-9,
    symmetric: bool = True
) -> np.ndarray:
    """
    Shapely STRtree 기반 rook adjacency(=경계선 공유 길이 > 0)를 계산합니다.

    ⚠️ Shapely 1.x vs 2.x 호환 주의
    --------------------------------
    - Shapely 1.x: STRtree.query(geom) -> "geometry 객체" 리스트를 반환
    - Shapely 2.x: STRtree.query(geom) -> "입력 배열에서의 인덱스(int)" 배열을 반환

    이전 버전 코드가 Shapely 1.x 방식(geometry 객체 반환)만 가정하면,
    Shapely 2.x 환경에서는 후보가 int로 들어오면서 인덱스 매핑이 실패하여
    adjacency가 전부 0이 되는 문제가 발생합니다.

    본 함수는 후보가 geometry인지 / index인지 자동으로 판별하여 두 버전 모두에서
    동일하게 동작하도록 구현했습니다.

    Parameters
    ----------
    geoms:
        각 기본 단위(tract/precinct) 폴리곤의 리스트 (길이 n)
    touch_length_eps:
        rook 판정에서 "공유 경계선 길이"가 이 값보다 클 때만 인접으로 봅니다.
        (Queen adjacency: 점 접촉만 하는 경우 length=0 이므로 제외됨)
    symmetric:
        True면 (i,j)와 (j,i)를 동시에 1로 세팅하여 대칭 adjacency를 만듭니다.

    Returns
    -------
    adj : (n,n) np.ndarray[int8]
        adj[i,j]=1 if i와 j가 rook 인접, else 0
    """
    n = len(geoms)
    adj = np.zeros((n, n), dtype=np.int8)

    # geometry validity 보정(가벼운 수준)
    fixed_geoms = [_make_geom_valid(g) for g in geoms]

    tree = STRtree(fixed_geoms)

    # Shapely 1.x 호환을 위한 id->index 매핑(Shapely 2.x에서는 사용하지 않을 수 있음)
    id_to_idx = {id(g): i for i, g in enumerate(fixed_geoms)}

    # 경계(라인) 미리 캐시 (intersection 반복 시 약간의 속도 개선)
    boundaries = [g.boundary for g in fixed_geoms]

    for i in range(n):
        gi = fixed_geoms[i]
        bi = boundaries[i]

        # bbox가 겹치는 후보를 가져온 뒤 정확 판정
        candidates = tree.query(gi)

        for cand in candidates:
            # ---- Shapely 2.x: cand is index(int) ----
            if not isinstance(cand, BaseGeometry):
                try:
                    j = int(cand)
                except Exception:
                    continue
            # ---- Shapely 1.x: cand is geometry object ----
            else:
                j = id_to_idx.get(id(cand), None)
                if j is None:
                    continue

            if j == i:
                continue
            if symmetric and j < i:
                # 대칭행렬을 만들 때 중복 계산 방지
                continue

            bj = boundaries[j]

            # rook 판정: 경계 교집합 길이 > 0
            try:
                inter = bi.intersection(bj)
                if getattr(inter, "length", 0.0) > touch_length_eps:
                    adj[i, j] = 1
                    if symmetric:
                        adj[j, i] = 1
            except Exception:
                # 판정 실패 시 보수적으로 0
                continue

    # self-loop 제거
    np.fill_diagonal(adj, 0)
    return adj


def extract_edges_from_adjacency(adj_matrix: np.ndarray) -> List[Tuple[int, int]]:
    """
    대칭 adjacency matrix(0/1)에서 무향 edge list (u<v)를 추출합니다.
    """
    mat = np.asarray(adj_matrix)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"adjacency must be square. got shape={mat.shape}")

    n = mat.shape[0]
    edges: List[Tuple[int, int]] = []
    rows, cols = np.where(np.triu(mat, 1) == 1)
    for u, v in zip(rows.tolist(), cols.tolist()):
        edges.append((int(u), int(v)))
    return edges


# ============================================================
# 3) Data loader (NHGIS 스타일 데이터 가정)
# ============================================================


def decode_districts(V, E, chromosome):
    """
    Decode an edge-based chromosome into district components.

    Inputs
    ------
    - V: list of node identifiers
    - E: list of edges (tuples of nodes), same order as chromosome
    - chromosome: list/array of values in {1, 0, -1}

    Outputs
    -------
    - districts: list of sets, each set is a connected component based on intra-edges (value == 1)
                 + 모든 incident edge 값이 0인 노드의 singleton district 포함
    - node2comp: dict, node -> the component (set) it belongs to
                 (incident edge에 -1이 있는 노드는 여기 포함되지 않을 수 있음)
    """
    # --- sanity checks ---
    if len(E) != len(chromosome):
        raise ValueError(f"len(E)={len(E)} != len(chromosome)={len(chromosome)}")

    # V 중복이 있으면 dict key가 덮여써져서 이상해짐
    if len(set(V)) != len(V):
        raise ValueError("V has duplicated node ids")

    # chromosome 값 검증 (numpy scalar 포함 가능)
    allowed = {0, 1, -1}
    for i, val in enumerate(chromosome):
        v = int(val)  # numpy scalar -> py int
        if v not in allowed:
            raise ValueError(f"chromosome[{i}] invalid value: {val}")

    # 1) x=1인 intra-edge adjacency
    adj = {v: [] for v in V}

    # 2) 각 노드별 incident edge 값 기록 (0, 1, -1)
    incident_vals = {v: [] for v in V}

    for idx, (u, v) in enumerate(E):
        val = int(chromosome[idx])
        incident_vals[u].append(val)
        incident_vals[v].append(val)

        if val == 1:
            adj[u].append(v)
            adj[v].append(u)

    # 3) intra-edge(=1) 그래프에서 connected components 찾기
    visited = set()
    districts = []

    for v in V:
        if v in visited:
            continue

        if adj[v]:
            # DFS/BFS로 컴포넌트 찾기
            stack = [v]
            comp = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                for nei in adj[node]:
                    if nei not in visited:
                        stack.append(nei)
            districts.append(comp)

    # 4) singleton district:
    #    아직 방문되지 않았고,
    #    - incident edge가 하나도 없거나
    #    - incident edge 값이 모두 0인 노드만 singleton으로 추가
    for v in V:
        if v in visited:
            continue

        vals = incident_vals[v]
        # --- DEBUG/ASSERT ---
        if callable(vals) or not isinstance(vals, (list, tuple)):
            print("[BUG] v =", v, "type(v) =", type(v))
            print("[BUG] incident_vals[v] =", vals, "type(vals) =", type(vals))
            print("[BUG] incident_vals sample types:", {k: type(incident_vals[k]) for k in list(incident_vals)[:3]})
            raise TypeError("incident_vals[v] is not list/tuple")

        if not vals or all(val == 0 for val in vals):
            districts.append({v})
            visited.add(v)
        # else: incident edge 중에 -1이 있는 노드는 아직 district에 넣지 않음

    # 5) node -> component 매핑
    node2comp = {}
    for comp in districts:
        for node in comp:
            node2comp[node] = comp

    return districts, node2comp

@dataclass
class RedistrictingInstance:
    """
    한 개 "대상 지역(예: 주(state))"에 대한 redistricting 인스턴스.

    Attributes
    ----------
    gdf : GeoDataFrame
        geometry + population을 포함 (index는 0..n-1로 리셋)
    geoms : List[BaseGeometry]
        gdf.geometry 리스트
    pop : np.ndarray (n,)
        노드별 인구
    adj : np.ndarray (n,n)
        rook adjacency (0/1)
    edges : List[Tuple[int,int]]
        adj에서 추출한 edge list (u<v)
    """
    gdf: gpd.GeoDataFrame
    geoms: List[BaseGeometry]
    pop: np.ndarray
    adj: np.ndarray
    edges: List[Tuple[int, int]]


def load_nhgis_state_instance(
    *,
    shp_path: str,
    pop_csv_path: str,
    # --- state selection ---
    state_fips: Optional[str] = None,
    state_abbr: Optional[str] = None,
    nhgisst_values: Optional[List[str]] = None,
    shp_state_col: Optional[str] = None,
    pop_state_col: str = "STUSAB",
    # --- key columns ---
    shp_id_col: str = "GISJOIN",
    pop_id_col: str = "GISJOIN",
    pop_col: str = "FL5001",     # 예: NHGIS total population 컬럼
    area_col: str = "AREALAND",  # 예: 육지면적(0이면 water-only tract일 수 있음)
    # --- projection ---
    projected_crs: str = "EPSG:5070",
    # --- filtering ---
    drop_water: bool = True,
    drop_empty_geometry: bool = True,
    # --- adjacency cache ---
    adjacency_cache_path: Optional[str] = None,
    rebuild_adjacency: bool = False,
    # --- rook 판정 ---
    touch_length_eps: float = 1e-9,
) -> RedistrictingInstance:
    """
    NHGIS(tract shapefile + census csv) 데이터에서 **한 개 주(state)** 인스턴스를 로드합니다.

    사용자가 올린 ipynb에서의 전처리 순서를 최대한 그대로 따릅니다:

    1) census csv 읽기 → (옵션) AREALAND > 0 필터
    2) tract shapefile 읽기 → (옵션) NHGISST 등 state 컬럼으로 주 선택
    3) geometry make_valid(가능하면) / buffer(0) 보정
    4) GISJOIN으로 merge → (옵션) pop NaN / AREALAND==0 제거
    5) (옵션) projected CRS로 투영(EPSG:5070 권장)
    6) rook adjacency + edge list 생성(캐시 지원)

    Parameters
    ----------
    shp_path:
        NHGIS tract/precinct polygons shapefile 경로
        예) "_redistricting/nhgis0001_shapefile_tl2000_us_tract_2000/US_tract_2000.shp"
    pop_csv_path:
        NHGIS census csv 경로 (GISJOIN, 인구, AREALAND 등을 포함)
        예) "_redistricting/nhgis0001_ds146_2000_tract.csv"
    state_fips:
        보통 "31"(Nebraska) 같은 2자리 FIPS 문자열.
        단, shapefile이 NHGISST(예: '310')를 쓰는 경우를 고려해 자동으로 후보 코드를 만들어 매칭합니다.
    state_abbr:
        "NE" 같은 2자리 약어.
        제공되면 pop_csv에서 pop_state_col(기본: STUSAB)로 한 번 더 필터링합니다.
    nhgisst_values:
        ipynb처럼 NHGISST를 **명시적으로** 지정하고 싶을 때 사용.
        예) ["310"]  (Nebraska), ["310","190",...] (여러 주를 한 번에 로드하고 싶을 때)
        - 지정되면 state_fips 기반 자동 후보 생성 대신 이 값을 우선 사용합니다.
    shp_state_col:
        shapefile에서 state를 나타내는 컬럼명을 강제 지정.
        None이면 ["NHGISST","STATEFP","STATEA","STATE","STATE_CODE"] 중 존재하는 것을 자동 선택합니다.
    pop_state_col:
        pop csv에서 state 약어(STUSAB 등)가 들어있는 컬럼명.
        state_abbr 필터를 쓰지 않으면 사실상 없어도 됩니다.
    drop_water:
        True면 census csv에서 AREALAND<=0을 먼저 제거하고,
        merge 이후에도 AREALAND<=0(or NaN)인 행을 최종적으로 제거합니다.
        (ipynb의 `df_census_1 = df_census[df_census['AREALAND']>0]`와 동일한 의도)
    adjacency_cache_path:
        adj/edges를 캐시할 npz 경로. 존재하면 로딩하고 없으면 계산 후 저장합니다.
    rebuild_adjacency:
        True면 캐시가 있어도 재계산합니다.
    touch_length_eps:
        rook 인접 판정에서 공유 경계 길이가 이 값 이하이면 "점 접촉"으로 보고 인접에서 제외합니다.

    Returns
    -------
    RedistrictingInstance
        gdf(0..n-1 index), geoms(list), pop(np), adj(np), edges(list)
    """

    # -----------------------------
    # 0) 입력 검증
    # -----------------------------
    shp_path = str(shp_path)
    pop_csv_path = str(pop_csv_path)

    if state_fips is None and state_abbr is None and nhgisst_values is None:
        raise ValueError(
            "state_fips 또는 state_abbr 또는 nhgisst_values 중 최소 1개는 지정해야 합니다."
        )

    # -----------------------------
    # 1) census csv 로드 (+ ipynb처럼 AREALAND>0 선필터)
    # -----------------------------
    pop_df = pd.read_csv(pop_csv_path)

    for col in [pop_id_col, pop_col, area_col]:
        if col not in pop_df.columns:
            raise KeyError(f"'{col}' not found in population csv columns: {list(pop_df.columns)[:20]} ...")

    # join key는 문자열로 맞춤 (GISJOIN은 문자열이 안전)
    pop_df = pop_df.copy()
    pop_df[pop_id_col] = pop_df[pop_id_col].astype(str)

    # (옵션) state_abbr로 pop_df를 한 번 더 필터링 (ipynb의 STUSAB 활용)
    if state_abbr is not None and pop_state_col in pop_df.columns:
        pop_df = pop_df.loc[
            pop_df[pop_state_col].astype(str).str.upper() == str(state_abbr).upper()
        ].copy()

    # (옵션) AREALAND>0 선필터 (ipynb의 df_census_1 단계)
    if drop_water:
        pop_df = pop_df.loc[pop_df[area_col].fillna(0) > 0].copy()

    # -----------------------------
    # 2) shapefile 로드 + 주(state) 필터
    # -----------------------------
    gdf_all = gpd.read_file(shp_path)

    if shp_id_col not in gdf_all.columns:
        raise KeyError(f"'{shp_id_col}' not found in shapefile columns.")

    # state 필터 컬럼 선택
    if shp_state_col is None:
        state_col_candidates = ["NHGISST", "STATEFP", "STATEA", "STATE", "STATE_CODE"]
        shp_state_col = next((c for c in state_col_candidates if c in gdf_all.columns), None)

    if shp_state_col is not None:
        # 문자열 정규화(예: 310.0 -> 310)
        svals = gdf_all[shp_state_col].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

        # 사용자가 nhgisst_values를 명시하면 그걸 우선 사용
        if nhgisst_values is not None:
            wanted = {str(v).strip() for v in nhgisst_values}
        else:
            # state_fips로부터 가능한 코드 후보를 넓게 생성
            def _state_code_candidates(code: str) -> set[str]:
                code = str(code).strip()
                out: set[str] = set()
                if code == "":
                    return out

                out.add(code)

                # 숫자만이면 leading zero 제거/추가 버전도 포함
                if code.isdigit():
                    try:
                        ival = int(code)
                    except Exception:
                        ival = None

                    if ival is not None:
                        base = str(ival)
                        out.add(base)
                        out.add(base.zfill(2))
                        out.add(base.zfill(3))
                        out.add(base.zfill(4))

                        # NHGISST(예: '310') 대응: 2자리 FIPS에 '0'을 붙인 형태도 후보에 추가
                        # (ipynb에서 사용한 ['310','190','180','420','130'] 패턴)
                        out.add(base.zfill(2) + "0")
                        out.add(base.zfill(2) + "00")

                # trailing 0이 있는 경우(예: 310) → 31도 후보에 추가
                t = code
                while len(t) > 1 and t.endswith("0"):
                    t = t[:-1]
                    out.add(t)
                    if t.isdigit():
                        out.add(str(int(t)).zfill(2))
                        out.add(str(int(t)).zfill(3))

                return out

            if state_fips is None:
                wanted = set()
            else:
                wanted = _state_code_candidates(state_fips)

        # 실제 필터 적용
        gdf_state = gdf_all.loc[svals.isin(wanted)].copy()
    else:
        # shapefile 자체에 state 컬럼이 없을 때:
        # - state_abbr 필터를 pop_df에서 걸었으면 merge 이후 pop NaN drop으로 자동 필터링됨
        gdf_state = gdf_all.copy()

    # -----------------------------
    # 3) geometry 정리 (ipynb의 make_valid 의도)
    # -----------------------------
    if drop_empty_geometry:
        gdf_state = gdf_state.loc[gdf_state.geometry.notnull()].copy()
        # geopandas 버전에 따라 is_empty가 attribute/Series일 수 있음
        try:
            gdf_state = gdf_state.loc[~gdf_state.geometry.is_empty].copy()
        except Exception:
            pass

    # geometry validity 보정(Shapely 2.x의 make_valid가 없을 수 있으므로 buffer(0) 기반 보정)
    gdf_state["geometry"] = gdf_state["geometry"].apply(_make_geom_valid)

    # -----------------------------
    # 4) merge (GISJOIN) + (옵션) AREALAND/pop NaN 제거
    # -----------------------------
    pop_keep_cols = [pop_id_col, pop_col, area_col]
    if pop_state_col in pop_df.columns:
        pop_keep_cols.append(pop_state_col)
    pop_sub = pop_df[pop_keep_cols].copy()

    gdf_state[shp_id_col] = gdf_state[shp_id_col].astype(str)
    merged = gdf_state.merge(pop_sub, left_on=shp_id_col, right_on=pop_id_col, how="left")

    # drop_water=True이면 merge 이후에도 AREALAND<=0(or NaN) 제거
    if drop_water:
        merged = merged.loc[merged[area_col].fillna(0) > 0].copy()

    # pop이 없는 행은 제거(=merge 실패)
    merged = merged.loc[merged[pop_col].notna()].copy()

    # -----------------------------
    # 5) 투영 + 파생 컬럼(centroid/area)
    # -----------------------------
    if merged.crs is not None:
        try:
            merged = merged.to_crs(projected_crs)
        except Exception:
            # 투영 실패 시 원 CRS 그대로(면적/둘레 해석 주의)
            pass

    merged = merged.reset_index(drop=True)

    # 표준화 컬럼(편의): pop, centroid, area
    merged["pop"] = merged[pop_col].astype(float)
    merged["centroid"] = merged.geometry.centroid
    merged["area"] = merged.geometry.area

    # -----------------------------
    # 6) adjacency / edges (캐시 지원)
    # -----------------------------
    geoms = merged.geometry.tolist()
    pop = merged["pop"].to_numpy(dtype=float)

    if adjacency_cache_path is not None and (not rebuild_adjacency) and os.path.exists(adjacency_cache_path):
        npz = np.load(adjacency_cache_path, allow_pickle=True)
        adj = npz["adj"].astype(np.int8)
        edges = [tuple(map(int, e)) for e in npz["edges"]]
    else:
        adj = build_rook_adjacency_strtree(geoms, touch_length_eps=touch_length_eps)
        edges = extract_edges_from_adjacency(adj)
        if adjacency_cache_path is not None:
            Path(adjacency_cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(adjacency_cache_path, adj=adj, edges=np.array(edges, dtype=int))

    return RedistrictingInstance(gdf=merged, geoms=geoms, pop=pop, adj=adj, edges=edges)

# ============================================================
# 4) Representation helpers (decode / sampling)
# ============================================================

def build_graph_from_adj(adj: np.ndarray) -> nx.Graph:
    """
    adjacency matrix -> networkx Graph
    """
    n = adj.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(adj, 1) == 1)
    G.add_edges_from(zip(rows.tolist(), cols.tolist()))
    if not nx.is_connected(G):
        raise ValueError("Adjacency must define a connected graph (at least within the target region).")
    return G


def normalize_edges(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    return [(min(u, v), max(u, v)) for (u, v) in edges]


def bfs_spanning_tree_edges(G: nx.Graph, root: int) -> List[Tuple[int, int]]:
    """
    root에서 BFS spanning tree를 만들고, 간선을 (u<v)로 정규화한 뒤 정렬하여 반환.
    """
    Tdir = nx.bfs_tree(G, source=root)
    T = Tdir.to_undirected()
    edges = normalize_edges(list(T.edges()))
    edges.sort()
    return edges


def random_spanning_tree_edges(G: nx.Graph, seed: Optional[int]) -> Tuple[int, List[Tuple[int, int]]]:
    """
    간단한 랜덤 spanning tree 생성(DFS-tree 기반).
    - Wilson algorithm처럼 uniform spanning tree는 아니지만,
      초기해 다양성을 주기에는 충분한 경우가 많습니다.
    """
    rng = random.Random(seed)
    root = rng.randrange(G.number_of_nodes())
    Tdir = nx.dfs_tree(G, source=root)
    T = Tdir.to_undirected()
    edges = normalize_edges(list(T.edges()))
    edges.sort()
    return root, edges


def cut_tree_into_components(
    n: int,
    tree_edges: List[Tuple[int, int]],
    cut_ids: List[int],
) -> List[List[int]]:
    """
    tree_edges(n-1개) 중 cut_ids에 해당하는 간선을 제거했을 때 생기는 connected components를 반환.
    """
    cut_set = set(int(i) for i in cut_ids)
    # 트리 edge로 adjacency 만들기 (cut 제외)
    adj = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(tree_edges):
        if eid in cut_set:
            continue
        adj[u].append(v)
        adj[v].append(u)

    comps: List[List[int]] = []
    seen = [False] * n
    for s in range(n):
        if seen[s]:
            continue
        # BFS/DFS
        stack = [s]
        seen[s] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        comps.append(sorted(comp))
    return comps


def components_to_labels(n: int, comps: List[List[int]]) -> np.ndarray:
    """
    컴포넌트 리스트 -> 라벨 벡터 (값 1..K)
    라벨은 "컴포넌트의 최소 노드 id" 기준으로 정렬해 안정화합니다.
    """
    comps_sorted = sorted(comps, key=lambda C: (len(C) == 0, C[0] if len(C) else -1))
    y = np.zeros(n, dtype=int)
    for k, nodes in enumerate(comps_sorted, start=1):
        for u in nodes:
            y[u] = k
    return y


def labels_to_edge_chromosome(y: np.ndarray, edges_norm: List[Tuple[int, int]]) -> np.ndarray:
    """
    node labels(1..K) -> edge chromosome(0/1):
        1: intra-edge (same label)
        0: inter-edge
    """
    chrom = np.zeros(len(edges_norm), dtype=int)
    for i, (u, v) in enumerate(edges_norm):
        chrom[i] = 1 if y[u] == y[v] else 0
    return chrom


# ============================================================
# 4) Sampling (초기해 생성)
# ============================================================
#
# v3까지의 기본 샘플링:
#   - 임의 root에서 BFS spanning tree를 만들고
#   - 간선 K-1개를 무작위로 잘라 K개 컴포넌트를 만든 뒤
#   - (node/edge/tree) 표현으로 변환해서 반환
#
# 문제점:
#   - 인구(pop)를 전혀 고려하지 않기 때문에 초기해의 population deviation(f1)이 매우 클 수 있음
#
# v4 개선:
#   - 동일한 spanning tree 위에서 "인구 균형 성장(pop-balanced growth)"으로 K개 구역을 만든다.
#   - seed가 같으면 항상 동일한 초기해가 나오도록, 각 sample마다 (seed, sample_index)로 RNG를 분리한다.
#   - tree 표현(root+cut_ids)은 우리가 만든 partition과 정확히 일치하도록 cut_ids를 역으로 계산한다.
# ============================================================

def build_adj_list_from_edges(n: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    """무방향 edge list -> adjacency list. (재현성을 위해 각 이웃 리스트를 정렬)"""
    adj_list: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        u = int(u); v = int(v)
        if u == v:
            continue
        adj_list[u].append(v)
        adj_list[v].append(u)
    for nbrs in adj_list:
        nbrs.sort()
    return adj_list


def _pick_seeds_nonadjacent(
    adj_list: List[List[int]],
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    가능한 한 서로 인접하지 않도록 k개의 seed 노드를 고르는 간단한 greedy.

    - 1개는 랜덤 선택
    - 이후는 '이미 선택된 seed의 이웃이 아닌 노드'에서 랜덤 선택
    - 만약 후보가 고갈되면, (완화) seed와의 인접 충돌 수가 최소인 노드부터 채움

    Notes
    -----
    - 원 논문/코드에서 "서로 인접한 seed 금지" 같은 규칙을 재현할 때 유용합니다.
    - k가 커지면(혹은 그래프가 매우 촘촘하면) 완벽한 독립집합이 존재하지 않을 수 있어
      마지막 완화 단계가 필요합니다.
    """
    n = len(adj_list)
    if not (1 <= k <= n):
        raise ValueError("k must be in [1, n].")

    # 첫 seed는 랜덤
    first = int(rng.integers(n))
    seeds = [first]

    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True

    # forbidden = seed 자체 + seed의 이웃
    forbidden = np.zeros(n, dtype=bool)
    forbidden[first] = True
    for nb in adj_list[first]:
        forbidden[nb] = True

    # 독립집합 후보에서 최대한 채우기
    while len(seeds) < k:
        avail = np.where(~chosen & ~forbidden)[0]
        if avail.size == 0:
            break
        s = int(rng.choice(avail))
        seeds.append(s)
        chosen[s] = True
        forbidden[s] = True
        for nb in adj_list[s]:
            forbidden[nb] = True

    # 완화: 충돌 최소 노드로 남은 seed 채움
    if len(seeds) < k:
        remain = np.where(~chosen)[0]
        if remain.size == 0:
            return np.array(seeds, dtype=int)

        # 각 remain 노드에 대해 (seed와 인접한 개수) 계산
        seeds_arr = np.array(seeds, dtype=int)
        conflict = np.zeros(remain.size, dtype=int)
        seed_set = set(seeds)
        for i, v in enumerate(remain):
            # v의 이웃 중 seed가 몇 개인지
            conflict[i] = sum((nb in seed_set) for nb in adj_list[int(v)])

        # conflict 작은 순으로 채우되, 동률은 랜덤
        # (rng.permutation으로 tie-break 일관성 유지)
        order = np.lexsort((rng.random(remain.size), conflict))
        for idx in order:
            v = int(remain[idx])
            seeds.append(v)
            if len(seeds) == k:
                break

    return np.array(seeds[:k], dtype=int)


def _pop_balanced_grow_on_tree(
    tree_adj: List[List[int]],
    pop: np.ndarray,
    seeds: np.ndarray,
    K: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Tree(스패닝 트리) 위에서 K개의 connected district를 만드는 population-balanced region growing.

    핵심 아이디어
    -----------
    - 각 district는 seed에서 시작
    - 매 스텝마다 "현재 인구가 가장 작은" district가 한 노드를 가져가서 성장
    - 가져갈 후보는 해당 district의 frontier(경계)에 접한 미할당 노드들
    - 후보 노드 중에서는 (현재_pop + pop[v])가 target_pop에 가장 가까워지도록 선택

    장점
    ----
    - 항상 연결성(contiguity) 보장 (tree edge로만 확장)
    - population deviation이 큰 '극단적으로 불균형한 초기해'를 줄여줌
    - RNG를 tie-break에만 쓰면 재현성과 다양성을 동시에 확보 가능
    """
    n = len(tree_adj)
    pop = np.asarray(pop, dtype=float)
    if pop.shape[0] != n:
        raise ValueError("pop length must match number of nodes.")

    if seeds.shape[0] != K:
        raise ValueError("seeds length must be K.")

    target = float(pop.sum()) / float(K)

    labels = -np.ones(n, dtype=int)   # 0..K-1
    unassigned = np.ones(n, dtype=bool)

    # district별 pop 합
    dpop = np.zeros(K, dtype=float)

    # frontier[c] = cluster c에 인접한 '미할당 노드' 집합
    frontier: List[set] = [set() for _ in range(K)]

    for c, s in enumerate(seeds):
        s = int(s)
        labels[s] = c
        unassigned[s] = False
        dpop[c] += pop[s]

    # 초기 frontier
    for c, s in enumerate(seeds):
        s = int(s)
        for nb in tree_adj[s]:
            if unassigned[nb]:
                frontier[c].add(int(nb))

    # 메인 루프 (노드 1개씩 할당)
    while unassigned.any():
        # grow 가능한 district 후보
        growable = [c for c in range(K) if frontier[c]]
        if not growable:
            # tree라면 이론상 거의 발생하지 않지만, 방어적 처리:
            # 임의 미할당 노드를 잡아서 인접한 라벨 중 가장 작은 pop district로 붙임
            v = int(np.where(unassigned)[0][0])
            neigh_labels = [labels[nb] for nb in tree_adj[v] if labels[nb] >= 0]
            if neigh_labels:
                c_pick = int(min(set(neigh_labels), key=lambda cc: dpop[cc]))
            else:
                c_pick = int(np.argmin(dpop))
            labels[v] = c_pick
            unassigned[v] = False
            dpop[c_pick] += pop[v]
            # frontier 업데이트
            for cc in range(K):
                frontier[cc].discard(v)
            for nb in tree_adj[v]:
                if unassigned[nb]:
                    frontier[c_pick].add(int(nb))
            continue

        # 1) district pop 최소 우선 ("작은 권역 우선권")
        pops = np.array([dpop[c] for c in growable], dtype=float)
        min_pop = pops.min()
        cand_clusters = [growable[i] for i in range(len(growable)) if pops[i] == min_pop]
        c = int(rng.choice(cand_clusters))

        # 2) 후보 노드 중 target에 가장 가까워지도록 1개 선택
        cand_nodes = np.fromiter(frontier[c], dtype=int)
        # 현재 pop + 후보 pop이 target에 가까운 것
        new_pop = dpop[c] + pop[cand_nodes]
        score = np.abs(new_pop - target)
        best = cand_nodes[score == score.min()]
        v = int(rng.choice(best))

        # 3) 할당
        labels[v] = c
        unassigned[v] = False
        dpop[c] += pop[v]

        # 4) frontier 갱신
        # v는 모든 frontier에서 제거
        for cc in range(K):
            frontier[cc].discard(v)
        # v의 미할당 이웃을 c의 frontier에 추가
        for nb in tree_adj[v]:
            if unassigned[nb]:
                frontier[c].add(int(nb))

    return labels


class UnifiedDistrictingSampling(Sampling):
    """
    (v4) 트리 기반 sampling.

    - 기본(random cut): tree에서 K-1개 간선을 무작위로 절단
    - 옵션(pop-balanced): 동일 tree 위에서 pop-balanced region growing으로 labels를 만든 뒤
      tree edge 중 label이 다른 간선들을 cut edge로 사용

    *중요*: seed가 같으면 node/edge/tree 어느 representation에서도 같은 partition이 나오도록
            sample index별로 RNG를 분리합니다.
    """

    def __init__(
        self,
        adj: np.ndarray,
        edges: List[Tuple[int, int]],
        K: int,
        representation: Literal["tree", "node", "edge"] = "node",
        *,
        pop: Optional[np.ndarray] = None,
        balance_pop: bool = True,
        seed: Optional[int] = None,
        tree_strategy: Literal["bfs", "random"] = "bfs",
    ):
        super().__init__()
        self.adj = adj.astype(int)
        self.n = int(adj.shape[0])
        self.E_all = normalize_edges(edges)
        self.m = len(self.E_all)
        self.K = int(K)
        self.representation = representation
        self.pop = None if pop is None else np.asarray(pop).astype(float)
        self.balance_pop = bool(balance_pop)
        self.seed = None if seed is None else int(seed)
        self.tree_strategy = tree_strategy

        if not (2 <= self.K <= self.n):
            raise ValueError("K must be in [2, n].")
        if self.pop is not None and self.pop.shape[0] != self.n:
            raise ValueError("pop length must match adj.shape[0].")

        self.G = build_graph_from_adj(self.adj)

    def _draw_tree(self, rng: np.random.Generator) -> Tuple[int, List[Tuple[int, int]]]:
        """sample별 RNG를 받아 tree(root+edges)를 결정."""
        if self.tree_strategy == "bfs":
            root = int(rng.integers(self.n))
            tree_edges = bfs_spanning_tree_edges(self.G, root)
        elif self.tree_strategy == "random":
            # NOTE: 여기서 'random spanning tree'는 엄밀한 uniform spanning tree가 아닙니다.
            #       재현성/다양성 목적의 간단 구현입니다.
            root = int(rng.integers(self.n))
            Tdir = nx.dfs_tree(self.G, source=root)
            T = Tdir.to_undirected()
            tree_edges = normalize_edges(list(T.edges()))
            tree_edges.sort()
        else:
            raise ValueError("tree_strategy must be 'bfs' or 'random'.")
        return root, tree_edges

    def _do(self, problem, n_samples, **kwargs):
        # 반환 배열 shape는 representation별로 다릅니다.
        if self.representation == "node":
            X = np.zeros((n_samples, self.n), dtype=int)
        elif self.representation == "edge":
            X = np.zeros((n_samples, self.m), dtype=int)
        elif self.representation == "tree":
            # [root, cut_0, ..., cut_{K-2}] → 길이 K
            X = np.zeros((n_samples, self.K), dtype=int)
        else:
            raise ValueError("representation must be 'tree' | 'node' | 'edge'.")

        base_seed = 0 if self.seed is None else int(self.seed)

        for i in range(n_samples):
            # representation에 관계없이 동일한 초기해가 나오도록 sample index로 RNG 분리
            rng_i = np.random.default_rng(np.random.SeedSequence([base_seed, int(i)]))

            root, tree_edges = self._draw_tree(rng_i)
            mT = len(tree_edges)  # = n-1

            if self.pop is not None and self.balance_pop:
                # --- pop-balanced partition 생성 ---
                tree_adj = build_adj_list_from_edges(self.n, tree_edges)
                seeds = _pick_seeds_nonadjacent(tree_adj, self.K, rng_i)
                labels0 = _pop_balanced_grow_on_tree(tree_adj, self.pop, seeds, self.K, rng_i)  # 0..K-1

                # tree edge 중 label이 다른 간선들이 cut edge
                cut_ids = [eid for eid, (u, v) in enumerate(tree_edges) if labels0[u] != labels0[v]]
                cut_ids = sorted(list(dict.fromkeys(cut_ids)))

                # 이론상 tree partition이면 항상 K-1개여야 함.
                # 혹시라도(버그/예외) 개수가 맞지 않으면 fallback: 랜덤 컷
                if len(cut_ids) != self.K - 1:
                    cut_ids = rng_i.choice(mT, size=self.K - 1, replace=False).tolist()
                    comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
                    labels = components_to_labels(self.n, comps)  # 1..K
                else:
                    labels = labels0 + 1  # 1..K

            else:
                # --- baseline: random cut ---
                cut_ids = rng_i.choice(mT, size=self.K - 1, replace=False).tolist()
                comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
                if len(comps) != self.K:
                    # 균등 간격 컷 fallback
                    cut_ids = list(np.linspace(0, mT - 1, self.K, endpoint=False, dtype=int))[1:]
                    comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
                labels = components_to_labels(self.n, comps)  # 1..K

            if self.representation == "node":
                X[i] = labels
            elif self.representation == "edge":
                X[i] = labels_to_edge_chromosome(labels, self.E_all)
            else:  # tree
                out_vec = np.zeros(self.K, dtype=int)
                out_vec[0] = int(root)
                out_vec[1:] = np.array(sorted(cut_ids), dtype=int)
                X[i] = out_vec

        return X


class NodeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, K, *, pop=None, balance_pop=True, seed=None, tree_strategy="bfs"):
        super().__init__(
            adj,
            edges,
            K,
            representation="node",
            pop=pop,
            balance_pop=balance_pop,
            seed=seed,
            tree_strategy=tree_strategy,
        )


class EdgeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, K, *, pop=None, balance_pop=True, seed=None, tree_strategy="bfs"):
        super().__init__(
            adj,
            edges,
            K,
            representation="edge",
            pop=pop,
            balance_pop=balance_pop,
            seed=seed,
            tree_strategy=tree_strategy,
        )


class TreeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, K, *, pop=None, balance_pop=True, seed=None, tree_strategy="bfs"):
        super().__init__(
            adj,
            edges,
            K,
            representation="tree",
            pop=pop,
            balance_pop=balance_pop,
            seed=seed,
            tree_strategy=tree_strategy,
        )
class OverlapCrossover(Crossover):
    def __init__(self, adjacency, prob=0.9, **kwargs):
        super().__init__(n_parents=2, n_offsprings=1, **kwargs)
        self.n_parents = 2
        self.n_offsprings = 1
        self.prob = prob
        self.adjacency = adjacency

    def _next_unused_label(self, arr: np.ndarray) -> int:
        """현재 배열(arr)에 존재하지 않는 가장 작은 양의 정수 라벨 반환"""
        used = set(np.unique(arr).astype(int))
        lab = 1
        while lab in used:
            lab += 1
        return lab

    def relabel_connected_nodes(self, arr: np.ndarray) -> np.ndarray:
        """
        동일 라벨의 연결성분을 찾아 컴포넌트별로 라벨을 부여하되,
        최종 라벨 1..C를 '무작위 순열'로 매핑해 반환.
        """
        n = len(arr)
        visited = np.zeros(n, dtype=bool)
        comp_id = np.full(n, -1, dtype=int)
        cur_comp = 0

        # 1) 연결성분 id 부여 (원본 라벨 arr에 기반)
        for i in range(n):
            if not visited[i]:
                q = deque([i])
                visited[i] = True
                comp_id[i] = cur_comp
                base_val = arr[i]
                while q:
                    u = q.popleft()
                    for v in range(n):
                        if (self.adjacency[u, v]
                            and not visited[v]
                            and arr[v] == base_val):
                            visited[v] = True
                            comp_id[v] = cur_comp
                            q.append(v)
                cur_comp += 1

        # 2) 0..(C-1) 컴포넌트를 1..C 라벨로 무작위 매핑
        C = cur_comp
        if C <= 0:
            return np.ones_like(arr, dtype=int)

        perm = np.arange(1, C + 1)      # 최종 라벨 후보
        np.random.shuffle(perm)          # 라벨 순서 랜덤화
        # comp_id k -> perm[k]
        new_arr = perm[comp_id]
        return new_arr.astype(int)

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        offsprings = np.full((1, n_matings, n_var), -1, dtype=int)

        for k in range(n_matings):
            parent1 = X[0, k].astype(np.int8, copy=True)
            parent2 = X[1, k].astype(np.int8, copy=True)

            if np.random.random() > self.prob:  # crossover 미실시
                offsprings[0, k] = parent1
                continue

            # 부모1의 임의 권역 선택
            unique_regions = np.unique(parent1)
            chosen_region = np.random.choice(unique_regions)
            indices = np.where(parent1 == chosen_region)[0]

            # 자식 초기상태 = 부모2 복사
            child = parent2.copy()

            # (변경) 선택 영역을 '새로운 미사용 라벨'로 덮어쓰기
            new_label = self._next_unused_label(child)
            child[indices] = new_label

            # (변경) 연결성분 단위로 재라벨링하되 최종 라벨 순서는 랜덤 셔플
            offsprings[0, k] = self.relabel_connected_nodes(child)

        return offsprings

# class BoundaryMutation(Mutation):
#     def __init__(self, adjacency, prob=0.05, **kwargs):
#         super().__init__(**kwargs)
#         self.adjacency = adjacency
#         self.prob = prob

#     def find_boundary_indices(self, arr):
#         n = len(arr)
#         boundary_indices = []
#         for i in range(n):
#             region = arr[i]
#             for j in range(n):
#                 if self.adjacency[i,j] and arr[j] != region:
#                     boundary_indices.append(i)
#                     break
#         return np.unique(boundary_indices)

#     def _do(self, problem, X, **kwargs):
        
#         n_individuals, n_var = X.shape
#         offsprings = X.copy()

#         for k in range(n_individuals):
#             arr = offsprings[k]
#             boundary_indices = self.find_boundary_indices(arr)
#             for idx in boundary_indices:
#                 if np.random.random() < self.prob: # mutation 확률
#                     # 인접한 다른 권역 중 하나로 이동
#                     neighbors = [j for j in range(n_var) if self.adjacency[idx,j] and arr[j]!=arr[idx]] 
#                     if neighbors:
#                         new_region = arr[np.random.choice(neighbors)]
#                         arr[idx] = new_region
#             offsprings[k] = arr
        
#         return offsprings

class BoundaryMutation(Mutation):
    def __init__(self, adjacency, prob=0.05, **kwargs):
        super().__init__(**kwargs)
        A = np.asarray(adjacency)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"adjacency must be square 2D. got {A.shape}")

        # bool + contiguous로 강제 (안정성/속도에 도움)
        self.adjacency = np.ascontiguousarray(A, dtype=bool)
        self.prob = float(prob)

        # 각 노드의 이웃 리스트를 미리 만들어 O(n^2) 루프 제거 (속도↑, 불필요한 numpy 호출↓)
        self.neigh = [np.flatnonzero(self.adjacency[i]) for i in range(self.adjacency.shape[0])]

    def find_boundary_indices(self, arr):
        arr = np.asarray(arr)
        n = arr.shape[0]
        if n != self.adjacency.shape[0]:
            raise ValueError(f"len(arr)={n} != adjacency size={self.adjacency.shape[0]}")

        boundary = []
        seen = set()
        for i in range(n):
            region = arr[i]
            # i의 이웃만 확인
            for j in self.neigh[i]:
                if arr[j] != region:
                    if i not in seen:
                        boundary.append(i)
                        seen.add(i)
                    break
        return boundary  # 파이썬 리스트(정수)

    def _do(self, problem, X, **kwargs):
        
        n_individuals, n_var = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            arr = offsprings[k]
            boundary_indices = self.find_boundary_indices(arr)
            for idx in boundary_indices:
                if np.random.random() < self.prob: # mutation 확률
                    # 인접한 다른 권역 중 하나로 이동
                    idx = int(idx)
                    neighbors = [j for j in range(n_var) if self.adjacency[idx,j] and arr[j]!=arr[idx]] 
                    if neighbors:
                        new_region = arr[np.random.choice(neighbors)]
                        arr[idx] = new_region
            offsprings[k] = arr
        
        return offsprings

class RegionRepair(Repair):
    def __init__(self, adjacency, r, **kwargs):
        super().__init__(**kwargs)
        self.adjacency = adjacency
        self.r = r # 권역 수

    def find_region_sizes(self, arr):
        unique, counts = np.unique(arr, return_counts=True)
        return dict(zip(unique, counts))

    def find_neighbors(self, arr, idx):
        region_label = arr[idx]
        neighbors = set()
        for j in range(len(arr)):
            if self.adjacency[idx, j] and arr[j] != region_label:
                neighbors.add(arr[j])
        return list(neighbors)


    def _find_unused_label(self, arr):
        used = set(np.unique(arr).astype(int))
        for lab in range(1, self.r + 1):
            if lab not in used:
                return lab
        return None  # 이 경우는 len(unique)==r일 때만 가능

    def _do(self, problem, X, **kwargs):
        # X: (n_individuals, n_var)
        X_repair = X.copy()
        n_ind, n_var = X.shape

        for k in range(n_ind):
            arr = X_repair[k]
            region_sizes = self.find_region_sizes(arr)
            current_regions = list(region_sizes.keys())

            if len(current_regions) == self.r:
                # 이미 타깃 권역 수
                X_repair[k] = arr
                continue
            
            if len(current_regions) > self.r:
                # 초과 권역 수
                excess = len(current_regions) - self.r

                # (OLD) 한 번 정렬 후 i로 접근 → 병합 과정에서 길이가 바뀌어 index 에러 가능
                # sorted_regions = sorted(region_sizes.items(), key=lambda x: x[1])
                # i = 0
                # while True:
                #     region_to_remove = sorted_regions[i][0]
                #     indices_to_reassign = np.where(arr == region_to_remove)[0].tolist()
                #
                #     while len(indices_to_reassign) > 0:
                #         random.shuffle(indices_to_reassign)
                #         for idx in indices_to_reassign:
                #             neighbors = self.find_neighbors(arr, idx)
                #             if not neighbors:
                #                 pass
                #             else:
                #                 new_region = random.choice(neighbors)
                #                 arr[idx] = new_region
                #                 indices_to_reassign.remove(idx)
                #     i += 1
                #     excess -= 1
                #     if excess == 0:
                #         break

                # (NEW) 매번 최신 사이즈 기준 '가장 작은 권역'을 재선택하여 해체 → 이웃으로 부착
                while excess > 0:
                    # 최신 사이즈로 가장 작은 권역 선택
                    region_sizes = self.find_region_sizes(arr)
                    # 안전장치: 이미 목표 도달했으면 종료
                    if len(region_sizes) <= self.r:
                        break

                    region_to_remove = min(region_sizes.items(), key=lambda x: x[1])[0]
                    indices_to_reassign = np.where(arr == region_to_remove)[0].tolist()

                    # 해체-부착 루프: 진행이 없을 때를 대비해 fallback 제공
                    while indices_to_reassign:
                        progressed = False

                        # 1) 이웃 있는 노드부터 우선적으로 부착
                        for idx in list(indices_to_reassign):  # 복사본 순회
                            neighbors = self.find_neighbors(arr, idx)
                            if neighbors:
                                new_region = random.choice(neighbors)
                                arr[idx] = new_region
                                indices_to_reassign.remove(idx)
                                progressed = True

                        if progressed:
                            continue

                        # 2) 여전히 남았으면, 남은 노드들의 경계 이웃 라벨 다수결로 일괄 부착 (fallback-1)
                        neighbor_labels = []
                        for idx in indices_to_reassign:
                            neighbor_labels.extend(self.find_neighbors(arr, idx))
                        if neighbor_labels:
                            # 최빈 이웃 라벨
                            vals, cnts = np.unique(np.array(neighbor_labels, dtype=int), return_counts=True)
                            best_label = int(vals[np.argmax(cnts)])
                            for idx in indices_to_reassign:
                                arr[idx] = best_label
                            indices_to_reassign.clear()
                            break

                        # 3) 정말 이웃 라벨이 하나도 없으면(이례적) 가장 큰 권역으로 붙임 (fallback-2)
                        labels, counts = np.unique(arr[arr != region_to_remove], return_counts=True)
                        if labels.size > 0:
                            best_label = int(labels[np.argmax(counts)])
                            for idx in indices_to_reassign:
                                arr[idx] = best_label
                        indices_to_reassign.clear()

                    excess -= 1

                X_repair[k] = arr
                continue

            if len(current_regions) < self.r:
                deficit = self.r - len(current_regions)

                # 분할을 deficit 횟수만큼 수행 시도
                for _ in range(deficit):
                    # 현재 라벨/사이즈 갱신
                    region_sizes = self.find_region_sizes(arr)
                    current_regions = list(region_sizes.keys())

                    # 더 이상 분할 가능한(노드 ≥ 2) 권역이 없으면 중단
                    cand_regions = [lab for lab, sz in region_sizes.items() if sz >= 2]
                    if not cand_regions:
                        break

                    # (OLD) 랜덤 선택
                    target_label = random.choice(cand_regions)

                    # 대상 권역의 노드 집합
                    nodes = np.where(arr == target_label)[0].tolist()

                    # 대상 권역 유도부분그래프 (intra-edges: adjacency==1인 것만)
                    G_sub = nx.Graph()
                    G_sub.add_nodes_from(nodes)
                    for i in range(len(nodes)):
                        u = nodes[i]
                        # j>i로 중복 방지
                        for j in range(i+1, len(nodes)):
                            v = nodes[j]
                            if self.adjacency[u, v] == 1:
                                G_sub.add_edge(u, v)

                    # 간선이 전혀 없거나 노드 1개면 분할 불가 → 다음 후보로
                    if G_sub.number_of_nodes() <= 1 or G_sub.number_of_edges() == 0:
                        # 다른 권역으로 시도
                        # 후보에서 제거하고 남아있으면 다시 시도
                        cand_left = [c for c in cand_regions if c != target_label]
                        fallback_done = False
                        while cand_left and not fallback_done:
                            sizes2 = np.array([region_sizes[lab] for lab in cand_left], dtype=float)
                            probs2 = sizes2 / sizes2.sum()
                            target_label = cand_left[np.random.choice(len(cand_left), p=probs2)]
                            nodes = np.where(arr == target_label)[0].tolist()
                            G_sub.clear()
                            G_sub.add_nodes_from(nodes)
                            for i in range(len(nodes)):
                                u = nodes[i]
                                for j in range(i+1, len(nodes)):
                                    v = nodes[j]
                                    if self.adjacency[u, v] == 1:
                                        G_sub.add_edge(u, v)
                            if G_sub.number_of_nodes() > 1 and G_sub.number_of_edges() > 0:
                                fallback_done = True
                            else:
                                cand_left = [c for c in cand_left if c != target_label]

                        if not fallback_done:
                            # 더 시도 불가
                            break

                    # DFS 스패닝트리 구성
                    root = random.choice(nodes)
                    T = nx.dfs_tree(G_sub, root)
                    T_edges = list(T.edges())
                    if not T_edges:
                        # 트리에 간선이 없으면(실질적으로 단일노드이거나 비연결), 다른 후보로 넘김
                        continue

                    # (OLD) 임의 간선 컷
                    cut_u, cut_v = random.choice(T_edges)
                    nodes_set = set(nodes)
                    comp_A = set(nx.descendants(T, cut_v)) | {cut_v}
                    comp_A &= nodes_set
                    comp_B = nodes_set - comp_A

                    # 새 라벨 부여 (현재 미사용 라벨 )
                    new_label = self._find_unused_label(arr)
                    if new_label is None:
                        # 이론상 발생 X(분할 단계는 len(unique)<r) — 그래도 안전장치
                        break

                    # 두 컴포넌트 중 하나를 새 라벨로 분할(여기선 comp_B)
                    if len(comp_A) == 0 or len(comp_B) == 0:
                        # 안전장치: 분할 실패 시 스킵
                        continue
                    arr[list(comp_B)] = new_label

                # 분할 후 갱신
                X_repair[k] = arr
                continue

            
        return X_repair

def _cluster_nodes(labels: np.ndarray, k) -> np.ndarray:
    """라벨이 k인 노드 인덱스 배열 반환"""
    return np.nonzero(labels == k)[0]

# def _is_connected_subgraph(G: nx.Graph, nodes: Iterable[int]) -> bool:
#     """(이전 함수) 유도부분그래프가 연결인지 확인. 노드 수 0 또는 1이면 연결로 간주."""
#     nodes = list(nodes)
#     if len(nodes) <= 1:
#         return True
#     H = G.subgraph(nodes)
#     # networkx 2.x: is_connected는 빈 그래프에서 에러 → 위에서 처리
#     return nx.is_connected(H)

def _is_connected_subgraph(G, nodes) -> bool:
    nodes = list(nodes)
    if len(nodes) <= 1:
        return True

    node_set = set(nodes)
    start = nodes[0]

    # start가 node_set에 있는데 G에 없으면 바로 False
    if start not in G:
        return False

    stack = [start]
    seen = {start}

    while stack:
        u = stack.pop()
        for w in G[u]:  # adjacency iteration
            if w in node_set and w not in seen:
                seen.add(w)
                if len(seen) == len(node_set):
                    return True
                stack.append(w)

    return len(seen) == len(node_set)

def _can_move_label(i: int, new_k, labels: np.ndarray, G: nx.Graph, forbid_empty_cluster: bool = True) -> bool:
    """
    노드 i의 라벨을 old_k -> new_k로 바꿔도 되는지 검사.
    규칙:
      1) (옵션) 빈 클러스터 금지: old_k가 i 하나뿐이면 불허
      2) old_k에서 i 제거 후 연결성 유지
      3) new_k에 i를 추가할 때, i가 new_k 소속 노드 중 적어도 1개와 인접(경계 접촉)
         (→ 기존 new_k가 연결이라는 가정하에 추가 후에도 연결을 만족)
    """
    old_k = labels[i]
    if new_k == old_k:
        return False

    # 1) 빈 클러스터 금지
    if forbid_empty_cluster:
        cnt_old = np.count_nonzero(labels == old_k)
        if cnt_old == 1:
            return False  # old_k가 비게 됨

    # 2) 제거 측 연결성
    nodes_old = _cluster_nodes(labels, old_k)
    nodes_old_wo_i = [u for u in nodes_old if u != i]
    if not _is_connected_subgraph(G, nodes_old_wo_i):
        return False

    # 3) 추가 측 경계 접촉 (new_k가 비어 있으면 경계 접촉 불가)
    nodes_new = _cluster_nodes(labels, new_k)
    if len(nodes_new) == 0:
        return False  # 빈 클러스터로의 이동 금지(경계 접촉 불가)

    # i가 new_k의 어떤 노드와도 인접해야 함
    for nb in G.neighbors(i):
        if labels[nb] == new_k:
            return True

    return False

class ContiguityPreservingCrossover(Crossover):
    """
    제안 교차자:
      - 교차점(crossover point)을 '처리 시작점'으로 사용
      - 순회 순서: cp, cp+1, ..., n-1, 0, ..., cp-1
      - 각 locus i에서 두 자식(child1, child2)에 대해
          child1[i]를 parent2[i]로 바꿔도 되면 교체
          child2[i]를 parent1[i]로 바꿔도 되면 교체
      - 각 교체는 _can_move_label로 로컬 호환성 검사 후 수행
    비고:
      - 부모 라벨 번호가 서로 달라도 '각 자식 내부의 지리 구조'만 봅니다(절대 라벨 매핑 불요).
    """

    def __init__(self,
                 G: nx.Graph,
                 prob=0.9, 
                 forbid_empty_cluster: bool = True,
                 rng: Optional[np.random.Generator] = None):
        # 2 parents -> 2 offsprings
        super().__init__(2, 2)
        self.G = G
        self.prob = prob
        self.forbid_empty_cluster = forbid_empty_cluster
        self.rng = np.random.default_rng() if rng is None else rng

    def _do(self, problem, X, **kwargs):
        """
        X: (n_matings, 2, n_var) 부모 집합
        반환: (n_matings, 2, n_var) 자식 집합
        """

        _, n_matings, n_var = X.shape
        off = np.empty_like(X)

        for m in range(n_matings):
            p1 = X[0, m].astype(np.int8, copy=True)
            p2 = X[1, m].astype(np.int8, copy=True)

            # 자식 초기화(부모 복사)
            c1 = p1.copy()
            c2 = p2.copy()

            if np.random.random() > self.prob: # crossover를 안함
                off[0, m] = c1
                off[1, m] = c2
                continue

            # 교차점 선택 (0..n_var-1)
            cp = int(self.rng.integers(0, n_var))
            # 순회 순서: cp → cp+1 → ... → n-1 → 0 → ... → cp-1
            order = list(range(cp, n_var)) + list(range(0, cp))

            for i in order:
                k1 = c1[i]      # 현재 자식1 라벨(=p1에서 누적 변경된 상태)
                k2 = c2[i]      # 현재 자식2 라벨(=p2에서 누적 변경된 상태)
                # 부모의 원래 라벨도 참고할 수 있지만, 제안 연산자는
                # "현재 상태의 자식들"을 기준으로 상호 치환을 시도하는 게 자연스럽습니다.

                # c1[i] <- k2 시도
                if _can_move_label(i, k2, c1, self.G, self.forbid_empty_cluster):
                    c1[i] = k2

                # c2[i] <- k1 시도
                if _can_move_label(i, k1, c2, self.G, self.forbid_empty_cluster):
                    c2[i] = k1

            off[0, m] = c1
            off[1, m] = c2

        return off

class ContiguityPreservingMutation(Mutation):
    """
    제안 변이자:
      - 각 개체의 각 locus를 확률 p로 후보에 올림
      - 후보 i에 대해, i와 경계를 맞댄 '다른 라벨'들의 집합 A를 구성
      - A 중 무작위로 하나를 골라 i -> a로 이동 시도
      - _can_move_label 검사 통과 시에만 교체
    """

    def __init__(self,
                 G: nx.Graph,
                 prob: float = 0.05,
                 forbid_empty_cluster: bool = True,
                 rng: Optional[np.random.Generator] = None):
        super().__init__()
        self.G = G
        self.prob = prob
        self.forbid_empty_cluster = forbid_empty_cluster
        self.rng = np.random.default_rng() if rng is None else rng

    def _do(self, problem, X, **kwargs):
        """
        X: (n_individuals, n_var)
        반환: (n_individuals, n_var)
        """
        Y = X.copy()
        n_ind, n_var = Y.shape

        for r in range(n_ind):
            labels = Y[r]

            # 각 locus를 독립적으로 확률적으로 시도
            mask = self.rng.random(n_var) < self.prob
            idxs = np.nonzero(mask)[0]

            for i in idxs:
                k = labels[i]

                # i의 이웃 노드가 가진 '다른 라벨' 집합 A
                neighbor_labels = {labels[j] for j in self.G.neighbors(i) if labels[j] != k}
                if not neighbor_labels:
                    continue

                # 무작위 시도 순서로 섞기
                A = list(neighbor_labels)
                self.rng.shuffle(A)

                # 가능한 라벨 하나를 찾아 이동
                moved = False
                for new_k in A:
                    if _can_move_label(i, new_k, labels, self.G, self.forbid_empty_cluster):
                        labels[i] = new_k
                        moved = True
                        break

                # moved == False면 아무 것도 안 함(해당 locus 변이 실패)
            Y[r] = labels

        return Y

# Problems (MOEA/D는 algorithm='MOEA/D'로 정의 (목적함수 파트 다름))
def decode_districts_from_edge_chromosome(
    V: List[int],
    E: List[Tuple[int, int]],
    chromosome: np.ndarray
) -> List[set]:
    """
    Edge representation(0/1)에서 intra-edge(1)로 연결된 컴포넌트를 district로 해석합니다.
    - 1인 간선만으로 만든 그래프의 connected components가 district.
    - 어떤 노드가 1-간선에 전혀 포함되지 않으면 singleton district로 들어갑니다.

    Returns
    -------
    districts : List[set]
        각 district는 노드 index set
    """
    if len(E) != len(chromosome):
        raise ValueError("len(E) must match chromosome length")

    adj = {v: [] for v in V}
    incident_ones = {v: 0 for v in V}

    for idx, (u, v) in enumerate(E):
        val = int(chromosome[idx])
        if val == 1:
            adj[u].append(v)
            adj[v].append(u)
            incident_ones[u] += 1
            incident_ones[v] += 1

    visited = set()
    districts: List[set] = []

    # components from intra-edges
    for v in V:
        if v in visited:
            continue
        if adj[v]:
            stack = [v]
            comp = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                for nei in adj[node]:
                    if nei not in visited:
                        stack.append(nei)
            districts.append(comp)

    # singleton nodes
    for v in V:
        if v in visited:
            continue
        # no intra-edge incident -> singleton
        if incident_ones[v] == 0:
            districts.append({v})
            visited.add(v)

    return districts


class EdgeOverlapCrossover(Crossover):
    """
    Edge-based Overlap Crossover for graph partitioning with connectivity constraints.
    Representation: 1 = intra-edge, 0 = inter-edge, -1 = undecided
    """

    def __init__(self, target_idx, target_edge, nDistricts, prob=0.9, n_parents=2, n_offspring=1):
        super().__init__(n_parents, n_offspring)
        self.target_idx = target_idx      # node list
        self.target_edge = target_edge    # edge list
        self.predefined = nDistricts      # number of districts required
        self.prob = prob

    def _do(self, problem, X, **kwargs):

        _, n_matings, n_var = X.shape
        Y = np.full((1, n_matings, n_var), -1, dtype=int)

        for i in range(n_matings):
            parent1 = X[0, i].astype(np.int8, copy=True)
            parent2 = X[1, i].astype(np.int8, copy=True)

            # crossover를 안 하는 경우
            if np.random.random() > self.prob:
                Y[0, i, :] = parent1
                continue

            # 1) Overlap: 두 부모가 같은 값을 가진 위치는 그대로, 나머지는 -1
            offspring = np.where(parent1 == parent2, parent1, np.int8(-1)).astype(np.int8, copy=False)
            undecided_edges = [idx for idx, v in enumerate(offspring) if v == -1]

            # 2) undecided edge들을 하나씩 선택해서 0/1로 결정 + 전파
            while undecided_edges:
                edge_idx = self.select_from(undecided_edges)
                offspring = self.update_edge_crossover(
                    offspring, edge_idx, random.randint(0, 1)
                )
                undecided_edges = [idx for idx, v in enumerate(offspring) if v == -1]

            Y[0, i, :] = offspring

        return Y

    def update_edge_crossover(self, chromosome, edge_index, edge_value):
        """
        Update a single edge and propagate only minimal necessary changes:
        - chromosome : current array of {1,0,-1}
        - edge_index, edge_value : index and new value for that edge
        Returns: new chromosome array

        Propagation logic (revised):

        * Merge (edge_value == 1):
            - merged = comp_u ∪ comp_v  (u, v가 속한 1-컴포넌트의 합집합)
            - forbidden nodes:
                - merged 에 속한 노드와 0-edge 로 직접 연결된 노드들,
                - 그리고 그 노드가 속한 1-컴포넌트 전체
            - For each edge:
                - If both endpoints in merged → set to 1
                - If one endpoint in merged and the other in forbidden
                  and chromosome[idx] == -1 → set to 0
            - 나머지 엣지는 그대로 둔다.

        * Split (edge_value == 0):
            - comp_u, comp_v 는 decode_districts 로 얻은 현재 1-컴포넌트
            - For each edge:
                - If one endpoint in comp_u and the other in comp_v → set to 0
                - If both endpoints in comp_u or both in comp_v and chromosome[idx] == -1 → set to 1
        """

        new = chromosome.copy()
        new[edge_index] = edge_value

        # 현재 엣지 상태(new)로 districts / node2comp 계산
        _, node2comp = decode_districts(self.target_idx, self.target_edge, new)
        u, v = self.target_edge[edge_index]
        comp_u = node2comp.get(u, {u})
        comp_v = node2comp.get(v, {v})

        if edge_value == 1:  # Merge
            # 1) merged component
            merged = comp_u.union(comp_v)

            # 2) merged 와 0-edge 로 연결된 노드들의 컴포넌트 = forbidden
            forbidden = set()
            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == 0:
                    if a in merged and b not in merged:
                        forbidden |= node2comp.get(b, {b})
                    elif b in merged and a not in merged:
                        forbidden |= node2comp.get(a, {a})

            
            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == -1:
                    # 3) merged 내부 엣지는 모두 1
                    if a in merged and b in merged:
                        new[idx] = 1

                    # 4) merged 와 forbidden 사이의 -1 엣지는 0 으로
                    if (a in merged and b in forbidden) or (b in merged and a in forbidden):
                        new[idx] = 0

        else:  # Split (edge_value == 0)
            # 1) comp_u - comp_v 사이의 엣지는 0
            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == -1:
                    if (a in comp_u and b in comp_v) or (a in comp_v and b in comp_u):
                        new[idx] = 0

        return new

    def select_from(self, edge_list):
        """Select one edge index from the list (e.g., random or heuristic)"""
        return np.random.choice(edge_list)

    
class EdgeBoundaryMutation(Mutation):
    def __init__(self, target_idx, target_edge, prob=0.1, **kwargs):
        super().__init__(**kwargs)
        self.target_idx = target_idx      # list of node ids (V)
        self.target_edge = target_edge    # list of (u, v) edges (E), order == chromosome order
        self.prob = prob           # mutation probability (pm) per inter-edge visit

    def _do(self, problem, X, **kwargs):
        """
        Single-pass, on-the-fly boundary mutation:
        1) For each individual, draw a random permutation of edge indices (single pass).
        2) Iterate in that order; if the *current* value is inter-edge (0),
           then mutate with probability `self.prob`.
        3) Each successful mutation updates the chromosome immediately
           (including cascaded edge updates), so later checks see the new state.
        """
        n_individuals, n_var = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            chromosome = offsprings[k]

            # 무작위 단일 패스 순서
            edge_order = np.random.permutation(n_var)

            for edge_index in edge_order:
                # 현재 시점에서 inter-edge(0)일 때만, pm 확률로 변이 시도
                if chromosome[edge_index] == 0:
                    if np.random.rand() < self.prob:
                        chromosome = self.update_edge_mutation(chromosome, edge_index)
                        # 상태가 즉시 갱신되므로 이후 엣지 판단은 최신 상태 기준

            offsprings[k] = chromosome

        return offsprings

    def update_edge_mutation(self, chromosome, edge_index):
        """
        Specialized mutation update: simulate moving one node across boundary.
        Given an inter-edge flip at edge_index = (u,v), treat v as migrating into u's partition.

        Inputs:
            - chromosome: array of {1,0}
            - edge_index: index of flipped inter-edge
            - edges: list of (u,v)
            - nodes: list of node identifiers
        Returns:
            - new chromosome after migration

        Propagation:
            1) Identify u,v and their old components comp_u_old, comp_v_old using decode_districts
            2) Define new component for v as comp_new = comp_u_old ∪ {v}
            3) For each edge idx:(a,b):
                - if one endpoint is v and the other in comp_u_old → set new[idx] = 1
                - if one endpoint is v and the other in comp_v_old → set new[idx] = 0
                - all other edges remain as in original chromosome
        """
        new = chromosome.copy()
        # 1) Remove original inter-edge flip
        new[edge_index] = 1
        u, v = self.target_edge[edge_index]
        # 2) Decode old partitions before mutation to identify comp_u_old and comp_v_old
        districts_old, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

        comp_u_old = next((c for c in districts_old if u in c), {u})
        # print(f'comp_u_old: {comp_u_old}')
        comp_v_old = next((c for c in districts_old if v in c), {v})
        # print(f'comp_v_old: {comp_v_old}')

        random_num = random.random()

        if random_num < 0.5: # merge u to comp_v 
        # print (f'{u}->{v}')
        # 3) Migrate u into v's old partition
        # 4) Propagate edges involving u
            for idx, (a, b) in enumerate(self.target_edge):
                # edge connecting u to w
                if a == u and b in comp_v_old or b == u and a in comp_v_old:
                    new[idx] = 1
                elif a == u and b in comp_u_old or b == u and a in comp_u_old:
                    new[idx] = 0
        else: # merge v to comp_u
            # print (f'{v}->{u}')
            # 3) Migrate v into u's old partition
            # 4) Propagate edges involving v
            for idx, (a, b) in enumerate(self.target_edge):
                # edge connecting v to w
                if a == v and b in comp_u_old or b == v and a in comp_u_old:
                    new[idx] = 1
                elif a == v and b in comp_v_old or b == v and a in comp_v_old:
                    new[idx] = 0

        return new

    # ## 이전 mutation 방식. 이건 mutation 할 개수를 미리 정해놓는 셈. 이게 아니라 probability로 각 edge마다 적용하는 식으로 변경
    # class BoundaryEdgeMutation(Mutation):
    #     def __init__(self, target_idx, target_edge, mutate_rate=0.25, **kwargs):
    #         super().__init__(**kwargs)
    #         self.target_idx = target_idx
    #         self.target_edge = target_edge
    #         self.rate = mutate_rate

    #     def _do(self, problem, X, **kwargs):
            
    #         # print('X.shape(mutation):', X.shape)
            
    #         n_individuals, n_var = X.shape
    #         offsprings = X.copy()
    #         # print(f'n_individuals: {n_individuals}')
    #         for k in range(n_individuals):
    #             chromosome = offsprings[k]
    #             # print(f'Mutation0 [{k}]-{decode_districts(self.target_idx, self.target_edge, chromosome)}')
    #             flip_num = int(len(self.target_edge) * self.rate)  # number of edges to flip
    #             for _ in range(flip_num):
    #                 cur_inter_edges = [i for i, x in enumerate(chromosome) if x == 0]
    #                 if len(cur_inter_edges) > 0:
    #                     edge_index = np.random.choice(cur_inter_edges)
    #                     chromosome = self.update_edge_mutation(chromosome, edge_index)

    #             offsprings[k] = chromosome
    #             # print(f'Mutation1 [{k}]-{decode_districts(self.target_idx, self.target_edge, chromosome)}')
    #         return offsprings

class EdgeDistrictNumRepair(Repair):
    def __init__(self, target_idx, target_edge, nDistricts, **kwargs):
        super().__init__(**kwargs)
        self.target_idx = target_idx
        self.target_edge = target_edge
        self.nDistricts = nDistricts
        self.toomany = 0
        self.toofew = 0

    def _do(self, problem, X, **kwarg):
        n_individuals, n_var = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            chromosome = offsprings[k].copy()
            districts, _ = decode_districts(self.target_idx, self.target_edge, chromosome)
            cur_nDistricts = int(len(districts))

            if -1 in chromosome:
                raise ValueError('ISSUE IN REPAIR: there is an undecided edge')

            if cur_nDistricts == self.nDistricts:
                offsprings[k] = chromosome
                continue

            # -----------------------------
            # CASE 1) Too many districts (>K)
            # -----------------------------
            if cur_nDistricts > self.nDistricts:
                self.toomany += 1
                iter_num = cur_nDistricts - self.nDistricts
                for _ in range(iter_num):
                    # (OLD) 무작위 inter-edge 하나 골라 merge
                    # edge_index = np.random.choice([i for i, x in enumerate(chromosome) if x == 0])
                    # chromosome = self.update_edge_merge(chromosome, edge_index)

                    # (NEW) inter-edge를 크기 가중치 1/(a+b)로 샘플링
                    dist, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

                    # node -> component(set) 매핑 준비
                    comp_of = {}
                    for comp in dist:
                        for node in comp:
                            comp_of[node] = comp

                    inter_edges = []
                    weights = []
                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 0:  # inter-edge 후보
                            cu = comp_of[u]
                            cv = comp_of[v]
                            if cu is cv:
                                continue
                            a = len(cu); b = len(cv)
                            w = 1.0 / ((a + b + 1e-9)**2)   # <= 요청하신 규칙
                            inter_edges.append(idx)
                            weights.append(w)

                    if not inter_edges:
                        break  # 더 이상 병합할 inter-edge가 없다면 종료

                    p = np.array(weights, dtype=float)
                    p /= p.sum()
                    edge_index = np.random.choice(inter_edges, p=p)

                    chromosome = self.update_edge_merge(chromosome, edge_index)

            # -----------------------------
            # CASE 2) Too few districts (<K)
            # -----------------------------
            elif cur_nDistricts < self.nDistricts:
                self.toofew += 1
                iter_num = self.nDistricts - cur_nDistricts
                for _ in range(iter_num):
                    dist, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

                    # (OLD) 랜덤으로 2개 이상 노드 가진 권역 선택
                    # target_district = random.choice([d for d in dist if len(d)>=2])

                    # (NEW) 큰 권역일수록 선택 확률 ↑ (크기 가중치)
                    cand = [d for d in dist if len(d) >= 2]
                    if len(cand) == 0:
                        raise ValueError('ISSUE IN REPAIR: no district with size >= 2 to split')
                    sizes = np.array([len(d) for d in cand], dtype=float)
                    probs = sizes / sizes.sum()
                    target_district = cand[np.random.choice(len(cand), p=probs)]

                    # target_district에 해당하는 subgraph 구축 (intra-edge만)
                    subgraph_edges = []
                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 1 and (u in target_district and v in target_district):
                            subgraph_edges.append((u, v, idx))

                    G_sub = nx.Graph([(u, v) for u, v, _ in subgraph_edges])
                    if G_sub.number_of_edges() == 0:
                        raise ValueError('ISSUE IN REPAIR: there is no subgraph edge')

                    # (OLD) BFS 트리 + 임의 간선 컷
                    # root = random.choice(list(target_district))
                    # T = nx.bfs_tree(G_sub, root)
                    # T_edges = list(T.edges)
                    # cut_u, cut_v = random.choice(T_edges)

                    # (NEW) DFS 트리 + "가장 균형 좋은" 간선 컷 선택
                    root = random.choice(list(target_district))
                    T = nx.dfs_tree(G_sub, root)          # ← DFS로 변경
                    T_edges = list(T.edges())
                    if not T_edges:
                        raise ValueError('ISSUE IN REPAIR: DFS tree has no edges')

                    # # 각 DFS 간선을 자를 때 생기는 두 컴포넌트 크기 균형을 평가
                    # # 점수: min(|A|, |B|) 최대 (가장 균형적인 분할)
                    # best_score = -1
                    # best_cut = None
                    # best_compA = None
                    # best_compB = None

                    # # DFS 트리는 방향성(digraph)이므로 descendants를 사용
                    # nodes_in_target = set(target_district)
                    # for cu, cv in T_edges:
                    #     # cu -> cv 방향 간선 가정: cu 쪽 서브트리를 A로
                    #     comp_A = set(nx.descendants(T, cu)) | {cu}
                    #     # 만약 cu->cv가 트리 방향과 반대이면, comp_A가 전체가 될 수 있음.
                    #     # 그런 경우를 피하려면 "parent-child" 관계를 확인해 cv가 A에 포함되도록 보정
                    #     if cv not in comp_A:
                    #         # cu가 parent가 아닐 수 있으니, 반대로 cv 기준으로 한 번 더 계산
                    #         comp_A = set(nx.descendants(T, cv)) | {cv}

                    #     comp_A &= nodes_in_target  # 안전: 대상 권역에 한정
                    #     comp_B = nodes_in_target - comp_A
                    #     if len(comp_A) == 0 or len(comp_B) == 0:
                    #         continue

                    #     score = min(len(comp_A), len(comp_B))
                    #     if score > best_score:
                    #         best_score = score
                    #         best_cut = (cu, cv)
                    #         best_compA = comp_A
                    #         best_compB = comp_B

                    # if best_cut is None:
                    #     # 균형 컷을 못 찾으면(희박) 임의 간선 fallback
                    #     cut_u, cut_v = random.choice(T_edges)
                    #     comp_A = set(nx.descendants(T, cut_u)) | {cut_u}
                    #     comp_A &= nodes_in_target
                    #     comp_B = nodes_in_target - comp_A
                    # else:
                    #     cut_u, cut_v = best_cut
                    #     comp_A, comp_B = best_compA, best_compB

                    # randomly cut one edge from the spanning tree
                    cut_u, cut_v = random.choice(T_edges)
                    # 2 subgraphs
                    comp_A = nx.descendants(T, cut_u)
                    comp_A.add(cut_u)
                    comp_B = set(target_district) - comp_A


                    # 선택한 컷에 따라 A-B 사이 intra-edges를 inter-edges로 변경 (1 -> 0)
                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 1:
                            if (u in comp_A and v in comp_B) or (u in comp_B and v in comp_A):
                                chromosome[idx] = 0

            offsprings[k] = chromosome
        # print(f'[repair] too many {self.toomany}, too few {self.toofew}')
        return offsprings

    def update_edge_merge(self, chromosome, edge_index):
        """
        Given an inter-edge flip at edge_index = (u,v), merge v's partition and u's partition. 

        Inputs:
            - chromosome: array of {1,0}
            - edge_index: index of flipped inter-edge
            - edges: list of (u,v)
        Returns:
            - new chromosome 

        Propagation:
            1) Identify u,v and their old components comp_u_old, comp_v_old using decode_districts
            2) Inter-edges between comp_u_old and comp_v_old -> intra-edge(1)
        """
        new = chromosome.copy()
        # 1) Remove original inter-edge flip
        new[edge_index] = 1
        u, v = self.target_edge[edge_index]
        # 2) Decode old partitions before mutation to identify comp_u_old and comp_v_old
        districts_old, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

        comp_u_old = next((c for c in districts_old if u in c), {u})
        # print(f'comp_u_old: {comp_u_old}')
        comp_v_old = next((c for c in districts_old if v in c), {v})
        # print(f'comp_v_old: {comp_v_old}')

        for idx, (a, b) in enumerate(self.target_edge):
            if (a in comp_u_old and b in comp_v_old) or (a in comp_v_old and b in comp_u_old):
                new[idx] = 1 

        return new
    
class TreeTwoPointCrossover(Crossover):
    """
    염색체(0-based): [ root(0..n-1), cut_0..cut_{K-2}(0..n_edges-1) ]
    - root(인덱스 0)는 항상 보존 (parent1 기준)
    - 구간 [1 .. K-1]에서 two-point 교차
    - 교차 후 중복/범위 수리
    """
    def __init__(self, n_edges, prob=0.9, **kwargs):
        super().__init__(n_parents=2, n_offsprings=2, **kwargs)
        self.n_edges = int(n_edges)      # 보통 n_edges = n-1
        self.prob = float(prob)

    def _do(self, problem, X, **kwargs):
        # X: (2, n_matings, n_var)
        _, n_matings, n_var = X.shape
        # print(f'n_var:{n_var}')
        off = np.full((2, n_matings, n_var), -1, dtype=int)

        for k in range(n_matings):
            p1 = X[0, k].astype(np.int8, copy=True)
            p2 = X[1, k].astype(np.int8, copy=True)

            # 기본: 각 부모를 그대로 복사
            c1 = p1.copy()
            c2 = p2.copy()

            # 교차 수행
            if (n_var > 2) and (np.random.random() < self.prob):
                i = np.random.randint(1, n_var)  # root 제외
                j = np.random.randint(1, n_var)
                l, r = sorted((i, j))
                c1[l:r+1] = p2[l:r+1]
                c2[l:r+1] = p1[l:r+1]

            # root 보존
            c1[0] = p1[0]
            c2[0] = p2[0]

            # 중복/범위 수리
            c1[1:] = self.repair_unique_cuts(c1[1:], self.n_edges)
            c2[1:] = self.repair_unique_cuts(c2[1:], self.n_edges)

            off[0, k] = c1
            off[1, k] = c2

        return off
    
    def repair_unique_cuts(self, cuts, n_edges):
        """
        cuts: 1D np.array[int], 각 값은 0..(n_edges-1) 이어야 하며, 서로 달라야 함.
        n_edges: 트리 엣지 수 (= n-1)
        규칙: 왼쪽 우선(left-first)로 가장 가까운 미사용 값을 탐색해 교체.
        """
        cuts = cuts.astype(int).copy()
        used = set()
        for i, v in enumerate(cuts):
            # 범위 밖이거나, 이미 사용된 값이면 교체 대상
            need_fix = (v in used) or (v < 0) or (v >= n_edges)
            if not need_fix:
                used.add(v)
                continue

            # 시작점을 [0, n_edges-1]로 클램핑한 뒤 좌/우로 확장
            start = v
            if start < 0: start = 0
            elif start >= n_edges: start = n_edges - 1

            found = None
            for d in range(0, n_edges):
                left = start - d
                if left >= 0 and left not in used:
                    found = left
                    break
                right = start + d
                if right < n_edges and right not in used:
                    found = right
                    break

            if found is None:
                # (이론상 발생 X) 모든 값이 사용 중일 때의 방어 코드
                remaining = [u for u in range(n_edges) if u not in used]
                found = remaining[0]

            cuts[i] = found
            used.add(found)

        return cuts

class TreePointMutation(Mutation):
    """
    - 확률 prob로 cut 영역(인덱스 1..K-1) 중 1개를 0..n_edges-1 임의값으로 치환
    - root(0)는 불변
    - 변이 후 중복/범위 수리
    """
    def __init__(self, n_edges, prob=0.05, **kwargs):
        super().__init__(**kwargs)
        self.n_edges = int(n_edges)
        self.prob = float(prob)

    def _do(self, problem, X, **kwargs):
        # X: (n_individuals, n_var)
        n_individuals, n_var = X.shape
        off = X.copy()

        for k in range(n_individuals):
            off[k, 0] = X[k, 0]  # root 보호

            if (n_var > 1) and (np.random.random() < self.prob):
                idx = np.random.randint(1, n_var)              # mutate 위치
                off[k, idx] = np.random.randint(0, self.n_edges)  # 0..n_edges-1
                off[k, 1:] = self.repair_unique_cuts(off[k, 1:], self.n_edges)
        return off

    def repair_unique_cuts(self, cuts, n_edges):
        """
        cuts: 1D np.array[int], 각 값은 0..(n_edges-1) 이어야 하며, 서로 달라야 함.
        n_edges: 트리 엣지 수 (= n-1)
        규칙: 왼쪽 우선(left-first)로 가장 가까운 미사용 값을 탐색해 교체.
        """
        cuts = cuts.astype(int).copy()
        used = set()
        for i, v in enumerate(cuts):
            # 범위 밖이거나, 이미 사용된 값이면 교체 대상
            need_fix = (v in used) or (v < 0) or (v >= n_edges)
            if not need_fix:
                used.add(v)
                continue

            # 시작점을 [0, n_edges-1]로 클램핑한 뒤 좌/우로 확장
            start = v
            if start < 0: start = 0
            elif start >= n_edges: start = n_edges - 1

            found = None
            for d in range(0, n_edges):
                left = start - d
                if left >= 0 and left not in used:
                    found = left
                    break
                right = start + d
                if right < n_edges and right not in used:
                    found = right
                    break

            if found is None:
                # (이론상 발생 X) 모든 값이 사용 중일 때의 방어 코드
                remaining = [u for u in range(n_edges) if u not in used]
                found = remaining[0]

            cuts[i] = found
            used.add(found)

        return cuts
    

# Node-based Operators - Omega(2015)
def count_components_in_induced_subgraph(nodes: List[int], adj_list: List[List[int]]) -> int:
    """
    adj_list(0..n-1)에서 nodes로 유도된 부분그래프의 연결 컴포넌트 수를 계산합니다.
    """
    if len(nodes) == 0:
        return 0
    if len(nodes) == 1:
        return 1

    node_set = set(nodes)
    seen: set = set()
    comps = 0

    for s in node_set:
        if s in seen:
            continue
        comps += 1
        stack = [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            for v in adj_list[u]:
                if v in node_set and v not in seen:
                    seen.add(v)
                    stack.append(v)

    return comps


def build_adj_list_from_matrix(adj: np.ndarray) -> List[List[int]]:
    """
    (n,n) adjacency matrix -> adjacency list
    """
    n = adj.shape[0]
    adj_list: List[List[int]] = []
    for i in range(n):
        adj_list.append(np.where(adj[i] == 1)[0].astype(int).tolist())
    return adj_list


def evaluate_partition_by_labels(
    labels_1based: np.ndarray,
    *,
    K: int,
    pop: np.ndarray,
    geoms: List[BaseGeometry],
    adj_list: Optional[List[List[int]]] = None,
    empty_penalty: float = 1e18
) -> Tuple[float, float, float, float]:
    """
    labels(길이 n, 값 1..K)을 기반으로
    - f1(인구 편차), f2(compactness), g1(contiguity 위반), g2(empty districts)
    를 계산합니다.

    Returns
    -------
    f1, f2, g1, g2
      - g1, g2는 모두 0이면 feasible을 의미하도록 구성.
    """
    n = labels_1based.shape[0]
    labels = labels_1based.astype(int)

    # district별 노드 목록
    districts: List[List[int]] = []
    empty_cnt = 0
    for k in range(1, K + 1):
        nodes = np.where(labels == k)[0].astype(int).tolist()
        if len(nodes) == 0:
            empty_cnt += 1
        districts.append(nodes)

    total_pop = float(pop.sum())
    ideal = total_pop / float(K)

    # f1: pop deviation
    pop_dev = 0.0
    for nodes in districts:
        dpop = float(pop[nodes].sum()) if nodes else 0.0
        pop_dev += abs(dpop - ideal)
    f1 = pop_dev

    # f2: compactness (sum)
    f2 = 0.0
    for nodes in districts:
        f2 += compute_compactness_uu(geoms, nodes, empty_penalty=empty_penalty)

    # g1: contiguity violation
    g1 = 0.0
    if adj_list is not None:
        for nodes in districts:
            if len(nodes) <= 1:
                continue
            c = count_components_in_induced_subgraph(nodes, adj_list)
            if c > 1:
                g1 += float(c - 1)

    # g2: empty districts count
    g2 = float(empty_cnt)

    return f1, f2, g1, g2


def evaluate_partition_by_components(
    comps: List[List[int]],
    *,
    K: int,
    pop: np.ndarray,
    geoms: List[BaseGeometry],
    empty_penalty: float = 1e18,
) -> Tuple[float, float, float]:
    """
    connected components 리스트(comps)를 직접 받아서 objective를 계산합니다.
    (edge/tree 디코딩 결과에 적합)

    Returns
    -------
    f1, f2, g2
      - g2 = |len(comps) - K|  (0이면 district 수가 정확)
    """
    curK = len(comps)
    g2 = float(abs(curK - K))

    if curK != K:
        # district 수가 틀리면 목적함수는 큰 패널티로
        return float(empty_penalty), float(empty_penalty), g2

    total_pop = float(pop.sum())
    ideal = total_pop / float(K)

    f1 = 0.0
    f2 = 0.0
    for nodes in comps:
        nodes = list(nodes)
        dpop = float(pop[nodes].sum()) if nodes else 0.0
        f1 += abs(dpop - ideal)
        f2 += compute_compactness_uu(geoms, nodes, empty_penalty=empty_penalty)

    return f1, f2, g2


# ============================================================
# 7) Problems (node / edge / tree)
# ============================================================

class NodeRedistrictingProblem(Problem):
    """
    Node representation:
      x[i] ∈ {1..K} (각 노드의 district 라벨)

    목적: f1(pop deviation), f2(compactness) 최소화
    제약: g1(contiguity), g2(empty districts) 모두 0이어야 feasible
    """

    def __init__(
        self,
        instance: RedistrictingInstance,
        K: int,
        *,
        algorithm: Optional[str] = None,
    ):
        self.instance = instance
        self.n = int(len(instance.pop))
        self.K = int(K)

        self.adj_list = build_adj_list_from_matrix(instance.adj)

        super().__init__(
            n_var=self.n,
            n_obj=2,
            n_ieq_constr=2,       # g1, g2
            xl=np.ones(self.n),
            xu=np.full(self.n, self.K),
            vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        # X shape: (batch, n)
        batch = X.shape[0]
        F = np.zeros((batch, 2), dtype=float)
        G = np.zeros((batch, 2), dtype=float)

        for i in range(batch):
            f1, f2, g1, g2 = evaluate_partition_by_labels(
                X[i],
                K=self.K,
                pop=self.instance.pop,
                geoms=self.instance.geoms,
                adj_list=self.adj_list,
            )
            F[i, 0] = f1
            F[i, 1] = f2
            G[i, 0] = g1
            G[i, 1] = g2

        out["F"] = F
        out["G"] = G


class EdgeRedistrictingProblem(Problem):
    """
    Edge representation:
      x[e] ∈ {0,1}  (0=inter-edge, 1=intra-edge)

    district = intra-edge(1)로 연결된 connected components.

    제약:
      g2 = |#components - K| (0이어야 feasible)
    contiguity는 component 정의상 자동 만족(=intra-edge가 adjacency 부분그래프이므로).
    """

    def __init__(
        self,
        instance: RedistrictingInstance,
        K: int,
        *,
        algorithm: Optional[str] = None,
    ):
        self.instance = instance
        self.n = int(len(instance.pop))
        self.K = int(K)
        self.V = list(range(self.n))
        self.E = normalize_edges(instance.edges)
        self.m = len(self.E)

        super().__init__(
            n_var=self.m,
            n_obj=2,
            n_ieq_constr=1,      # g2 only
            xl=np.zeros(self.m),
            xu=np.ones(self.m),
            vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        batch = X.shape[0]
        F = np.zeros((batch, 2), dtype=float)
        G = np.zeros((batch, 1), dtype=float)

        for i in range(batch):
            comps = decode_districts_from_edge_chromosome(self.V, self.E, X[i])
            f1, f2, g2 = evaluate_partition_by_components(
                [sorted(list(c)) for c in comps],
                K=self.K,
                pop=self.instance.pop,
                geoms=self.instance.geoms,
            )
            F[i, 0] = f1
            F[i, 1] = f2
            G[i, 0] = g2

        out["F"] = F
        out["G"] = G


class TreeRedistrictingProblem(Problem):
    """
    Tree representation:
      chromosome = [root, cut_0, ..., cut_{K-2}] (0-based)

    - root: 0..n-1
    - cut_j: 0..(n-2) (BFS tree edge index)
    디코딩:
      - root에서 BFS spanning tree를 만들고
      - cut edge를 제거해 K개 component 생성

    제약:
      g2 = |#components - K| (0이어야 feasible; 정상 디코딩이면 항상 0)
    """

    def __init__(
        self,
        instance: RedistrictingInstance,
        K: int,
        *,
        tree_strategy: Literal["bfs", "random"] = "bfs",
        algorithm: Optional[str] = None,
    ):
        self.instance = instance
        self.n = int(len(instance.pop))
        self.K = int(K)
        self.tree_strategy = tree_strategy

        self.G_nx = build_graph_from_adj(instance.adj)

        # 캐시: root -> tree_edges
        self._tree_edges_cache: Dict[int, List[Tuple[int, int]]] = {}

        super().__init__(
            n_var=self.K,
            n_obj=2,
            n_ieq_constr=1,  # g2 only
            xl=np.zeros(self.K),
            xu=np.full(self.K, self.n - 1),  # root/cut 공통 upper bound (repair로 보정)
            vtype=int,
        )

    def _get_tree_edges(self, root: int) -> List[Tuple[int, int]]:
        root = int(root)
        if root in self._tree_edges_cache:
            return self._tree_edges_cache[root]

        if self.tree_strategy == "bfs":
            edges = bfs_spanning_tree_edges(self.G_nx, root)
        else:
            _, edges = random_spanning_tree_edges(self.G_nx, seed=root)

        self._tree_edges_cache[root] = edges
        return edges

    def _decode(self, chrom: np.ndarray) -> List[List[int]]:
        root = int(chrom[0])
        root = max(0, min(root, self.n - 1))

        tree_edges = self._get_tree_edges(root)
        n_edges = len(tree_edges)  # = n-1
        cut_ids = [int(v) for v in chrom[1:]]

        # cut id 범위 보정
        cut_ids = [max(0, min(v, n_edges - 1)) for v in cut_ids]
        # 중복 제거 후 부족하면 채우기
        cut_ids = sorted(list(dict.fromkeys(cut_ids)))
        if len(cut_ids) < self.K - 1:
            # 남는 값 중에서 채우기
            for cand in range(n_edges):
                if cand not in cut_ids:
                    cut_ids.append(cand)
                if len(cut_ids) == self.K - 1:
                    break
            cut_ids = sorted(cut_ids[: self.K - 1])
        else:
            cut_ids = cut_ids[: self.K - 1]

        comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
        return comps

    def _evaluate(self, X, out, *args, **kwargs):
        batch = X.shape[0]
        F = np.zeros((batch, 2), dtype=float)
        G = np.zeros((batch, 1), dtype=float)

        for i in range(batch):
            comps = self._decode(X[i])
            f1, f2, g2 = evaluate_partition_by_components(
                comps,
                K=self.K,
                pop=self.instance.pop,
                geoms=self.instance.geoms,
            )
            F[i, 0] = f1
            F[i, 1] = f2
            G[i, 0] = g2

        out["F"] = F
        out["G"] = G


# ============================================================
# 8) MOEA/D_CDP (선택 구현: CDP 스타일의 간단 버전)
#    - 기존 MOEA_functions_v3.py에 있는 더 정교한 MOEAD_CDP
# ============================================================

from pymoo.core.selection import Selection
from pymoo.core.variable import Real, get
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.reference_direction import default_ref_dirs
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.to_bound import set_to_bounds_if_outside_by_problem


# MOEA/D-CDP
class NeighborhoodSelection(Selection):

    def __init__(self, prob=1.0) -> None:
        super().__init__()
        self.prob = Real(prob, bounds=(0.0, 1.0))

    def _do(self, problem, pop, n_select, n_parents, neighbors=None, random_state=None, **kwargs):
        assert n_select == len(neighbors)
        P = np.full((n_select, n_parents), -1)

        prob = get(self.prob, size=n_select)

        for k in range(n_select):
            if random_state.random() < prob[k]:
                P[k] = random_state.choice(neighbors[k], n_parents, replace=False)
            else:
                P[k] = random_state.permutation(len(pop))[:n_parents]

        return P

def default_decomp(problem):
    if problem.n_obj <= 2:
        from pymoo.decomposition.tchebicheff import Tchebicheff
        return Tchebicheff()
    else:
        from pymoo.decomposition.pbi import PBI
        return PBI()

class MOEAD_CDP(LoopwiseAlgorithm, GeneticAlgorithm):
    def __init__(self,
                 ref_dirs=None,
                 n_neighbors=20,
                 decomposition=None,
                 prob_neighbor_mating=0.9,
                 sampling=FloatRandomSampling(),
                 crossover=SBX(prob=1.0, eta=20),
                 mutation=PM(prob_var=None, eta=20),
                 output=MultiObjectiveOutput(),
                 **kwargs):

        self.ref_dirs = ref_dirs
        self.decomposition = decomposition
        self.n_neighbors = n_neighbors
        self.neighbors = None
        self.selection = NeighborhoodSelection(prob=prob_neighbor_mating)
        self.random_state = None # 명시

        super().__init__(pop_size=(len(ref_dirs) if ref_dirs is not None else None),
                         sampling=sampling,
                         crossover=crossover,
                         mutation=mutation,
                         eliminate_duplicates=None,   # 원본 MOEAD는 NoDuplicateElimination
                         output=output,
                         advance_after_initialization=False,
                         **kwargs)

        self.ideal = None  # 이상점
    
    def _cdp_better(self, off_cv, x_cv, off_val, x_val, eps=1e-12):
        '''
        feasible > infeasible / both infeasible: CV small / both feasbile : decomposition small
        '''
        off_feas = off_cv <= eps
        x_feas   = x_cv   <= eps

        if off_feas and not x_feas:
            return True
        if not off_feas and x_feas:
            return False
        if not off_feas and not x_feas:
            return off_cv < x_cv
        # both feasible
        return off_val < x_val

    
    # *** 원본 MOEAD의 assert 제거하고 동일 동작 ***
    def _setup(self, problem, **kwargs):
        # assert not problem.has_constraints(), ...  ← 이 줄 제거!

        if self.ref_dirs is None:
            self.ref_dirs = default_ref_dirs(problem.n_obj)

        # pop_size는 ref_dirs 길이로 확정
        self.pop_size = len(self.ref_dirs)

        # 이웃 계산 (자기 자신 포함)
        self.neighbors = np.argsort(cdist(self.ref_dirs, self.ref_dirs),
                                    axis=1, kind='quicksort')[:, :self.n_neighbors]

        if self.decomposition is None:
            self.decomposition = default_decomp(problem)

        # --- 여기 한 덩어리만 추가하면 끝! ---
        # 1) minimize(..., seed=123) → kwargs/속성에서 seed 가져오기
        seed = kwargs.get("seed", getattr(self, "seed", None))

        # 2) 버전에 따라 self.random / self.random_state 명칭이 달라져서,
        #    공통적으로 self.random_state를 보장하고, 가능하면 self.random에도 alias 연결
        if getattr(self, "random_state", None) is None:
            if hasattr(self, "random") and self.random is not None:
                # 일부 버전은 self.random이 이미 준비됨 → 그대로 alias
                self.random_state = self.random
            else:
                # 직접 생성 (seed가 None이면 비시드 RNG)
                self.random_state = np.random.RandomState(seed)

        # 원하면 self.random 별칭도 맞춰주기 (일부 연산자가 self.random을 볼 수 있음)
        if not hasattr(self, "random") or self.random is None:
            self.random = self.random_state

    # 초기화 이후 한 번 호출
    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills, **kwargs)
        self.ideal = np.min(self.pop.get("F"), axis=0)

    # 세대 루프
    def _next(self):
        pop = self.pop

        # 모든 개체를 무작위 순서로 순회
        for k in self.random_state.permutation(len(pop)):

            # 이웃 기반 부모 선택
            P = self.selection.do(self.problem, pop, 1, self.mating.crossover.n_parents,
                                  neighbors=[self.neighbors[k]], random_state=self.random_state)

            # 교차/돌연변이로 offspring 생성 (여럿이면 하나만 선택)
            off = self.random_state.choice(
                self.mating.do(self.problem, pop, 1, parents=P, n_max_iterations=1, random_state=self.random_state)
            )

            # 경계 밖이면 보정
            set_to_bounds_if_outside_by_problem(self.problem, off.X)

            # 평가 (yield 규약)
            off = yield off

            # 이상점 업데이트
            self.ideal = np.min(np.vstack([self.ideal, off.F]), axis=0)

            # 교체(대체) — 여기서 CDP 적용
            self._replace(k, off)

    # *** CDP 교체 규칙 ***
    def _replace(self, k, off):
        pop = self.pop

        # 이웃 집합
        N = self.neighbors[k]

        # 분해값 (각 이웃의 weight에 대해)
        FV = self.decomposition.do(pop[N].get("F"),
                                   weights=self.ref_dirs[N, :],
                                   ideal_point=self.ideal)
        off_FV = self.decomposition.do(off.F[None, :],
                                       weights=self.ref_dirs[N, :],
                                       ideal_point=self.ideal)

        # 제약 위반량(CV) 추출
        CV = pop[N].get("CV")
        if CV is None:
            CV = np.zeros((len(N), 1))
        CV = CV.ravel().astype(float)

        off_cv_scalar = float(off.CV) if off.CV is not None else 0.0
        off_cv_vec = np.full_like(CV, off_cv_scalar, dtype=float)

        # CDP: feasible-first → (both infeasible: CV 작은 쪽) → (both feasible: decomposition 작은 쪽)
        I = []
        eps = 1e-12
        for j, (x_cv, x_val, y_val) in enumerate(zip(CV, FV, off_FV)):
            if self._cdp_better(off_cv_vec[j], x_cv, y_val, x_val, eps=eps):
                I.append(j)

        if len(I) > 0:
            pop[N[np.array(I)]] = off




# ============================================================
# 9) Experiment runner (run_same_seed 스타일)
# ============================================================

def run_same_seed_redistrict(
    *,
    algo: Literal["NSGA2", "NSGA3", "SMS-EMOA", "MOEA/D"],
    operator: Literal["node-omega", "node-swarm", "edge", "tree"],
    instance: RedistrictingInstance,
    K: int,
    pop_size: int,
    n_offsprings: int,
    prob_c: float = 0.9,
    prob_m: float = 0.1,
    prob_n: float = 0.7,  # MOEA/D neighbor mating probability
    num_trials: int = 10,
    seed_init: Optional[List[int]] = None,
    balance_pop_init: bool = True,  # sampling 단계에서 pop 균형을 맞출지 여부

    term_type: Literal["basic", "n_gen"] = "n_gen",
    num_gen: int = 200,
    save_history: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    MOEA_functions_v3.py의 run_same_seed(...) 감각으로 redistricting 실험을 수행합니다.

    반환 형식은 다음 dict를 기본으로 합니다:
      {
        "param": {...},
        "res": [
           {"opt_X":..., "opt_F":..., "exec_time":..., "his_X":..., "his_F":...},
           ...
        ]
      }

    Notes
    -----
    - 본 함수는 "결과 저장"은 하지 않습니다. 필요하면 아래 save_dict_out()/load_dict_out()를 쓰세요.
    - operator별로 문제/샘플링/교차/변이를 세팅합니다.
    """
    n = int(len(instance.pop))
    edges = normalize_edges(instance.edges)

    if seed_init is not None and len(seed_init) != num_trials:
        raise ValueError("seed_init length must match num_trials")

    seeds = list(range(num_trials)) if seed_init is None else list(seed_init)

    # 파라미터 기록
    dict_param = dict(
        algo=algo,
        operator=operator,
        balance_pop_init=bool(balance_pop_init),

        pop_size=int(pop_size),
        off_size=int(n_offsprings),
        prob_c=float(prob_c),
        prob_m=float(prob_m),
        prob_n=(None if prob_n is None else float(prob_n)),
        term_type=term_type,
        num_gen=int(num_gen),
        num_trials=int(num_trials),
        K=int(K),
        n=int(n),
    )

    results: List[Dict[str, object]] = []

    # 실험 루프
    for t in range(num_trials):
        seed = int(seeds[t])
        np.random.seed(seed)
        random.seed(seed)

        # ---- operator별 problem + operators ----
        repair = None

        if operator == "node-omega":
            problem = NodeRedistrictingProblem(instance, K)
            sampling = NodeBasedSeeding(instance.adj, edges, K, pop=instance.pop, balance_pop=balance_pop_init, seed=seed, tree_strategy="bfs")
            crossover = OverlapCrossover(instance.adj, prob=prob_c)
            mutation = BoundaryMutation(instance.adj, prob=prob_m)
            repair = RegionRepair(instance.adj, K)

        elif operator == "node-swarm":
            problem = NodeRedistrictingProblem(instance, K)
            G = nx.Graph(edges)
            sampling = NodeBasedSeeding(instance.adj, edges, K, pop=instance.pop, balance_pop=balance_pop_init, seed=seed, tree_strategy="bfs")
            crossover = ContiguityPreservingCrossover(G, prob=prob_c)
            mutation = ContiguityPreservingMutation(G, prob=prob_m)
            # node-swarm은 연산자 자체가 contiguity를 유지하도록 설계되어
            # 일반적으로 repair가 필요 없지만, 상황에 따라 추가할 수 있습니다.
            repair = None

        elif operator == "edge":
            problem = EdgeRedistrictingProblem(instance, K)
            sampling = EdgeBasedSeeding(instance.adj, edges, K, pop=instance.pop, balance_pop=balance_pop_init, seed=seed, tree_strategy="bfs")
            crossover = EdgeOverlapCrossover(list(range(n)), edges, K, prob=prob_c)
            mutation = EdgeBoundaryMutation(list(range(n)), edges, prob=prob_m)
            repair = EdgeDistrictNumRepair(list(range(n)), edges, K)

        elif operator == "tree":
            problem = TreeRedistrictingProblem(instance, K, tree_strategy="bfs")
            sampling = TreeBasedSeeding(instance.adj, edges, K, pop=instance.pop, balance_pop=balance_pop_init, seed=seed, tree_strategy="bfs")
            crossover = TreeTwoPointCrossover(n_edges=n - 1, prob=prob_c)
            mutation = TreePointMutation(n_edges=n - 1, prob=prob_m)
            repair = None

        else:
            raise ValueError("operator must be one of node-omega/node-swarm/edge/tree")

        # ---- algorithm 세팅 ----
        if algo == "NSGA2":
            algorithm = NSGA2(
                pop_size=pop_size,
                n_offsprings=n_offsprings,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                repair=repair,
                eliminate_duplicates=True,
            )
        elif algo == "SMS-EMOA":
            algorithm = SMSEMOA(
                pop_size=pop_size,
                n_offsprings=n_offsprings,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                repair=repair,
                eliminate_duplicates=True,
            )
        elif algo == "NSGA3":
            ref_dirs = get_reference_directions("uniform", 2, n_partitions=max(pop_size - 1, 1))
            algorithm = NSGA3(
                ref_dirs=ref_dirs,
                pop_size=pop_size,
                n_offsprings=n_offsprings,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                repair=repair,
                eliminate_duplicates=True,
            )
        elif algo == "MOEA/D":
            # 간단히 pymoo 내장 MOEAD를 쓰는 방법도 있지만,
            # 여기선 기존 파일의 MOEAD_CDP처럼 커스터마이징이 많을 수 있어
            # 최소 구현만 남겨두고 NSGA계열 사용을 권장합니다.
            ref_dirs = get_reference_directions("uniform", 2, n_partitions=max(pop_size - 1, 1))
            n_neighbors = int(pop_size/5) if int(pop_size/5)<2 else 2
            algorithm = MOEAD_CDP(
                ref_dirs=ref_dirs,
                n_neighbors=n_neighbors,
                decomposition=Tchebicheff(),
                prob_neighbor_mating=prob_n,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                repair=repair,
            )
        else:
            raise ValueError("algo must be NSGA2/NSGA3/SMS-EMOA/MOEA/D")

        # ---- termination ----
        if term_type in ("n_gen", "basic"):
            termination = get_termination("n_gen", num_gen)
        else:
            termination = get_termination("n_gen", num_gen)

        # ---- run ----
        res = minimize(
            problem,
            algorithm,
            termination,
            save_history=save_history,
            verbose=verbose,
        )

        trial_out: Dict[str, object] = dict(
            exec_time=getattr(res, "exec_time", None),
            opt_X=getattr(res, "X", None),
            opt_F=getattr(res, "F", None),
            his_X=None,
            his_F=None,
        )

        if save_history and getattr(res, "history", None) is not None:
            his_X_list, his_F_list = [], []
            for h in res.history:
                pop = getattr(h, "pop", None)
                if pop is None and isinstance(h, dict):
                    pop = h.get("pop", None)
                if pop is None:
                    continue
                Xg = pop.get("X")
                Fg = pop.get("F")
                his_X_list.append(Xg)
                his_F_list.append(Fg)

            # 세대별 pop size가 달라질 수 있으니 NaN padding
            G = len(his_X_list)
            P = max(x.shape[0] for x in his_X_list) if G else 0
            D = his_X_list[0].shape[1] if G else 0

            his_X = np.full((G, P, D), np.nan, dtype=float)
            his_F = np.full((G, P, 2), np.nan, dtype=float)

            for g, (Xg, Fg) in enumerate(zip(his_X_list, his_F_list)):
                Pg = Xg.shape[0]
                his_X[g, :Pg, :] = Xg
                his_F[g, :Pg, :] = Fg

            trial_out["his_X"] = his_X
            trial_out["his_F"] = his_F

        results.append(trial_out)

    return {"param": dict_param, "res": results}


# ============================================================
# 10) Save/Load helpers (기존 파일 스타일)
# ============================================================

def save_dict_out(base_path: str, dict_out: dict) -> None:
    """
    dict_out = {'param': {...}, 'res': [ {...}, {...}, ... ]}
    를
      base_path + '_param.json'
      base_path + '_res.npz'
      base_path + '_res_meta.json'
    로 나누어 저장.
    """
    base_path = str(base_path)
    param = dict_out.get("param", {})
    res_list = dict_out.get("res", [])

    with open(base_path + "_param.json", "w", encoding="utf-8") as f:
        json.dump(param, f, ensure_ascii=False, indent=2)

    array_dict = {}
    meta_list = []

    for i, r in enumerate(res_list):
        meta = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                array_dict[f"{k}_{i}"] = v
            else:
                meta[k] = v
        meta_list.append(meta)

    if array_dict:
        np.savez(base_path + "_res.npz", **array_dict)

    with open(base_path + "_res_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_list, f, ensure_ascii=False, indent=2)


def load_dict_out(base_path: str) -> dict:
    """
    save_dict_out로 저장한 결과를 다시
    {'param': {...}, 'res': [ {...}, ... ]} 형태로 복원.
    """
    base_path = str(base_path)

    with open(base_path + "_param.json", "r", encoding="utf-8") as f:
        param = json.load(f)

    with open(base_path + "_res_meta.json", "r", encoding="utf-8") as f:
        meta_list = json.load(f)

    npz_path = base_path + "_res.npz"
    if os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        array_keys = list(npz.files)
    else:
        npz = None
        array_keys = []

    res_list = []
    n_res = len(meta_list)

    for i in range(n_res):
        r = dict(meta_list[i])
        suffix = f"_{i}"
        for name in array_keys:
            if name.endswith(suffix):
                key = name[:-len(suffix)]
                r[key] = npz[name]
        res_list.append(r)

    return {"param": param, "res": res_list}


# ============================================================
# 11) Example (주석 해제 후 사용)
# ============================================================

if __name__ == "__main__":
    # 예시 사용법 (데이터 경로는 사용자 환경에 맞게 수정)
    #
    # instance = load_nhgis_state_instance(
    #     shp_path="_data/NHGIS/US_tracts.shp",
    #     pop_csv_path="_data/NHGIS/tract_pop.csv",
    #     state_fips="31",  # Nebraska
    #     pop_col="FL5001",
    #     area_col="AREALAND",
    #     adjacency_cache_path="_cache/NE_adj.npz",
    # )
    #
    # out = run_same_seed_redistrict(
    #     algo="NSGA2",
    #     operator="node-swarm",
    #     instance=instance,
    #     K=3,
    #     pop_size=100,
    #     n_offsprings=100,
    #     num_gen=200,
    #     num_trials=3,
    #     seed_init=[0, 1, 2],
    #     save_history=True,
    #     verbose=True,
    # )
    #
    # save_dict_out("_results/redistrict_NE_K3", out)
    #
    pass
