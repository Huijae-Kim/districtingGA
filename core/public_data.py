from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Dict

import geopandas as gpd
import pandas as pd
import requests


TIGER_URL_TEMPLATE = "https://www2.census.gov/geo/tiger/TIGER{year}/TRACT/tl_{year}_{state_fips}_tract.zip"
PL2020_API_URL = "https://api.census.gov/data/2020/dec/pl"


def _find_existing_tract_shapefile(out_dir: Path, *, state_fips: str, year: int) -> Path | None:
    expected = out_dir / f"tl_{year}_{state_fips}_tract.shp"
    if expected.exists():
        return expected

    shp_matches = sorted(out_dir.glob("*.shp"))
    if shp_matches:
        return shp_matches[0]

    return None


def _csv_has_expected_columns(csv_path: Path, expected: set[str]) -> bool:
    if not csv_path.exists():
        return False

    try:
        columns = set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception:
        return False

    return expected.issubset(columns)


def download_tiger_tracts(*, state_fips: str, out_dir: Path, year: int = 2020, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = _find_existing_tract_shapefile(out_dir, state_fips=state_fips, year=year)
    if existing is not None and not force:
        return existing

    url = TIGER_URL_TEMPLATE.format(year=year, state_fips=state_fips)
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(out_dir)

    shp_path = _find_existing_tract_shapefile(out_dir, state_fips=state_fips, year=year)
    if shp_path is None:
        raise FileNotFoundError(f"No shapefile found after extracting {url}")
    return shp_path


def download_2020_pl_population(*, state_fips: str, api_key: str | None = None) -> pd.DataFrame:
    params = [
        ("get", "NAME,P1_001N"),
        ("for", "tract:*"),
        ("in", f"state:{state_fips}"),
        ("in", "county:*"),
    ]
    key = api_key or os.environ.get("CENSUS_API_KEY")
    if key:
        params.append(("key", key))

    response = requests.get(PL2020_API_URL, params=params, timeout=120)
    response.raise_for_status()
    try:
        rows = response.json()
    except requests.exceptions.JSONDecodeError as exc:
        preview = response.text[:300].strip()
        raise RuntimeError(
            "Could not decode the Census PL API response. "
            "The 2020 Decennial PL API now requires an API key. "
            "Set CENSUS_API_KEY or pass api_key=... . "
            f"Response preview: {preview}"
        ) from exc

    frame = pd.DataFrame(rows[1:], columns=rows[0])
    frame["GEOID"] = frame["state"] + frame["county"] + frame["tract"]
    frame["population"] = pd.to_numeric(frame["P1_001N"], errors="coerce")
    return frame[["GEOID", "population"]]


def build_public_example_csv(*, shp_path: Path, population_df: pd.DataFrame, out_csv_path: Path) -> Path:
    gdf = gpd.read_file(shp_path)
    required = ["GEOID", "STATEFP", "ALAND"]
    missing = [col for col in required if col not in gdf.columns]
    if missing:
        raise KeyError(f"Missing required shapefile columns: {missing}")

    base = gdf[required].copy().rename(columns={"ALAND": "AREALAND"})
    merged = base.merge(population_df, on="GEOID", how="left")
    merged["STATEFP"] = merged["STATEFP"].astype(str)
    merged["population"] = pd.to_numeric(merged["population"], errors="coerce")

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv_path, index=False)
    return out_csv_path


def download_public_example_data(
    *,
    state_fips: str,
    state_abbr: str,
    root_dir: Path,
    year: int = 2020,
    api_key: str | None = None,
    force: bool = False,
) -> Dict[str, Path]:
    root_dir.mkdir(parents=True, exist_ok=True)
    shapefile_dir = root_dir / f"tiger_{year}_{state_abbr.lower()}_tracts"
    cache_dir = root_dir / "cache"
    csv_path = root_dir / f"{state_abbr.lower()}_{year}_tract_population.csv"
    expected_csv_columns = {"GEOID", "STATEFP", "AREALAND", "population"}

    shp_path = download_tiger_tracts(state_fips=state_fips, out_dir=shapefile_dir, year=year, force=force)
    if force or not _csv_has_expected_columns(csv_path, expected_csv_columns):
        population_df = download_2020_pl_population(state_fips=state_fips, api_key=api_key)
        build_public_example_csv(
            shp_path=shp_path,
            population_df=population_df,
            out_csv_path=csv_path,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    return {
        "root_dir": root_dir,
        "shp_path": shp_path,
        "csv_path": csv_path,
        "cache_dir": cache_dir,
    }


def download_nebraska_example_data(*, root_dir: Path, year: int = 2020, api_key: str | None = None, force: bool = False) -> Dict[str, Path]:
    return download_public_example_data(
        state_fips="31",
        state_abbr="NE",
        root_dir=root_dir,
        year=year,
        api_key=api_key,
        force=force,
    )
