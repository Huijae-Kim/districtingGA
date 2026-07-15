# Examples

The notebook in this folder is meant to keep visualization and quick experimentation outside the operator and configuration code itself.

Main notebook:

- `redistricting_USA.ipynb`

The notebook supports two experiment modes in one place:

1. Run only `edge_overlap`
2. Run all built-in configurations and compare their Pareto fronts

The example uses one data workflow only:

1. Set `CENSUS_API_KEY` (`https://api.census.gov/data/2020/dec/pl/examples.html`)
2. Run the notebook
3. Let the notebook automatically download the official Nebraska 2020 tract example into `districtingGA_data/nebraska_2020/`

Exact sources used by the notebook:

- TIGER/Line landing page: `https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html`
- Direct Nebraska tract ZIP: `https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_31_tract.zip`
- 2020 PL API examples: `https://api.census.gov/data/2020/dec/pl/examples.html`
- Population query pattern: `https://api.census.gov/data/2020/dec/pl?get=NAME,P1_001N&for=tract:*&in=state:31&in=county:*&key=YOUR_KEY`

Recommended environment:

- Use Python 3.10+
- Install with `pip install -e .` or `pip install -r requirements.txt`
- If you want to run the notebook itself, also install `jupyterlab` or `notebook`

Notes:

- On the first run, the helper downloads the tract shapefile and creates `ne_2020_tract_population.csv`
- Later runs reuse the downloaded files automatically
- The Census PL API call requires `CENSUS_API_KEY`
- The older workspace files were NHGIS-based, but NHGIS codebooks in this workspace explicitly state that redistribution requires permission
