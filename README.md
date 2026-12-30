# ALTIBIKE: terrain and hourly wind of a city from bike-sharing dock logs

Code for the paper "A Windy City Is a Tilted City Until Time Separates Wind From Terrain in Bike-Sharing Dock Logs".
The method reads a dock log (start dock, end dock, start time, end time) and the dock positions. It returns the relative dock heights and one wind vector per hour. Surveyed heights and station winds are used only for the evaluation, for the height scale and the wind gain that other cities provide, and for training the learned comparison methods.

## Environment

Linux with bash and curl, Python 3.13:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is not needed. If the default build of PyTorch is too large, install the CPU build of the same version first (`pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`). The experiments of the paper were run with two CPU cores and 16 GB of memory. The raw files, the station records, and the converted logs take about 5 GB. All paths are relative to this folder, and all scripts find it by themselves.

Fonts (only for the look of the figures): the figures use Inter (SIL Open Font License, https://github.com/rsms/inter), converted to TrueType outlines. The font files are not part of this package. Place `Inter-*.otf` in a folder and run

```bash
mkdir -p figures/fonts && python figures/make_fonts.py FOLDER_WITH_OTF figures/fonts
```

Without them, matplotlib falls back to its default font, and the layout of the labels changes.

## Input data

`bash run_all.sh data` downloads the public files into `cache/` and converts them. The data have the licenses and terms of their providers and are not part of this package.

| Data | Source | Fetched by |
|---|---|---|
| Dock logs of San Francisco, East Bay, San Jose, Boston, Washington, Jersey City, New York, Chicago, Minneapolis, Portland, Columbus | public buckets of the operators (Bay Wheels, Bluebikes, Capital Bikeshare, Citi Bike, Divvy, Nice Ride, Biketown, CoGo) | `code/download.sh` |
| Dock log of London; dock positions | Transport for London open data; file in the repository `fraspass/gb-mep` | `code/download.sh` |
| Dock log of Montreal | BIXI open data, copy `AntoineGiraud/bixi_opendata` on Hugging Face | `code/download.sh` |
| Dock log of Mexico City | ECOBICI open data, copy `dar4datascience/MX.Ecobici.DB` on Hugging Face | `code/download_extra.py` |
| Dock positions of Mexico City | open data of Mexico City, copy in the repository `paupradel/ecobici_viz` | `code/download.sh` |
| Dock log of Buenos Aires | Buenos Aires open data, copy `juan-gallardo/trips_2021_to_2024_ecobici` on Hugging Face | `code/download.sh` |
| Logs with the type of the bike (2023, Boston 2024) | same operators | `code/download_extra.py` |
| Terrain tiles, one arc second | Terrain Tiles, Registry of Open Data on AWS | `code/data.py` |
| Hourly station winds | NOAA Integrated Surface Database, public bucket | `code/download_extra.py` (station list), `code/weather.py` |
| Weather analysis | NOAA High-Resolution Rapid Refresh, public bucket | `exp/hrrr.py` |
| Outlines of the station maps | Natural Earth, 1:50 million | `code/download_extra.py` |

If a trip file could not be fetched, `download.sh` names it and stops the step. A second start continues with the missing files. If an address no longer exists, place the file by hand under the name that `download.sh` or `download_extra.py` gives it. Two of these files need the following columns:

- `cache/bue.parquet` (January 2022 to October 2024; original at https://data.buenosaires.gob.ar/dataset/bicicletas-publicas): `fecha_origen_recorrido` (start time), `diferencia_segundos` (duration in seconds), `id_estacion_origen`, `id_estacion_destino`, `lat_estacion_origen`, `long_estacion_origen`, `lat_estacion_destino`, `long_estacion_destino`
- `cache/raw/mex_station.csv` (separated by semicolons): `ID`, `location/lat`, `location/lon`

### Converted input

All experiments read two files for each region, which `data.py` and `weather.py` write. A log of another city can be used in the same format.

| File | Array | Content |
|---|---|---|
| `cache/city_<key>.npz` | `a`, `b` | index of the start and the end dock of each trip |
| | `t`, `dur` | local start time in seconds since 1970, duration in seconds |
| | `mem` | 1 member, 0 casual rider, -1 unknown |
| | `lat`, `lon`, `x`, `y`, `ids` | position of each dock in degrees and in meters to the east and north, name of the dock |
| | `h` | surveyed height of each dock in meters, for the evaluation and for training on other regions |
| `cache/wind_<key>.npz` | `hour` | local hour since 1970 |
| | `u`, `v` | wind in m/s in the direction in which the air moves, to the east and to the north, one row for each station |
| | `name`, `lat`, `lon`, `d`, `cov` | name, position, distance from the docks in km, and covered share of the daytime hours of each station |

The trips are kept if they last 1 to 120 minutes and join two docks more than 300 m apart. The rules for the docks and stations are in `region` and `network` of `code/data.py` and in `code/weather.py`.

## Run

```bash
bash run_all.sh                    # everything, in the order below
bash run_all.sh tables figures     # single steps
```

| Step | Scripts | Output |
|---|---|---|
| `data` | `download.sh`, `download_extra.py`, `data.py`, `weather.py` | `cache/city_<key>.npz`, `cache/wind_<key>.npz` |
| `main` | `run_main.py` for each region: ALTIBIKE, methods without training, method without single parts | `results_main/` |
| `extra` | `run_extra.py` (fewer trips and docks, coarser clock), `reliability.py` (two halves of a log) | `results_extra/`, `results_rel/` |
| `ebike` | `ebike.py`, `ebike_gain.py`, `ebike_wind.py` (classic and electric bikes) | `results_ebike/` |
| `baselines` | `baselines_learned.py`, `localize.py`, `bootstrap.py`, `placebo.py`, `analyze.py` | `out/`, with `out/summary.json` as the input of the later steps |
| `followup` | all scripts in `exp/` | `out/` |
| `tables` | `tables/make_tables.py` | `tables_out/table_<number>.tex`, the rows of the tables |
| `figures` | `figures/fig_*.py` | `figures_out/fig1_method.pdf` to `fig8_limits.pdf` |

Results that already exist are kept in the steps `data`, `main`, and `extra`. `baselines_learned.py` and `learned15.py` append to their files, so delete `out/learned_*.jsonl` and `out/learned15.jsonl` before a new run. One region can be computed alone:

```bash
cd code && mkdir -p ../results_main && python run_main.py ../cache ../results_main bos
```

The keys of the regions are listed in the next section.

## Regions, split, and aggregation

The split is defined in `code/data.py` (`DESIGN`, `HELD`), and `code/analyze.py` applies the following rules.

| Key | Development region | Key | Test region | Key | Test region |
|---|---|---|---|---|---|
| `sf` | San Francisco | `chi` | Chicago | `lon` | London |
| `eb` | East Bay | `msp` | Minneapolis | `mtl` | Montreal |
| `bos` | Boston | `pdx` | Portland | `mex` | Mexico City |
| `dc` | Washington | `cmh` | Columbus | `bue` | Buenos Aires |
| `jc` | Jersey City | `sj` | San Jose | | |
| `nyc` | New York | | | | |

- Choices: the constants of ALTIBIKE and, for each comparison method, the smoothing width and the rule for the height scale come from the development regions alone.
- Height scale, transferred wind gain, and width of the intervals: a test region receives the values of the six development regions, and a development region those of the other five.
- Learned comparison methods: for the test regions, they are trained on the six development regions with the seeds 0, 1, and 2, and the scores of the three seeds are averaged. For a development region, they are trained on the other five with seed 0. `exp/learned15.py` trains on the other fourteen regions with seed 0.
- ALTIBIKE: the wind correlations of the complete method in the comparison with other methods and with single parts removed are the mean of the scores with the seeds 0, 1, and 2 of the noise network. All other results use seed 0.
- Hours: the scores use the local hours from 8 a.m. to 8 p.m. (`code/refwind.py`). A daily value needs at least six of these hours.
- Reference: hourly mean vector of up to four stations within 35 km that cover at least 80% of the daytime hours. The score removes the mean of both winds.
- Aggregation: each score is computed for one region, and values for several regions are the unweighted means of the regions.
- Intervals of the wind correlation: 4,000 resamples of whole weeks. The comparison with all methods uses the Wilcoxon signed-rank test over the fifteen regions with the Holm correction.

## Where to find what

| Part of the paper | Code |
|---|---|
| Whole method, both passes | `code/altibike.py` |
| Evidence from opposite rides, terrain (Section IV-A, B) | `code/terrain.py` |
| Expected time, commuter pattern, noise network, hourly wind (Section IV-C to E) | `code/wind.py` |
| Dock logs, dock rules, dock heights (Sections V-A, S-II) | `code/data.py` |
| Station winds and scores (Section V-B, C) | `code/weather.py`, `code/refwind.py` |
| Comparison methods (Section S-IV) | `code/baselines_free.py`, `code/baselines_learned.py` |
| Height scale, wind gain, choices in the development regions, means and tests, coverage | `code/analyze.py` |
| Opposite winds (Table S-XXX, Fig. 2) | `exp/matched.py`, `exp/crossfit.py`, `exp/deshrunk.py` |
| Signal law (Table S-XXV) | `exp/response.py`, `exp/law.py` |
| Value beside other sources (Tables V, S-XIV to S-XVI) | `exp/regional.py`, `exp/hrrr.py`, `exp/hrrr_value.py` |
| Live operation (Table S-XIII) | `exp/live.py` |
| Values quoted in the text only | `exp/text_numbers.py` |

Some names in the code are shorter than in the paper: `design` and `held` are the development and the test regions, `tides` is the commuter pattern, and the `trust network` is the network that gives the noise scale of a trip.
