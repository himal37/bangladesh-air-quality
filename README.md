# Air pollution in Bangladesh from satellite and ground data

This project estimates air pollution in the 64 districts of Bangladesh, its trend since 1998, and how far ahead polluted days in Dhaka can be forecast. It uses 27 years of satellite PM2.5, 8 years of satellite NO2, and readings from 19 ground stations in 13 cities.

Personal practice project applying methods from MS coursework at East West University: Time Series, Regression Analysis and Machine Learning.

## Main findings

1. All 64 districts are above the national PM2.5 limit of 35 µg/m³ a year, even after allowing for satellite errors. The average resident breathes about 67 µg/m³, and even the cleanest district has almost 8 times the WHO guideline of 5.
2. The satellite follows the ground stations well through the year (correlation 0.84) but hardly agrees with them on which city is more polluted (0.09 across 12 cities). In Rangpur and Mymensingh it reads about 40% too low.
3. A ranking of districts is therefore not reliable. With these errors, Dhaka could be anywhere from 1st to 54th.
4. PM2.5 rose until about 2011 and has stayed high since. It went from 46 µg/m³ in 1998 to 2002 to 67 in 2020 to 2024.
5. Outdoor air is more polluted in better-off districts, but solid fuel is used more in poorer ones. Where mud floors are most common, 93% of homes cook with solid fuel, against 30% where they are least common.
6. Current air quality and weather improve the forecast for the next day but not for a week ahead. Seven days ahead, the usual value for the date is as good as any model.
7. Measured NO2 around Dhaka is about a third lower in 2025 than in 2022, but part of the drop may come from a change in the satellite processing.

![PM2.5 by season](figures/pm25_seasons.png)
![Satellite and ground stations](figures/satellite_check.png)
![Range for each district](figures/district_ranges.png)
![PM2.5 since 1998](figures/pm25_trend.png)
![Exposure by poverty group](figures/exposure.png)
![Forecasts](figures/forecast.png)
![NO2](figures/no2.png)

## Results

**Correcting the satellite with ground stations: typical error in µg/m³ (R²)**

| Model | Random months hidden | Whole cities hidden |
|---|---|---|
| Satellite as it is | 32.7 (0.66) | 32.7 (0.66) |
| Regression | 28.1 (0.75) | 29.8 (0.72) |
| Random forest with location | 23.2 (0.83) | 27.2 (0.77) |

The test with random months overstates how well the models work. The test with whole cities is closer to what can be expected in a place with no station.

**Average forecast error for Dhaka, µg/m³, over 72 months from 2019**

| Model | 1 day ahead | 3 days | 7 days |
|---|---|---|---|
| Same as today | 22.1 | 31.2 | 35.9 |
| Usual for the date | 26.4 | 26.2 | 26.2 |
| Regression on recent days | 20.1 | 25.3 | 26.3 |
| Regression with today's weather | 19.7 | 25.3 | 26.4 |
| Random forest | 19.7 | 25.8 | 26.7 |
| If the weather were known in advance | 17.1 | 20.3 | 21.2 |

The last row uses the actual weather of the forecast day, which is not available in advance. It shows the most that a perfect weather forecast could add.

- One day ahead, the regression with weather catches 84% of the 612 very unhealthy days (125.5 µg/m³ or more), and 11% of its warnings are wrong.
- The 90% ranges hold the true value on 90% of days, but on 96% in winter and 86% in the monsoon.
- The regression also beats "same as today" one day ahead at every other station with enough data.

**Average NO2, 10¹⁵ molecules/cm²**

| Place | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| Dhaka, Gazipur and Narayanganj | 10.0 | 10.1 | 12.0 | 12.0 | 10.2 | 8.1 | 7.8 |
| Chattogram | 3.1 | 2.9 | 4.2 | 4.3 | 3.4 | 2.8 | 2.7 |
| Bandarban, a hill district | 1.1 | 1.1 | 1.3 | 1.2 | 1.3 | 1.1 | 1.1 |

All districts, with their ranges, are in [districts.csv](results/districts.csv).

## Data

| What | Source | Licence |
|---|---|---|
| PM2.5, monthly, about 1 km, 1998 to 2024 | [V6.GL.03](https://sites.wustl.edu/acag/datasets/surface-pm2-5/), Washington University in St. Louis | CC BY 4.0 |
| NO2, daily passes, about 4 km, 2019 to 2026 | [Sentinel-5P](https://registry.opendata.aws/sentinel5p/), contains modified Copernicus Sentinel data | Copernicus open data |
| Ground stations, hourly | Department of Environment (CAMS-BD), through [Mendeley Data](https://data.mendeley.com/datasets/hwmzyh5w4w/1) | CC BY 4.0 |
| Dhaka US Embassy monitor, hourly | [OpenAQ](https://openaq.org) and [Kaggle](https://www.kaggle.com/datasets/shawkatsujon/dhaka-bangladesh-hourly-air-quality-20162022) | CC0 (Kaggle) |
| Weather at Dhaka airport, daily | [NOAA Global Surface Summary of the Day](https://registry.opendata.aws/noaa-gsod/) | Public domain |
| 2022 census | Bangladesh Bureau of Statistics, through [HDX](https://data.humdata.org/dataset/populationa-and-housing-census-dataset) | CC0 |
| Where people live, 400 m | [Kontur Population](https://data.humdata.org/dataset/kontur-population-bangladesh) | CC BY 4.0 |
| District boundaries | [HDX](https://data.humdata.org/dataset/cod-ab-bgd) | CC BY-IGO |

The satellite results come from public cloud copies, which need no account. Google Earth Engine has the same NO2 data and an older version of the PM2.5 data. [Notebook 0](notebooks/00_earth_engine.ipynb) shows how to get them there.

## Methods

| Step | Method |
|---|---|
| Station cleaning | Fixed swapped days and months, removed stuck and impossible readings, kept days with at least 18 good hours |
| District PM2.5 | Average weighted by where people live |
| NO2 | Cloud-free pixels only (quality 0.75 or more). Reprocessed archive until July 2022, standard archive after |
| Satellite check | 1,126 station months, with and without the season and the place |
| Correction | Regression and random forest, tested with whole cities hidden |
| District ranges | Errors in 12 cities applied to every district, with simulated ranks |
| PM2.5 trend | Theil-Sen slope with a block bootstrap |
| Exposure | Districts in five groups with about equal population, by share of homes with a mud floor |
| Forecasts | Models refitted every month on all earlier days, then tested on that month. Ranges from conformal prediction |

## Limits

- Few cities have stations. Ranges and the city comparison rest on 12 cities, and most stations are in city centres. Some station locations are approximate.
- The station files had errors. Five stations had no dates, so the dates were copied from stations with matching readings. The cleaned data was checked against the US Embassy monitor: six stations in and near Dhaka have daily correlations from 0.86 to 0.96.
- The satellite product was adjusted with ground monitors, which may include some of these. The match may look better than it is elsewhere.
- NO2 processing changed several times after 2022. With the same method, January to October 2023 was 8% below 2022 and November was 35% below. Most of the later drop came after [version 2.6](https://www.temis.nl/airpollution/no2col/tropomi_no2_data_versions.php) in November 2023, which its producers say to use with care. The stations' own NO2 readings drift too much to settle it.
- Exposure is by district, not by home. It does not show who breathes the worst air inside a city.
- The 2022 population is used for every year.
- Weather comes from one airport. The US Embassy monitor stopped sharing data in [March 2025](https://energyandcleanair.org/us-embassy-aq-data-halt/).

## Notebooks

| Notebook | Topic |
|---|---|
| [0. Earth Engine](notebooks/00_earth_engine.ipynb) | Getting the data from Google Earth Engine |
| [1. Satellite and ground](notebooks/01_satellite_and_ground.ipynb) | Comparing satellite and ground stations |
| [2. Trends](notebooks/02_trends.ipynb) | Trends in PM2.5 and NO2 |
| [3. Forecasting](notebooks/03_forecasting.ipynb) | Forecasting PM2.5 in Dhaka |
| [4. Exposure](notebooks/04_exposure.ipynb) | Exposure by district |

The statistical methods follow *An Introduction to Statistical Learning with Python* (James and others, 2023).

## Run it

The small tables are included, so the analysis runs without the raw data.

```bash
pip install -r requirements.txt
python src/analysis.py
python src/forecast.py
python src/figures.py
```

Chart colours are set in [themes.py](src/themes.py): `violet`, `teal`, `blue` and `dark`. Change `DEFAULT` to switch every chart, or run `python src/figures.py all` to draw them all. The other three are in [figures/themes](figures/themes).

To rebuild the tables, run the four `src/download_*.py` files and put the other files in `data/raw`. The file names are in `src/stations.py` and `src/prepare.py`. Then run `src/stations.py` and `src/prepare.py`.
