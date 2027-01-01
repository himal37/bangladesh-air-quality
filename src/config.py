"""Paths and choices shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA = ROOT / "data" / "raw", ROOT / "data"
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
RAW.mkdir(parents=True, exist_ok=True)

BOX = (87.9, 20.5, 92.8, 26.8)      # west, south, east, north, with a margin around Bangladesh
YEARS = range(1998, 2025)           # years in the PM2.5 dataset
WHO, NATIONAL = 5, 35               # annual PM2.5 limits, micrograms per cubic metre
DRY = [11, 12, 1, 2]                # the polluted season
QA = 75                             # Sentinel-5P quality needed for NO2 (cloud-free)
MOLEC = 6.02214e19                  # mol/m2 to molecules/cm2
