# @title ⚙️ SALVATAGGIO CONFIGURAZIONE ('1.py' e '1.txt')
import os

# 1. Creazione pulita del file delle librerie (1.txt)
librerie = [
    "eccodes",
    "cfgrib",
    "xarray",
    "numpy",
    "matplotlib",
    "cartopy",
    "scipy",
    "requests",
    "beautifulsoup4",
    "netCDF4"
]

with open("1.txt", "w", encoding="utf-8") as f:
    for lib in librerie:
        f.write(lib + "\n")

# 2. Creazione dello script Python principale (1.py) collegato direttamente al DWD con URL e nomi corretti
script_content = """# -*- coding: utf-8 -*-
import os, re, time, bz2, zipfile
from pathlib import Path
from urllib.parse import urljoin
import requests
import numpy as np
import xarray as xr
import cfgrib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as path_effects
from scipy.ndimage import maximum_filter
from scipy.interpolate import RegularGridInterpolator
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from bs4 import BeautifulSoup

LON_MIN, LON_MAX = 6.0, 19.0
LAT_MIN, LAT_MAX = 36.0, 48.0
MAP_MARGIN = 0.1

FORECAST_HOURS = [24, 48, 72, 96, 120]
DOWNLOAD_PAUSE_SECONDS = 2
REQUEST_TIMEOUT = 180
SNOW_TO_CM = 1.0
MAX_PEAK_LABELS = 15
PEAK_MIN_DISTANCE_KM = 10.0
MIN_PEAK_CM = 1.0
DPI = 200
FIGSIZE = (12, 10)
OUTPUT_DIR = Path('output_neve_iconeu')

# URL DWD OpenData corretto (case-sensitive e strutturato)
DWD_BASE_URL = 'https://opendata.dwd.de/weather/nwp/icon-eu/grib/'
VARIABLES = ['snow_con', 'snow_gsp']

LEVELS_CM = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60, 65, 70, 75, 80, 85, 90, 100]
COLORS = ['#164C50', '#195B60', '#1D6A70', '#237A80', '#2B8A90', '#359AA0', '#43AAB0', '#55B9BE', '#69C7CB', '#7DD3D5', '#91DDDC', '#A4E4DF', '#B6EAE2', '#C7EFE6', '#D7F3EA', '#E5F7EF', '#F0FAF4', '#F0FCFA', '#164C50', '#195B60', '#1D6A70', '#237A80', '#2B8A90', '#359AA0', '#43AAB0', '#55B9BE', '#69C7CB', '#7DD3D5', '#91DDDC', '#A4E4DF', '#B6EAE2', '#C7EFE6', '#D7F3EA', '#E5F7EF', '#F0FAF4', '#F0FCFA', '#FFFFFF', '#FFFFFF']

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 PMG-DWD-Neve/1.0"})

def get_soup(url):
    r = SESSION.get(url, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")

def get_latest_run():
    # Le cartelle sul DWD sono strutturate con l'ora della run (00, 06, 12, 18)
    soup = get_soup(DWD_BASE_URL + "snow_con/")
    runs = []
    for a in soup.select("a[href]"):
        href = a.get("href", "")
        name = href.strip("/")
        if re.fullmatch(r"\\d{2}", name):
            runs.append(name)
    if not runs:
        raise RuntimeError("Impossibile determinare le ore delle run sul server DWD.")
    selected_run = sorted(runs)[-1]
    print(f"-> Ora della run DWD selezionata: {selected_run} UTC")
    return selected_run

def get_grib_urls_for_run(run, variable):
    folder_url = f"{DWD_BASE_URL}{variable}/{run}/"
    print(f"-> Scansione della directory DWD per {variable}: {folder_url}")
    soup = get_soup(folder_url)
    urls = {}
    count = 0
    for a in soup.select("a[href]"):
        href = a.get("href", "")
        if ".grib2.bz2" in href:
            # Il pattern cerca il lead time a tre cifre, ad esempio _024_ o _120_
            m = re.search(r"_(\\d{3})_", href)
            if m:
                step = int(m.group(1))
                urls[step] = urljoin(folder_url, href)
                count += 1
    print(f"   Trovati {count} file GRIB2 compressi per {variable}")
    return urls

def download_and_decompress(url, dest_path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_bz2 = dest_path.with_suffix(".bz2")

    print(f"   Download in corso da: {url}")
    with SESSION.get(url, stream=True, timeout=REQUEST_TIMEOUT) as r:
        r.raise_for_status()
        with open(temp_bz2, "wb") as f:
            for chunk in r.iter_content(chunk_size=512 * 1024):
                f.write(chunk)

    print(f"   Decompressione BZ2 in corso per: {dest_path.name}")
    with bz2.BZ2File(temp_bz2, "rb") as f_in:
        with open(dest_path, "wb") as f_out:
            shutil_copyfileobj(f_in, f_out)

    temp_bz2.unlink(missing_ok=True)
    print(f"   Salvataggio completato: {dest_path} (Dimensione: {dest_path.stat().st_size / (1024*1024):.2f} MB)")
    return dest_path

def shutil_copyfileobj(fsrc, fdst, length=1024*1024):
    while True:
        buf = fsrc.read(length)
        if not buf:
            break
        fdst.write(buf)

def extract_grib_data(path):
    ds = cfgrib.open_dataset(str(path), backend_kwargs={"indexpath": ""})
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    if lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)

    var_name = list(ds.data_vars)[0]
    values = ds[var_name].values
    units = ds[var_name].attrs.get("units", "kg m**-2")
    ds.close()
    return values, lat, lon, units

def local_maxima(field, lat, lon):
    finite = np.isfinite(field)
    work = np.where(finite, field, -9999)
    address = max(1, int(round(PEAK_MIN_DISTANCE_KM / 7.0)))
    maxima = (work == maximum_filter(work, size=2*address+1, mode="nearest")) & finite & (work >= MIN_PEAK_CM)
    yy, xx = np.where(maxima)
    candidates = sorted(zip(work[yy, xx], yy, xx), reverse=True)
    chosen = []
    for val, y, x in candidates:
        if all((y-y0)**2 + (x-x0)**2 >= (address*1.5)**2 for _, y0, x0 in chosen):
            chosen.append((val, y, x))
        if len(chosen) >= MAX_PEAK_LABELS:
            break
    return chosen

def plot_map(field, lat, lon, run, hours):
    bounds = [0.0] + LEVELS_CM
    cmap = mcolors.LinearSegmentedColormap.from_list("PMG_neve", COLORS[:len(LEVELS_CM)], N=256)
    norm = mcolors.BoundaryNorm(bounds, cmap.N, clip=True)

    fig = plt.figure(figsize=FIGSIZE, facecolor="#1c2022")
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_facecolor("#282c2e")
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#2e3336", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#1c2022", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#a5b1b5", linewidth=1.0, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="#6a7375", linewidth=0.7, zorder=5)

    y_indices, x_indices = np.arange(lat.shape[0]), np.arange(lat.shape[1])
    fine_y = np.linspace(0, lat.shape[0]-1, lat.shape[0] * 3)
    fine_x = np.linspace(0, lat.shape[1]-1, lat.shape[1] * 3)
    interp_lat = RegularGridInterpolator((y_indices, x_indices), lat, method='linear', bounds_error=False, fill_value=None)
    interp_lon = RegularGridInterpolator((y_indices, x_indices), lon, method='linear', bounds_error=False, fill_value=None)
    interp_field = RegularGridInterpolator((y_indices, x_indices), field, method='linear', bounds_error=False, fill_value=0.0)
    X_fine, Y_fine = np.meshgrid(fine_x, fine_y)
    coords_fine = np.stack([Y_fine, X_fine], axis=-1)
    lat_fine, lon_fine, field_fine = interp_lat(coords_fine), interp_lon(coords_fine), interp_field(coords_fine)

    masked_field_fine = np.ma.masked_where(field_fine < 0.1, field_fine)
    mesh = ax.contourf(lon_fine, lat_fine, masked_field_fine, levels=[0.0]+LEVELS_CM, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), zorder=2, alpha=0.95)

    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="#ffffff", alpha=0.2, linestyle="--")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"color": "#c5cecf", "size": 9}

    tick_values = [LEVELS_CM[i] for i in range(0, len(LEVELS_CM), 4) if i < len(LEVELS_CM)]
    cbar = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.065, fraction=0.05, aspect=38, ticks=tick_values)
    cbar.set_label("Accumulo nevoso stimato al suolo (cm)", color="white", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(colors="white", labelsize=7.5)
    cbar.outline.set_edgecolor("#8a9597")

    for val, y, x in local_maxima(field, lat, lon):
        ax.plot(lon[y, x], lat[y, x], marker="o", markersize=4.5, markerfacecolor="#ffffff", markeredgecolor="#111a1c", transform=ccrs.PlateCarree(), zorder=8)
        txt = ax.text(lon[y, x], lat[y, x], f"{val:.0f} cm", color="#ffffff", fontsize=9, fontweight="bold", ha="center", va="bottom", transform=ccrs.PlateCarree(), zorder=9)
        txt.set_path_effects([path_effects.Stroke(linewidth=2.5, foreground="#111a1c"), path_effects.Normal()])

    ax.set_title("PMG ICON-EU 7km NEVE — ITALIA ED EUROPA HD (DWD)", color="white", fontsize=14, fontweight="bold", pad=15)
    ax.text(0.985, 0.985, f"PMG | ICON-EU\\nRun {run} UTC\\nAccumulo: 0–{hours}h", transform=ax.transAxes, ha="right", va="top", color="white", fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.4", facecolor="#1c2022", edgecolor="#707d80", alpha=0.9), zorder=10)
    fig.savefig(OUTPUT_DIR / f"PMG_ICONEU_NEVE_{hours}H.png", dpi=DPI, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run = get_latest_run()
    print(f"Run DWD più recente individuata: {run} UTC")

    urls_con = get_grib_urls_for_run(run, 'snow_con')
    urls_gsp = get_grib_urls_for_run(run, 'snow_gsp')

    steps_available = sorted(list(set(urls_con.keys()) & set(urls_gsp.keys())))
    print(f"Step disponibili sul DWD per questa run: {steps_available}")

    targets = [h for h in FORECAST_HOURS if h in steps_available]
    if not targets:
        targets = [steps_available[-1]]

    for h in targets:
        print(f"\\n--- Elaborazione accumulo +{h}h ---")
        path_con = OUTPUT_DIR / "grib" / f"snow_con_{run}_{h}.grib2"
        path_gsp = OUTPUT_DIR / "grib" / f"snow_gsp_{run}_{h}.grib2"

        print(f"Download e decompress di SNOW_CON +{h}h...")
        download_and_decompress(urls_con[h], path_con)
        time.sleep(DOWNLOAD_PAUSE_SECONDS)

        print(f"Download e decompress di SNOW_GSP +{h}h...")
        download_and_decompress(urls_gsp[h], path_gsp)
        time.sleep(DOWNLOAD_PAUSE_SECONDS)

        val_con, lat, lon, units = extract_grib_data(path_con)
        val_gsp, _, _, _ = extract_grib_data(path_gsp)

        total_snow = val_con + val_gsp
        if units in ("m", "meter"):
            total_snow = total_snow * 1000.0
        total_cm = total_snow * SNOW_TO_CM

        mask = ((lon >= LON_MIN - MAP_MARGIN) & (lon <= LON_MAX + MAP_MARGIN) & (lat >= LAT_MIN - MAP_MARGIN) & (lat <= LAT_MAX + MAP_MARGIN))
        iy, ix = np.where(mask)
        ys = slice(max(0, iy.min()-2), min(lat.shape[0], iy.max()+3))
        xs = slice(max(0, ix.min()-2), min(lat.shape[1], ix.max()+3))

        lat_crop, lon_crop = lat[ys, xs], lon[ys, xs]
        field_crop = total_cm[ys, xs]

        print(f"Generazione mappa per +{h}h...")
        plot_map(field_crop, lat_crop, lon_crop, run, h)

    zip_path = OUTPUT_DIR / "PMG_ICONEU_NEVE_120H.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT_DIR.glob("PMG_ICONEU_NEVE_*.png"):
            z.write(p, arcname=p.name)
    print("\\nCompletato con successo!")

if __name__ == '__main__':
    main()"""

with open("1.py", "w", encoding="utf-8") as f:
    f.write(script_content)

print("✅ File '1.py' e '1.txt' creati correttamente e configurati per scaricare direttamente dal DWD!")
