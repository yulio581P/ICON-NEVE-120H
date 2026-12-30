import os, re, time, zipfile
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
RUN_PREFERENCE = 'latest'
DOWNLOAD_PAUSE_SECONDS = 4
REQUEST_TIMEOUT = 180
SNOW_TO_CM = 1.0
MAX_PEAK_LABELS = 15
PEAK_MIN_DISTANCE_KM = 10.0
MIN_PEAK_CM = 1.0
DPI = 200
FIGSIZE = (12, 10)
OUTPUT_DIR = Path('output_neve_iconeu')
BASE_URL = 'https://meteohub.agenziaitaliameteo.it/nwp/ICON-EU_SURFACE_PRESSURE_LEVELS/'
VARIABLES = ['SNOW_CON', 'SNOW_GSP']

LEVELS_CM = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60, 65, 70, 75, 80, 85, 90, 100]
COLORS = ['#164C50', '#195B60', '#1D6A70', '#237A80', '#2B8A90', '#359AA0', '#43AAB0', '#55B9BE', '#69C7CB', '#7DD3D5', '#91DDDC', '#A4E4DF', '#B6EAE2', '#C7EFE6', '#D7F3EA', '#E5F7EF', '#F0FAF4', '#F0FCFA', '#164C50', '#195B60', '#1D6A70', '#237A80', '#2B8A90', '#359AA0', '#43AAB0', '#55B9BE', '#69C7CB', '#7DD3D5', '#91DDDC', '#A4E4DF', '#B6EAE2', '#C7EFE6', '#D7F3EA', '#E5F7EF', '#F0FAF4', '#F0FCFA', '#FFFFFF', '#FFFFFF']

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 PMG-ICONEU-Neve/1.0"})

def get_soup(url):
    r = SESSION.get(url, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")

def list_dirs(url):
    soup = get_soup(url)
    found = []
    for a in soup.select("a[href]"):
        href = a.get("href", "")
        name = href.strip("/")
        if re.fullmatch(r"20\\d{8}", name):
            found.append(name)
    return sorted(set(found))

def choose_run():
    runs = list_dirs(BASE_URL)
    if not runs:
        raise RuntimeError("Nessuna cartella run trovata su MeteoHub.")
    return runs[-1]

def find_grib_file(run, variable):
    folder = urljoin(BASE_URL, f"{run}/{variable}/")
    soup = get_soup(folder)
    links = []
    for a in soup.select("a[href]"):
        href = a.get("href", "")
        if href and not href.startswith("?") and not href.startswith("../"):
            links.append(urljoin(folder, href))
    candidates = [u for u in links if any(x in u.lower() for x in (".grib", ".grb", ".bz2", ".gz"))]
    if not candidates:
        candidates = [u for u in links if u.rstrip("/").split("/")[-1] not in ("", variable)]
    if not candidates:
        raise RuntimeError(f"Nessun file trovato per {variable} nella run {run}.")
    return candidates[0]

def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 1000:
        return destination
    with SESSION.get(url, stream=True, timeout=REQUEST_TIMEOUT) as r:
        r.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return destination

def step_hours(value):
    if isinstance(value, np.timedelta64):
        return float(value / np.timedelta64(1, "h"))
    try:
        return float(value)
    except Exception:
        s = str(value).lower()
        m = re.search(r"(-?\\d+(?:\\.\\d+)?)\\s*(hour|hours|hr|h)", s)
        if m: return float(m.group(1))
        raise ValueError(f"Step non riconosciuto: {value}")

def open_grib(path):
    datasets = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    if not isinstance(datasets, list): datasets = [datasets]
    return datasets

def find_snow_field(path, expected):
    datasets = open_grib(path)
    for ds in datasets:
        for name, da in ds.data_vars.items():
            short = str(da.attrs.get("GRIB_shortName", "")).upper()
            longn = str(da.attrs.get("long_name", "")).upper()
            if expected in short or expected in name.upper() or "SNOW" in longn:
                return ds, name
    return datasets[0], list(datasets[0].data_vars)[0]

def extract_cumulative(path, variable):
    ds, name = find_snow_field(path, variable)
    da = ds[name]
    step_dim = "step" if "step" in da.dims or "step" in ds.coords else da.dims[0]
    steps = [step_hours(v) for v in da[step_dim].values]
    order = np.argsort(steps)
    steps = np.asarray(steps)[order]
    da = da.isel({step_dim: order})
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    if lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    da = da.squeeze(drop=True)
    values = np.asarray(da.values, dtype=float)
    if values.ndim == 2: values = values[None, :, :]
    ds.close()
    return steps, values, lat, lon, str(da.attrs.get("units", "")).lower()

def crop_grid(lat2d, lon2d, arrays):
    mask = ((lon2d >= LON_MIN - MAP_MARGIN) & (lon2d <= LON_MAX + MAP_MARGIN) & (lat2d >= LAT_MIN - MAP_MARGIN) & (lat2d <= LAT_MAX + MAP_MARGIN))
    iy, ix = np.where(mask)
    ys = slice(max(0, iy.min()-2), min(lat2d.shape[0], iy.max()+3))
    xs = slice(max(0, ix.min()-2), min(lat2d.shape[1], ix.max()+3))
    return lat2d[ys, xs], lon2d[ys, xs], [a[:, ys, xs] for a in arrays]

def nearest_step_index(steps, target):
    return int(np.argmin(np.abs(np.asarray(steps, dtype=float) - target)))

def snow_cm_at_targets(run, files):
    data = {}
    grid = None
    for variable in VARIABLES:
        path = files[variable]
        steps, arr, lat, lon, units = extract_cumulative(path, variable)
        if grid is None: grid = (lat, lon, steps)
        data[variable] = {"steps": steps, "arr": arr, "units": units}
    steps = data[VARIABLES[0]]["steps"]
    total = data["SNOW_CON"]["arr"] + data["SNOW_GSP"]["arr"]
    i0 = nearest_step_index(steps, 0)
    total = np.maximum(total - total[i0:i0+1, :, :], 0.0)
    if (data["SNOW_GSP"]["units"] or data["SNOW_CON"]["units"]).lower() in ("m", "meter"):
        total = total * 1000.0
    total_cm = total * SNOW_TO_CM
    out = {h: total_cm[nearest_step_index(steps, h)] for h in FORECAST_HOURS}
    lat, lon = grid[0], grid[1]
    lat, lon, cropped = crop_grid(lat, lon, [np.stack([out[h] for h in FORECAST_HOURS])])
    return lat, lon, {h: cropped[0][i] for i, h in enumerate(FORECAST_HOURS)}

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

    ax.set_title("PMG ICON-EU 7km NEVE — ITALIA ED EUROPA HD", color="white", fontsize=14, fontweight="bold", pad=15)
    ax.text(0.985, 0.985, f"PMG | ICON-EU\\nRun {run[:8]} {run[-2:]} UTC\\nAccumulo: 0–{hours}h", transform=ax.transAxes, ha="right", va="top", color="white", fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.4", facecolor="#1c2022", edgecolor="#707d80", alpha=0.9), zorder=10)
    fig.savefig(OUTPUT_DIR / f"PMG_ICONEU_NEVE_{hours}H.png", dpi=DPI, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run = choose_run()
    print(f"Run ICON-EU selezionata: {run}")
    files = {}
    for i, variable in enumerate(VARIABLES):
        url = find_grib_file(run, variable)
        destination = OUTPUT_DIR / "grib" / f"{variable}_{run}.grib2"
        print(f"Download {variable}: {url}")
        files[variable] = download_file(url, destination)
        if i < len(VARIABLES)-1:
            time.sleep(DOWNLOAD_PAUSE_SECONDS)

    lat, lon, maps = snow_cm_at_targets(run, files)
    for hours in FORECAST_HOURS:
        print(f"Creo mappa accumulo {hours}h...")
        plot_map(maps[hours], lat, lon, run, hours)

    zip_path = OUTPUT_DIR / "PMG_ICONEU_NEVE_120H.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT_DIR.glob("PMG_ICONEU_NEVE_*.png"):
            z.write(p, arcname=p.name)
    print("Completato!")

if __name__ == '__main__':
    main()
