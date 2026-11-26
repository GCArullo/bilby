"""Render ML orbital eccentricities and the frozen two-window cuts from the event-scan archive."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
TRACKS = ROOT / "tracks"
PRIMARY = ["GW200105", "GW200129", "GW231224", "GW230706", "GW231114", "GW200208"]
STYLE = {
    "native": ("#006b59", "-", "Native joint ML (pyEFPE or v5 EOB)"),
    "v5proxy": ("#23558c", (0, (5, 2)), "v5 EOB at v6 joint ML"),
    "peters": ("#9c560c", (0, (5, 2, 1, 2)), "Peters at v6 or Phenom joint ML"),
    "rift": ("#8b547b", (0, (1, 1.5)), "v5 EOB at RIFT marginalized ML"),
}
EARLY, LATE = "#dfedf9", "#ffead5"
BORDER, INK = "#5e6168", "#1b2a36"
HZ_COLOR = "#536575"
mpl.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False})
with (ROOT / "candidate_catalog.csv").open() as f:
    catalog = {r["event"][:8]: r for r in csv.DictReader(f)}
assert len(catalog) == 23


def in_band(filename, low):
    with np.load(filename) as data:
        time, freq, ecc = (data[k] for k in ("time", "freq", "eccentricity"))
    assert np.all(np.diff(time) > 0)
    # Interpolate at the amplitude peak when the EOB dynamics straddle it.
    if time[-1] > 0:
        before = time < 0
        freq = np.r_[freq[before], np.interp(0, time, freq)]
        ecc = np.r_[ecc[before], np.interp(0, time, ecc)]
        time = np.r_[time[before], 0.]
    crossing = np.flatnonzero(freq >= low)
    if not len(crossing):
        return None
    i = crossing[0]
    if i and freq[i] > low:
        weight = (low-freq[i-1]) / (freq[i]-freq[i-1])
        t0 = time[i-1] + weight * (time[i]-time[i-1])
        e0 = ecc[i-1] + weight * (ecc[i]-ecc[i-1])
        return np.r_[t0, time[i:]], np.r_[low, freq[i:]], np.r_[e0, ecc[i:]]
    return time[i:], freq[i:], ecc[i:]


def event_data(prefix):
    low = float(catalog[prefix]["low_hz"])
    files = sorted(TRACKS.glob(prefix + "*.npz"))
    series = {}
    for suffix, kind in [("rift_native", "rift"), ("v5proxy", "v5proxy"),
                         ("gupte_native", "native")]:
        filename = next((p for p in files if p.name.endswith("_"+suffix+".npz")), None)
        if filename:
            series[kind] = in_band(filename, low)
    # Use Peters only where needed to draw the common joint-ML row.
    if "v5proxy" not in series:
        filename = next((p for p in files if p.name.endswith("_peters.npz")), None)
        if filename:
            series["peters"] = in_band(filename, low)
    if prefix == "GW200105":
        f, t, _, _, e, _, _ = np.loadtxt(ROOT / "nsbh_pyefpe_track.txt", unpack=True)
        series["native"] = t - 24.4210, f, e
    assert series and all(x is not None for x in series.values())
    assert all(len(t) >= 2 and np.all(np.isfinite([t,f,e])) and (e >= 0).all()
               for t,f,e in series.values())
    path = ROOT / f"design_{prefix}.json"
    design = json.loads(path.read_text())["designs"]["2"]["best"] if path.exists() else None
    if design:
        first, last = design["windows"]
        assert first["end_s"] == last["start_s"] == design["cut_s"][0] and "v5proxy" in series
    name = catalog[prefix]["event"]
    if len(name) == 8:
        name = next(p.name.split("_rift_native")[0] for p in files if p.name.endswith("_rift_native.npz"))
    return name, series, design


def ticktext(value):
    if value == 0:
        return "0"
    return f"{value:g}".replace("-", "−")


def time_ticks(span):
    # Keep a similar number of ticks on signals lasting milliseconds and seconds.
    if span >= 12: candidates = [20, 5, 1, .2, .04]
    elif span >= 3: candidates = [5, 1, .2, .04]
    elif span >= 1: candidates = [2, .5, .1, .03]
    elif span >= .45: candidates = [.5, .2, .08, .03]
    elif span >= .15: candidates = [.25, .1, .04]
    elif span >= .075: candidates = [.1, .05, .02]
    elif span >= .035: candidates = [.05, .025, .01]
    else: candidates = [.02, .01, .005]
    return [-v for v in candidates if v < span*1.018] + [0]


def hertz_axis(ax):
    right = ax.twinx()
    right.spines[["top", "left", "bottom"]].set_visible(False)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color(HZ_COLOR)
    right.tick_params(axis="y", colors=HZ_COLOR, labelsize=8, length=3, pad=2)
    right.grid(False)
    return right


def draw_panel(ax, data, frequency, shortlisted):
    name, series, design = data
    start = min(t[0] for t,_,_ in series.values())
    if frequency:
        low = min(f.min() for _,f,_ in series.values())
        high = max(f.max() for _,f,_ in series.values())
        xmin, xmax = low * .984, high * 1.03
        ax.set_xscale("log")
        candidates = ([11,15,20,30] if name.startswith("GW190521") else
                      [20,22,24] if high < 27 else [20,25,30,40] if high < 50 else
                      [20,30,50,80] if high < 100 else [20,40,80,160,320,640])
        ticks = [x for x in candidates if xmin <= x <= xmax]
    else:
        xmin, xmax = start*1.03, 0
        ax.set_xscale("asinh", linear_width=.04)
        ticks = time_ticks(-start)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(ticks, [ticktext(x) for x in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(-.012,.55)
    ax.set_yticks([0,.2,.4], ["0", "0.2", "0.4"])
    ax.tick_params(length=3, width=.7, pad=3)
    ax.spines[["left","bottom"]].set_color("#93a0a8")
    ax.grid(axis="y", color="#b1bdc5", alpha=.45, lw=.55)
    ax.set_axisbelow(True)
    ax.set_title(name, loc="left", fontsize=12, weight="bold", pad=7)
    if design:
        cut = design["cut_hz" if frequency else "cut_s"][0]
        ax.axvspan(xmin,cut,color=EARLY,zorder=-3)
        ax.axvspan(cut,xmax,color=LATE,zorder=-3)
        ax.axvline(cut, color=BORDER, lw=1.05, zorder=1)
        ct, cf = design["cut_s"][0], design["cut_hz"][0]
        label = f"split {ticktext(float(f'{ct:.3g}'))} s  /  {cf:.0f} Hz"
        ax.text(.98 if frequency else .025,.94,label,transform=ax.transAxes,
                ha="right" if frequency else "left",va="top",fontsize=8.6)
        first, last = design["windows"]
        left, right = first["start_s"], last["end_s"]
        bar = ax.inset_axes([0,-.40,1,.105])
        bar.set(xlim=(left,right),ylim=(0,1))
        bar.add_patch(Rectangle((left,0),ct-left,1,facecolor=EARLY,edgecolor="#96b3ce",lw=.7))
        bar.add_patch(Rectangle((ct,0),right-ct,1,facecolor=LATE,edgecolor="#ceac89",lw=.7))
        bar.axvline(ct, color=BORDER, lw=1)
        bar.axis("off")
        for xpos,align,txt in [(0,"left",f"{ticktext(left)} s"),(1,"right",f"+{right:g} s")]:
            bar.text(xpos,-.22,txt,transform=bar.transAxes,ha=align,va="top",fontsize=8)
        bar.text(.5,-.22,"Full strain frame",transform=bar.transAxes,ha="center",va="top",fontsize=8)
    elif shortlisted:
        ax.text(.98 if frequency else .025,.94,"No qualifying two-window split",
                transform=ax.transAxes,ha="right" if frequency else "left",va="top",fontsize=8.6)
    for kind in ("rift","peters","v5proxy","native"):
        if kind in series:
            t,f,e=series[kind]
            color,ls,_=STYLE[kind]
            ax.plot(f if frequency else t,e,color=color,ls=ls,lw=1.85,
                    dash_capstyle="round",solid_capstyle="round")
    if design:
        for w in design["windows"]:
            ax.plot(w["ref_freq" if frequency else "ref_time_s"], w["e"], "o",
                    ms=5.1,mec=STYLE["v5proxy"][0],mfc="white",mew=1.35,zorder=5)
    if not frequency:
        right = hertz_axis(ax)
        right.set_yscale("log")
        fmin = min(hz.min() for _, hz, _ in series.values())
        fmax = max(hz.max() for _, hz, _ in series.values())
        lower, upper = fmin / 1.05, fmax * 1.06
        right.set_ylim(lower, upper)
        ticks = [v for v in (10, 20, 50, 100, 200, 500, 1000) if lower <= v <= upper]
        if len(ticks) < 3:
            levels = mpl.ticker.MaxNLocator(nbins=4).tick_values(fmin, fmax)
            ticks = [v for v in levels if lower <= v <= upper]
        right.set_yticks(ticks, [f"{v:g}" for v in ticks])
        right.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        for kind, (time, hz, _) in series.items():
            right.plot(time, hz, color=HZ_COLOR, ls=STYLE[kind][1], lw=1.25,
                       solid_capstyle="round", dash_capstyle="round")
        if design:
            right.plot(design["cut_s"], design["cut_hz"], "s", color=HZ_COLOR, ms=3.5)


def sheet(events, all_data, frequency, shortlisted):
    nrows = (len(events)+2)//3
    fig, axes = plt.subplots(nrows,3,figsize=(12.6,7.05 if shortlisted else 12.9),squeeze=False)
    fig.subplots_adjust(left=.065,right=.984 if frequency else .941,top=.755 if shortlisted else .863,
                        bottom=.205 if shortlisted else .095,
                        hspace=1.05 if shortlisted else .65,wspace=.22 if frequency else .37)
    title = "Orbital eccentricity versus frequency" if frequency else "Orbital eccentricity and frequency versus time"
    fig.text(.065,.968,title,fontsize=23,va="top",weight="bold")
    description = ("Proposed two-window analyses and the GW200208 comparison" if shortlisted else
                   "Remaining candidates and historical controls")
    fig.text(.065,.905 if shortlisted else .933,description,fontsize=12.5)
    handles = [Line2D([],[],color=c,ls=ls,lw=2,label=lab) for c,ls,lab in STYLE.values()]
    if not frequency:
        handles.append(Line2D([],[],color=HZ_COLOR,lw=1.3,label="Frequency (right axis)"))
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.059,.879 if shortlisted else .918),
               ncol=len(handles),frameon=False,handlelength=2.6 if frequency else 2.4,
               columnspacing=1.5 if frequency else 1.1,fontsize=9)
    if shortlisted:
        extra = [Patch(facecolor=EARLY,edgecolor="#96b3ce",label="Early window"),
                 Patch(facecolor=LATE,edgecolor="#ceac89",label="Late window"),
                 Line2D([],[],color=BORDER,lw=1.1,marker=None if frequency else "s",ms=3.5,label="Window boundary"),
                 Line2D([],[],marker="o",mec=STYLE["v5proxy"][0],mfc="white",ls="",label="Local eccentricity reference")]
        fig.legend(handles=extra,loc="upper left",bbox_to_anchor=(.059,.83),ncol=4,
                   frameon=False,columnspacing=1.6,fontsize=9)
    for ax, prefix in zip(axes.flat,events):
        draw_panel(ax,all_data[prefix],frequency,shortlisted)
    for ax in axes.flat[len(events):]:
        ax.remove()
    fig.text(.017,.50,"Model orbital eccentricity",rotation=90,va="center",fontsize=11)
    if not frequency:
        fig.text(.988,.50,"Orbit-averaged quadrupole frequency (Hz)",rotation=-90,
                 ha="center",va="center",fontsize=10.5,color=HZ_COLOR)
    bottom = .077 if shortlisted else .054
    fig.text(.52,bottom,"Orbit-averaged quadrupole frequency (Hz)" if frequency else
             "Time relative to each model endpoint (s)",ha="center",fontsize=12,weight="semibold")
    if frequency:
        note = ("Shading shows the design frequency of each fixed time cut. The bars give the full time windows."
                if shortlisted else "Each curve follows time order. Some high-eccentricity EOB tracks revisit the same frequency.")
    else:
        note = ("Grey frequency curves match each eccentricity curve’s line style. Right axes are logarithmic. "
                "Time is compressed away from zero.")
        if shortlisted:
            note += " Full-frame bars are linear."
    foot = ("Zero is the EOB amplitude peak, the pyEFPE inspiral endpoint or the Peters ISCO. "
            "Band entry is 20 Hz, except 11 Hz for GW190521.")
    fig.text(.065,.045 if shortlisted else .031,note,fontsize=8.9)
    fig.text(.065,.019 if shortlisted else .014,foot if not frequency else
             "RIFT maximizes over intrinsic grid points after marginalizing extrinsic parameters. "
             "The eccentricity convention is model dependent.",fontsize=8.9)
    return fig


if __name__ == "__main__":
    all_data = {k:event_data(k) for k in catalog}
    others = sorted(set(catalog)-set(PRIMARY))
    assert len(others) == 17 and sum(bool(v[2]) for v in all_data.values()) == 5
    with PdfPages(ROOT/"eccentricity_evolution_all_events.pdf",
                  metadata={"Title":"Maximum-likelihood orbital eccentricity tracks and proposed time windows"}) as pdf:
        for frequency in (False, True):
            for events, shortlisted in [(PRIMARY,True),(others,False)]:
                fig=sheet(events,all_data,frequency,shortlisted)
                pdf.savefig(fig)
                if not frequency:
                    suffix="windows" if shortlisted else "other_events"
                    fig.savefig(ROOT/f"eccentricity_evolution_{suffix}.png",dpi=160)
                plt.close(fig)
