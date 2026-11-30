"""
STEP 2 OF 2

Export Untitled99 GSC38 CNQX + AP5 versus untreated overlays from saved trace CSVs."""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



OUTPUT_DIR = Path(
    r"C:\Users\P016196\Dropbox\VUMC\Results\2 In vitro\Transvision"
) / "Untitled99_GSC38_CNQX_AP5_comparison"
EXPERIMENT_NAME = "Untitled99"
EXPERIMENT_CELL_LINE = "GSC38"
ND2_TREATMENT_DIRS = {
    "cnqx": Path(r"E:\261116 GSC38 CNQX AP5"),
    "control": Path(r"E:\261118 GSC38 no CNQX AP5"),
}

ELECTRIC_START = 30.0
ELECTRIC_END = 35.0
RESPONDER_Z_THRESHOLD = 3.0
RESPONDER_MIN_CONSECUTIVE_FRAMES = 2
ELECTRIC_BASELINE_START = 10.0
ELECTRIC_BASELINE_END = 28.0
GLUTAMATE_START = 90.0
GLUTAMATE_BASELINE_START = 65.0
GLUTAMATE_BASELINE_END = 88.0
ZSCORE_USE_ROBUST_MAD = True
ZSCORE_NOISE_FLOOR = 1e-6
DAILY_COMPARISON_MIN_BASELINE_FRAMES = 3
PNG_DPI = 180



def identify_experiment_group(path, analysis_root):
    """Assign group from *source provenance*, never from CNQX alone.

    Crucial: `no CNQX AP5` contains the word CNQX, and must be classified
    as UNTREATED. The original exporter expected exact names in the first
    output path component. This also handles nested source folders and
    minor variants of the Step 1 output layout.
    """
    relative = path.relative_to(analysis_root)
    parents = list(relative.parts[:-1])
    if parents and parents[-1].lower() == path.parent.name.lower():
        parents = parents[:-1]  # remove recording name
    # Prefer exact source directory names anywhere in the output path.
    for component in parents:
        if component.casefold() == ND2_TREATMENT_DIRS["control"].name.casefold():
            return "control", "261118", "exact source folder"
        if component.casefold() == ND2_TREATMENT_DIRS["cnqx"].name.casefold():
            return "cnqx", "261116", "exact source folder"
    # Normalized folder spellings; do not identify from recording names because
    # they can lack condition labels, and these two experiments differ by day.
    for component in parents:
        norm = re.sub(r"[^a-z0-9]+", " ", component.lower()).strip()
        if "261118" in norm and "gsc38" in norm:
            return "control", "261118", "dated control folder"
        if "261116" in norm and "gsc38" in norm:
            return "cnqx", "261116", "dated treated folder"
    # Last fallback: date in an unambiguous original recording identifier.
    stem = " ".join([part.lower() for part in relative.parts])
    if re.search(r"(?<!\d)261118(?!\d)", stem):
        return "control", "261118", "recording date fallback"
    if re.search(r"(?<!\d)261116(?!\d)", stem):
        return "cnqx", "261116", "recording date fallback"
    return None, "", "No source folder or unambiguous date in path"


def _baseline_center_scale(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size < 2:
        return np.nan, np.nan

    if ZSCORE_USE_ROBUST_MAD:
        center = float(np.median(values))
        mad = float(np.median(np.abs(values - center)))
        scale = 1.4826 * mad

        if not np.isfinite(scale) or scale <= ZSCORE_NOISE_FLOOR:
            scale = float(np.std(values, ddof=1))
    else:
        center = float(np.mean(values))
        scale = float(np.std(values, ddof=1))

    if not np.isfinite(scale) or scale <= ZSCORE_NOISE_FLOOR:
        scale = ZSCORE_NOISE_FLOOR

    return center, scale


def trace_z_over_baseline(trace, times, baseline_start, baseline_end):
    trace = np.asarray(trace, dtype=float)
    times = np.asarray(times, dtype=float)

    mask = (
        np.isfinite(times)
        & np.isfinite(trace)
        & (times >= baseline_start)
        & (times <= baseline_end)
    )

    center, scale = _baseline_center_scale(trace[mask])

    if not np.isfinite(center) or not np.isfinite(scale):
        return np.full_like(trace, np.nan, dtype=float), np.nan, np.nan

    return (trace - center) / scale, center, scale


def _read_numeric_trace_csv(path):
    """Read only saved traces; preserve missing measurements as NaN."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "time_sec" not in reader.fieldnames:
            raise ValueError("Trace CSV has no time_sec column")
        cols = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in cols:
                try:
                    cols[name].append(float(row[name]))
                except (TypeError, ValueError, KeyError):
                    cols[name].append(np.nan)
    return {name: np.asarray(vals, dtype=float) for name, vals in cols.items()}


def _recording_mean_z(traces, cell_type, event_name):
    """Standardize each cell first, then average cells within one recording."""
    if event_name in ("electric", "electric_responders"):
        t0, t1 = ELECTRIC_BASELINE_START, ELECTRIC_BASELINE_END
    else:
        t0, t1 = GLUTAMATE_BASELINE_START, GLUTAMATE_BASELINE_END
    times = traces["time_sec"]
    if cell_type == "neuron":
        names = [name for name in traces
                 if re.fullmatch(r"neuron\d+", name)]
    else:
        names = [name for name in traces
                 if re.fullmatch(r"tumor\d+_whole", name)]
    normalized = []
    eligible = 0
    for name in names:
        values = traces[name]
        valid = np.isfinite(times) & np.isfinite(values) & (times >= t0) & (times <= t1)
        if np.count_nonzero(valid) < DAILY_COMPARISON_MIN_BASELINE_FRAMES:
            continue
        z, _, _ = trace_z_over_baseline(values, times, t0, t1)
        if event_name == "electric_responders":
            window = (times >= ELECTRIC_START) & (times <= ELECTRIC_END)
            valid = window & np.isfinite(z)
            kernel = np.ones(RESPONDER_MIN_CONSECUTIVE_FRAMES, dtype=int)
            if len(z) < len(kernel) or not np.any(
                np.convolve(valid, kernel, mode="valid") == len(kernel)
            ):
                continue
            eligible += 1
            above = valid & (z >= RESPONDER_Z_THRESHOLD)
            if not np.any(np.convolve(above, kernel, mode="valid") == len(kernel)):
                continue
        if np.isfinite(z).any():
            normalized.append(z)
    if not normalized:
        return None, 0, eligible
    matrix = np.asarray(normalized, dtype=float)
    counts = np.sum(np.isfinite(matrix), axis=0)
    means = np.divide(np.nansum(matrix, axis=0), counts,
                      out=np.full(matrix.shape[1], np.nan), where=counts > 0)
    return means, len(normalized), eligible


def _daily_group_statistics(records, cell_type, event_name):
    """Interpolate recording means onto a common clock without extrapolation."""
    valid_records = []
    intervals = []
    for record in records:
        trace, n_cells, _ = record["means"][cell_type, event_name]
        if trace is None:
            continue
        t = record["times"]
        good = np.isfinite(t) & np.isfinite(trace)
        if np.count_nonzero(good) < 3:
            continue
        t, trace = t[good], trace[good]
        t, unique_idx = np.unique(t, return_index=True)
        trace = trace[unique_idx]
        diffs = np.diff(t)
        diffs = diffs[diffs > 0]
        if diffs.size:
            intervals.append(float(np.median(diffs)))
        valid_records.append((t, trace, record, n_cells))
    return valid_records, intervals


def _write_daily_comparison(records, out_dir, date, cell_line=None):
    """Overlay the all-cell means and the electrical tumor-responder means."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"{date}" + (f" | {cell_line}" if cell_line else " | all cell lines")
    safe_group = re.sub(r"[^A-Za-z0-9_-]+", "-", cell_line) if cell_line else "all_cell_lines"
    basename = f"{date}_{safe_group}_CNQX_AP5_vs_untreated_combined"

    color_map = {
        ("control", "neuron"): "#8B0000",
        ("cnqx", "neuron"): "#D9534F",
        ("control", "tumor"): "#1B5E20",
        ("cnqx", "tumor"): "#4C9E55",
    }
    label_map = {
        ("control", "neuron"): "Untreated neurons",
        ("control", "tumor"): "Untreated tumor cells",
        ("cnqx", "neuron"): "CNQX + AP5 neurons",
        ("cnqx", "tumor"): "CNQX + AP5 tumor cells",
    }

    panels = (
        ("electric", "Electrical baseline • all cells", ("neuron", "tumor")),
        ("glutamate", "Glutamate baseline • all cells", ("neuron", "tumor")),
        ("electric_responders", "Electrical responders • tumor cells", ("tumor",)),
    )
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.8))
    output_rows = []
    any_curves = False

    for ax, (event_name, panel_title, cell_types) in zip(axs, panels):
        ax.set_title(panel_title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Mean normalized fluorescence (z)")
        loaded = {}
        intervals = []
        for condition in ("control", "cnqx"):
            subset = [r for r in records if r["metadata"]["condition"] == condition]
            for cell_type in cell_types:
                recs, local_intervals = _daily_group_statistics(subset, cell_type, event_name)
                if recs:
                    loaded[(condition, cell_type)] = recs
                    intervals.extend(local_intervals)

        if event_name == "electric_responders":
            counts = []
            for condition in ("control", "cnqx"):
                cells = [r["means"]["tumor", event_name] for r in records
                         if r["metadata"]["condition"] == condition]
                positive = sum(count for _, count, _ in cells)
                eligible = sum(count for _, _, count in cells)
                label = "Untreated" if condition == "control" else "CNQX + AP5"
                fraction = f"{positive}/{eligible} ({positive / eligible:.1%})" if eligible else "no eligible cells"
                counts.append(f"{label} {fraction}")
            ax.set_title(f"{panel_title}\n{' · '.join(counts)}")
        if not loaded:
            ax.text(0.5, 0.5, "No usable traces", ha="center", va="center", transform=ax.transAxes)
            continue

        dt = min(intervals) if intervals else 0.5
        dt = max(0.05, dt)
        all_recs = [item for recs in loaded.values() for item in recs]
        start = min(t[0] for t, _, _, _ in all_recs)
        end = max(t[-1] for t, _, _, _ in all_recs)
        if end <= start:
            ax.text(0.5, 0.5, "Insufficient time range", ha="center", va="center", transform=ax.transAxes)
            continue

        grid = np.arange(start, end + dt * 0.1, dt)

        for condition in ("control", "cnqx"):
            for cell_type in cell_types:
                key = (condition, cell_type)
                if key not in loaded:
                    continue
                recs = loaded[key]
                curves = []
                for t, z, record, n_cells in recs:
                    interpolated = np.interp(grid, t, z, left=np.nan, right=np.nan)
                    curves.append(interpolated)
                matrix = np.asarray(curves, dtype=float)
                counts = np.sum(np.isfinite(matrix), axis=0)
                sums = np.nansum(matrix, axis=0)
                mean = np.divide(sums, counts, out=np.full(grid.size, np.nan), where=counts > 0)
                differences = np.where(np.isfinite(matrix), matrix - mean, 0.0)
                ss = np.sum(differences ** 2, axis=0)
                sem = np.sqrt(np.divide(ss, counts - 1, out=np.zeros_like(ss), where=counts > 1)) / np.sqrt(np.maximum(counts, 1))
                sem[counts < 2] = np.nan

                color = color_map[key]
                label = f"{label_map[key]} (n={len(recs)})"
                ax.plot(
                    grid, mean, lw=2.2, color=color, label=label,
                    ls="-" if condition == "control" else "--",
                )
                if len(recs) > 1:
                    ax.fill_between(grid, mean - sem, mean + sem, color=color, alpha=0.16)

                any_curves = True
                for tval, mval, sval, nval in zip(grid, mean, sem, counts):
                    output_rows.append((cell_type, event_name, condition,
                                        float(tval), float(mval), float(sval) if np.isfinite(sval) else "", int(nval)))

        ax.axhline(0, color="0.5", lw=0.7)
        ax.axvspan(ELECTRIC_START, ELECTRIC_END, color="0.5", alpha=0.12)
        if event_name == "electric_responders":
            ax.set_xlim(ELECTRIC_BASELINE_START, ELECTRIC_END + 15)
        else:
            ax.axvline(GLUTAMATE_START, ls="--", lw=1, color="0.4")
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(loc="best", fontsize=9)

    if not any_curves:
        plt.close(fig)
        print(f"DAILY COMPARISON: no usable recordings for {title}")
        return

    fig.suptitle(
        f"Untitled99 | GSC38 | CNQX + AP5 (261116) vs untreated (261118)\n"
        f"Mean of recordings ± SEM | Electrical responders: z ≥ {RESPONDER_Z_THRESHOLD:g} for "
        f"{RESPONDER_MIN_CONSECUTIVE_FRAMES} consecutive frames during {ELECTRIC_START:g}–{ELECTRIC_END:g} s",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    plot_path = out_dir / f"{basename}.png"
    fig.savefig(plot_path, dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)

    csv_path = out_dir / f"{basename}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell_type", "baseline_event", "condition", "time_sec",
                         "mean_z", "sem_z", "n_recordings_at_time"])
        writer.writerows(output_rows)
    print(f"DAILY COMPARISON: {plot_path}")



def _write_celltype_comparison(records, out_dir, cell_type):
    """Explicit 2-condition comparison, one cell type per figure."""
    color = {"control": "#8B0000" if cell_type == "neuron" else "#176B35",
             "cnqx": "#E57373" if cell_type == "neuron" else "#65B86F"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    csvrows = []
    for ax, event in zip(axes, ("electric", "glutamate")):
        loaded = {}
        all_intervals = []
        for condition in ("control", "cnqx"):
            subset = [r for r in records if r["metadata"]["condition"] == condition]
            recs, intervals = _daily_group_statistics(subset, cell_type, event)
            if recs:
                loaded[condition] = recs
                all_intervals.extend(intervals)
        if loaded:
            all_rec = [r for records_of_group in loaded.values() for r in records_of_group]
            dt = max(0.05, min(all_intervals) if all_intervals else 0.5)
            start, end = min(r[0][0] for r in all_rec), max(r[0][-1] for r in all_rec)
            grid = np.arange(start, end + dt * 0.1, dt)
            for condition in ("control", "cnqx"):
                if condition not in loaded:
                    continue
                matrix = np.asarray([np.interp(grid, t, curve, left=np.nan, right=np.nan)
                                     for t, curve, _, _ in loaded[condition]])
                counts = np.isfinite(matrix).sum(axis=0)
                mean = np.divide(np.nansum(matrix, axis=0), counts,
                                 out=np.full(grid.size, np.nan), where=counts > 0)
                deviations = np.where(np.isfinite(matrix), matrix-mean, 0.0)
                sem = np.sqrt(np.divide(np.sum(deviations**2, axis=0), counts-1,
                                        out=np.full(grid.size, np.nan), where=counts > 1)) / np.sqrt(np.maximum(counts,1))
                label = "Untreated" if condition == "control" else "CNQX + AP5"
                ax.plot(grid, mean, color=color[condition], lw=2.3,
                        ls="-" if condition == "control" else "--",
                        label=f"{label} (n={len(loaded[condition])} recordings)")
                ax.fill_between(grid, mean-sem, mean+sem, color=color[condition], alpha=0.15)
                for t, m, se, n in zip(grid, mean, sem, counts):
                    csvrows.append((event, condition, t, m, se if np.isfinite(se) else "", int(n)))
        else:
            ax.text(.5, .5, "No usable data", ha="center", transform=ax.transAxes)
        ax.axhline(0, color="gray", lw=.6)
        ax.axvspan(ELECTRIC_START, ELECTRIC_END, color="gray", alpha=.12)
        ax.axvline(GLUTAMATE_START, ls=":", color="gray", lw=.9)
        ax.set_title("Electrical baseline (10–28 s)" if event == "electric" else "Glutamate baseline (65–88 s)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Fluorescence relative to own baseline (z)")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
    fig.suptitle(f"Untitled99 | GSC38 {cell_type.capitalize()}s | CNQX + AP5 vs untreated", fontsize=14)
    fig.tight_layout()
    base = f"Untitled99_{cell_type}_treated_vs_untreated"
    fig.savefig(out_dir / f"{base}.png", dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)
    with (out_dir / f"{base}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event", "condition", "time_sec", "mean_z", "sem_z", "n_recordings_at_time"])
        w.writerows(csvrows)
    print(f"SAVED: {out_dir / (base + '.png')}")


def _four_group_overlay(records, out_dir):
    """Mandatory four-curve comparisons, with explicit missing-group reporting.

    One curve per cell type × condition. A curve is the equal-weight average of
    recording means; each cell is baseline-z-normalized before averaging.
    """
    labels = {
        ("control", "neuron"): "Neurons · untreated (18 Nov)",
        ("cnqx", "neuron"): "Neurons · CNQX + AP5 (16 Nov)",
        ("control", "tumor"): "GSC38 tumor · untreated (18 Nov)",
        ("cnqx", "tumor"): "GSC38 tumor · CNQX + AP5 (16 Nov)",
    }
    colors = {
        ("control", "neuron"): "#8B0000", ("cnqx", "neuron"): "#E57373",
        ("control", "tumor"): "#176B35", ("cnqx", "tumor"): "#74B87A",
    }
    keys = list(labels)
    loaded = {}
    for event in ("electric", "glutamate"):
        for condition, cell_type in keys:
            subset = [r for r in records if r["metadata"]["condition"] == condition]
            recs, intervals = _daily_group_statistics(subset, cell_type, event)
            loaded[event, condition, cell_type] = (recs, intervals)
    audit = out_dir / "Untitled99_four_group_counts.csv"
    with audit.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["event", "condition", "cell_type", "n_recordings", "n_cells_across_recordings"])
        for event in ("electric", "glutamate"):
            for condition, cell_type in keys:
                recs, _ = loaded[event, condition, cell_type]
                writer.writerow([event, condition, cell_type, len(recs), sum(row[3] for row in recs)])
                print(f"FOUR-CURVE CHECK {event:9s} {labels[condition, cell_type]}: "
                      f"{len(recs)} recordings, {sum(row[3] for row in recs)} cells")

    missing = [(event, labels[c, t]) for event in ("electric", "glutamate")
               for c, t in keys if not loaded[event, c, t][0]]
    if missing:
        print("\nERROR: Untitled99 four-curve overlay NOT generated. Missing:")
        for event, label in missing:
            print(f"  {event}: {label}")
        print(f"Inspect {out_dir / 'recording_manifest.csv'} and {audit}.")
        print("The exporter does not invent a missing curve. Check whether Step 1 "
              "saved trace CSVs for both acquisition directories.")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True)
    output_rows = []
    for ax, event in zip(axes, ("electric", "glutamate")):
        items = [row for c, t in keys for row in loaded[event, c, t][0]]
        intervals = [dt for c,t in keys for dt in loaded[event, c, t][1]]
        dt = max(0.05, min(intervals) if intervals else 0.5)
        grid = np.arange(min(row[0][0] for row in items),
                         max(row[0][-1] for row in items) + dt * .1, dt)
        for condition, cell_type in keys:
            recs, _ = loaded[event, condition, cell_type]
            matrix = np.asarray([np.interp(grid, t, curve, left=np.nan, right=np.nan)
                                 for t, curve, _, _ in recs], dtype=float)
            count = np.isfinite(matrix).sum(axis=0)
            mean = np.divide(np.nansum(matrix, axis=0), count,
                             out=np.full(grid.size, np.nan), where=count > 0)
            difference = np.where(np.isfinite(matrix), matrix - mean, 0.)
            variance = np.divide(np.sum(difference ** 2, axis=0), count - 1,
                                 out=np.full(grid.size, np.nan), where=count > 1)
            sem = np.sqrt(variance / np.maximum(count, 1))
            color = colors[condition, cell_type]
            ax.plot(grid, mean, color=color, linewidth=2.3,
                    linestyle="--" if condition == "cnqx" else "-",
                    label=f"{labels[condition, cell_type]} (n={len(recs)})")
            ax.fill_between(grid, mean - sem, mean + sem, color=color, alpha=0.13)
            for ti, mu, se, n in zip(grid, mean, sem, count):
                output_rows.append([event, condition, cell_type, ti, mu,
                                    se if np.isfinite(se) else "", int(n)])
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvspan(ELECTRIC_START, ELECTRIC_END, color="0.65", alpha=0.13)
        ax.axvline(GLUTAMATE_START, color="0.5", lw=0.9, linestyle=":")
        ax.grid(alpha=0.18)
        ax.set_title("Electrical baseline (10–28 s)" if event == "electric"
                     else "Glutamate baseline (65–88 s)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Fluorescence / own baseline noise (z-score)")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Untitled99 | GSC38: CNQX + AP5 vs untreated | four-group overlay\n"
                 "Mean of recordings ± SEM", fontsize=13)
    fig.tight_layout()
    png = out_dir / "Untitled99_FOUR_CURVES_neurons_tumors_treated_untreated.png"
    fig.savefig(png, dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)
    with (out_dir / "Untitled99_FOUR_CURVES_data.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event", "condition", "cell_type", "time_sec", "mean_z", "sem_z", "n_recordings_at_time"])
        w.writerows(output_rows)
    print(f"FOUR-CURVE COMPARISON SAVED: {png}")
    return True

def export_daily_comparisons(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise SystemExit(f"Analysis folder does not exist: {output_dir}")

    summary_dir = output_dir / "Untitled99_combined_comparison"
    summary_dir.mkdir(exist_ok=True)
    groups = defaultdict(list)
    paths = sorted(output_dir.rglob("*_traces.csv"))
    # Match the raw fluorescence trace only; exclude the companion z-score file.
    # For older versions, accept suffixes after the recording folder name.
    paths = [p for p in paths if not p.name.lower().endswith("_zscore_traces.csv")
             and summary_dir not in p.parents]
    print(f"Found {len(paths)} per-recording trace CSVs in {output_dir}", flush=True)

    with (summary_dir / "recording_manifest.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "trace_csv", "status", "date", "cell_line", "field_of_view",
            "condition", "recording", "detail",
        ])
        for path in paths:
            relative = path.relative_to(output_dir)
            # The experimental conditions are defined by the SOURCE FOLDERS.
            # These two acquisition days must be compared together, rather
            # than being separated into date-specific figures.
            condition, acquisition_date, classification_detail = identify_experiment_group(path, output_dir)
            if condition is None:
                writer.writerow([relative, "skipped", "", "", "", "", "", classification_detail])
                continue
            meta = {"date": EXPERIMENT_NAME, "cell_line": EXPERIMENT_CELL_LINE,
                    "fov": path.parent.name, "condition": condition,
                    "recording": path.parent.name, "acquisition_date": acquisition_date}
            fields = [meta[k] for k in ("date", "cell_line", "fov", "condition", "recording")]
            if re.search(r"copy$|bad[ _]*glia|\bbroke\b", meta["recording"], re.IGNORECASE):
                writer.writerow([relative, "skipped", *fields, "Filename marked copy or failed recording"])
                continue
            try:
                traces = _read_numeric_trace_csv(path)
                times = traces["time_sec"]
                if len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                    raise ValueError("Expected at least three strictly increasing finite time points")
                means = {
                    (cell_type, event): _recording_mean_z(traces, cell_type, event)
                    for cell_type in ("neuron", "tumor")
                    for event in ("electric", "glutamate")
                }
                means["tumor", "electric_responders"] = _recording_mean_z(
                    traces, "tumor", "electric_responders"
                )
                if not any(count for _, count, _ in means.values()):
                    raise ValueError("No neuron or whole-tumor traces with a usable baseline")
            except (OSError, ValueError, csv.Error) as exc:
                writer.writerow([relative, "skipped", *fields, str(exc)])
                continue
            groups[meta["date"]].append({
                "metadata": meta, "times": times, "means": means, "trace_csv": relative,
            })
            writer.writerow([relative, "included", *fields, classification_detail])

    with (summary_dir / "electrical_tumor_responders.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "condition", "trace_csv", "responding_cells", "eligible_cells"])
        for date, records in sorted(groups.items()):
            for record in records:
                _, responding, eligible = record["means"]["tumor", "electric_responders"]
                writer.writerow([date, record["metadata"]["condition"],
                                 record["trace_csv"], responding, eligible])

    included = sum(len(records) for records in groups.values())
    print(f"Included {included} recordings and skipped {len(paths) - included}.")
    if not included:
        raise SystemExit(f"No usable Untitled99 traces. Inspect {summary_dir / 'recording_manifest.csv'}")
    for condition, display in (("control", "UNTREATED (261118)"), ("cnqx", "CNQX + AP5 (261116)")):
        subset = [r for rr in groups.values() for r in rr if r["metadata"]["condition"] == condition]
        print(f"\n{display}: {len(subset)} accepted recordings")
        for cell_type in ("neuron", "tumor"):
            nrecordings = sum(r["means"][cell_type, "electric"][1] > 0 for r in subset)
            ncells = sum(r["means"][cell_type, "electric"][1] for r in subset)
            print(f"  {cell_type}: {nrecordings} recordings, {ncells} cells")
    if not any(r["metadata"]["condition"] == "control" for rr in groups.values() for r in rr) or not any(r["metadata"]["condition"] == "cnqx" for rr in groups.values() for r in rr):
        print("WARNING: A treatment group is missing. Check the manifest and Step 1 output folders.")
    all_records = [r for subset in groups.values() for r in subset]
    _four_group_overlay(all_records, summary_dir)
    for date, records in sorted(groups.items()):
        conditions = {r["metadata"]["condition"] for r in records}
        if len(conditions) < 2:
            print(f"WARNING: Untitled99 has only {next(iter(conditions)).upper()} usable traces; "
                  "the plot cannot compare both conditions.")
        for cell_type in ("neuron", "tumor"):
            for event in ("electric", "glutamate"):
                counts = {
                    condition: sum(
                        r["means"][cell_type, event][1] > 0 for r in records
                        if r["metadata"]["condition"] == condition
                    )
                    for condition in ("control", "cnqx")
                }
                print(f"{date} {event}, {cell_type}: "
                      f"Untreated {counts['control']}, CNQX+AP5 {counts['cnqx']} recordings")
        _write_daily_comparison(records, summary_dir / date, date)
        _write_celltype_comparison(records, summary_dir, "neuron")
        _write_celltype_comparison(records, summary_dir, "tumor")
        lines = {r["metadata"]["cell_line"] for r in records}
        if len(lines) > 1:
            for line in sorted(lines):
                selected = [r for r in records if r["metadata"]["cell_line"] == line]
                _write_daily_comparison(selected, summary_dir / date, date, line)

    if not groups:
        raise SystemExit(f"No usable Untitled99 trace CSVs. See {summary_dir / 'recording_manifest.csv'}")
    print(f"Daily comparisons: {summary_dir}")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Existing analysis folder containing recording subfolders")
    args = parser.parse_args(argv)
    export_daily_comparisons(args.output_dir)


if __name__ == "__main__":
    # Code pasted into a notebook cell inherits the kernel's launch arguments.
    # IPython %run sets sys.argv[0] to the script name and passes script arguments.
    main([] if Path(sys.argv[0]).name == "ipykernel_launcher.py" else None)
