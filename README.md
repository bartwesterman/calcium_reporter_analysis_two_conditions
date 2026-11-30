# calcium_reporter_analysis_two_conditions
Real time calcium signal measurement in neurons and tumor cells
# Red-neuron / green-tumor calcium-imaging analysis

This repository provides a two-stage workflow for analysing live-cell calcium-imaging experiments in which **neurons carry a red fluorescent reporter** and **tumor cells carry a green fluorescent reporter**. The acquisition design assumes an **electrical stimulus at approximately 30–35 s** followed by a **glutamate stimulus around 90–100 s**.

The workflow was designed to address several recurring problems in these experiments: spectral bleed-through from the red neuronal reporter into the green tumor channel, image drift, small subcellular tumor responses that are diluted by whole-cell averaging, gradual fluorescence baseline decay, and the need to combine multiple fields of view without counting several derived regions from one tumor cell as independent observations.

The analysis is therefore separated into two stages:

**Stage 1 — image quantification:** ND2/AVI/TIFF movies are registered, segmented, corrected for red→green bleed-through, analysed for whole-cell and subcellular responses, and exported as numerical traces.

**Stage 2 — trace normalization and model-level analysis:** exported traces are corrected for slow baseline drift, classified for electrical responsiveness, normalized for profile-shape comparison, and combined into cell-line averages.

## Repository structure

```text
red_green_calcium_pipeline_github/
├── README.md
├── requirements.txt
├── scripts/
│   ├── quantify_red_green_timelapse_hotspots_nd2_v12_resume.py
│   └── plot_nd2_individual_average_and_positive_table.py
└── example_data/
    └── 251005/
        └── GSC38/
            ├── example_positive/
            │   └── example_positive_traces.csv
            └── example_low/
                └── example_low_traces.csv
```

## Stage 1: raw image analysis

The main image-processing script is:

[`scripts/quantify_red_green_timelapse_hotspots_nd2_v12_resume.py`](scripts/quantify_red_green_timelapse_hotspots_nd2_v12_resume.py)

Nikon ND2 files are read using `nd2` and `dask`. AVI and TIFF inputs are also supported using OpenCV and `tifffile`.

### Image registration

Small translational movement can produce false fluorescence changes at cell borders. Frame-to-frame shifts are estimated using OpenCV phase correlation and the inverse translation is applied to align each frame to the reference.

### Segmentation

Neurons and tumor cells are segmented independently using intensity rescaling, Gaussian filtering, Otsu thresholding, morphology, distance transform and watershed separation.

The segmentation is deliberately transparent and should always be checked using the saved QC images.

### Red→green spectral correction

Red neuronal fluorescence can contaminate the green acquisition channel. The corrected green fluorescence is

\[
G_{\mathrm{corr}}(t,p)
=
G_{\mathrm{raw}}(t,p)
-
\alpha
\left[
R_{\mathrm{raw}}(t,p)-R_{\mathrm{background}}
\right]
\]

where \(t\) is time, \(p\) is pixel position and \(\alpha\) is the red→green bleed-through coefficient.

In automatic mode the coefficient is estimated from strongly red-responsive pixels around the electrical stimulus:

\[
r_p=\frac{\Delta G_p}{\Delta R_p}
\]

A lower/central percentile of these ratios is used to reduce inflation caused by genuine overlapping green tumor responses. An experimentally measured red-only calibration can instead be supplied manually.

### Pixel-wise response maps

For every pixel, the maximum response is compared with its pre-event baseline:

\[
\Delta_p
=
F_{p,\mathrm{response,max}}
-
\bar F_{p,\mathrm{baseline}}
\]

and

\[
z_p
=
\frac{\Delta_p}
{\max(\sigma_{p,\mathrm{baseline}},\sigma_{\mathrm{floor}})}
\]

Connected z-positive regions inside segmented tumor cells are retained as candidate subcellular hotspots.

This enables detection of small spatially restricted responses that may disappear when the entire tumor cell is averaged.

### Robust trace z-score

Event traces are additionally normalized relative to baseline variability:

\[
z(t)
=
\frac{
F(t)-\operatorname{median}(F_{\mathrm{baseline}})
}{
1.4826\,\operatorname{MAD}(F_{\mathrm{baseline}})
}
\]

with

\[
\operatorname{MAD}(x)
=
\operatorname{median}
\left(
|x-\operatorname{median}(x)|
\right)
\]

By default, an image-level hotspot is considered positive when \(z\ge3\) for at least two consecutive frames inside the response window.

Typical output includes:

```text
<sample>_traces.csv
<sample>_zscore_traces.csv
<sample>_hotspot_metrics.csv
<sample>_red_to_green_correction.csv
<sample>_segmentation_hotspots.png
<sample>_event_maps.png
<sample>_all_traces.png
<sample>_summary_panel.avi
.analysis_complete
```

## Stage 2: guarded baseline normalization

The downstream script is:

[`scripts/plot_nd2_individual_average_and_positive_table.py`](scripts/plot_nd2_individual_average_and_positive_table.py)

The main input is the wide `*_traces.csv` file generated during Stage 1. Typical columns are:

```text
time_sec
neuron1
neuron2
tumor1_whole
tumor2_whole
tumor1_hotspot_electric
tumor1_top5pct_electric
...
```

Whole-cell tumor traces (`tumorN_whole`) are used as the default independent tumor observations. Hotspots and top-percentile regions are derived measurements from the same cells and are therefore not counted as separate cells in model-level summaries.

### Correcting downward baseline drift

Fluorescence traces frequently show a pronounced downward baseline over the recording. A conventional centered moving average can distort the 30-s response because future peak values influence the pre-response baseline.

The workflow therefore uses a guarded baseline.

Before the first response, a trailing or causal moving average is used:

\[
B_i
=
\frac{1}{n_i}
\sum_{j=\max(0,i-w+1)}^{i}
F_j
\]

with \(w=9\) points by default.

The first response window, 28–40 s, is excluded from baseline estimation and bridged by interpolation:

\[
B(t)
=
B_L
+
(B_R-B_L)
\frac{t-t_L}{t_R-t_L}
\]

The second response window, 80–100 s, is treated differently. The baseline is frozen at the final pre-response level:

\[
B(t)=B(t_{\mathrm{pre}})
\qquad 80\leq t\leq100
\]

This prevents a post-response slope from being subtracted from the glutamate response.

The corrected trace is then

\[
F_{\mathrm{residual}}(t)
=
F_{\mathrm{raw}}(t)-B(t)
\]

followed by quiet-region anchoring:

\[
F_{\mathrm{corr}}(t)
=
F_{\mathrm{raw}}(t)-B(t)-A_{\mathrm{quiet}}
\]

This is the principal operation that converts the declining raw baseline into an approximately flat baseline while preserving the responses around 30 s and 90 s.

## Electrical-response classification

For each corrected whole-cell tumor profile:

\[
\bar F_{\mathrm{baseline}}
=
\operatorname{mean}
[F_{\mathrm{corr}}(t)]_{0-20s}
\]

\[
F_{\mathrm{peak}}
=
\max
[F_{\mathrm{corr}}(t)]_{25-35s}
\]

and

\[
\Delta F
=
F_{\mathrm{peak}}
-
\bar F_{\mathrm{baseline}}
\]

The current absolute response criterion is

\[
\boxed{\Delta F\ge5}
\]

One tested case corresponds to one `tumorN_whole` trace.

A separate response-to-noise score is also retained:

\[
S
=
\frac{\Delta F}{\sigma_{\mathrm{baseline}}}
\]

The absolute \(\Delta F\) threshold and noise-normalized score are deliberately kept separate.

## 0–1 normalization for profile comparison

For visual comparison and averaging of profile shape:

\[
y_{\mathrm{norm}}(t)
=
\frac{
y_{\mathrm{corr}}(t)-\min(y_{\mathrm{corr}})
}{
\max(y_{\mathrm{corr}})-\min(y_{\mathrm{corr}})
}
\]

This is a display/profile transformation and is **not** used as the absolute biological response threshold.

## Cell-line averages

Corrected and normalized profiles are interpolated onto a common time grid. The cell-line mean is

\[
\bar F(t)
=
\frac{1}{n(t)}
\sum_{i=1}^{n(t)}F_i(t)
\]

with

\[
\operatorname{SEM}(t)
=
\frac{\operatorname{SD}(t)}{\sqrt{n(t)}}
\]

so model profiles are shown as mean \(\pm\) SEM.

The downstream analysis creates, among other files:

```text
individual_profiles/
average_profiles/
ranked_compilations/
cell_line_positive_response_summary.csv
tumor_profile_positive_response_details.csv
cell_line_positive_field_summary.csv
nd2_profile_dataset_report.csv
```

## Installation

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Main packages include:

```text
numpy
matplotlib
opencv-python-headless
tifffile
nd2
dask
scipy
scikit-image
openpyxl
```

If running inside Jupyter, installing through the active Python interpreter avoids environment mismatches:

```python
import sys
!"{sys.executable}" -m pip install -r requirements.txt
```

## Quick test

Two synthetic trace files are included:

[`example_positive_traces.csv`](example_data/251005/GSC38/example_positive/example_positive_traces.csv)

[`example_low_traces.csv`](example_data/251005/GSC38/example_low/example_low_traces.csv)

Both contain a deliberately declining fluorescence baseline. The first contains clear electrical tumor responses, whereas the second contains smaller responses.

Run from the repository root:

```bash
python scripts/plot_nd2_individual_average_and_positive_table.py
```

The example has been validated with the supplied script and gives:

```text
GSC38
Positive whole-cell tumor profiles: 2
Tested whole-cell tumor profiles:   4
Positive fraction:                  2/4
Positive percentage:                50.0%
Threshold:                          ΔF ≥ 5
```

These synthetic files test the **trace-normalization and model-summary stage only**. ND2 reading, registration, segmentation, bleed-through correction and hotspot detection require genuine image data.

## Running on real extracted traces

### Windows PowerShell

```powershell
$env:ND2_EXTRACTED_ROOT="D:\path\to\automatic_red_green_quantification_nd2"
python scripts\plot_nd2_individual_average_and_positive_table.py
```

### Linux/macOS

```bash
export ND2_EXTRACTED_ROOT="/path/to/automatic_red_green_quantification_nd2"
python scripts/plot_nd2_individual_average_and_positive_table.py
```

## Running the full ND2 pipeline

```bash
python scripts/quantify_red_green_timelapse_hotspots_nd2_v12_resume.py \
    --nd2-root "/path/to/raw_nd2_root" \
    --output-dir "/path/to/automatic_red_green_quantification_nd2"
```

The v12 script can resume interrupted analyses. Completed fields are skipped, partial fields can be reprocessed, and `.analysis_complete` markers identify successfully completed fields.

## Interpretation

Three quantitative scales are deliberately kept separate:

| Quantity | Purpose |
|---|---|
| Absolute corrected \(\Delta F\) | response magnitude in acquisition units |
| Robust z-score / response-to-noise score | response relative to baseline variability |
| 0–1 normalized trace | comparison of temporal profile shape |

These should not be interchanged.

## Quality control

This pipeline is intended as an automated first-pass workflow. Before using results biologically, inspect segmentation, event maps, channel assignment, spectral-correction coefficients and response profiles. The absolute \(\Delta F=5\) threshold is instrument- and experiment-dependent and should be validated for the acquisition conditions used.

The included example data are synthetic and are provided only to verify that the software executes and produces the expected output structure.
