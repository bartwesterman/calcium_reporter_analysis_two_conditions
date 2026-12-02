# Red-neuron / green-tumor calcium-imaging analysis

This repository describes a two-stage workflow for analysing live-cell calcium-imaging experiments in which **neurons carry a red fluorescent reporter** and **tumor cells carry a green fluorescent reporter**.

<img src="figures/Workflow_overview2.jpg"
     alt="Red-to-green bleed-through correction"
     width="800">
     
The acquisition design assumes an **electrical stimulus at approximately 30–35 s** followed by a **glutamate stimulus around 90–100 s**.

## Getting started

**New user? Start here:** [**Anaconda + Jupyter environment setup →**](SETUP.md)

The short setup guide explains how to create a dedicated Anaconda environment, install all required Python packages, register the environment in Jupyter, and start Jupyter Notebook.

By default, keep the complete repository in `C:\\Users\\<your-user-name>\\calcium_reporter_analysis_two_conditions\\` so that scripts, figures, notebooks and other project source files are collected in one location.

After installation:

1. edit the input and output paths in the **USER SETTINGS** section of `scripts/step1_red_green_calcium_quantification.py`;
2. run **Step 1** to quantify the red/green time-lapse recordings and generate trace files;
3. run `scripts/step2_gsc38_cnqx_ap5_comparison.py` for the downstream comparison and summary plots.

> [!TIP]
> If this is your first time using the repository, follow [SETUP.md](SETUP.md) before running either script. No GPU is required.

The workflow addresses several practical problems:

1. red neuronal fluorescence can bleed into the green tumor channel;
2. cells can drift during time-lapse acquisition;
3. whole-cell tumor averages can miss spatially restricted subcellular responses;
4. fluorescence traces can show a substantial slow downward baseline drift;
5. event strength should be expressed relative to baseline noise as well as in absolute signal units;
6. multiple fields of view need to be combined without counting several derived ROIs from the same tumor cell as independent observations.

The analysis is therefore separated into:

- **Stage 1 — raw image quantification**
- **Stage 2 — trace normalization and cell-line summarization**

> GitHub math note: inline mathematics uses `$...$`; multiline display equations use GitHub's fenced `math` blocks.

---

## Experimental concept

Two fluorescence channels are recorded simultaneously:

- **red:** neuronal calcium reporter;
- **green:** tumor-cell reporter.

The image-processing workflow extracts:

- whole-neuron fluorescence traces;
- whole-tumor-cell fluorescence traces;
- subcellular tumor hotspot traces around the electrical event;
- subcellular tumor hotspot traces around the glutamate event;
- top-percentile tumor response traces as a backup for small/diffuse responses;
- neuron–tumor temporal correlations around the electrical event.

---

## Software

| Step | Main packages | Purpose |
|---|---|---|
| ND2 reading | `nd2`, `dask`, `numpy` | lazy access to Nikon ND2 time series and metadata |
| AVI/TIFF reading | `opencv-python-headless`, `tifffile`, `numpy` | alternative image formats |
| Registration | `opencv-python-headless`, `numpy` | phase-correlation drift estimation and affine translation |
| Segmentation | `scikit-image`, `scipy`, `numpy` | Gaussian filtering, Otsu thresholding, morphology, distance transform and watershed |
| Red→green correction | `numpy` | spectral bleed-through estimation and subtraction |
| Hotspot detection | `numpy`, `scikit-image`, `scipy` | pixel-wise response maps and connected responsive regions |
| Trace z-scoring | `numpy` | robust MAD-based normalization |
| QC images / plots | `matplotlib`, `opencv-python-headless` | static plots and annotated summary movies |
| CSV / Excel output | Python `csv`, `openpyxl` | trace tables, metrics and combined workbook |
| Downstream profile analysis | `numpy`, `matplotlib` | baseline correction, normalization, classification, averaging and SEM |

No GPU is required.

**Installation:** see [SETUP.md](SETUP.md) for a short Anaconda/Jupyter setup guide.

---

# Stage 1 — raw image quantification

## Registration

Small translational movement can create false fluorescence changes at cell borders. Registration estimates a frame displacement

```math
(\Delta x,\Delta y)
```

between the reference image and each moving frame using OpenCV phase correlation. The inverse translation is then applied to align the frame.

---

## Segmentation

Neurons and tumor cells are segmented independently using:

1. intensity rescaling;
2. Gaussian filtering;
3. Otsu thresholding;
4. removal of small objects and holes;
5. morphological closing;
6. distance transform;
7. watershed separation;
8. minimum/maximum area filtering.

The segmentation is deliberately transparent and should always be checked using the saved QC images.

---

## Red→green spectral correction

Red neuronal fluorescence can contaminate the green acquisition channel. The corrected green fluorescence is

```math
G_{\mathrm{corr}}(t,p)
=
G_{\mathrm{raw}}(t,p)
-
\alpha
\left[
R_{\mathrm{raw}}(t,p)
-
R_{\mathrm{background}}
\right]
```

where $t$ is time, $p$ is pixel position and $\alpha$ is the red→green bleed-through coefficient.

In automatic mode the coefficient is estimated from strongly red-responsive pixels around the electrical stimulus:

```math
r_p
=
\frac{\Delta G_p}{\Delta R_p}
```

A lower/central percentile of these ratios is used to reduce inflation caused by genuine overlapping green tumor responses. An experimentally measured red-only calibration can instead be supplied manually.

### Illustrative effect of spectral correction

<img src="figures/workflow_step_1.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">


---

## Pixel-wise response maps

For every pixel, the maximum response is compared with its pre-event baseline:

```math
\Delta_p
=
F_{p,\mathrm{response,max}}
-
\bar{F}_{p,\mathrm{baseline}}
```

and

```math
z_p
=
\frac{\Delta_p}
{\max\left(\sigma_{p,\mathrm{baseline}},\sigma_{\mathrm{floor}}\right)}
```

Pixels with a sufficiently high event $z$-value are grouped into connected regions inside each segmented tumor cell.

This allows small responsive subregions to be detected even when averaging over the complete tumor cell would dilute the response.

---

## Robust event z-score

For time-series comparison, the workflow uses a robust baseline z-score:

```math
z(t)
=
\frac{
F(t)-\mathrm{median}\left(F_{\mathrm{baseline}}\right)
}{
1.4826\,
\mathrm{MAD}\left(F_{\mathrm{baseline}}\right)
}
```

with

```math
\mathrm{MAD}(x)
=
\mathrm{median}
\left(
\left|
x-\mathrm{median}(x)
\right|
\right)
```

The factor 1.4826 converts MAD to a robust estimate comparable to the standard deviation for approximately normally distributed noise.

At the image-analysis stage, a tumor hotspot is considered positive when the configured z-threshold is reached for the required number of consecutive frames in the response window. The current default is $z\geq3$ for at least two consecutive frames.

---

# Stage 2 — trace normalization and cell-line summarization

## Guarded baseline correction

The exported `*_traces.csv` files are analysed separately so that normalization can be modified without repeating image registration and segmentation.

A central problem is the gradual decline in fluorescence during the recording. A conventional centered moving average can distort the 30-s response because future peak values can influence the estimated pre-response baseline.

The downstream analysis therefore uses a **guarded moving-average baseline**.

---

## Causal baseline before the first response

Before the electrical-response interval, the baseline is calculated using current and preceding points only:

```math
B_i
=
\frac{1}{n_i}
\sum_{j=\max(0,i-w+1)}^{i}
F_j
```

with a default window size of $w=9$ points.

Because this is causal, the upcoming electrical peak cannot influence the pre-stimulation baseline.

---

## Protect the electrical-response interval

The default protected interval is 28–40 s.

Response values inside this interval are excluded from slow-trend estimation. The baseline is bridged between the points on either side:

```math
B(t)
=
B_L
+
\left(B_R-B_L\right)
\frac{t-t_L}{t_R-t_L}
```

This preserves the electrical response while still estimating the underlying slow drift.

---

## Quiet-region peak exclusion

Transient peaks in the quiet interval can also distort the slow trend.

A point is considered a candidate peak when

```math
r_i
>
\mathrm{median}(r)
+
3\sigma_{\mathrm{quiet}}
```

and is excluded from estimation of the slow baseline trend.

---

## Freeze the baseline during the second response

For the second protected interval, 80–100 s, the baseline is frozen at the final pre-response level:

```math
B(t)
=
B(t_{\mathrm{pre}})
\qquad
80\leq t\leq100
```

This prevents a post-response slope from being subtracted from the glutamate response.

---

## Subtract the baseline and anchor the corrected trace

First,

```math
F_{\mathrm{residual}}(t)
=
F_{\mathrm{raw}}(t)-B(t)
```

The residual is then anchored using the median of non-peak points in the quiet region:

```math
F_{\mathrm{corr}}(t)
=
F_{\mathrm{raw}}(t)
-
B(t)
-
A_{\mathrm{quiet}}
```

This is the principal operation that converts a strongly declining raw baseline into an approximately flat corrected baseline while preserving event-related peaks.

### Illustrative guarded baseline correction

The example deliberately contains a pronounced downward fluorescence drift. The estimated baseline follows the slow trend while the response windows remain protected.

<img src="figures/workflow_step_2.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">

### Baseline subtraction and quiet anchoring

The estimated baseline is then subtracted and the residual is anchored using a quiet interval.

<img src="figures/workflow_step_3.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">


---

## Optional floor during the second response

The initial corrected baseline is

```math
F_{\mathrm{initial}}
=
\mathrm{median}
\left[
F_{\mathrm{corr}}(t)
\right]_{0-20\,\mathrm{s}}
```

During 80–100 s the corrected trace can optionally be floored:

```math
F_{\mathrm{corr}}(t)
=
\max
\left[
F_{\mathrm{corr}}(t),
F_{\mathrm{initial}}
\right]
```

This prevents the corrected glutamate-period trace from being pushed artificially below its initial baseline.

---

## Response metrics

### Absolute electrical-response delta

For an already corrected trace:

```math
\bar{F}_{\mathrm{baseline}}
=
\mathrm{mean}
\left[
F_{\mathrm{corr}}(t)
\right]_{0-20\,\mathrm{s}}
```

The electrical peak is

```math
F_{\mathrm{peak}}
=
\max
\left[
F_{\mathrm{corr}}(t)
\right]_{25-35\,\mathrm{s}}
```

and therefore

```math
\Delta F
=
F_{\mathrm{peak}}
-
\bar{F}_{\mathrm{baseline}}
```

The current whole-tumor response classification is

```math
\boxed{\Delta F\geq5}
```

One tested case corresponds to one `tumorN_whole` trace.

The threshold of 5 is an **absolute signal-unit threshold** and should be validated for the instrument, reporter and acquisition settings used in each study.

---

### Response-to-noise score

The baseline noise is

```math
\sigma_{\mathrm{baseline}}
=
\mathrm{SD}
\left[
F_{\mathrm{corr}}(t)
\right]_{0-20\,\mathrm{s}}
```

and the response-to-noise score is

```math
S
=
\frac{\Delta F}
{\sigma_{\mathrm{baseline}}}
```

The earlier noise-adaptive criterion corresponds to

```math
\Delta F
\geq
3\sigma_{\mathrm{baseline}}
```

or equivalently

```math
S\geq3
```

The absolute $\Delta F\geq5$ criterion and the noise-normalized criterion answer different questions and are intentionally retained separately.

---

## Display normalization

For comparing temporal profile shape, a corrected trace can be scaled to 0–1:

```math
y_{\mathrm{norm}}(t)
=
\frac{
y_{\mathrm{corr}}(t)-\min\left(y_{\mathrm{corr}}\right)
}{
\max\left(y_{\mathrm{corr}}\right)-\min\left(y_{\mathrm{corr}}\right)
}
```

This transformation is used for visualization and profile averaging. It is **not** the biological response threshold and should not be confused with $\Delta F$ or the robust z-score.

### Display normalization versus event z-score

These two transformations have different purposes: 0–1 normalization compares temporal profile shape, whereas the z-score expresses event magnitude relative to baseline noise.

<img src="figures/workflow_step_4.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">

<img src="figures/workflow_step_5.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">


---

## Cell-line average profiles

Individual profiles are interpolated onto a common time grid.

At each time point,

```math
\bar{F}(t)
=
\frac{1}{n(t)}
\sum_{i=1}^{n(t)}F_i(t)
```

and

```math
\mathrm{SEM}(t)
=
\frac{\mathrm{SD}(t)}
{\sqrt{n(t)}}
```

The cell-line profile is therefore shown as mean $\pm$ SEM.

<img src="figures/workflow_step_6.jpg"
     alt="Red-to-green bleed-through correction"
     width="500">

By default, the model-level average uses **whole-cell tumor traces**, rather than hotspot or top-percentile traces, so that one biological cell is not counted multiple times.

---

## Positive-response summary

For each cell-line model,

```math
f_{\mathrm{positive}}
=
\frac{N_{\mathrm{positive}}}
{N_{\mathrm{tested}}}
```

and

```math
\%\mathrm{positive}
=
100
\times
f_{\mathrm{positive}}
```

The downstream analysis reports both tumor-profile-level and field-of-view-level summaries.

---

## Conceptual distinction between the normalized quantities

The workflow deliberately keeps three scales separate:

| Quantity | Purpose |
|---|---|
| **Absolute corrected response $\Delta F$** | response magnitude in acquisition units |
| **Noise-normalized z or response/noise score** | response relative to baseline variability |
| **0–1 normalized trace** | comparison of temporal profile shape and cell-line averaging |

A display normalization should therefore not be used as if it were an absolute biological response threshold.

---

# Quality control

This pipeline is intended as an automated first-pass quantification workflow, not as a substitute for visual QC.

Recommended checks are:

1. inspect segmentation boundaries;
2. inspect the event maps for spatially plausible responses;
3. confirm red/green channel identification;
4. verify the red→green bleed-through coefficient;
5. compare whole-cell and hotspot traces;
6. inspect both protected response windows;
7. confirm that slow baseline correction removes drift without generating artificial peaks;
8. validate whether $\Delta F=5$ is appropriate for the acquisition conditions.

A red-only control is preferable for final calibration of the bleed-through coefficient.

---

# Test data and scripts

The repository is intended to contain:

- `scripts/quantify_red_green_timelapse_hotspots_nd2_v12_resume.py`
- `scripts/plot_nd2_individual_average_and_positive_table.py`
- two synthetic `*_traces.csv` files for a reproducible downstream test.

The synthetic examples contain a deliberate downward baseline drift. One example contains clear electrical tumor responses, whereas the other contains smaller responses. They are intended to test baseline correction, response classification and model averaging without distributing experimental microscopy data.

A typical test run should identify 2 positive whole-cell tumor profiles among 4 tested profiles in the synthetic GSC38 example, corresponding to 50%.

---

## Disclaimer

The example data are synthetic and provided only to verify that the downstream software executes and produces the expected output structure. Biological conclusions should be based on validated experimental data and appropriate QC.
