"""
STEP 1 OF 2
Automatic red/green live-cell calcium-imaging quantification
============================================================

Purpose
-------
Quantify time-lapse microscopy in which:
    - neurons carry a RED fluorescent reporter
    - tumor/cancer cells carry a GREEN fluorescent reporter
    - electrical stimulation occurs at 30-35 s
    - glutamate stimulation starts at ~90 s

The script extracts:
    1. whole-neuron traces
    2. whole-tumor-cell traces
    3. subcellular tumor hotspot traces around the 30-s event
    4. subcellular tumor hotspot traces around the 90-s event
    5. top-percentile tumor response traces as a backup for tiny/diffuse events
    6. neuron-tumor temporal correlation around the 30-s response

Supported input
---------------
A. All AVI files in AVI_DIR
B. Selected AVI/TIFF files via a Windows file picker
C. One multiframe RGB TIFF / OME-TIFF
D. A sequence of single-frame RGB TIFFs
E. Separate grayscale red + green TIFF stacks via PAIRED_TIFFS

Important
---------
This is intended as an automated first-pass pipeline. Always inspect the
segmentation/hotspot QC images. The script deliberately saves raw traces so
that questionable segmentations can be reanalysed without changing the source
movie.

No PDF files are generated.
"""

from pathlib import Path

SCRIPT_VERSION = "2026-11-26-v16-Untitled99-GSC38-two-folder-comparison"
from collections import defaultdict, deque
import argparse
import csv
import math
import re
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="skimage")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile

try:
    import nd2 as nd2lib
except ImportError:
    nd2lib = None

from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu

try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None


# =====================================================================
# USER SETTINGS
# =====================================================================

# ---------------------------------------------------------------------
# DEFAULT INPUT: recursively scan Nikon ND2 files
# ---------------------------------------------------------------------

# Untitled99: the two acquisition folders are compared across dates.
# Treatment identity is taken from the SOURCE FOLDER, not individual ND2 names.
EXPERIMENT_NAME = "Untitled99"
EXPERIMENT_CELL_LINE = "GSC38"
ND2_TREATMENT_DIRS = {
    "cnqx": Path(r"E:\261116 GSC38 CNQX AP5"),
    "control": Path(r"E:\261118 GSC38 no CNQX AP5"),
}
ND2_ROOT_DIR = ND2_TREATMENT_DIRS["cnqx"]

# Keep the ND2 source files on E: unchanged. Write results to the
# existing Transvision results directory on C:, in a dedicated subfolder.
OUTPUT_DIR = Path(
    r"C:\Users\P016196\Dropbox\VUMC\Results\2 In vitro\Transvision"
) / "Untitled99_GSC38_CNQX_AP5_comparison"

PROCESS_ND2_TREE = True

# Exclude directories containing AVI versions. Folder-name matching is
# case-insensitive and normalizes straight/curly apostrophes.
ND2_EXCLUDED_FOLDER_NAMES = {
    "video",
    "videos",
    "video's",
    "video’s",
}

# The ND2 reader will identify red/green channels from Nikon metadata when
# possible. Set either value to an integer channel index or a substring of the
# channel name to override automatic detection.
#
# Examples:
#     ND2_GREEN_CHANNEL = 0
#     ND2_RED_CHANNEL = 1
# or
#     ND2_GREEN_CHANNEL = "GFP"
#     ND2_RED_CHANNEL = "mCherry"
ND2_GREEN_CHANNEL = None
ND2_RED_CHANNEL = None

# If channel metadata is ambiguous and exactly two channels exist, assume:
# channel 0 = green, channel 1 = red.
ND2_DEFAULT_GREEN_INDEX = 0
ND2_DEFAULT_RED_INDEX = 1

# Fallback sampling interval if no usable Nikon time-loop metadata is present.
DEFAULT_ND2_FRAME_INTERVAL_SEC = 0.5

# If an ND2 unexpectedly contains a Z stack, collapse Z for each time point.
# Options: "max", "mean", "middle".
ND2_Z_PROJECTION = "max"

# ---------------------------------------------------------------------
# OPTIONAL LEGACY INPUTS
# ---------------------------------------------------------------------

# AVI input is retained as an optional mode, but is OFF by default.
AVI_DIR = Path(
    r"C:\Users\P016196\Dropbox\VUMC\Results\2 In vitro\Transvision"
    r"\video's 251005 to 260417"
)
PROCESS_AVI_FOLDER = False

# If True, a Windows file-selection dialog opens after default discovery.
SELECT_ADDITIONAL_FILES = False

# Optional explicit TIFF files.
TIFF_FILES = []

# Optional separate grayscale red and green TIFF stacks.
PAIRED_TIFFS = []

# Used if a TIFF does not contain usable time metadata.
DEFAULT_TIFF_FRAME_INTERVAL_SEC = 0.5

# Reject/flag movies longer than this.
MAX_MOVIE_DURATION_SEC = 200.0

# ---------------------------------------------------------------------
# Experimental timing
# ---------------------------------------------------------------------

ELECTRIC_START = 30.0
ELECTRIC_END = 35.0

# Baseline used for pixel-wise detection of the electrical response.
ELECTRIC_BASELINE_START = 10.0
ELECTRIC_BASELINE_END = 28.0

GLUTAMATE_START = 90.0
GLUTAMATE_RESPONSE_DURATION = 8.0

GLUTAMATE_BASELINE_START = 65.0
GLUTAMATE_BASELINE_END = 88.0

# ---------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------

REGISTER_MOVIE = True

# Registration is estimated on a downsampled combined red+green image.
REGISTRATION_DOWNSAMPLE = 4

# Ignore implausibly large calculated shifts.
MAX_REGISTRATION_SHIFT_PIXELS = 15.0

# ---------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------

# Reference image used for segmentation:
#    SEGMENT_REFERENCE_MAX_WEIGHT * maximum projection
#  + remaining fraction * mean projection
SEGMENT_REFERENCE_MAX_WEIGHT = 0.35

SEGMENT_GAUSSIAN_SIGMA = 1.5

# Minimum/maximum connected-object sizes in pixels.
NEURON_MIN_AREA = 100
NEURON_MAX_AREA = 150000

TUMOR_MIN_AREA = 100
TUMOR_MAX_AREA = 100000

# Splitting touching objects by watershed.
WATERSHED_MIN_DISTANCE = 10

# Optional manual increase/decrease of the automatically determined Otsu
# threshold. 1.0 = unchanged. Higher = more conservative segmentation.
RED_THRESHOLD_FACTOR = 1.00
GREEN_THRESHOLD_FACTOR = 1.00

# ---------------------------------------------------------------------
# Red -> green spectral bleed-through correction
# ---------------------------------------------------------------------

# The red reporter can bleed into the green acquisition channel.
#
# Corrected green is calculated as:
#
#     G_corrected = G_raw - alpha * (R_raw - R_background)
#
# where alpha is either estimated automatically from the strong red response
# around the 30-s electrical stimulation, supplied manually from a red-only
# calibration, or disabled.
#
# Recommended:
#     "auto"   = estimate alpha independently for each ND2 field of view
#     "manual" = use RED_TO_GREEN_MANUAL_ALPHA below
#     "off"    = no subtraction
RED_TO_GREEN_CROSSTALK_MODE = "auto"

# Use this when RED_TO_GREEN_CROSSTALK_MODE = "manual".
# A coefficient measured from red-only control experiments is the most rigorous
# option for final quantitative work.
RED_TO_GREEN_MANUAL_ALPHA = 0.15

# Automatic calibration:
# identify the pixels with the strongest RED change at the electrical event,
# then estimate the lower/central part of delta-green / delta-red. Using a
# lower percentile reduces inflation by genuine green tumor responses that
# happen to coincide spatially with a red neuron.
AUTO_CROSSTALK_RED_RESPONSE_PERCENTILE = 98.0
AUTO_CROSSTALK_RATIO_PERCENTILE = 35.0
AUTO_CROSSTALK_MAX_ALPHA = 1.0

# Downsample only for coefficient estimation; correction itself is applied at
# full image resolution.
AUTO_CROSSTALK_ESTIMATION_STRIDE = 4

# Minimum number of red-response pixels required for the event-based estimate.
AUTO_CROSSTALK_MIN_PIXELS = 30

# Camera/background red level is estimated from baseline images and is not
# subtracted as bleed-through.
AUTO_CROSSTALK_RED_BACKGROUND_PERCENTILE = 5.0

# Leave False for quantitative work. Negative corrected green values caused by
# noise are permitted; z-scoring and baseline analysis can handle them.
CROSSTALK_CLIP_CORRECTED_GREEN_AT_ZERO = False

# Legacy fallback for AVI/TIFF input only. ND2 uses the calibrated coefficient
# above. Set to 0 unless you know the AVI/TIFF bleed-through coefficient.
GREEN_FROM_RED_CROSSTALK = 0.0

# ---------------------------------------------------------------------
# Subcellular hotspot detection
# ---------------------------------------------------------------------

# Pixel-wise hotspot threshold relative to the pixel's pre-event noise.
HOTSPOT_Z_THRESHOLD = 3.0

# Minimum connected hotspot area.
HOTSPOT_MIN_AREA = 5

# A hotspot larger than this fraction of the whole tumor cell is allowed,
# but flagged as "broad" rather than "subcellular".
HOTSPOT_SUBCELLULAR_FRACTION = 0.35

# When no connected hotspot exceeds the threshold, keep the most responsive
# fraction of pixels as an exploratory backup trace.
TOP_RESPONSE_PERCENT = 5.0

# Response maps use the maximum of a short temporally smoothed signal.
RESPONSE_SMOOTH_FRAMES = 3

# Prevent unrealistically tiny baseline-noise estimates.
PIXEL_NOISE_FLOOR = 0.5

# ---------------------------------------------------------------------
# Z-score quantification and positive-event clips
# ---------------------------------------------------------------------

# Robust z-score:
#     z(t) = [F(t) - median(Fbaseline)] / [1.4826 * MAD(Fbaseline)]
#
# Separate baseline windows are used for the electrical and glutamate events.
ZSCORE_USE_ROBUST_MAD = True
ZSCORE_NOISE_FLOOR = 1e-6

# A tumor hotspot is considered positive when its z-value reaches this
# threshold for at least this many consecutive frames in the response window.
POSITIVE_Z_THRESHOLD = 3.0
POSITIVE_MIN_CONSECUTIVE_FRAMES = 2

# Create short annotated movies for positive tumor events.
SAVE_POSITIVE_EVENT_CLIPS = False

# Keep the output compact:
# at most one clip for electrical stimulation and one for glutamate,
# selecting the positive tumor hotspot with the highest peak z-value.
MAX_CLIPS_PER_EVENT = 1

# Clip duration around the detected peak. These defaults give ~4 seconds total.
# For a 2-second total clip, change both values to 1.0.
CLIP_SECONDS_BEFORE_PEAK = 2.0
CLIP_SECONDS_AFTER_PEAK = 2.0

# None = preserve the source frame rate.
CLIP_OUTPUT_FPS = None

# No PDFs are created anywhere in this script.
# ---------------------------------------------------------------------
# SINGLE QC SUMMARY DISPLAY PER FIELD OF VIEW
# ---------------------------------------------------------------------

# One AVI per source field of view:
#   LEFT: static 2x2 dark z-map panel
#         electric red | electric green
#         glutamate red | glutamate green
#   RIGHT: looping zooms of the strongest positive tumor regions.
SAVE_SOURCE_SUMMARY_PANEL = True

# Only the strongest positive regions are shown when there are many.
MAX_POSITIVE_SUMMARY_TILES = 6

SUMMARY_TILE_SIZE = 180
SUMMARY_CROP_MARGIN = 30

# Show each positive region shortly before and after the expected stimulation.
SUMMARY_PRE_STIM_SECONDS = 3.0
SUMMARY_POST_STIM_SECONDS = 6.0

# Repeat the before/after sequence internally. Standard media players do not
# necessarily loop AVI files automatically, so the sequence is repeated in the
# file itself.
SUMMARY_N_LOOPS = 5

# Playback acceleration relative to real acquisition time.
# Example: source = 2 frames/s and factor = 6 -> output = 12 frames/s.
SUMMARY_PLAYBACK_SPEED = 6.0

# Show only electrical-stimulation-positive tumor regions in the summary movie.
SUMMARY_EVENT_NAME = "electric"

# ---------------------------------------------------------------------
# Untitled99 GSC38: treated (CNQX + AP5) versus untreated (no CNQX/AP5)
# ---------------------------------------------------------------------
# Parse: date_cellline_Fieldofview#_condition_recording# (case insensitive).
# Produces one date-level comparison and, if more than one cell line occurs
# on a date, an additional comparison for each cell line.
SAVE_DAILY_CNQX_COMPARISONS = True
RESPONDER_Z_THRESHOLD = POSITIVE_Z_THRESHOLD
RESPONDER_MIN_CONSECUTIVE_FRAMES = POSITIVE_MIN_CONSECUTIVE_FRAMES
# One curve per acquisition (mean of segmented cells), then an equal-weight
# mean of acquisitions; error shading is SEM across acquisitions.
# Fluorescence is robustly baseline-standardized (z-score) separately for
# electric (10-28 s) and glutamate (65-88 s) responses.
DAILY_COMPARISON_MIN_BASELINE_FRAMES = 3


# ---------------------------------------------------------------------
# Resume after interruption / reboot
# ---------------------------------------------------------------------

# When True, already completed fields of view are skipped automatically.
RESUME_SKIP_COMPLETED = True

# A .complete marker is written after a field of view has finished successfully.
# For results created by an older script version before the reboot, completion
# is inferred from the existing core output files and then a marker is added.
RESUME_WRITE_COMPLETE_MARKER = True

# If a folder contains only a subset of the required outputs, it is treated as
# incomplete and that field of view is processed again from the beginning.
# Existing files are overwritten as needed; the folder is not deleted.
RESUME_REPROCESS_PARTIAL = True

# ---------------------------------------------------------------------
# Trace / QC output
# ---------------------------------------------------------------------

SAVE_COMBINED_XLSX = True
SAVE_PER_VIDEO_CSV = True
SAVE_QC_IMAGES = True
SAVE_TRACE_PLOTS = True

# Output is PNG only. No PDFs are written.
PNG_DPI = 180


# =====================================================================
# INPUT SOURCES
# =====================================================================

def natural_key(path):
    """Natural sorting for names containing numbers."""
    parts = re.split(r"(\d+)", str(path).lower())
    return [int(p) if p.isdigit() else p for p in parts]


def normalize_float_image(img):
    """Convert arbitrary numeric image to float32."""
    return np.asarray(img, dtype=np.float32)


class AviSource:
    def __init__(self, path):
        self.path = Path(path)

        if not self.path.exists():
            raise RuntimeError(f"AVI file does not exist: {self.path}")

        try:
            size_bytes = self.path.stat().st_size
        except OSError:
            size_bytes = 0

        if size_bytes < 1024:
            raise RuntimeError(
                f"AVI file is too small to be a valid movie "
                f"({size_bytes} bytes): {self.path}"
            )

        # First try OpenCV's automatic backend.
        cap = cv2.VideoCapture(str(self.path))

        # If that fails, explicitly try FFmpeg when available.
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(
                str(self.path),
                cv2.CAP_FFMPEG,
            )

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open AVI with OpenCV/FFmpeg: {self.path}"
            )

        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        # Verify that at least one frame can actually be decoded.
        ok, test_frame = cap.read()
        cap.release()

        if not ok or test_frame is None:
            raise RuntimeError(
                f"AVI opened but no frame could be decoded: {self.path}"
            )

        if fps <= 0:
            raise RuntimeError(
                f"AVI contains no valid frame rate: {self.path}"
            )

        if self.n_frames <= 0:
            raise RuntimeError(
                f"AVI contains no valid frame count: {self.path}"
            )

        self.dt = 1.0 / fps
        self.name = self.path.stem
        self.kind = "AVI"

    @property
    def duration(self):
        if self.n_frames <= 1:
            return 0.0
        return (self.n_frames - 1) * self.dt

    def iter_frames(self):
        cap = cv2.VideoCapture(str(self.path))

        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # OpenCV reads BGR.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)

            red = rgb[:, :, 0]
            green = rgb[:, :, 1]

            if GREEN_FROM_RED_CROSSTALK != 0:
                green = (
                    green
                    - GREEN_FROM_RED_CROSSTALK * red
                )
                green = np.clip(green, 0, None)

            yield i, i * self.dt, red, green
            i += 1

        cap.release()


def parse_tiff_dt(tif):
    """
    Try to read OME TimeIncrement. Fall back to user setting.
    """
    text = tif.ome_metadata

    if text:
        m = re.search(
            r'TimeIncrement="([0-9.eE+-]+)"',
            text,
        )
        if m:
            try:
                dt = float(m.group(1))
                if dt > 0:
                    return dt
            except Exception:
                pass

    return DEFAULT_TIFF_FRAME_INTERVAL_SEC


def standardize_multichannel_tiff(arr, axes=None):
    """
    Convert a multichannel TIFF to:
        red_stack   shape (T, Y, X)
        green_stack shape (T, Y, X)

    Supported examples:
        TYXS / TYXC RGB
        TCYX / CTYX with >=2 channels
        T,Y,X,3
        Y,X,3
    """
    arr = np.asarray(arr)

    if axes:
        axes = axes.upper()

    # -------------------------------------------------------------
    # OME-style explicit axes.
    # -------------------------------------------------------------
    if axes and all(a in axes for a in ("Y", "X")):
        # RGB sample axis.
        if "S" in axes:
            t_axis = axes.index("T") if "T" in axes else None
            y_axis = axes.index("Y")
            x_axis = axes.index("X")
            s_axis = axes.index("S")

            if t_axis is None:
                arr = np.expand_dims(arr, axis=0)
                axes = "T" + axes
                t_axis = 0
                y_axis += 1
                x_axis += 1
                s_axis += 1

            moved = np.moveaxis(
                arr,
                [t_axis, y_axis, x_axis, s_axis],
                [0, 1, 2, 3],
            )

            if moved.shape[3] < 2:
                raise ValueError(
                    "RGB TIFF has fewer than two sample channels."
                )

            return (
                moved[:, :, :, 0].astype(np.float32),
                moved[:, :, :, 1].astype(np.float32),
            )

        # Explicit channel axis.
        if "C" in axes:
            t_axis = axes.index("T") if "T" in axes else None
            c_axis = axes.index("C")
            y_axis = axes.index("Y")
            x_axis = axes.index("X")

            if t_axis is None:
                arr = np.expand_dims(arr, axis=0)
                axes = "T" + axes
                t_axis = 0
                c_axis += 1
                y_axis += 1
                x_axis += 1

            moved = np.moveaxis(
                arr,
                [t_axis, c_axis, y_axis, x_axis],
                [0, 1, 2, 3],
            )

            if moved.shape[1] < 2:
                raise ValueError(
                    "Multichannel TIFF has fewer than two channels."
                )

            # Assumption: channel 0 = red, channel 1 = green.
            return (
                moved[:, 0, :, :].astype(np.float32),
                moved[:, 1, :, :].astype(np.float32),
            )

    # -------------------------------------------------------------
    # Generic RGB numpy layout.
    # -------------------------------------------------------------
    if arr.ndim == 4 and arr.shape[-1] >= 3:
        return (
            arr[..., 0].astype(np.float32),
            arr[..., 1].astype(np.float32),
        )

    if arr.ndim == 3 and arr.shape[-1] >= 3:
        return (
            arr[None, ..., 0].astype(np.float32),
            arr[None, ..., 1].astype(np.float32),
        )

    raise ValueError(
        "Could not identify red and green channels in TIFF. "
        "For separate grayscale channels, use PAIRED_TIFFS."
    )


class TiffStackSource:
    def __init__(self, path):
        self.path = Path(path)

        with tifffile.TiffFile(self.path) as tif:
            series = tif.series[0]
            axes = getattr(series, "axes", None)
            arr = series.asarray()
            self.dt = parse_tiff_dt(tif)

        red, green = standardize_multichannel_tiff(
            arr,
            axes=axes,
        )

        if red.shape != green.shape:
            raise ValueError(
                f"Red/green TIFF channel shapes differ: {self.path}"
            )

        self.red = red
        self.green = green
        self.n_frames, self.height, self.width = red.shape
        self.name = self.path.stem
        self.kind = "TIFF stack"

    @property
    def duration(self):
        if self.n_frames <= 1:
            return 0.0
        return (self.n_frames - 1) * self.dt

    def iter_frames(self):
        for i in range(self.n_frames):
            red = normalize_float_image(self.red[i])
            green = normalize_float_image(self.green[i])

            if GREEN_FROM_RED_CROSSTALK != 0:
                green = green - GREEN_FROM_RED_CROSSTALK * red
                green = np.clip(green, 0, None)

            yield i, i * self.dt, red, green


class RGBTiffSequenceSource:
    """
    Multiple single-frame RGB TIFFs, ordered by filename.
    """
    def __init__(self, paths):
        self.paths = sorted(
            [Path(p) for p in paths],
            key=natural_key,
        )

        if not self.paths:
            raise ValueError("No TIFF frames supplied.")

        first = tifffile.imread(self.paths[0])

        if first.ndim != 3 or first.shape[-1] < 3:
            raise ValueError(
                "Selected TIFF sequence is not RGB. "
                "For separate grayscale channels use PAIRED_TIFFS."
            )

        self.height, self.width = first.shape[:2]
        self.n_frames = len(self.paths)
        self.dt = DEFAULT_TIFF_FRAME_INTERVAL_SEC
        self.name = self.paths[0].parent.name + "_tiff_sequence"
        self.kind = "RGB TIFF sequence"

    @property
    def duration(self):
        if self.n_frames <= 1:
            return 0.0
        return (self.n_frames - 1) * self.dt

    def iter_frames(self):
        for i, path in enumerate(self.paths):
            arr = tifffile.imread(path).astype(np.float32)

            red = arr[:, :, 0]
            green = arr[:, :, 1]

            if GREEN_FROM_RED_CROSSTALK != 0:
                green = green - GREEN_FROM_RED_CROSSTALK * red
                green = np.clip(green, 0, None)

            yield i, i * self.dt, red, green


class PairedGrayTiffSource:
    """
    Separate grayscale red + green TIFF stacks.
    """
    def __init__(self, red_path, green_path):
        self.red_path = Path(red_path)
        self.green_path = Path(green_path)

        red = tifffile.imread(self.red_path)
        green = tifffile.imread(self.green_path)

        if red.ndim == 2:
            red = red[None, ...]
        if green.ndim == 2:
            green = green[None, ...]

        if red.ndim != 3 or green.ndim != 3:
            raise ValueError(
                "Paired grayscale TIFFs must be T,Y,X stacks."
            )

        if red.shape != green.shape:
            raise ValueError(
                "Paired red and green TIFF stacks have different shapes."
            )

        self.red = red.astype(np.float32)
        self.green = green.astype(np.float32)

        self.n_frames, self.height, self.width = self.red.shape
        self.dt = DEFAULT_TIFF_FRAME_INTERVAL_SEC
        self.name = self.red_path.stem + "_paired"
        self.kind = "paired grayscale TIFF"

    @property
    def duration(self):
        if self.n_frames <= 1:
            return 0.0
        return (self.n_frames - 1) * self.dt

    def iter_frames(self):
        for i in range(self.n_frames):
            red = self.red[i]
            green = self.green[i]

            if GREEN_FROM_RED_CROSSTALK != 0:
                green = green - GREEN_FROM_RED_CROSSTALK * red
                green = np.clip(green, 0, None)

            yield i, i * self.dt, red, green


# =====================================================================
# NIKON ND2 INPUT
# =====================================================================

def _normalized_folder_name(name):
    return (
        str(name)
        .strip()
        .lower()
        .replace("’", "'")
    )


def _is_excluded_nd2_path(path, root):
    try:
        relative_parts = Path(path).relative_to(root).parts[:-1]
    except Exception:
        relative_parts = Path(path).parts[:-1]

    excluded = {
        _normalized_folder_name(x)
        for x in ND2_EXCLUDED_FOLDER_NAMES
    }

    for part in relative_parts:
        normalized = _normalized_folder_name(part)

        if (
            normalized in excluded
            or normalized.startswith("video")
        ):
            return True

    return False


def _nd2_channel_records(ndfile):
    n_channels = int(ndfile.sizes.get("C", 1))

    records = [
        {
            "index": i,
            "name": f"Channel {i}",
            "r": None,
            "g": None,
            "b": None,
            "emission_nm": None,
        }
        for i in range(n_channels)
    ]

    try:
        channels = ndfile.metadata.channels

        for i, channel in enumerate(channels):
            if i >= n_channels:
                break

            meta = channel.channel

            name = getattr(meta, "name", None)
            if name:
                records[i]["name"] = str(name)

            color = getattr(meta, "color", None)
            if color is not None:
                for key in ("r", "g", "b"):
                    value = getattr(color, key, None)
                    if value is not None:
                        try:
                            records[i][key] = float(value)
                        except Exception:
                            pass

            emission = getattr(meta, "emissionLambdaNm", None)
            if emission is not None:
                try:
                    records[i]["emission_nm"] = float(emission)
                except Exception:
                    pass

    except Exception:
        pass

    return records


def _resolve_nd2_channel_override(value, records, label):
    if value is None:
        return None

    if isinstance(value, int):
        if 0 <= value < len(records):
            return value
        raise ValueError(
            f"{label} channel override {value} is outside the available "
            f"channel range 0..{len(records)-1}."
        )

    target = str(value).strip().lower()

    matches = [
        r["index"]
        for r in records
        if target in r["name"].lower()
    ]

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise ValueError(
            f"Could not match {label} channel override '{value}' to "
            f"{[r['name'] for r in records]}"
        )

    raise ValueError(
        f"Channel override '{value}' matched multiple ND2 channels."
    )


def _score_nd2_channel(record, color_name):
    name = record["name"].lower()

    red_words = (
        "red", "rfp", "mcherry", "tdtomato", "tomato",
        "tritc", "texas", "cy3", "cy5", "594", "561", "647",
    )
    green_words = (
        "green", "gfp", "egfp", "fitc", "488", "fluo",
        "gcamp", "calcium green",
    )

    score = 0.0

    if color_name == "red":
        for word in red_words:
            if word in name:
                score += 10.0

        r = record.get("r")
        g = record.get("g")
        b = record.get("b")

        if all(v is not None for v in (r, g, b)):
            if r > 1.15 * max(g, b):
                score += 5.0

        emission = record.get("emission_nm")
        if emission is not None and emission >= 570:
            score += 4.0

    elif color_name == "green":
        for word in green_words:
            if word in name:
                score += 10.0

        r = record.get("r")
        g = record.get("g")
        b = record.get("b")

        if all(v is not None for v in (r, g, b)):
            if g > 1.15 * max(r, b):
                score += 5.0

        emission = record.get("emission_nm")
        if emission is not None and 495 <= emission < 570:
            score += 4.0

    return score


def _choose_nd2_red_green_channels(ndfile):
    records = _nd2_channel_records(ndfile)

    if len(records) < 2:
        raise ValueError(
            "ND2 file contains fewer than two channels. "
            "This script expects red-neuron and green-tumor channels "
            "in the same ND2 file."
        )

    green_idx = _resolve_nd2_channel_override(
        ND2_GREEN_CHANNEL,
        records,
        "green",
    )
    red_idx = _resolve_nd2_channel_override(
        ND2_RED_CHANNEL,
        records,
        "red",
    )

    if green_idx is None:
        scores = [
            _score_nd2_channel(r, "green")
            for r in records
        ]
        best = int(np.argmax(scores))
        if scores[best] > 0:
            green_idx = best

    if red_idx is None:
        scores = [
            _score_nd2_channel(r, "red")
            for r in records
        ]
        best = int(np.argmax(scores))
        if scores[best] > 0:
            red_idx = best

    # Resolve ambiguity using the default two-channel order.
    if len(records) == 2:
        if green_idx is None:
            green_idx = ND2_DEFAULT_GREEN_INDEX
        if red_idx is None:
            red_idx = ND2_DEFAULT_RED_INDEX

    # If one channel is known, use a different remaining channel for the other.
    if green_idx is None and red_idx is not None:
        candidates = [
            r["index"]
            for r in records
            if r["index"] != red_idx
        ]
        if len(candidates) == 1:
            green_idx = candidates[0]

    if red_idx is None and green_idx is not None:
        candidates = [
            r["index"]
            for r in records
            if r["index"] != green_idx
        ]
        if len(candidates) == 1:
            red_idx = candidates[0]

    if green_idx is None or red_idx is None:
        raise ValueError(
            "Could not automatically identify red and green ND2 channels. "
            f"Available channels: {[r['name'] for r in records]}. "
            "Set ND2_GREEN_CHANNEL and ND2_RED_CHANNEL near the top of "
            "the script."
        )

    if green_idx == red_idx:
        raise ValueError(
            "The inferred red and green channels are the same channel. "
            "Please set ND2_GREEN_CHANNEL and ND2_RED_CHANNEL manually."
        )

    return red_idx, green_idx, records


def _infer_nd2_dt(ndfile, n_frames):
    candidates = []

    try:
        for loop in ndfile.experiment:
            class_name = loop.__class__.__name__.lower()

            if "time" not in class_name:
                continue

            params = getattr(loop, "parameters", None)
            if params is None:
                continue

            period_ms = getattr(params, "periodMs", None)

            if period_ms is not None:
                try:
                    value = float(period_ms) / 1000.0
                    if np.isfinite(value) and value > 0:
                        candidates.append(("periodMs", value))
                except Exception:
                    pass

            duration_ms = getattr(params, "durationMs", None)
            count = getattr(loop, "count", n_frames)

            if duration_ms is not None and count and int(count) > 1:
                try:
                    value = (
                        float(duration_ms)
                        / 1000.0
                        / (int(count) - 1)
                    )
                    if np.isfinite(value) and value > 0:
                        candidates.append(("durationMs", value))
                except Exception:
                    pass
    except Exception:
        pass

    # Prefer a candidate that gives a plausible duration for this experiment.
    for source_name, dt in candidates:
        duration = dt * max(n_frames - 1, 1)
        if 10.0 <= duration <= MAX_MOVIE_DURATION_SEC * 1.25:
            return dt, source_name

    # Otherwise accept a sensible positive period.
    for source_name, dt in candidates:
        if 0.01 <= dt <= 10.0:
            return dt, source_name

    return DEFAULT_ND2_FRAME_INTERVAL_SEC, "fallback"


class ND2Source:
    """
    Lazy two-channel Nikon ND2 source.

    Frames are read on demand through nd2's dask-backed reader so the entire
    time lapse does not need to be loaded into RAM.
    """

    def __init__(
        self,
        path,
        position_index=0,
        input_root=None,
    ):
        if nd2lib is None:
            raise ImportError(
                "The Python package 'nd2' is required for Nikon files. "
                "Install it in the calcium_video environment with:\n"
                "    conda install -c conda-forge nd2 dask"
            )

        self.path = Path(path)
        self.input_root = (
            Path(input_root)
            if input_root is not None
            else self.path.parent
        )

        self._ndfile = nd2lib.ND2File(self.path)
        self.sizes = dict(self._ndfile.sizes)
        self.axes = list(self.sizes.keys())

        if "T" not in self.sizes:
            self._ndfile.close()
            raise ValueError(
                f"ND2 file has no time axis T: {self.path}"
            )

        if "Y" not in self.sizes or "X" not in self.sizes:
            self._ndfile.close()
            raise ValueError(
                f"ND2 file lacks Y/X image axes: {self.path}"
            )

        n_positions = int(self.sizes.get("P", 1))

        if not (0 <= int(position_index) < n_positions):
            self._ndfile.close()
            raise ValueError(
                f"Position {position_index} outside 0..{n_positions-1}"
            )

        self.position_index = int(position_index)

        self.red_channel, self.green_channel, channel_records = (
            _choose_nd2_red_green_channels(self._ndfile)
        )

        self.channel_records = channel_records

        try:
            self._dask = self._ndfile.to_dask()
        except Exception as exc:
            self._ndfile.close()
            raise RuntimeError(
                "Could not create lazy ND2 reader. Ensure 'dask' is "
                "installed in the calcium_video environment."
            ) from exc

        self.n_frames = int(self.sizes["T"])
        self.height = int(self.sizes["Y"])
        self.width = int(self.sizes["X"])

        self.dt, self.dt_source = _infer_nd2_dt(
            self._ndfile,
            self.n_frames,
        )

        self._n_positions = n_positions

        if n_positions > 1:
            suffix = f"_P{self.position_index + 1:02d}"
        else:
            suffix = ""

        self.name = self.path.stem + suffix
        self.kind = "Nikon ND2"

        try:
            rel_parent = self.path.parent.relative_to(self.input_root)
        except Exception:
            rel_parent = Path()

        self.output_relpath = rel_parent / self.name

        names = {
            r["index"]: r["name"]
            for r in channel_records
        }

        self.crosstalk_info = (
            self._configure_red_to_green_correction()
        )

        self.red_to_green_alpha = float(
            self.crosstalk_info["alpha"]
        )

        self.red_background = float(
            self.crosstalk_info["red_background"]
        )

        print(
            f"ND2 channel mapping for {self.name}: "
            f"green={self.green_channel} ({names.get(self.green_channel)}), "
            f"red={self.red_channel} ({names.get(self.red_channel)}); "
            f"dt={self.dt:g} s [{self.dt_source}]"
        )

        print(
            f"Red->green correction for {self.name}: "
            f"alpha={self.red_to_green_alpha:.4f}, "
            f"red background={self.red_background:.3f}, "
            f"method={self.crosstalk_info['method']}, "
            f"pixels={self.crosstalk_info['n_pixels']}"
        )

    def _estimate_red_background(self, baseline_red_mean):
        finite = np.asarray(
            baseline_red_mean,
            dtype=float,
        )
        finite = finite[np.isfinite(finite)]

        if finite.size == 0:
            return 0.0

        return float(
            np.percentile(
                finite,
                AUTO_CROSSTALK_RED_BACKGROUND_PERCENTILE,
            )
        )

    def _estimate_crosstalk_from_electric_event(self):
        """
        Estimate red->green spectral bleed-through from the electrical event.

        Rationale:
        the lower-left neuronal reporter shows a strong red change at ~30 s.
        In red-dominant responding pixels, a simultaneous green change that is
        proportional to delta-red is a direct estimate of red bleed-through.

        Genuine green tumor responses can overlap the event, therefore a lower
        percentile of deltaG/deltaR is used rather than the maximum/mean ratio.
        """
        stride = max(
            1,
            int(AUTO_CROSSTALK_ESTIMATION_STRIDE),
        )

        baseline_indices = [
            i
            for i in range(self.n_frames)
            if ELECTRIC_BASELINE_START <= i * self.dt <= ELECTRIC_BASELINE_END
        ]

        response_indices = [
            i
            for i in range(self.n_frames)
            if ELECTRIC_START <= i * self.dt <= ELECTRIC_END
        ]

        if len(baseline_indices) < 2 or len(response_indices) < 1:
            return None

        sum_r = None
        sum_g = None
        n_baseline = 0
        max_r = None
        max_g = None

        for i in baseline_indices:
            r = self._channel_frame(
                i,
                self.red_channel,
            )[::stride, ::stride].astype(np.float64)

            g = self._channel_frame(
                i,
                self.green_channel,
            )[::stride, ::stride].astype(np.float64)

            if sum_r is None:
                sum_r = np.zeros_like(r)
                sum_g = np.zeros_like(g)

            sum_r += r
            sum_g += g
            n_baseline += 1

        baseline_r = sum_r / max(n_baseline, 1)
        baseline_g = sum_g / max(n_baseline, 1)

        for i in response_indices:
            r = self._channel_frame(
                i,
                self.red_channel,
            )[::stride, ::stride].astype(np.float64)

            g = self._channel_frame(
                i,
                self.green_channel,
            )[::stride, ::stride].astype(np.float64)

            if max_r is None:
                max_r = r.copy()
                max_g = g.copy()
            else:
                max_r = np.maximum(max_r, r)
                max_g = np.maximum(max_g, g)

        if max_r is None:
            return None

        delta_r = max_r - baseline_r
        delta_g = max_g - baseline_g

        finite_r = delta_r[
            np.isfinite(delta_r)
        ]

        if finite_r.size < AUTO_CROSSTALK_MIN_PIXELS:
            return None

        red_threshold = float(
            np.percentile(
                finite_r,
                AUTO_CROSSTALK_RED_RESPONSE_PERCENTILE,
            )
        )

        selected = (
            np.isfinite(delta_r)
            & np.isfinite(delta_g)
            & (delta_r > 0)
            & (delta_r >= red_threshold)
        )

        if np.sum(selected) < AUTO_CROSSTALK_MIN_PIXELS:
            return None

        ratios = (
            delta_g[selected]
            / delta_r[selected]
        )

        ratios = ratios[
            np.isfinite(ratios)
            & (ratios >= 0)
        ]

        if ratios.size < AUTO_CROSSTALK_MIN_PIXELS:
            return None

        alpha = float(
            np.percentile(
                ratios,
                AUTO_CROSSTALK_RATIO_PERCENTILE,
            )
        )

        alpha = float(
            np.clip(
                alpha,
                0.0,
                AUTO_CROSSTALK_MAX_ALPHA,
            )
        )

        red_background = self._estimate_red_background(
            baseline_r
        )

        return {
            "alpha": alpha,
            "red_background": red_background,
            "method": "electric_event_delta_ratio",
            "n_pixels": int(ratios.size),
            "red_response_threshold": red_threshold,
        }

    def _estimate_crosstalk_from_baseline_intensity(self):
        """
        Fallback estimator using red-bright baseline pixels.
        """
        stride = max(
            1,
            int(AUTO_CROSSTALK_ESTIMATION_STRIDE),
        )

        baseline_indices = [
            i
            for i in range(self.n_frames)
            if ELECTRIC_BASELINE_START <= i * self.dt <= ELECTRIC_BASELINE_END
        ]

        if len(baseline_indices) < 2:
            baseline_indices = list(
                range(
                    min(
                        self.n_frames,
                        max(2, int(round(10.0 / self.dt))),
                    )
                )
            )

        sum_r = None
        sum_g = None
        n_frames = 0

        for i in baseline_indices:
            r = self._channel_frame(
                i,
                self.red_channel,
            )[::stride, ::stride].astype(np.float64)

            g = self._channel_frame(
                i,
                self.green_channel,
            )[::stride, ::stride].astype(np.float64)

            if sum_r is None:
                sum_r = np.zeros_like(r)
                sum_g = np.zeros_like(g)

            sum_r += r
            sum_g += g
            n_frames += 1

        if n_frames < 1:
            return None

        mean_r = sum_r / n_frames
        mean_g = sum_g / n_frames

        red_background = self._estimate_red_background(
            mean_r
        )

        finite_g = mean_g[np.isfinite(mean_g)]
        green_background = (
            float(np.percentile(finite_g, 5.0))
            if finite_g.size
            else 0.0
        )

        red_signal = mean_r - red_background
        green_signal = mean_g - green_background

        finite_red = red_signal[
            np.isfinite(red_signal)
        ]

        if finite_red.size < AUTO_CROSSTALK_MIN_PIXELS:
            return None

        threshold = float(
            np.percentile(
                finite_red,
                AUTO_CROSSTALK_RED_RESPONSE_PERCENTILE,
            )
        )

        selected = (
            np.isfinite(red_signal)
            & np.isfinite(green_signal)
            & (red_signal > 0)
            & (red_signal >= threshold)
        )

        ratios = (
            green_signal[selected]
            / red_signal[selected]
        )

        ratios = ratios[
            np.isfinite(ratios)
            & (ratios >= 0)
        ]

        if ratios.size < AUTO_CROSSTALK_MIN_PIXELS:
            return None

        alpha = float(
            np.percentile(
                ratios,
                AUTO_CROSSTALK_RATIO_PERCENTILE,
            )
        )

        alpha = float(
            np.clip(
                alpha,
                0.0,
                AUTO_CROSSTALK_MAX_ALPHA,
            )
        )

        return {
            "alpha": alpha,
            "red_background": red_background,
            "method": "baseline_red_bright_ratio",
            "n_pixels": int(ratios.size),
            "red_response_threshold": threshold,
        }

    def _configure_red_to_green_correction(self):
        mode = str(
            RED_TO_GREEN_CROSSTALK_MODE
        ).strip().lower()

        if mode == "off":
            return {
                "alpha": 0.0,
                "red_background": 0.0,
                "method": "off",
                "n_pixels": 0,
                "red_response_threshold": np.nan,
            }

        if mode == "manual":
            alpha = float(
                np.clip(
                    RED_TO_GREEN_MANUAL_ALPHA,
                    0.0,
                    AUTO_CROSSTALK_MAX_ALPHA,
                )
            )

            # Estimate only the camera/background red level.
            estimate = (
                self._estimate_crosstalk_from_baseline_intensity()
            )

            red_background = (
                estimate["red_background"]
                if estimate is not None
                else 0.0
            )

            return {
                "alpha": alpha,
                "red_background": red_background,
                "method": "manual_alpha",
                "n_pixels": (
                    estimate["n_pixels"]
                    if estimate is not None
                    else 0
                ),
                "red_response_threshold": np.nan,
            }

        if mode != "auto":
            raise ValueError(
                "RED_TO_GREEN_CROSSTALK_MODE must be "
                "'auto', 'manual', or 'off'."
            )

        estimate = (
            self._estimate_crosstalk_from_electric_event()
        )

        if estimate is None:
            estimate = (
                self._estimate_crosstalk_from_baseline_intensity()
            )

        if estimate is None:
            estimate = {
                "alpha": 0.0,
                "red_background": 0.0,
                "method": "auto_failed_no_correction",
                "n_pixels": 0,
                "red_response_threshold": np.nan,
            }

        return estimate

    @property
    def duration(self):
        if self.n_frames <= 1:
            return 0.0
        return (self.n_frames - 1) * self.dt

    def _channel_frame(self, time_index, channel_index):
        selection = []
        remaining_dims = []

        for dim in self.axes:
            size = int(self.sizes[dim])

            if dim == "T":
                selection.append(int(time_index))

            elif dim == "C":
                selection.append(int(channel_index))

            elif dim == "P":
                selection.append(self.position_index)

            elif dim == "Z":
                selection.append(slice(None))
                remaining_dims.append("Z")

            elif dim in ("Y", "X"):
                selection.append(slice(None))
                remaining_dims.append(dim)

            elif size == 1:
                selection.append(0)

            else:
                raise ValueError(
                    f"Unsupported ND2 dimension {dim}={size} in {self.path}. "
                    "Only T, C, P, optional Z, Y and X are supported."
                )

        arr = np.asarray(
            self._dask[tuple(selection)].compute()
        )

        if "Z" in remaining_dims:
            z_axis = remaining_dims.index("Z")

            mode = str(ND2_Z_PROJECTION).strip().lower()

            if mode == "max":
                arr = np.max(arr, axis=z_axis)
            elif mode == "mean":
                arr = np.mean(arr, axis=z_axis)
            elif mode == "middle":
                mid = arr.shape[z_axis] // 2
                arr = np.take(arr, mid, axis=z_axis)
            else:
                raise ValueError(
                    "ND2_Z_PROJECTION must be 'max', 'mean', or 'middle'."
                )

            remaining_dims.pop(z_axis)

        arr = np.squeeze(arr).astype(np.float32)

        if arr.ndim != 2:
            raise ValueError(
                f"Expected a 2D ND2 frame after slicing, got shape {arr.shape} "
                f"from axes {self.axes}."
            )

        return arr

    def get_frame(self, i):
        red = self._channel_frame(
            i,
            self.red_channel,
        )

        green_raw = self._channel_frame(
            i,
            self.green_channel,
        )

        red_signal = (
            red.astype(np.float32)
            - self.red_background
        )

        green = (
            green_raw.astype(np.float32)
            - self.red_to_green_alpha * red_signal
        )

        if CROSSTALK_CLIP_CORRECTED_GREEN_AT_ZERO:
            green = np.clip(
                green,
                0,
                None,
            )

        return i * self.dt, red, green

    def iter_frames(self):
        for i in range(self.n_frames):
            time_sec, red, green = self.get_frame(i)
            yield i, time_sec, red, green

    def close(self):
        try:
            if self._ndfile is not None:
                self._ndfile.close()
        except Exception:
            pass

    def __del__(self):
        self.close()


class ND2Recording:
    """Describe a recording without holding an open ND2 reader."""

    def __init__(self, path, position_index, n_positions, input_root):
        self.path = Path(path)
        self.position_index = position_index
        self.input_root = Path(input_root)
        suffix = f"_P{position_index + 1:02d}" if n_positions > 1 else ""
        self.name = self.path.stem + suffix
        self.output_relpath = self.path.parent.relative_to(self.input_root) / self.name

    def open(self):
        return ND2Source(self.path, position_index=self.position_index, input_root=self.input_root)


def discover_nd2_sources(root):
    root = Path(root)

    if not root.exists():
        print(f"ND2 root folder not found:\n{root}")
        return []

    if nd2lib is None:
        raise ImportError(
            "ND2 files were requested but package 'nd2' is not installed.\n"
            "Run:\n"
            "    conda install -c conda-forge nd2 dask"
        )

    candidates = sorted(
        [
            p
            for p in root.rglob("*.nd2")
            if not p.name.startswith("._")
            and not p.name.startswith(".")
            and not p.name.startswith("~")
            and not _is_excluded_nd2_path(p, root)
            and OUTPUT_DIR not in p.parents
        ],
        key=natural_key,
    )

    print()
    print(f"Found {len(candidates)} ND2 file(s) under:")
    print(root)
    print("Excluded folders:", ", ".join(sorted(ND2_EXCLUDED_FOLDER_NAMES)))

    sources = []

    for path in candidates:
        try:
            with nd2lib.ND2File(path) as f:
                n_positions = int(f.sizes.get("P", 1))
        except Exception as exc:
            print(
                f"SKIPPED unreadable ND2: {path} | {exc}"
            )
            continue

        for position_index in range(n_positions):
            try:
                sources.append(
                    ND2Recording(
                        path,
                        position_index=position_index,
                        n_positions=n_positions,
                        input_root=root,
                    )
                )
            except Exception as exc:
                print(
                    f"SKIPPED ND2: {path.name} "
                    f"(position {position_index + 1}/{n_positions}) | {exc}"
                )

    return sources



# =====================================================================
# REGISTRATION
# =====================================================================

def resize_for_registration(img):
    factor = max(1, int(REGISTRATION_DOWNSAMPLE))

    if factor == 1:
        return img.astype(np.float32)

    new_w = max(16, img.shape[1] // factor)
    new_h = max(16, img.shape[0] // factor)

    return cv2.resize(
        img.astype(np.float32),
        (new_w, new_h),
        interpolation=cv2.INTER_AREA,
    )


def estimate_shift(reference_small, moving_red, moving_green):
    if not REGISTER_MOVIE:
        return 0.0, 0.0

    moving = 0.5 * (
        moving_red.astype(np.float32)
        + moving_green.astype(np.float32)
    )

    moving_small = resize_for_registration(moving)

    try:
        (dx, dy), response = cv2.phaseCorrelate(
            reference_small,
            moving_small,
        )
    except Exception:
        return 0.0, 0.0

    factor = max(1, int(REGISTRATION_DOWNSAMPLE))
    dx *= factor
    dy *= factor

    if (
        not np.isfinite(dx)
        or not np.isfinite(dy)
        or math.hypot(dx, dy) > MAX_REGISTRATION_SHIFT_PIXELS
        or response < 0.02
    ):
        return 0.0, 0.0

    # cv2.phaseCorrelate(ref, moving) returns the displacement of moving
    # relative to ref. Apply the negative displacement to align moving.
    return -dx, -dy


def apply_shift(img, shift_xy):
    dx, dy = shift_xy

    if dx == 0 and dy == 0:
        return img.astype(np.float32, copy=False)

    matrix = np.float32(
        [
            [1, 0, dx],
            [0, 1, dy],
        ]
    )

    return cv2.warpAffine(
        img.astype(np.float32),
        matrix,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


# =====================================================================
# SEGMENTATION
# =====================================================================

def robust_rescale(img):
    img = np.asarray(img, dtype=np.float32)
    finite = img[np.isfinite(img)]

    if finite.size == 0:
        return np.zeros_like(img, dtype=np.float32)

    lo, hi = np.percentile(finite, [2, 99.7])

    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)

    out = (img - lo) / (hi - lo)
    return np.clip(out, 0, 1)


def filter_label_areas(labels, min_area, max_area):
    output = np.zeros_like(labels, dtype=np.int32)
    new_label = 1

    for region in measure.regionprops(labels):
        if min_area <= region.area <= max_area:
            output[labels == region.label] = new_label
            new_label += 1

    return output


def segment_cells(reference_img, min_area, max_area, threshold_factor):
    """
    Threshold + morphology + watershed segmentation.

    This deliberately remains transparent and does not require a trained
    neural-network model. Inspect the QC images and adjust threshold/area
    settings when needed.
    """
    img = robust_rescale(reference_img)
    img = gaussian(
        img,
        sigma=SEGMENT_GAUSSIAN_SIGMA,
        preserve_range=True,
    )

    valid = img[np.isfinite(img)]

    if valid.size == 0 or np.max(valid) <= 0:
        return np.zeros_like(img, dtype=np.int32)

    threshold = threshold_otsu(valid) * threshold_factor
    threshold = float(np.clip(threshold, 0.01, 0.99))

    binary = img > threshold

    # scikit-image >=0.26 deprecates min_size/area_threshold in favor of
    # max_size. Subtract 1 to preserve the old "remove objects smaller than
    # threshold" behavior, because max_size removes objects <= threshold.
    binary = morphology.remove_small_objects(
        binary,
        max_size=max(0, int(min_area) - 1),
    )
    binary = morphology.remove_small_holes(
        binary,
        max_size=max(15, int(min_area) // 2 - 1),
    )
    binary = morphology.closing(
        binary,
        morphology.disk(2),
    )

    if not np.any(binary):
        return np.zeros_like(binary, dtype=np.int32)

    distance = ndi.distance_transform_edt(binary)

    coords = peak_local_max(
        distance,
        min_distance=WATERSHED_MIN_DISTANCE,
        labels=binary,
        exclude_border=False,
    )

    markers = np.zeros_like(binary, dtype=np.int32)

    for number, (row, col) in enumerate(coords, start=1):
        markers[row, col] = number

    if markers.max() == 0:
        labels = measure.label(binary)
    else:
        markers = measure.label(markers > 0)
        labels = segmentation.watershed(
            -distance,
            markers,
            mask=binary,
        )

    return filter_label_areas(
        labels,
        min_area=min_area,
        max_area=max_area,
    )


def label_means(frame, labels):
    """
    Mean signal for labels 1..N.
    """
    n = int(labels.max())

    if n == 0:
        return np.empty(0, dtype=np.float32)

    flat_labels = labels.ravel()
    flat_values = frame.ravel().astype(np.float64)

    sums = np.bincount(
        flat_labels,
        weights=flat_values,
        minlength=n + 1,
    )

    counts = np.bincount(
        flat_labels,
        minlength=n + 1,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums[1:] / counts[1:]

    return means.astype(np.float32)


# =====================================================================
# EVENT MAPS AND HOTSPOTS
# =====================================================================

def make_event_config(duration):
    events = {
        "electric": {
            "baseline_start": ELECTRIC_BASELINE_START,
            "baseline_end": min(
                ELECTRIC_BASELINE_END,
                duration,
            ),
            "response_start": ELECTRIC_START,
            "response_end": min(
                ELECTRIC_END,
                duration,
            ),
        }
    }

    if duration >= GLUTAMATE_START:
        events["glutamate"] = {
            "baseline_start": GLUTAMATE_BASELINE_START,
            "baseline_end": min(
                GLUTAMATE_BASELINE_END,
                duration,
            ),
            "response_start": GLUTAMATE_START,
            "response_end": min(
                GLUTAMATE_START + GLUTAMATE_RESPONSE_DURATION,
                duration,
            ),
        }

    return events


def new_event_accumulator(shape):
    return {
        "sum": np.zeros(shape, dtype=np.float32),
        "sumsq": np.zeros(shape, dtype=np.float32),
        "n": 0,
        "response_max": np.full(
            shape,
            -np.inf,
            dtype=np.float32,
        ),
        "response_buffer": deque(
            maxlen=max(1, RESPONSE_SMOOTH_FRAMES)
        ),
    }


def update_event_accumulator(acc, frame, time_sec, config):
    if (
        config["baseline_start"]
        <= time_sec
        <= config["baseline_end"]
    ):
        acc["sum"] += frame
        acc["sumsq"] += frame * frame
        acc["n"] += 1

    if (
        config["response_start"]
        <= time_sec
        <= config["response_end"]
    ):
        acc["response_buffer"].append(
            frame.astype(np.float32, copy=False)
        )

        if acc["response_buffer"]:
            smooth = np.mean(
                np.stack(
                    list(acc["response_buffer"]),
                    axis=0,
                ),
                axis=0,
            )

            acc["response_max"] = np.maximum(
                acc["response_max"],
                smooth,
            )


def finalize_event_map(acc):
    if acc["n"] < 2:
        return None

    mean = acc["sum"] / acc["n"]

    variance = (
        acc["sumsq"] / acc["n"]
        - mean * mean
    )

    variance = np.maximum(variance, 0)
    noise = np.sqrt(variance)
    noise = np.maximum(noise, PIXEL_NOISE_FLOOR)

    response_max = acc["response_max"]

    if not np.any(np.isfinite(response_max)):
        return None

    delta = response_max - mean
    z = delta / noise

    return {
        "baseline_mean": mean,
        "noise": noise,
        "response_max": response_max,
        "delta": delta,
        "z": z,
    }


def select_hotspot_for_cell(cell_mask, event_map):
    """
    Choose the strongest connected Z-positive subregion inside one tumor cell.

    Memory-efficient implementation:
      - analysis is restricted to the tumor-cell bounding box;
      - hotspot/top-percentile ROIs are returned as FLAT PIXEL INDICES rather
        than full-size boolean images.

    Also generates a top-percentile backup ROI for tiny/diffuse responses.
    """
    coords = np.argwhere(cell_mask)

    if coords.size == 0:
        return {
            "hotspot_indices": np.asarray([], dtype=np.int64),
            "top_indices": np.asarray([], dtype=np.int64),
            "hotspot_found": False,
            "hotspot_area": 0,
            "cell_area": 0,
            "hotspot_fraction": np.nan,
            "subcellular": False,
            "hotspot_mean_z": np.nan,
            "hotspot_mean_delta": np.nan,
        }

    r0, c0 = np.min(coords, axis=0)
    r1, c1 = np.max(coords, axis=0) + 1

    local_cell = cell_mask[r0:r1, c0:c1]
    local_z = event_map["z"][r0:r1, c0:c1]
    local_delta = event_map["delta"][r0:r1, c0:c1]

    candidate = (
        local_cell
        & np.isfinite(local_z)
        & (local_z >= HOTSPOT_Z_THRESHOLD)
        & (local_delta > 0)
    )

    candidate = morphology.remove_small_objects(
        candidate,
        max_size=max(0, int(HOTSPOT_MIN_AREA) - 1),
    )

    labels = measure.label(candidate)

    best_local = np.zeros_like(local_cell, dtype=bool)
    best_score = -np.inf

    for region in measure.regionprops(labels):
        component = labels == region.label
        values = local_z[component]

        if values.size == 0:
            continue

        score = float(
            np.nanmean(values)
            * math.sqrt(max(region.area, 1))
        )

        if score > best_score:
            best_score = score
            best_local = component

    # Convert local connected hotspot to global flat indices.
    hotspot_rows, hotspot_cols = np.where(best_local)
    hotspot_rows = hotspot_rows + r0
    hotspot_cols = hotspot_cols + c0

    full_width = cell_mask.shape[1]

    hotspot_indices = (
        hotspot_rows.astype(np.int64) * full_width
        + hotspot_cols.astype(np.int64)
    )

    # Top-percentile backup ROI within this cell.
    cell_rows, cell_cols = np.where(local_cell)
    cell_z = local_z[local_cell]

    top_indices = np.asarray([], dtype=np.int64)

    finite = np.isfinite(cell_z)

    if np.any(finite):
        valid_z = cell_z[finite]
        valid_rows = cell_rows[finite] + r0
        valid_cols = cell_cols[finite] + c0

        percentile = 100.0 - TOP_RESPONSE_PERCENT
        cutoff = np.percentile(valid_z, percentile)

        selected = valid_z >= cutoff

        top_indices = (
            valid_rows[selected].astype(np.int64) * full_width
            + valid_cols[selected].astype(np.int64)
        )

    cell_area = int(np.sum(local_cell))
    hotspot_area = int(len(hotspot_indices))

    fraction = (
        hotspot_area / cell_area
        if cell_area > 0
        else np.nan
    )

    return {
        "hotspot_indices": hotspot_indices,
        "top_indices": top_indices,
        "hotspot_found": bool(hotspot_area >= HOTSPOT_MIN_AREA),
        "hotspot_area": hotspot_area,
        "cell_area": cell_area,
        "hotspot_fraction": fraction,
        "subcellular": bool(
            hotspot_area > 0
            and fraction <= HOTSPOT_SUBCELLULAR_FRACTION
        ),
        "hotspot_mean_z": (
            float(np.nanmean(local_z[best_local]))
            if hotspot_area > 0
            else np.nan
        ),
        "hotspot_mean_delta": (
            float(np.nanmean(local_delta[best_local]))
            if hotspot_area > 0
            else np.nan
        ),
    }


# =====================================================================
# CORRELATION
# =====================================================================

def best_lagged_correlation(
    neuron_traces,
    tumor_trace,
    times,
    start=25.0,
    end=42.0,
    max_lag_sec=3.0,
):
    if neuron_traces.size == 0:
        return np.nan, np.nan, None

    times = np.asarray(times, dtype=float)
    window = (times >= start) & (times <= end)

    if np.sum(window) < 5:
        return np.nan, np.nan, None

    target = np.asarray(tumor_trace, dtype=float)[window]
    neurons = neuron_traces[:, window]

    dt_values = np.diff(times)
    dt_values = dt_values[np.isfinite(dt_values) & (dt_values > 0)]

    if dt_values.size == 0:
        return np.nan, np.nan, None

    dt = float(np.median(dt_values))
    max_lag_frames = max(1, int(round(max_lag_sec / dt)))

    best_corr = -np.inf
    best_lag = np.nan
    best_neuron = None

    for neuron_idx in range(neurons.shape[0]):
        ntrace = neurons[neuron_idx]

        for lag in range(-max_lag_frames, max_lag_frames + 1):
            if lag < 0:
                a = ntrace[-lag:]
                b = target[:len(target) + lag]
            elif lag > 0:
                a = ntrace[:-lag]
                b = target[lag:]
            else:
                a = ntrace
                b = target

            finite = np.isfinite(a) & np.isfinite(b)

            if np.sum(finite) < 5:
                continue

            aa = a[finite]
            bb = b[finite]

            if np.std(aa) <= 1e-12 or np.std(bb) <= 1e-12:
                continue

            corr = float(np.corrcoef(aa, bb)[0, 1])

            if corr > best_corr:
                best_corr = corr
                best_lag = lag * dt
                best_neuron = neuron_idx + 1

    if best_corr == -np.inf:
        return np.nan, np.nan, None

    return best_corr, best_lag, best_neuron


# =====================================================================
# QC PLOTTING
# =====================================================================

def draw_label_contours(ax, labels, color, prefix):
    for region in measure.regionprops(labels):
        mask = labels == region.label
        contours = measure.find_contours(mask, 0.5)

        for contour in contours:
            ax.plot(
                contour[:, 1],
                contour[:, 0],
                linewidth=0.8,
                color=color,
            )

        y, x = region.centroid
        ax.text(
            x,
            y,
            f"{prefix}{region.label}",
            color=color,
            fontsize=7,
            ha="center",
            va="center",
        )


def save_segmentation_qc(
    out_path,
    red_ref,
    green_ref,
    neuron_labels,
    tumor_labels,
    hotspots,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 7),
    )

    axes[0].imshow(red_ref, cmap="gray")
    draw_label_contours(
        axes[0],
        neuron_labels,
        "red",
        "N",
    )
    axes[0].set_title("Red channel — neuron segmentation")
    axes[0].axis("off")

    axes[1].imshow(green_ref, cmap="gray")
    draw_label_contours(
        axes[1],
        tumor_labels,
        "lime",
        "T",
    )

    # Event hotspot contours.
    event_colors = {
        "electric": "yellow",
        "glutamate": "cyan",
    }

    for event_name, per_cell in hotspots.items():
        color = event_colors.get(event_name, "orange")

        for tumor_id, result in per_cell.items():
            indices = result["hotspot_indices"]

            if len(indices) == 0:
                continue

            mask = np.zeros(
                tumor_labels.shape,
                dtype=bool,
            )
            mask.ravel()[indices] = True

            for contour in measure.find_contours(mask, 0.5):
                axes[1].plot(
                    contour[:, 1],
                    contour[:, 0],
                    linewidth=1.4,
                    color=color,
                )

    axes[1].set_title(
        "Green channel — tumor cells + detected hotspots\n"
        "yellow = electrical; cyan = glutamate"
    )
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(
        out_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)



def _dark_colorize_map(values, color_name):
    values = np.asarray(values, dtype=float)
    values[~np.isfinite(values)] = 0.0
    values = np.maximum(values, 0.0)

    vmax = (
        np.percentile(values[values > 0], 99.0)
        if np.any(values > 0)
        else 1.0
    )

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    scaled = np.clip(
        values / vmax,
        0.0,
        1.0,
    )

    rgb = np.zeros(
        values.shape + (3,),
        dtype=np.uint8,
    )

    if color_name == "red":
        rgb[..., 0] = np.round(
            255.0 * scaled
        ).astype(np.uint8)
    elif color_name == "green":
        rgb[..., 1] = np.round(
            255.0 * scaled
        ).astype(np.uint8)

    return rgb


def save_event_map_qc(
    out_path,
    event_maps_red,
    event_maps_green,
):
    """
    Dark 2x2 z-value heatmap panel without annotations.

        upper left  = electrical red z-map
        upper right = electrical green z-map
        lower left  = glutamate red z-map
        lower right = glutamate green z-map
    """
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 8),
        facecolor="black",
    )

    layout = [
        ("electric", event_maps_red, "red", 0, 0),
        ("electric", event_maps_green, "green", 0, 1),
        ("glutamate", event_maps_red, "red", 1, 0),
        ("glutamate", event_maps_green, "green", 1, 1),
    ]

    for event_name, maps, color_name, row, col in layout:
        ax = axes[row, col]
        ax.set_facecolor("black")

        event_map = maps.get(event_name)

        if event_map is None or event_map.get("z") is None:
            rgb = np.zeros(
                (32, 32, 3),
                dtype=np.uint8,
            )
        else:
            rgb = _dark_colorize_map(
                event_map["z"],
                color_name,
            )

        ax.imshow(rgb)
        ax.axis("off")

    fig.subplots_adjust(
        left=0,
        right=1,
        bottom=0,
        top=1,
        wspace=0.01,
        hspace=0.01,
    )

    fig.savefig(
        out_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0,
        facecolor="black",
    )
    plt.close(fig)


def save_trace_plot(out_path, times, traces):
    """
    Plot all extracted traces with event annotations.
    """
    times = np.asarray(times, dtype=float)

    fig, ax = plt.subplots(figsize=(12, 7))

    for name, values in traces.items():
        if name == "time_sec":
            continue

        values = np.asarray(values, dtype=float)

        if name.startswith("neuron"):
            color = "darkred"
            alpha = 0.65
        elif "hotspot" in name:
            color = "darkgreen"
            alpha = 0.95
        elif name.startswith("tumor"):
            color = "green"
            alpha = 0.45
        else:
            color = None
            alpha = 0.5

        ax.plot(
            times,
            values,
            linewidth=1.0,
            alpha=alpha,
            color=color,
        )

    ax.axvspan(
        ELECTRIC_START,
        ELECTRIC_END,
        alpha=0.10,
        color="gray",
    )

    if np.nanmax(times) >= GLUTAMATE_START:
        ax.axvline(
            GLUTAMATE_START,
            linewidth=1.0,
            linestyle="--",
            color="black",
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Raw / background-corrected fluorescence")
    ax.set_title("Extracted red-neuron and green-tumor traces")
    ax.grid(True, alpha=0.15)

    fig.tight_layout()
    fig.savefig(
        out_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


# =====================================================================
# OUTPUT
# =====================================================================

def write_wide_csv(path, times, traces):
    names = [
        key
        for key in traces.keys()
        if key != "time_sec"
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)

        writer.writerow(
            ["time_sec"] + names
        )

        for i, t in enumerate(times):
            writer.writerow(
                [t]
                + [
                    traces[name][i]
                    for name in names
                ]
            )


def append_quantification_block(ws, dataset_name, times, traces):
    """Append one dataset to the streaming workbook."""
    ws.append([dataset_name, "time", *map(float, times)])
    for name, values in traces.items():
        if name == "time_sec":
            continue
        ws.append([None, name, *(float(v) if np.isfinite(v) else None for v in values)])
    ws.append([])
    ws.append([])


# =====================================================================
# MAIN ANALYSIS
# =====================================================================

def process_source(source, root_output):
    print()
    print("=" * 88)
    print(f"PROCESSING : {source.name}")
    print(f"TYPE       : {source.kind}")
    print(f"FRAMES     : {source.n_frames}")
    print(f"dt         : {source.dt:.4g} s")
    print(f"DURATION   : {source.duration:.2f} s")
    print(f"SIZE       : {source.width} x {source.height}")
    print("=" * 88)

    if source.duration > MAX_MOVIE_DURATION_SEC:
        raise ValueError(
            f"{source.name} is {source.duration:.1f} s long, "
            f"which exceeds MAX_MOVIE_DURATION_SEC={MAX_MOVIE_DURATION_SEC}."
        )

    relative_output = getattr(
        source,
        "output_relpath",
        Path(source.name),
    )
    movie_dir = root_output / relative_output
    movie_dir.mkdir(parents=True, exist_ok=True)

    # Save the spectral-unmixing calibration so every quantitative result
    # remains traceable to the applied red->green correction.
    if hasattr(source, "crosstalk_info"):
        correction_file = (
            movie_dir
            / f"{source.name}_red_to_green_correction.csv"
        )

        with correction_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)

            writer.writerow(
                [
                    "source",
                    "mode",
                    "alpha_red_to_green",
                    "red_background",
                    "method",
                    "n_pixels_used",
                    "red_response_threshold",
                ]
            )

            writer.writerow(
                [
                    source.name,
                    RED_TO_GREEN_CROSSTALK_MODE,
                    getattr(source, "red_to_green_alpha", np.nan),
                    getattr(source, "red_background", np.nan),
                    source.crosstalk_info.get("method", ""),
                    source.crosstalk_info.get("n_pixels", ""),
                    source.crosstalk_info.get(
                        "red_response_threshold",
                        "",
                    ),
                ]
            )

    shape = (source.height, source.width)

    # -------------------------------------------------------------
    # PASS 1:
    # registration shifts + mean/max projections
    # -------------------------------------------------------------
    sum_red = np.zeros(shape, dtype=np.float64)
    sum_green = np.zeros(shape, dtype=np.float64)

    max_red = np.full(shape, -np.inf, dtype=np.float32)
    max_green = np.full(shape, -np.inf, dtype=np.float32)

    shifts = []
    reference_small = None
    count = 0

    for frame_idx, time_sec, red, green in source.iter_frames():
        if reference_small is None:
            combined = 0.5 * (
                red.astype(np.float32)
                + green.astype(np.float32)
            )
            reference_small = resize_for_registration(combined)
            shift_xy = (0.0, 0.0)
        else:
            shift_xy = estimate_shift(
                reference_small,
                red,
                green,
            )

        shifts.append(shift_xy)

        red_reg = apply_shift(red, shift_xy)
        green_reg = apply_shift(green, shift_xy)

        sum_red += red_reg
        sum_green += green_reg

        max_red = np.maximum(max_red, red_reg)
        max_green = np.maximum(max_green, green_reg)

        count += 1

    if count == 0:
        raise RuntimeError(
            f"No frames could be read from {source.name}"
        )

    mean_red = (
        sum_red / count
    ).astype(np.float32)

    mean_green = (
        sum_green / count
    ).astype(np.float32)

    red_ref = (
        SEGMENT_REFERENCE_MAX_WEIGHT * max_red
        + (1 - SEGMENT_REFERENCE_MAX_WEIGHT) * mean_red
    )

    green_ref = (
        SEGMENT_REFERENCE_MAX_WEIGHT * max_green
        + (1 - SEGMENT_REFERENCE_MAX_WEIGHT) * mean_green
    )

    # -------------------------------------------------------------
    # Cell segmentation
    # -------------------------------------------------------------
    neuron_labels = segment_cells(
        red_ref,
        min_area=NEURON_MIN_AREA,
        max_area=NEURON_MAX_AREA,
        threshold_factor=RED_THRESHOLD_FACTOR,
    )

    tumor_labels = segment_cells(
        green_ref,
        min_area=TUMOR_MIN_AREA,
        max_area=TUMOR_MAX_AREA,
        threshold_factor=GREEN_THRESHOLD_FACTOR,
    )

    n_neurons = int(neuron_labels.max())
    n_tumors = int(tumor_labels.max())

    print(f"Detected neuron ROIs : {n_neurons}")
    print(f"Detected tumor ROIs  : {n_tumors}")

    # -------------------------------------------------------------
    # PASS 2:
    # whole-cell traces + event maps
    # -------------------------------------------------------------
    times = np.full(
        source.n_frames,
        np.nan,
        dtype=np.float64,
    )

    neuron_traces = np.full(
        (n_neurons, source.n_frames),
        np.nan,
        dtype=np.float32,
    )

    tumor_traces = np.full(
        (n_tumors, source.n_frames),
        np.nan,
        dtype=np.float32,
    )

    event_configs = make_event_config(source.duration)

    red_accumulators = {
        name: new_event_accumulator(shape)
        for name in event_configs
    }

    green_accumulators = {
        name: new_event_accumulator(shape)
        for name in event_configs
    }

    frames_read = 0

    for frame_idx, time_sec, red, green in source.iter_frames():
        if frame_idx >= len(shifts):
            shift_xy = (0.0, 0.0)
        else:
            shift_xy = shifts[frame_idx]

        red_reg = apply_shift(red, shift_xy)
        green_reg = apply_shift(green, shift_xy)

        if frame_idx < len(times):
            times[frame_idx] = time_sec

        if n_neurons:
            neuron_traces[:, frame_idx] = label_means(
                red_reg,
                neuron_labels,
            )

        if n_tumors:
            tumor_traces[:, frame_idx] = label_means(
                green_reg,
                tumor_labels,
            )

        for name, config in event_configs.items():
            update_event_accumulator(
                red_accumulators[name],
                red_reg,
                time_sec,
                config,
            )

            update_event_accumulator(
                green_accumulators[name],
                green_reg,
                time_sec,
                config,
            )

        frames_read += 1

    # Trim if metadata frame count was slightly wrong.
    valid_frame_count = min(
        frames_read,
        source.n_frames,
    )

    times = times[:valid_frame_count]
    neuron_traces = neuron_traces[:, :valid_frame_count]
    tumor_traces = tumor_traces[:, :valid_frame_count]

    event_maps_red = {
        name: finalize_event_map(acc)
        for name, acc in red_accumulators.items()
    }

    event_maps_green = {
        name: finalize_event_map(acc)
        for name, acc in green_accumulators.items()
    }

    # Tumor hotspot detection uses the green tumor-reporter maps.
    event_maps = event_maps_green

    # -------------------------------------------------------------
    # Detect tumor hotspots inside each segmented tumor cell
    # -------------------------------------------------------------
    hotspots = {}

    for event_name, event_map in event_maps.items():
        hotspots[event_name] = {}

        if event_map is None:
            continue

        for tumor_id in range(1, n_tumors + 1):
            cell_mask = tumor_labels == tumor_id

            hotspots[event_name][tumor_id] = (
                select_hotspot_for_cell(
                    cell_mask,
                    event_map,
                )
            )

    # -------------------------------------------------------------
    # PASS 3:
    # full-time traces from hotspot and top-percentile ROIs
    # -------------------------------------------------------------
    roi_indices = {}
    roi_names = []

    for event_name, per_cell in hotspots.items():
        for tumor_id, result in per_cell.items():
            if result["hotspot_found"]:
                name = (
                    f"tumor{tumor_id}_hotspot_{event_name}"
                )
                roi_indices[name] = result["hotspot_indices"]
                roi_names.append(name)

            if len(result["top_indices"]) > 0:
                name = (
                    f"tumor{tumor_id}_top{TOP_RESPONSE_PERCENT:g}pct_"
                    f"{event_name}"
                )
                roi_indices[name] = result["top_indices"]
                roi_names.append(name)

    hotspot_traces = {
        name: np.full(
            valid_frame_count,
            np.nan,
            dtype=np.float32,
        )
        for name in roi_names
    }

    if roi_names:
        for frame_idx, time_sec, red, green in source.iter_frames():
            if frame_idx >= valid_frame_count:
                break

            shift_xy = (
                shifts[frame_idx]
                if frame_idx < len(shifts)
                else (0.0, 0.0)
            )

            green_reg = apply_shift(
                green,
                shift_xy,
            )

            flat_green = green_reg.ravel()

            for name in roi_names:
                indices = roi_indices[name]

                if len(indices):
                    hotspot_traces[name][frame_idx] = float(
                        np.mean(flat_green[indices])
                    )

    # -------------------------------------------------------------
    # Assemble trace dictionary
    # -------------------------------------------------------------
    traces = {
        "time_sec": times,
    }

    for i in range(n_neurons):
        traces[f"neuron{i + 1}"] = neuron_traces[i]

    for i in range(n_tumors):
        traces[f"tumor{i + 1}_whole"] = tumor_traces[i]

    for name, values in hotspot_traces.items():
        traces[name] = values

    # -------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------
    metrics = []

    for event_name, per_cell in hotspots.items():
        for tumor_id, result in per_cell.items():
            row = {
                "video": source.name,
                "tumor_id": tumor_id,
                "event": event_name,
                "hotspot_found": result["hotspot_found"],
                "hotspot_area_px": result["hotspot_area"],
                "cell_area_px": result["cell_area"],
                "hotspot_fraction": result["hotspot_fraction"],
                "subcellular": result["subcellular"],
                "hotspot_mean_z": result["hotspot_mean_z"],
                "hotspot_mean_delta": result["hotspot_mean_delta"],
                "best_neuron": "",
                "neuron_tumor_corr": np.nan,
                "lag_sec": np.nan,
            }

            if (
                event_name == "electric"
                and result["hotspot_found"]
                and n_neurons > 0
            ):
                trace_name = (
                    f"tumor{tumor_id}_hotspot_electric"
                )

                if trace_name in hotspot_traces:
                    corr, lag, neuron_id = (
                        best_lagged_correlation(
                            neuron_traces,
                            hotspot_traces[trace_name],
                            times,
                        )
                    )

                    row["best_neuron"] = (
                        neuron_id
                        if neuron_id is not None
                        else ""
                    )
                    row["neuron_tumor_corr"] = corr
                    row["lag_sec"] = lag

            metrics.append(row)

    # -------------------------------------------------------------
    # Save output
    # -------------------------------------------------------------
    if SAVE_PER_VIDEO_CSV:
        write_wide_csv(
            movie_dir / f"{source.name}_traces.csv",
            times,
            traces,
        )

        metric_file = (
            movie_dir / f"{source.name}_hotspot_metrics.csv"
        )

        with metric_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            fieldnames = [
                "video",
                "tumor_id",
                "event",
                "hotspot_found",
                "hotspot_area_px",
                "cell_area_px",
                "hotspot_fraction",
                "subcellular",
                "hotspot_mean_z",
                "hotspot_mean_delta",
                "best_neuron",
                "neuron_tumor_corr",
                "lag_sec",
            ]

            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(metrics)

    if SAVE_QC_IMAGES:
        save_segmentation_qc(
            movie_dir / f"{source.name}_segmentation_hotspots.png",
            red_ref,
            green_ref,
            neuron_labels,
            tumor_labels,
            hotspots,
        )

        save_event_map_qc(
            movie_dir / f"{source.name}_event_maps.png",
            event_maps_red,
            event_maps_green,
        )

    if SAVE_TRACE_PLOTS:
        save_trace_plot(
            movie_dir / f"{source.name}_all_traces.png",
            times,
            traces,
        )

    return {
        "source_name": source.name,
        "times": times,
        "traces": traces,
        "metrics": metrics,
        "n_neurons": n_neurons,
        "n_tumors": n_tumors,
        "output_dir": movie_dir,
        "_shifts": shifts,
        "_neuron_labels": neuron_labels,
        "_tumor_labels": tumor_labels,
        "_hotspots": hotspots,
        "_hotspot_traces": hotspot_traces,
        "_event_configs": event_configs,
        "_event_maps_red": event_maps_red,
        "_event_maps_green": event_maps_green,
        "_red_ref": red_ref,
        "_green_ref": green_ref,
        "_source_object": source,
    }


# =====================================================================
# Z-SCORE QUANTIFICATION + POSITIVE-EVENT CLIPS
# =====================================================================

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


def build_event_zscore_traces(traces, times, event_configs):
    z_by_event = {}
    baseline_parameters = {}

    for event_name, cfg in event_configs.items():
        z_by_event[event_name] = {}
        baseline_parameters[event_name] = {}

        for trace_name, values in traces.items():
            if trace_name == "time_sec":
                continue

            z, center, scale = trace_z_over_baseline(
                values,
                times,
                cfg["baseline_start"],
                cfg["baseline_end"],
            )

            z_by_event[event_name][trace_name] = z
            baseline_parameters[event_name][trace_name] = {
                "center": center,
                "scale": scale,
            }

    return z_by_event, baseline_parameters


def _has_consecutive_true(mask, minimum):
    run = 0

    for value in np.asarray(mask, dtype=bool):
        if value:
            run += 1
            if run >= minimum:
                return True
        else:
            run = 0

    return False


def evaluate_positive_z_event(z_trace, times, response_start, response_end):
    z_trace = np.asarray(z_trace, dtype=float)
    times = np.asarray(times, dtype=float)

    mask = (
        np.isfinite(times)
        & np.isfinite(z_trace)
        & (times >= response_start)
        & (times <= response_end)
    )

    if not np.any(mask):
        return {
            "positive": False,
            "peak_z": np.nan,
            "peak_time_sec": np.nan,
            "n_frames_above_threshold": 0,
        }

    z = z_trace[mask]
    t = times[mask]

    peak_idx = int(np.nanargmax(z))
    above = z >= POSITIVE_Z_THRESHOLD

    return {
        "positive": _has_consecutive_true(
            above,
            POSITIVE_MIN_CONSECUTIVE_FRAMES,
        ),
        "peak_z": float(z[peak_idx]),
        "peak_time_sec": float(t[peak_idx]),
        "n_frames_above_threshold": int(np.sum(above)),
    }


def write_event_zscore_csv(path, times, z_by_event):
    columns = []

    for event_name, trace_dict in z_by_event.items():
        for trace_name, values in trace_dict.items():
            columns.append(
                (
                    f"{trace_name}_z_{event_name}",
                    np.asarray(values, dtype=float),
                )
            )

    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_sec"] + [name for name, _ in columns])

        for i, t in enumerate(times):
            row = [float(t)]

            for _, values in columns:
                if i < len(values) and np.isfinite(values[i]):
                    row.append(float(values[i]))
                else:
                    row.append("")

            writer.writerow(row)


def save_event_zscore_plot(path, times, event_name, cfg, z_traces):
    fig, ax = plt.subplots(figsize=(12, 7))

    for name, values in z_traces.items():
        # Keep the plot readable:
        # all neurons + whole tumor cells + hotspot belonging to this event.
        include = (
            name.startswith("neuron")
            or name.endswith("_whole")
            or f"_hotspot_{event_name}" in name
        )

        if not include:
            continue

        if name.startswith("neuron"):
            color = "red"
            linewidth = 1.3
            alpha = 0.65
        elif "_hotspot_" in name:
            color = "darkgreen"
            linewidth = 1.8
            alpha = 0.95
        else:
            color = "green"
            linewidth = 1.0
            alpha = 0.45

        ax.plot(
            times,
            values,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.35)
    ax.axhline(
        POSITIVE_Z_THRESHOLD,
        color="black",
        linewidth=1.0,
        linestyle="--",
        alpha=0.65,
        label=f"positive threshold z={POSITIVE_Z_THRESHOLD:g}",
    )
    ax.axvspan(
        cfg["response_start"],
        cfg["response_end"],
        color="gray",
        alpha=0.12,
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Z-value over baseline")
    ax.set_title(
        f"{event_name.capitalize()} response: neurons (red) and tumor signals (green)"
    )
    ax.grid(True, alpha=0.15)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)


def _fixed_display_limits(reference):
    finite = np.asarray(reference, dtype=float)
    finite = finite[np.isfinite(finite)]

    if finite.size == 0:
        return 0.0, 1.0

    lo, hi = np.percentile(finite, [1.0, 99.7])

    if hi <= lo:
        hi = lo + 1.0

    return float(lo), float(hi)


def _scale_display_channel(channel, lo, hi):
    scaled = (np.asarray(channel, dtype=float) - lo) / (hi - lo)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _mask_from_indices(indices, shape):
    mask = np.zeros(shape, dtype=np.uint8)

    if len(indices):
        mask.ravel()[np.asarray(indices, dtype=np.int64)] = 255

    return mask


def _draw_mask_contour(frame_bgr, mask_u8, color, thickness):
    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if contours:
        cv2.drawContours(
            frame_bgr,
            contours,
            -1,
            color,
            thickness,
        )


def _open_clip_writer(mp4_path, width, height, fps):
    mp4_path = Path(mp4_path)

    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )

    if writer.isOpened():
        return writer, mp4_path

    writer.release()

    avi_path = mp4_path.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(avi_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (int(width), int(height)),
    )

    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Could not create MP4 or AVI positive-event clip.")

    return writer, avi_path


def save_positive_z_clip(
    source,
    out_path,
    shifts,
    neuron_labels,
    tumor_labels,
    hotspot_indices,
    tumor_id,
    event_name,
    z_trace,
    peak_z,
    peak_time_sec,
    red_ref,
    green_ref,
):
    start_time = max(
        0.0,
        peak_time_sec - CLIP_SECONDS_BEFORE_PEAK,
    )
    end_time = min(
        source.duration,
        peak_time_sec + CLIP_SECONDS_AFTER_PEAK,
    )

    fps = (
        float(CLIP_OUTPUT_FPS)
        if CLIP_OUTPUT_FPS is not None
        else 1.0 / source.dt
    )

    writer, actual_path = _open_clip_writer(
        out_path,
        source.width,
        source.height,
        fps,
    )

    red_lo, red_hi = _fixed_display_limits(red_ref)
    green_lo, green_hi = _fixed_display_limits(green_ref)

    neuron_mask = ((neuron_labels > 0).astype(np.uint8) * 255)
    tumor_mask = ((tumor_labels == tumor_id).astype(np.uint8) * 255)
    hotspot_mask = _mask_from_indices(
        hotspot_indices,
        tumor_labels.shape,
    )

    n_written = 0

    for frame_idx, time_sec, red, green in source.iter_frames():
        if time_sec < start_time:
            continue
        if time_sec > end_time:
            break

        shift_xy = (
            shifts[frame_idx]
            if frame_idx < len(shifts)
            else (0.0, 0.0)
        )

        red_reg = apply_shift(red, shift_xy)
        green_reg = apply_shift(green, shift_xy)

        r = _scale_display_channel(red_reg, red_lo, red_hi)
        g = _scale_display_channel(green_reg, green_lo, green_hi)
        b = np.zeros_like(r)

        rgb = np.dstack([r, g, b])
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Neurons red; selected tumor cell green; hotspot yellow.
        _draw_mask_contour(frame, neuron_mask, (0, 0, 255), 1)
        _draw_mask_contour(frame, tumor_mask, (0, 255, 0), 2)
        _draw_mask_contour(frame, hotspot_mask, (0, 255, 255), 2)

        current_z = np.nan
        if frame_idx < len(z_trace):
            current_z = z_trace[frame_idx]

        cv2.putText(
            frame,
            f"{source.name} | tumor {tumor_id} | {event_name}",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"time {time_sec:.1f} s",
            (15, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if np.isfinite(current_z):
            z_text = f"hotspot z {current_z:.2f} | peak {peak_z:.2f}"
        else:
            z_text = f"peak hotspot z {peak_z:.2f}"

        cv2.putText(
            frame,
            z_text,
            (15, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        n_written += 1

    writer.release()

    if n_written == 0:
        try:
            actual_path.unlink()
        except Exception:
            pass
        return None

    return actual_path


# Keep the original v3 processing routine and extend its output.
_process_source_v3_core = process_source


def process_source(source, root_output):
    result = _process_source_v3_core(
        source,
        root_output,
    )

    times = result["times"]
    raw_traces = dict(result["traces"])
    event_configs = result["_event_configs"]

    z_by_event, baseline_parameters = build_event_zscore_traces(
        raw_traces,
        times,
        event_configs,
    )

    movie_dir = Path(result["output_dir"])

    # Separate z-score CSV.
    write_event_zscore_csv(
        movie_dir / f"{source.name}_zscore_traces.csv",
        times,
        z_by_event,
    )

    # Comparable neuron/tumor z-score plots.
    if SAVE_TRACE_PLOTS:
        for event_name, z_traces in z_by_event.items():
            save_event_zscore_plot(
                movie_dir / f"{source.name}_{event_name}_zscore_traces.png",
                times,
                event_name,
                event_configs[event_name],
                z_traces,
            )

    # Determine positivity for every detected tumor hotspot.
    positive_events = []
    enhanced_metrics = []

    for row in result["metrics"]:
        row = dict(row)
        event_name = row["event"]
        tumor_id = int(row["tumor_id"])
        trace_name = f"tumor{tumor_id}_hotspot_{event_name}"

        z_trace = z_by_event.get(event_name, {}).get(trace_name)
        cfg = event_configs[event_name]

        positivity = {
            "positive": False,
            "peak_z": np.nan,
            "peak_time_sec": np.nan,
            "n_frames_above_threshold": 0,
        }

        if row.get("hotspot_found") and z_trace is not None:
            positivity = evaluate_positive_z_event(
                z_trace,
                times,
                cfg["response_start"],
                cfg["response_end"],
            )

        row["positive"] = positivity["positive"]
        row["peak_z_trace"] = positivity["peak_z"]
        row["peak_time_sec"] = positivity["peak_time_sec"]
        row["positive_frames"] = positivity["n_frames_above_threshold"]

        enhanced_metrics.append(row)

        if positivity["positive"]:
            hotspot_info = (
                result["_hotspots"]
                .get(event_name, {})
                .get(tumor_id)
            )

            if hotspot_info is not None:
                positive_events.append(
                    {
                        "event_name": event_name,
                        "tumor_id": tumor_id,
                        "z_trace": z_trace,
                        "peak_z": positivity["peak_z"],
                        "peak_time_sec": positivity["peak_time_sec"],
                        "hotspot_indices": hotspot_info["hotspot_indices"],
                    }
                )

    result["metrics"] = enhanced_metrics
    result["event_z_traces"] = z_by_event
    result["zscore_baselines"] = baseline_parameters
    result["positive_events"] = positive_events

    # Rewrite the per-video metrics CSV with the positivity columns included.
    if SAVE_PER_VIDEO_CSV:
        metric_file = movie_dir / f"{source.name}_hotspot_metrics.csv"

        fieldnames = [
            "video",
            "tumor_id",
            "event",
            "hotspot_found",
            "positive",
            "peak_z_trace",
            "peak_time_sec",
            "positive_frames",
            "hotspot_area_px",
            "cell_area_px",
            "hotspot_fraction",
            "subcellular",
            "hotspot_mean_z",
            "hotspot_mean_delta",
            "best_neuron",
            "neuron_tumor_corr",
            "lag_sec",
        ]

        with metric_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(enhanced_metrics)

    # Add z-score traces to the combined Excel output generated by run().
    # Raw traces stay unchanged; z-score rows are added with explicit names.
    combined_traces = dict(result["traces"])

    for event_name, z_traces in z_by_event.items():
        for trace_name, values in z_traces.items():
            combined_traces[
                f"{trace_name}_z_{event_name}"
            ] = values

    result["traces"] = combined_traces

    # Positive-event clips only.
    #
    # Keep output compact: select only the strongest positive tumor hotspot
    # per event type (electrical and glutamate). Therefore each source movie
    # generates at most two short clips.
    clip_paths = []

    if SAVE_POSITIVE_EVENT_CLIPS and positive_events:
        selected_events = []

        for event_name in ("electric", "glutamate"):
            candidates = [
                event
                for event in positive_events
                if event["event_name"] == event_name
            ]

            candidates.sort(
                key=lambda event: (
                    -np.inf
                    if not np.isfinite(event["peak_z"])
                    else event["peak_z"]
                ),
                reverse=True,
            )

            selected_events.extend(
                candidates[:MAX_CLIPS_PER_EVENT]
            )

        for event in selected_events:
            # Save directly alongside the other processed outputs for this
            # source movie, rather than in a separate clip subfolder.
            preferred_path = (
                movie_dir
                / (
                    f"{source.name}_positive_{event['event_name']}_"
                    f"tumor{event['tumor_id']}.mp4"
                )
            )

            try:
                clip_path = save_positive_z_clip(
                    source=source,
                    out_path=preferred_path,
                    shifts=result["_shifts"],
                    neuron_labels=result["_neuron_labels"],
                    tumor_labels=result["_tumor_labels"],
                    hotspot_indices=event["hotspot_indices"],
                    tumor_id=event["tumor_id"],
                    event_name=event["event_name"],
                    z_trace=event["z_trace"],
                    peak_z=event["peak_z"],
                    peak_time_sec=event["peak_time_sec"],
                    red_ref=result["_red_ref"],
                    green_ref=result["_green_ref"],
                )

                if clip_path is not None:
                    clip_paths.append(clip_path)
                    print(f"Positive-event clip: {clip_path}")

            except Exception as exc:
                print(
                    f"Could not create clip for tumor {event['tumor_id']} "
                    f"({event['event_name']}): {exc}"
                )

    result["positive_clip_paths"] = clip_paths

    print(
        f"Positive tumor events in {source.name}: "
        f"{len(positive_events)}"
    )

    return result



# =====================================================================
# ONE COMPACT QC SUMMARY AVI PER FIELD OF VIEW
# =====================================================================

def _summary_bbox(mask):
    coords = np.argwhere(mask)

    if coords.size == 0:
        return None

    r0, c0 = np.min(coords, axis=0)
    r1, c1 = np.max(coords, axis=0) + 1

    return int(r0), int(r1), int(c0), int(c1)


def _summary_expand_box(box, margin, shape):
    r0, r1, c0, c1 = box
    h, w = shape[:2]

    return (
        max(0, r0 - margin),
        min(h, r1 + margin),
        max(0, c0 - margin),
        min(w, c1 + margin),
    )


def _summary_limits(reference):
    finite = np.asarray(
        reference,
        dtype=float,
    )
    finite = finite[np.isfinite(finite)]

    if finite.size == 0:
        return 0.0, 1.0

    lo, hi = np.percentile(
        finite,
        [1.0, 99.7],
    )

    if hi <= lo:
        hi = lo + 1.0

    return float(lo), float(hi)


def _summary_scale(channel, limits):
    lo, hi = limits

    result = (
        (np.asarray(channel, dtype=float) - lo)
        / (hi - lo)
        * 255.0
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def _summary_resize_mask(mask, size):
    return cv2.resize(
        np.asarray(mask, dtype=np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )


def _summary_draw_mask(frame, mask, color, thickness=1):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if contours:
        cv2.drawContours(
            frame,
            contours,
            -1,
            color,
            thickness,
        )


def _summary_get_frame(source, frame_index):
    getter = getattr(
        source,
        "get_frame",
        None,
    )

    if callable(getter):
        try:
            return getter(frame_index)
        except Exception:
            pass

    for idx, time_sec, red, green in source.iter_frames():
        if idx == frame_index:
            return time_sec, red, green

    return None, None, None


def _summary_static_z_panel(result):
    tile = int(SUMMARY_TILE_SIZE)

    panel = np.zeros(
        (2 * tile, 2 * tile, 3),
        dtype=np.uint8,
    )

    layout = [
        ("electric", result["_event_maps_red"], "red", 0, 0),
        ("electric", result["_event_maps_green"], "green", 0, 1),
        ("glutamate", result["_event_maps_red"], "red", 1, 0),
        ("glutamate", result["_event_maps_green"], "green", 1, 1),
    ]

    for event_name, maps, color_name, row, col in layout:
        event_map = maps.get(event_name)

        if event_map is None or event_map.get("z") is None:
            rgb = np.zeros(
                (tile, tile, 3),
                dtype=np.uint8,
            )
        else:
            rgb = _dark_colorize_map(
                event_map["z"],
                color_name,
            )
            rgb = cv2.resize(
                rgb,
                (tile, tile),
                interpolation=cv2.INTER_AREA,
            )

        y0 = row * tile
        y1 = y0 + tile
        x0 = col * tile
        x1 = x0 + tile

        panel[y0:y1, x0:x1] = rgb

    return panel




def _summary_full_hotspot_mask(result, entry):
    mask = np.zeros(
        result["_tumor_labels"].shape,
        dtype=np.uint8,
    )
    indices = np.asarray(
        entry["hotspot_indices"],
        dtype=np.int64,
    )
    mask.ravel()[indices] = 255
    return mask


def _summary_full_tumor_mask(result, entry):
    tumor_id = int(entry["tumor_id"])
    return (
        (result["_tumor_labels"] == tumor_id)
        .astype(np.uint8)
        * 255
    )


def _summary_mask_centroid(mask_u8):
    coords = np.argwhere(mask_u8 > 0)
    if coords.size == 0:
        return None
    r, c = np.mean(coords, axis=0)
    return float(r), float(c)


def _summary_overlay_selected_entries(panel_bgr, result, entries, row_index):
    """
    Overlay the selected electric-response tumor regions on one row of the left
    static panel. row_index = 0 (upper/electric) or 1 (lower/glutamate).
    """
    tile = int(SUMMARY_TILE_SIZE)
    out_h = tile
    out_w = 2 * tile

    y_offset = row_index * tile

    source_h, source_w = result["_tumor_labels"].shape

    sx = out_w / float(source_w)
    sy = out_h / float(source_h)

    for entry in entries:
        tumor_mask = _summary_full_tumor_mask(
            result,
            entry,
        )
        hotspot_mask = _summary_full_hotspot_mask(
            result,
            entry,
        )

        tumor_resized = cv2.resize(
            tumor_mask,
            (out_w, out_h),
            interpolation=cv2.INTER_NEAREST,
        )
        hotspot_resized = cv2.resize(
            hotspot_mask,
            (out_w, out_h),
            interpolation=cv2.INTER_NEAREST,
        )

        roi = panel_bgr[
            y_offset:y_offset + out_h,
            0:out_w,
        ]

        _summary_draw_mask(
            roi,
            tumor_resized,
            (255, 255, 255),
            1,
        )
        _summary_draw_mask(
            roi,
            hotspot_resized,
            (0, 255, 255),
            2,
        )

        center = _summary_mask_centroid(
            hotspot_mask
        )
        if center is None:
            center = _summary_mask_centroid(
                tumor_mask
            )

        if center is not None:
            r, c = center
            x = int(round(c * sx))
            y = int(round(r * sy)) + y_offset
            y = max(14, min(y, y_offset + out_h - 6))
            x = max(4, min(x, out_w - 20))

            label = str(entry["display_id"])
            cv2.putText(
                panel_bgr,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel_bgr,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )


def _summary_static_overlay_panel(result, entries):
    """
    Build the left static panel with TWO overlapped z-images:
      upper = electric response with red+green overlap
      lower = glutamate response with red+green overlap

    The selected electric-response tumor regions are drawn on top of both rows
    so they can be localized in the global response maps.
    """
    tile = int(SUMMARY_TILE_SIZE)

    panel = np.zeros(
        (2 * tile, 2 * tile, 3),
        dtype=np.uint8,
    )

    rows = [
        ("electric", 0),
        ("glutamate", 1),
    ]

    for event_name, row in rows:
        red_map = result["_event_maps_red"].get(
            event_name
        )
        green_map = result["_event_maps_green"].get(
            event_name
        )

        if red_map is None or red_map.get("z") is None:
            red_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        else:
            red_rgb = _dark_colorize_map(
                red_map["z"],
                "red",
            )

        if green_map is None or green_map.get("z") is None:
            green_rgb = np.zeros_like(red_rgb)
        else:
            green_rgb = _dark_colorize_map(
                green_map["z"],
                "green",
            )

        overlap = np.maximum(
            red_rgb,
            green_rgb,
        )

        overlap = cv2.resize(
            overlap,
            (2 * tile, tile),
            interpolation=cv2.INTER_AREA,
        )

        y0 = row * tile
        y1 = y0 + tile
        panel[y0:y1, : 2 * tile] = overlap

    panel_bgr = cv2.cvtColor(
        panel,
        cv2.COLOR_RGB2BGR,
    )

    # Show the same selected electric-response cells/areas on both the upper
    # electric map and the lower glutamate map for easy comparison.
    _summary_overlay_selected_entries(
        panel_bgr,
        result,
        entries,
        row_index=0,
    )
    _summary_overlay_selected_entries(
        panel_bgr,
        result,
        entries,
        row_index=1,
    )

    return cv2.cvtColor(
        panel_bgr,
        cv2.COLOR_BGR2RGB,
    )

def _summary_prepare_positive(result, event, display_id=None):
    tumor_labels = result["_tumor_labels"]
    neuron_labels = result["_neuron_labels"]

    tumor_id = int(event["tumor_id"])

    tumor_mask = tumor_labels == tumor_id

    hotspot_mask = np.zeros(
        tumor_labels.shape,
        dtype=bool,
    )

    hotspot_indices = np.asarray(
        event["hotspot_indices"],
        dtype=np.int64,
    )

    hotspot_mask.ravel()[hotspot_indices] = True

    box = _summary_bbox(
        tumor_mask | hotspot_mask
    )

    if box is None:
        return None

    box = _summary_expand_box(
        box,
        SUMMARY_CROP_MARGIN,
        tumor_labels.shape,
    )

    r0, r1, c0, c1 = box

    return {
        "display_id": display_id,
        "event_name": event["event_name"],
        "tumor_id": tumor_id,
        "peak_z": float(event["peak_z"]),
        "hotspot_indices": hotspot_indices,
        "z_trace": np.asarray(
            event["z_trace"],
            dtype=float,
        ),
        "stim_time": float(
            result["_event_configs"][
                event["event_name"]
            ]["response_start"]
        ),
        "times": np.asarray(
            result["times"],
            dtype=float,
        ),
        "box": box,
        "tumor_mask": (
            tumor_mask[r0:r1, c0:c1]
            .astype(np.uint8)
            * 255
        ),
        "hotspot_mask": (
            hotspot_mask[r0:r1, c0:c1]
            .astype(np.uint8)
            * 255
        ),
        "neuron_mask": (
            (neuron_labels > 0)[r0:r1, c0:c1]
            .astype(np.uint8)
            * 255
        ),
    }


def _summary_render_positive_tile(
    source,
    result,
    entry,
    frame_index,
    red_limits,
    green_limits,
):
    time_sec, red, green = _summary_get_frame(
        source,
        frame_index,
    )

    tile_size = int(SUMMARY_TILE_SIZE)

    if red is None or green is None:
        return np.zeros(
            (tile_size, tile_size, 3),
            dtype=np.uint8,
        )

    shift = (
        result["_shifts"][frame_index]
        if frame_index < len(result["_shifts"])
        else (0.0, 0.0)
    )

    red = apply_shift(red, shift)
    green = apply_shift(green, shift)

    r0, r1, c0, c1 = entry["box"]

    r = _summary_scale(
        red[r0:r1, c0:c1],
        red_limits,
    )
    g = _summary_scale(
        green[r0:r1, c0:c1],
        green_limits,
    )

    b = np.zeros_like(r)

    rgb = np.dstack([r, g, b])

    rgb = cv2.resize(
        rgb,
        (tile_size, tile_size),
        interpolation=cv2.INTER_AREA,
    )

    frame = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR,
    )

    neuron_mask = _summary_resize_mask(
        entry["neuron_mask"],
        tile_size,
    )
    tumor_mask = _summary_resize_mask(
        entry["tumor_mask"],
        tile_size,
    )
    hotspot_mask = _summary_resize_mask(
        entry["hotspot_mask"],
        tile_size,
    )

    # Subtle outlines help confirm that the dynamic spot belongs to the
    # detected tumor region.
    _summary_draw_mask(
        frame,
        neuron_mask,
        (0, 0, 255),
        1,
    )
    _summary_draw_mask(
        frame,
        tumor_mask,
        (0, 255, 0),
        1,
    )
    _summary_draw_mask(
        frame,
        hotspot_mask,
        (0, 255, 255),
        2,
    )

    current_z = np.nan

    if frame_index < len(entry["z_trace"]):
        current_z = entry["z_trace"][frame_index]

    label_prefix = (
        f"#{entry['display_id']} "
        if entry.get("display_id") is not None
        else ""
    )

    cv2.putText(
        frame,
        f"{label_prefix}{entry['event_name']} T{entry['tumor_id']}",
        (6, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if np.isfinite(current_z):
        z_text = (
            f"t={time_sec:.1f}s  "
            f"z={current_z:.1f}"
        )
    else:
        z_text = (
            f"t={time_sec:.1f}s  "
            f"peak={entry['peak_z']:.1f}"
        )

    cv2.putText(
        frame,
        z_text,
        (6, tile_size - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return frame


def _open_summary_avi(path, width, height, fps):
    path = Path(path).with_suffix(".avi")

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (int(width), int(height)),
    )

    if not writer.isOpened():
        writer.release()
        raise RuntimeError(
            "Could not create MJPG AVI summary file."
        )

    return writer, path



def save_source_summary_panel_movie(result):
    if not SAVE_SOURCE_SUMMARY_PANEL:
        return None

    # Show ONLY electrical-stimulation-induced tumor signals on the right.
    positive_events = [
        event
        for event in result.get("positive_events", [])
        if str(event.get("event_name", "")).lower()
        == str(SUMMARY_EVENT_NAME).lower()
    ]

    if not positive_events:
        return None

    # Rank strongest electrical responses first, matching the earlier
    # compilation logic of prioritizing the largest event responses.
    positive_events.sort(
        key=lambda event: (
            -np.inf
            if not np.isfinite(event["peak_z"])
            else event["peak_z"]
        ),
        reverse=True,
    )

    if (
        MAX_POSITIVE_SUMMARY_TILES is not None
        and len(positive_events)
        > MAX_POSITIVE_SUMMARY_TILES
    ):
        positive_events = positive_events[
            :MAX_POSITIVE_SUMMARY_TILES
        ]

    entries = []

    for display_id, event in enumerate(
        positive_events,
        start=1,
    ):
        entry = _summary_prepare_positive(
            result,
            event,
            display_id=display_id,
        )

        if entry is not None:
            entries.append(entry)

    if not entries:
        return None

    source = result["_source_object"]
    tile = int(SUMMARY_TILE_SIZE)

    left_rgb = _summary_static_overlay_panel(
        result,
        entries,
    )
    left_bgr = cv2.cvtColor(
        left_rgb,
        cv2.COLOR_RGB2BGR,
    )

    # Right side uses two rows and enough columns for the selected positives.
    n_rows = 2
    n_cols = int(
        np.ceil(len(entries) / n_rows)
    )

    right_width = max(1, n_cols) * tile

    canvas_width = (
        2 * tile
        + right_width
    )
    canvas_height = 2 * tile

    times = np.asarray(
        result["times"],
        dtype=float,
    )

    if len(times) > 1:
        dt_values = np.diff(times)
        dt_values = dt_values[
            np.isfinite(dt_values)
            & (dt_values > 0)
        ]
    else:
        dt_values = np.asarray([])

    dt = (
        float(np.median(dt_values))
        if len(dt_values)
        else source.dt
    )

    if not np.isfinite(dt) or dt <= 0:
        dt = 0.5

    fps = (
        1.0 / dt
        * float(SUMMARY_PLAYBACK_SPEED)
    )

    relative_times = np.arange(
        -SUMMARY_PRE_STIM_SECONDS,
        SUMMARY_POST_STIM_SECONDS + 1e-9,
        dt,
    )

    red_limits = _summary_limits(
        result["_red_ref"]
    )
    green_limits = _summary_limits(
        result["_green_ref"]
    )

    out_path = (
        Path(result["output_dir"])
        / f"{result['source_name']}_summary_panel.avi"
    )

    writer, actual_path = _open_summary_avi(
        out_path,
        canvas_width,
        canvas_height,
        fps,
    )

    for _ in range(int(SUMMARY_N_LOOPS)):
        for relative_time in relative_times:
            canvas = np.zeros(
                (
                    canvas_height,
                    canvas_width,
                    3,
                ),
                dtype=np.uint8,
            )

            canvas[
                :,
                : 2 * tile,
            ] = left_bgr

            for index, entry in enumerate(entries):
                row = index // n_cols
                col = index % n_cols

                x0 = (
                    2 * tile
                    + col * tile
                )
                x1 = x0 + tile

                y0 = row * tile
                y1 = y0 + tile

                absolute_time = (
                    entry["stim_time"]
                    + relative_time
                )

                frame_index = int(
                    np.argmin(
                        np.abs(
                            entry["times"]
                            - absolute_time
                        )
                    )
                )

                frame_index = max(
                    0,
                    min(
                        frame_index,
                        len(entry["times"]) - 1,
                    ),
                )

                tile_frame = (
                    _summary_render_positive_tile(
                        source,
                        result,
                        entry,
                        frame_index,
                        red_limits,
                        green_limits,
                    )
                )

                canvas[
                    y0:y1,
                    x0:x1,
                ] = tile_frame

            writer.write(canvas)

    writer.release()

    return actual_path



# Extend the z-score processing with the single summary panel movie.
_process_source_before_summary = process_source


def process_source(source, root_output):
    result = _process_source_before_summary(
        source,
        root_output,
    )

    result["_source_object"] = source

    summary_path = None

    try:
        summary_path = save_source_summary_panel_movie(
            result
        )

        if summary_path is not None:
            print(
                f"Summary panel movie: {summary_path}"
            )

    except Exception as exc:
        print(
            f"Could not create summary panel movie "
            f"for {source.name}: {exc}"
        )

    result["summary_panel_path"] = summary_path

    return result



# =====================================================================
# FILE DISCOVERY / GUI
# =====================================================================

def select_files_interactively():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        print(
            "Tkinter file picker is unavailable:",
            exc,
        )
        return []

    root = tk.Tk()
    root.withdraw()

    paths = filedialog.askopenfilenames(
        title="Select ND2, AVI or TIFF files",
        filetypes=[
            (
                "ND2 / AVI / TIFF",
                "*.nd2 *.avi *.tif *.tiff",
            ),
            ("Nikon ND2", "*.nd2"),
            ("AVI", "*.avi"),
            ("TIFF", "*.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )

    root.destroy()

    return [
        Path(path)
        for path in paths
    ]


def sources_from_selected_files(paths):
    """
    Interpret explicitly selected ND2, AVI and TIFF files.
    """
    paths = [Path(p) for p in paths]

    nd2_files = [
        p
        for p in paths
        if p.suffix.lower() == ".nd2"
    ]

    avis = [
        p
        for p in paths
        if p.suffix.lower() == ".avi"
    ]

    tiffs = [
        p
        for p in paths
        if p.suffix.lower() in (".tif", ".tiff")
    ]

    sources = []

    for p in nd2_files:
        try:
            if nd2lib is None:
                raise ImportError(
                    "Install ND2 support with: "
                    "conda install -c conda-forge nd2 dask"
                )

            with nd2lib.ND2File(p) as f:
                n_positions = int(
                    f.sizes.get("P", 1)
                )

            for position_index in range(n_positions):
                sources.append(
                    ND2Recording(
                        p,
                        position_index=position_index,
                        n_positions=n_positions,
                        input_root=p.parent,
                    )
                )

        except Exception as exc:
            print(
                f"SKIPPED ND2: {p.name} | {exc}"
            )

    for p in avis:
        if p.name.startswith("._") or p.name.startswith("."):
            print(f"SKIPPED metadata file: {p.name}")
            continue

        try:
            sources.append(
                AviSource(p)
            )
        except Exception as exc:
            print(
                f"SKIPPED unreadable AVI: {p.name} | {exc}"
            )

    if len(tiffs) == 1:
        sources.append(
            TiffStackSource(tiffs[0])
        )

    elif len(tiffs) > 1:
        try:
            sources.append(
                RGBTiffSequenceSource(tiffs)
            )
        except Exception as exc:
            print()
            print(
                "Could not interpret selected TIFFs as one RGB frame sequence."
            )
            print(
                "If these are separate red/green grayscale stacks, "
                "define them under PAIRED_TIFFS at the top of the script."
            )
            print(f"Reason: {exc}")

    return sources


# =====================================================================
# RESUME / COMPLETION CHECKS
# =====================================================================

def _source_output_folder(source, output_dir):
    """
    Return the per-source output folder using the same hierarchy as
    process_source().
    """
    relative_output = getattr(
        source,
        "output_relpath",
        Path(source.name),
    )

    return Path(output_dir) / relative_output


def _nonempty_file(path):
    path = Path(path)

    try:
        return (
            path.exists()
            and path.is_file()
            and path.stat().st_size > 0
        )
    except OSError:
        return False


def _metrics_has_positive_event(metric_file):
    """
    Return True when the existing per-video hotspot metrics CSV contains at
    least one positive event. If the file cannot be read, return None.
    """
    metric_file = Path(metric_file)

    if not _nonempty_file(metric_file):
        return None

    try:
        with metric_file.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as handle:
            reader = csv.DictReader(handle)

            # Older files may not contain a positive column.
            if (
                reader.fieldnames is None
                or "positive" not in reader.fieldnames
            ):
                return None

            found_any_row = False

            for row in reader:
                found_any_row = True

                value = str(
                    row.get("positive", "")
                ).strip().lower()

                if value in (
                    "true",
                    "1",
                    "yes",
                    "y",
                ):
                    return True

            if found_any_row:
                return False

            # Empty metrics table is valid if no tumor cells were found.
            return False

    except Exception:
        return None


def _completion_marker_path(source, output_dir):
    folder = _source_output_folder(
        source,
        output_dir,
    )

    return folder / ".analysis_complete"


def _required_core_outputs(source, output_dir):
    folder = _source_output_folder(
        source,
        output_dir,
    )

    name = source.name

    required = [
        folder / f"{name}_traces.csv",
        folder / f"{name}_zscore_traces.csv",
        folder / f"{name}_hotspot_metrics.csv",
        folder / f"{name}_event_maps.png",
    ]

    # ND2 analysis also records the spectral-unmixing coefficient.
    if isinstance(source, (ND2Recording, ND2Source)):
        required.append(
            folder
            / f"{name}_red_to_green_correction.csv"
        )

    return required


def _legacy_outputs_look_complete(source, output_dir):
    """
    Check outputs made before resume markers existed.

    Core quantitative outputs must all exist. If the metrics table contains
    positive electric responses, the summary AVI must also exist because that
    is part of the current intended QC output.
    """
    required = _required_core_outputs(
        source,
        output_dir,
    )

    if not all(
        _nonempty_file(path)
        for path in required
    ):
        return False, "missing core output"

    folder = _source_output_folder(
        source,
        output_dir,
    )

    metric_file = (
        folder
        / f"{source.name}_hotspot_metrics.csv"
    )

    has_positive = _metrics_has_positive_event(
        metric_file
    )

    if has_positive is True:
        summary_file = (
            folder
            / f"{source.name}_summary_panel.avi"
        )

        if not _nonempty_file(summary_file):
            return False, "positive events found but summary AVI missing"

    elif has_positive is None:
        # If positivity cannot be determined from an older metrics schema,
        # accept the core outputs rather than forcing expensive reprocessing.
        pass

    return True, "existing outputs complete"


def _write_completion_marker(source, output_dir):
    if not RESUME_WRITE_COMPLETE_MARKER:
        return

    folder = _source_output_folder(
        source,
        output_dir,
    )

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    marker = _completion_marker_path(
        source,
        output_dir,
    )

    marker.write_text(
        (
            f"complete\n"
            f"script_version={SCRIPT_VERSION}\n"
            f"source={source.name}\n"
        ),
        encoding="utf-8",
    )


def source_is_complete(source, output_dir):
    """
    Return (is_complete, reason).

    A marked recording must still have its saved trace CSV.
    For pre-resume results, inspect the generated outputs before marking complete.
    """
    marker = _completion_marker_path(
        source,
        output_dir,
    )

    if _nonempty_file(marker):
        trace_csv = _source_output_folder(source, output_dir) / f"{source.name}_traces.csv"
        if SAVE_PER_VIDEO_CSV and not _nonempty_file(trace_csv):
            return False, "completion marker exists but the trace CSV is missing or empty"
        return True, "completion marker"

    complete, reason = _legacy_outputs_look_complete(
        source,
        output_dir,
    )

    if complete:
        try:
            _write_completion_marker(
                source,
                output_dir,
            )
        except Exception:
            pass

        return True, reason

    return False, reason




# =====================================================================
# DAILY CONTROL/CNQX COMPARISONS FROM SAVED PER-MOVIE TRACES
# =====================================================================

def parse_condition_filename(stem):
    """Read a date, cell line, field identifier, condition and recording number."""
    match = re.fullmatch(
        r"(\d{6}|\d{8})_(.+?)_(control|cnqx)_(.+)",
        stem, re.IGNORECASE,
    )
    if match is None:
        return None
    date, sample, condition, recording = match.groups()
    recording = re.sub(r"_P\d+$", "", recording, flags=re.IGNORECASE)
    fields = sample.split("_")
    field_index = next(
        (i for i, token in enumerate(fields[1:], 1)
         if re.fullmatch(r"(?:fieldofview|field|fov|cs)[-# ]*\d+", token, re.IGNORECASE)),
        len(fields) - 1,
    )
    return {
        "date": date,
        "cell_line": "_".join(fields[:field_index]) or sample,
        "fov": "_".join(fields[field_index:]) if len(fields) > 1 else "",
        "condition": condition.lower(),
        "recording": recording,
    }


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


def export_daily_comparisons(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise SystemExit(f"Analysis folder does not exist: {output_dir}")

    summary_dir = output_dir / "Untitled99_combined_comparison"
    summary_dir.mkdir(exist_ok=True)
    groups = defaultdict(list)
    paths = sorted(output_dir.rglob("*_traces.csv"))
    paths = [p for p in paths if p.name == f"{p.parent.name}_traces.csv"]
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
            relative_parts = relative.parts
            folder_name = relative_parts[0].lower() if len(relative_parts) > 1 else ""
            if folder_name == ND2_TREATMENT_DIRS["cnqx"].name.lower():
                condition, acquisition_date = "cnqx", "261116"
            elif folder_name == ND2_TREATMENT_DIRS["control"].name.lower():
                condition, acquisition_date = "control", "261118"
            else:
                writer.writerow([relative, "skipped", "", "", "", "", "", "Outside Untitled99 source folders"])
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
            writer.writerow([relative, "included", *fields, ""])

    detected_conditions = {rec["metadata"]["condition"]
                           for batch in groups.values() for rec in batch}
    if detected_conditions != {"cnqx", "control"}:
        print("\nWARNING: Cannot generate Untitled99 four-curve comparisons:")
        print(f"  Conditions with usable recordings: {sorted(detected_conditions)}")
        print("  Check the per-group trace audit and recording_manifest.csv.")
        return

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
    for date, records in sorted(groups.items()):
        conditions = {r["metadata"]["condition"] for r in records}
        if len(conditions) < 2:
            print(f"{date}: only {next(iter(conditions)).upper()} has usable traces")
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
                      f"Control {counts['control']}, CNQX {counts['cnqx']} recordings")
        _write_daily_comparison(records, summary_dir / date, date)
        lines = {r["metadata"]["cell_line"] for r in records}
        if len(lines) > 1:
            for line in sorted(lines):
                selected = [r for r in records if r["metadata"]["cell_line"] == line]
                _write_daily_comparison(selected, summary_dir / date, date, line)

    if not groups:
        raise SystemExit(f"No usable Untitled99 trace CSVs. See {summary_dir / 'recording_manifest.csv'}")
    print(f"Daily comparisons: {summary_dir}")


# =====================================================================
# RUN
# =====================================================================

def run(sources, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    workbook = None
    worksheet = None

    if SAVE_COMBINED_XLSX:
        if Workbook is None:
            print(
                "openpyxl is not installed; combined XLSX output will be skipped."
            )
        else:
            workbook = Workbook(write_only=True)
            worksheet = workbook.create_sheet("video extracted")

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    total_sources = len(sources)

    for source_index, source in enumerate(
        sources,
        start=1,
    ):
        print()
        print(
            f"[{source_index}/{total_sources}] "
            f"{getattr(source, 'name', source)}"
        )

        if RESUME_SKIP_COMPLETED:
            complete, reason = source_is_complete(
                source,
                output_dir,
            )

            if complete:
                skipped_count += 1

                print(
                    f"RESUME: skipped completed field "
                    f"({reason})."
                )

                continue

            elif RESUME_REPROCESS_PARTIAL:
                folder = _source_output_folder(
                    source,
                    output_dir,
                )

                if folder.exists():
                    print(
                        f"RESUME: incomplete field detected "
                        f"({reason}); reprocessing it."
                    )

        active_source = None
        result = None
        try:
            active_source = source.open() if isinstance(source, ND2Recording) else source
            result = process_source(active_source, output_dir)
            processed_count += 1
            try:
                _write_completion_marker(source, output_dir)
            except OSError as exc:
                print(f"WARNING: could not write completion marker for {source.name} | {exc}")

            if worksheet is not None:
                append_quantification_block(
                    worksheet, result["source_name"], result["times"], result["traces"],
                )
        except MemoryError as exc:
            if result is None:
                failed_count += 1
            print(f"FAILED: {source.name} | {exc}", flush=True)
            print("Memory allocation failed. Restart Python and rerun to resume.", flush=True)
            break
        except Exception as exc:
            if result is None:
                failed_count += 1
                print(f"FAILED: {source.name} | {exc}", flush=True)
            else:
                print(f"WARNING: post-processing output for {source.name} | {exc}", flush=True)
        finally:
            result = None
            if isinstance(source, ND2Recording) and active_source is not None:
                active_source.close()
            active_source = None
            plt.close("all")

    # -----------------------------------------------------------------
    # The combined Excel workbook contains newly processed fields in this
    # resumed invocation. Per-source CSVs remain the authoritative full output.
    # -----------------------------------------------------------------
    if workbook is not None:
        xlsx_path = (
            output_dir
            / "automatic_video_quantification_resume.xlsx"
        )

        workbook.save(xlsx_path)

        print(
            f"Resume-session Excel "
            f"(newly processed fields only): {xlsx_path}"
        )

    # -----------------------------------------------------------------
    # Rebuild the combined hotspot-metrics CSV from ALL existing per-source
    # metrics files, including fields skipped because they were already done.
    # -----------------------------------------------------------------
    metric_files = sorted(
        [
            path
            for path in output_dir.rglob(
                "*_hotspot_metrics.csv"
            )
            if path.name
            != "all_video_hotspot_metrics.csv"
        ],
        key=natural_key,
    )

    all_metric_rows = []
    all_fieldnames = []

    for metric_file in metric_files:
        try:
            with metric_file.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as handle:
                reader = csv.DictReader(handle)

                if reader.fieldnames:
                    for field in reader.fieldnames:
                        if field not in all_fieldnames:
                            all_fieldnames.append(
                                field
                            )

                for row in reader:
                    all_metric_rows.append(
                        dict(row)
                    )

        except Exception as exc:
            print(
                f"Warning: could not include metrics "
                f"from {metric_file}: {exc}"
            )

    if all_metric_rows and all_fieldnames:
        combined_metrics = (
            output_dir
            / "all_video_hotspot_metrics.csv"
        )

        with combined_metrics.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=all_fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()

            for row in all_metric_rows:
                writer.writerow(
                    {
                        field: row.get(
                            field,
                            "",
                        )
                        for field in all_fieldnames
                    }
                )

        print(
            f"Combined hotspot metrics "
            f"(all completed fields): {combined_metrics}"
        )

    if SAVE_DAILY_CNQX_COMPARISONS:
        try:
            export_daily_comparisons(output_dir)
        except (Exception, SystemExit) as exc:
            print(f"WARNING: daily Control/CNQX comparison failed: {exc}")

    print()
    print("=" * 88)
    print("RESUME RUN FINISHED")
    print(
        f"Newly processed: {processed_count}"
    )
    print(
        f"Already complete / skipped: {skipped_count}"
    )
    print(
        f"Failed: {failed_count}"
    )
    print(
        f"Total input fields: {total_sources}"
    )
    print(
        f"Output directory: {output_dir}"
    )
    print("=" * 88)

    remaining_count = total_sources - processed_count - skipped_count - failed_count
    if remaining_count:
        print(f"Not reached: {remaining_count}")
    return processed_count, skipped_count, failed_count



def audit_untitled99_recordings(output_dir):
    """Report existing trace CSV counts per condition, not just output folders."""
    root = Path(output_dir)
    print("\n" + "=" * 72)
    print("UNTITLED99 TREATMENT-GROUP TRACE AUDIT")
    print("=" * 72)
    for condition, source_folder in ND2_TREATMENT_DIRS.items():
        expected = root / source_folder.name
        valid = [p for p in expected.rglob("*_traces.csv")
                 if p.is_file() and p.stat().st_size > 30] if expected.exists() else []
        print(f"{condition.upper():8s}: {len(valid):3d} trace CSV(s) in {expected}")
        if not valid:
            print("  MISSING: no usable trace CSVs were found in this group")
    print("=" * 72 + "\n")


def verify_discovered_sources(sources):
    """Abort with a useful diagnostic if either experimental arm was not found."""
    print("\nUNTITLED99 PRE-RUN SOURCE DISCOVERY")
    counts = {}
    for condition, folder in ND2_TREATMENT_DIRS.items():
        members = [r for r in sources if isinstance(r, ND2Recording)
                   and (r.path == folder or folder in r.path.parents)]
        counts[condition] = len(members)
        print(f"  {condition.upper():8s} {len(members):3d} ND2 field(s) | {folder}")
        if members:
            print(f"      Example output: {members[0].output_relpath}")
    if not all(counts.values()):
        raise RuntimeError(
            "Untitled99 requires BOTH source folders. One treatment arm has "
            "zero readable ND2 recordings. Check folder names, ND2 files and "
            "the earlier 'SKIPPED unreadable ND2' messages."
        )
    return counts


def main():
    print()
    print("=" * 88)
    print(
        f"VIDEO QUANTIFICATION SCRIPT VERSION: "
        f"{SCRIPT_VERSION}"
    )
    print("=" * 88)

    parser = argparse.ArgumentParser(
        description=(
            "Automatic red-neuron / green-tumor calcium imaging "
            "quantification for Nikon ND2, AVI and TIFF."
        )
    )

    parser.add_argument(
        "--input",
        nargs="*",
        help="Specific ND2/AVI/TIFF files to process.",
    )

    parser.add_argument(
        "--nd2-root",
        type=str,
        default=None,
        help="Override recursive ND2 root directory.",
    )

    parser.add_argument(
        "--avi-dir",
        type=str,
        default=None,
        help="Override optional AVI directory.",
    )

    parser.add_argument(
        "--select",
        action="store_true",
        help="Open a file picker for ND2/AVI/TIFF input.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory.",
    )

    # Jupyter/IPython supplies its own -f kernel argument.
    args, unknown_args = parser.parse_known_args()

    if unknown_args:
        filtered = []
        skip_next = False

        for i, arg in enumerate(unknown_args):
            if skip_next:
                skip_next = False
                continue

            if arg == "-f" and i + 1 < len(unknown_args):
                skip_next = True
                continue

            filtered.append(arg)

        if filtered:
            print(
                "Ignoring unrecognized arguments:",
                filtered,
            )

    sources = []

    # -------------------------------------------------------------
    # Explicit input has priority.
    # -------------------------------------------------------------
    if args.input:
        sources.extend(
            sources_from_selected_files(
                [Path(p) for p in args.input]
            )
        )

    # -------------------------------------------------------------
    # Default recursive ND2 tree.
    # -------------------------------------------------------------
    if (
        not args.input
        and not args.select
        and PROCESS_ND2_TREE
    ):
        nd2_root = (
            Path(args.nd2_root)
            if args.nd2_root
            else ND2_ROOT_DIR
        )

        # Compare BOTH source folders and preserve folder provenance in the
        # outputs, preventing collisions when ND2 basenames are identical.
        if args.nd2_root:
            print("Custom --nd2-root supplied: analysing that directory only")
            roots = [nd2_root]
        else:
            roots = list(ND2_TREATMENT_DIRS.values())
        for folder in roots:
            discovered = discover_nd2_sources(folder)
            for recording in discovered:
                if isinstance(recording, ND2Recording):
                    recording.input_root = folder.parent
                    recording.output_relpath = Path(folder.name) / recording.name
            sources.extend(discovered)

    # -------------------------------------------------------------
    # Optional AVI folder.
    # -------------------------------------------------------------
    if (
        not args.input
        and not args.select
        and PROCESS_AVI_FOLDER
    ):
        avi_dir = (
            Path(args.avi_dir)
            if args.avi_dir
            else AVI_DIR
        )

        if avi_dir.exists():
            avi_files = sorted(
                [
                    path
                    for path in avi_dir.glob("*.avi")
                    if not path.name.startswith("._")
                    and not path.name.startswith(".")
                    and not path.name.startswith("~")
                ],
                key=natural_key,
            )

            for path in avi_files:
                try:
                    sources.append(
                        AviSource(path)
                    )
                except Exception as exc:
                    print(
                        f"SKIPPED unreadable AVI: "
                        f"{path.name} | {exc}"
                    )

    # -------------------------------------------------------------
    # Optional explicit TIFF settings.
    # -------------------------------------------------------------
    if TIFF_FILES:
        for path in TIFF_FILES:
            sources.append(
                TiffStackSource(path)
            )

    for red_path, green_path in PAIRED_TIFFS:
        sources.append(
            PairedGrayTiffSource(
                red_path,
                green_path,
            )
        )

    # -------------------------------------------------------------
    # Interactive selection.
    # -------------------------------------------------------------
    if args.select or SELECT_ADDITIONAL_FILES:
        selected = select_files_interactively()

        sources.extend(
            sources_from_selected_files(
                selected
            )
        )

    # Verify both source arms before the expensive quantification starts.
    if not args.input and not args.select and not args.nd2_root and PROCESS_ND2_TREE:
        verify_discovered_sources(sources)

    if not sources:
        print()
        print("No input movies were found.")
        print(
            "Check ND2_ROOT_DIR, the excluded folder names, "
            "or use --input / --select."
        )
        return

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUT_DIR
    )

    print(f"Experiment: {EXPERIMENT_NAME} | {EXPERIMENT_CELL_LINE}")
    for condition, folder in ND2_TREATMENT_DIRS.items():
        print(f"{condition.upper()} source: {folder}")
    print(f"Writing results to: {output_dir}")

    audit_untitled99_recordings(output_dir)
    try:
        run(
            sources,
            output_dir,
        )
    finally:
        audit_untitled99_recordings(output_dir)
        # Close ND2 file handles cleanly.
        for source in sources:
            close = getattr(
                source,
                "close",
                None,
            )
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
