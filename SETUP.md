# Environment setup

The analysis can be run in a dedicated Anaconda environment. A GPU is not required.

## 1. Open Anaconda Prompt

On Windows, open **Anaconda Prompt** from the Start menu.

## 2. Create and activate the environment

```bash
conda create -n calcium_imaging python=3.12 -y
conda activate calcium_imaging
```

## 3. Install the required packages

```bash
conda install -c conda-forge numpy scipy scikit-image matplotlib tifffile openpyxl opencv nd2 dask notebook ipykernel -y
```

The main analysis scripts use NumPy, SciPy, scikit-image, OpenCV, Matplotlib, tifffile, the Nikon ND2 reader, and openpyxl. Dask is included for ND2/lazy-array support.

## 4. Register the environment in Jupyter

```bash
python -m ipykernel install --user --name calcium_imaging --display-name "Python (calcium_imaging)"
```

## 5. Check the installation

```bash
python -c "import cv2, matplotlib, numpy, tifffile, nd2, scipy, skimage, openpyxl; print('Environment OK')"
```

If the command prints `Environment OK`, the main dependencies are available.

> [!TIP]
> ### Start Jupyter Notebook
>
> Activate the environment and start Jupyter:
>
> ```bash
> conda activate calcium_imaging
> jupyter notebook
> ```
>
> Jupyter Notebook should open automatically in your web browser. Select **Python (calcium_imaging)** as the notebook kernel.

## 6. Leave the environment

```bash
conda deactivate
```
