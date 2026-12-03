# Environment setup

The analysis can be run in a dedicated Anaconda environment. A GPU is not required.

## 1. Open Anaconda Prompt

On Windows or Mac, open **Anaconda Prompt** from the Start menu.


## 2. Create and activate the environment

```bash
conda create -n calcium_imaging python=3.12 -y
conda activate calcium_imaging
```

## 3. Install the required packages (only once)

```bash
conda install -c conda-forge numpy scipy scikit-image matplotlib tifffile openpyxl opencv nd2 dask notebook ipykernel -y
```

The main analysis scripts use NumPy, SciPy, scikit-image, OpenCV, Matplotlib, tifffile, the Nikon ND2 reader, and openpyxl. Dask is included for ND2/lazy-array support.

## 4. Register the environment in Jupyter (only once)

```bash
python -m ipykernel install --user --name calcium_imaging --display-name "Python (calcium_imaging)"
```

## 5. Check the installation (only once)

```bash
python -c "import cv2, matplotlib, numpy, tifffile, nd2, scipy, skimage, openpyxl; print('Environment OK')"
```

If the command prints `Environment OK`, the main dependencies are available.

> [!TIP]
> ### Start Jupyter Notebook
>
> I would advise to use all scripts in a single root folder to keep oversight of your scripts by ranking them in a numerical way. Save output in a folder with the same numerical number so that all is traceable. 
> 
> Activate the environment and start Jupyter:
>
> ```bash
> conda activate calcium_imaging
> jupyter notebook
> ```
>
> New notebooks saved from this Jupyter session will therefore default to the same project location.

## 6. Save the script using a number and clear and unique description

When the script has been edited and when it works properly, save it under a unique namen using a chronolical number or date yyyy_mm_dd followed by a short description what the script does. Repeat this for new scripts and keep all analyses organized. 


## 7. Leave the environment

```bash
conda deactivate
```
