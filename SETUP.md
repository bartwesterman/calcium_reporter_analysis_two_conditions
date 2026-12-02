# Environment setup

The analysis can be run in a dedicated Anaconda environment. A GPU is not required.

## 1. Open Anaconda Prompt

On Windows or Mac, open **Anaconda Prompt** from the Start menu.

## 2. Download the repository to your Windows user folder

Keep the complete project in one location:

```text
C:\Users\<your-user-name>\calcium_reporter_analysis_two_conditions
```

In **Anaconda Prompt**, `%USERPROFILE%` automatically means `C:\Users\<your-user-name>`, so you do not need to type your Windows username manually.

```bash
cd %USERPROFILE%
git clone https://github.com/bartwesterman/calcium_reporter_analysis_two_conditions.git
cd calcium_reporter_analysis_two_conditions
```

The project will then have one main location:

```text
C:\Users\<your-user-name>\calcium_reporter_analysis_two_conditions\
    README.md
    SETUP.md
    LICENSE
    scripts\
    figures\
```

Scripts, figures, notebooks and other project source files should be kept inside this project folder.

## 3. Create and activate the environment

```bash
conda create -n calcium_imaging python=3.12 -y
conda activate calcium_imaging
```

## 4. Install the required packages

```bash
conda install -c conda-forge numpy scipy scikit-image matplotlib tifffile openpyxl opencv nd2 dask notebook ipykernel -y
```

The main analysis scripts use NumPy, SciPy, scikit-image, OpenCV, Matplotlib, tifffile, the Nikon ND2 reader, and openpyxl. Dask is included for ND2/lazy-array support.

## 5. Register the environment in Jupyter

```bash
python -m ipykernel install --user --name calcium_imaging --display-name "Python (calcium_imaging)"
```

## 6. Check the installation

```bash
python -c "import cv2, matplotlib, numpy, tifffile, nd2, scipy, skimage, openpyxl; print('Environment OK')"
```

If the command prints `Environment OK`, the main dependencies are available.

> [!TIP]
> ### Start Jupyter Notebook
>
> Activate the environment, move to the project folder and start Jupyter:
>
> ```bash
> conda activate calcium_imaging
> cd %USERPROFILE%\calcium_reporter_analysis_two_conditions
> jupyter notebook
> ```
>
> New notebooks saved from this Jupyter session will therefore default to the same project location.

## 7. Save the script using a number and clear and unique description

When the script has been edited and when it works properly, save it under a unique namen using a chronolical number or date yyyy_mm_dd followed by a short description what the script does. Repeat this for new scripts and keep all analyses organized. 


## 8. Leave the environment

```bash
conda deactivate
```
