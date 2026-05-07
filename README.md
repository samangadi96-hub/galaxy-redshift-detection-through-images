# Galaxy Redshift Prediction from FITS Images

## Overview
This project predicts galaxy redshift using astronomical FITS images obtained from the Sloan Digital Sky Survey (SDSS). The pipeline downloads galaxy data, extracts photometric features using aperture photometry, and trains a Random Forest regression model to estimate redshift.

## Features
- Queries SDSS galaxy data using Astroquery
- Downloads FITS images in multiple bands (g, r, i)
- Extracts brightness and color-based photometric features
- Uses aperture photometry for flux measurement
- Trains a Random Forest regression model
- Predicts redshift for a new uploaded FITS image

## Technologies Used
- Python
- Astroquery
- Astropy
- Photutils
- Scikit-learn
- NumPy
- Pandas

## Workflow
1. Query SDSS galaxies with spectroscopic redshift
2. Download FITS images
3. Extract photometric flux features
4. Compute color indices
5. Train Random Forest regressor
6. Predict redshift for new galaxy FITS image

## Input
- FITS astronomical image

## Output
- Predicted galaxy redshift value

## Installation
Install required libraries:

```bash
pip install astroquery photutils astropy scikit-learn pandas numpy
```

## Run
```bash
python galaxy_redshift_prediction.py
```

## Applications
- Galaxy distance estimation
- Astronomical image analysis
- Photometric redshift prediction
- Machine learning in astrophysics