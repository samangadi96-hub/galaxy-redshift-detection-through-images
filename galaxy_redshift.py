# pip install astroquery photutils astropy scikit-learn pandas numpy matplotlib


# IMPORT LIBRARIES

import pandas as pd
import numpy as np

from astroquery.sdss import SDSS
from astropy import coordinates as coords
from astropy import units
from astropy.io import fits

from photutils.aperture import aperture_photometry, CircularAperture

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# SUPPRESS WARNINGS

np.seterr(divide='ignore', invalid='ignore')


# HELPER FUNCTION

def flux_to_mag(flux, F0=3631):
    return -2.5 * np.log10(flux / F0)


# APERTURE SETTINGS

aperture = CircularAperture([(50, 50)], r=10)


# DEFINE SKY POSITIONS

positions = [
    coords.SkyCoord(180, 0, unit="deg"),
    coords.SkyCoord(181, 0.5, unit="deg"),
    coords.SkyCoord(182, -0.5, unit="deg"),
    coords.SkyCoord(183, 1, unit="deg"),
    coords.SkyCoord(184, -1, unit="deg")
]


# COLLECT GALAXY FEATURES

all_galaxy_features = []

print("Searching SDSS data...")

for pos in positions:

    xid = SDSS.query_region(
        pos,
        spectro=True,
        radius=3 * units.arcmin
    )

    if xid is None:
        continue

    print(f"Found {len(xid)} objects")

    images_g = SDSS.get_images(matches=xid, band='g')
    images_r = SDSS.get_images(matches=xid, band='r')
    images_i = SDSS.get_images(matches=xid, band='i')

    for i in range(len(xid)):

        try:
            redshift = xid['z'][i]

            if np.isnan(redshift):
                continue

            fluxes = {}

            for band, images in zip(
                ['g', 'r', 'i'],
                [images_g, images_r, images_i]
            ):

                if i < len(images) and images[i] is not None:

                    fluxes[band] = aperture_photometry(
                        images[i][0].data,
                        aperture
                    )['aperture_sum'][0]

                else:
                    fluxes[band] = None

            features = {
                "size": 5.0,
                "ellipticity": 0.3,
                "redshift": redshift
            }

            if fluxes['r'] is not None:
                features["brightness"] = fluxes['r']

            if (
                fluxes['g'] is not None and
                fluxes['r'] is not None
            ):
                features["g_r"] = (
                    flux_to_mag(fluxes['g']) -
                    flux_to_mag(fluxes['r'])
                )

            if (
                fluxes['r'] is not None and
                fluxes['i'] is not None
            ):
                features["r_i"] = (
                    flux_to_mag(fluxes['r']) -
                    flux_to_mag(fluxes['i'])
                )

            if len(features) > 3:
                all_galaxy_features.append(features)

        except Exception as e:
            print(f"Skipped galaxy {i} due to error: {e}")


# CREATE DATAFRAME

df = pd.DataFrame(all_galaxy_features)


# TRAIN MODEL

if df.empty:

    print("No galaxy features extracted.")

else:

    print(f"\nCollected {len(df)} galaxies")

    features_for_training = [
        col for col in df.columns
        if col not in ['redshift', 'g_r', 'r_i']
    ]

    X = df[features_for_training]
    y = df["redshift"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nTraining Metrics:")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R²:", r2_score(y_test, y_pred))


# LOAD LOCAL FITS FILE
  # Put your FITS image in same folder as script

    fits_file = "frame-g-000756-2-0427.fits"

    print(f"\nLoading FITS file: {fits_file}")

    image_data = fits.getdata(fits_file)

    phot_table = aperture_photometry(
        image_data,
        aperture
    )

    flux_r = phot_table['aperture_sum'][0]


    # PREDICT REDSHIFT
    
    new_features = pd.DataFrame([
        {
            "size": 5.0,
            "ellipticity": 0.3,
            "brightness": flux_r
        }
    ])

    predicted_z = model.predict(new_features)[0]

    print("\nPredicted redshift for uploaded galaxy:")
    print(predicted_z)