# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Contains the transformation functions for getting to/from ITRS, AltAz, and HADec.
These are surprisingly complicated because they are the only transformations that
require a change of location without a change of time.
"""

import numpy as np
import erfa

from astropy import units as u
from astropy.coordinates.baseframe import frame_transform_graph
from astropy.coordinates.transformations import FunctionTransformWithFiniteDifference
from astropy.coordinates.representation import (SphericalRepresentation,
                                                UnitSphericalRepresentation)
from astropy.coordinates.matrix_utilities import rotation_matrix, matrix_transpose

from .altaz import AltAz
from .hadec import HADec
from .itrs import ITRS
from .utils import PIOVER2


def itrs_to_observed_mat(observed_frame):
    """
    Compute the transformation matrix from ITRS to an observed frame (AltAz or HADec).

    Parameters
    ----------
    observed_frame : `~astropy.coordinates.AltAz` or `~astropy.coordinates.HADec`
        The target observed frame.

    Returns
    -------
    mat : ndarray
        The 3x3 rotation matrix for the transformation.
    """
    lon, lat, height = observed_frame.location.to_geodetic('WGS84')
    elong = lon.to_value(u.radian)

    if isinstance(observed_frame, AltAz):
        # form ITRS to AltAz matrix
        elat = lat.to_value(u.radian)
        # AltAz frame is left handed
        minus_x = np.eye(3)
        minus_x[0][0] = -1.0
        mat = (minus_x
               @ rotation_matrix(PIOVER2 - elat, 'y', unit=u.radian)
               @ rotation_matrix(elong, 'z', unit=u.radian))

    else:
        # form ITRS to HADec matrix
        # HADec frame is left handed
        minus_y = np.eye(3)
        minus_y[1][1] = -1.0
        mat = (minus_y
               @ rotation_matrix(elong, 'z', unit=u.radian))
    return mat


@frame_transform_graph.transform(FunctionTransformWithFiniteDifference, ITRS, AltAz)
@frame_transform_graph.transform(FunctionTransformWithFiniteDifference, ITRS, HADec)
def itrs_to_observed(itrs_coo, observed_frame):
    """
    Transform from ITRS to an observed frame (AltAz or HADec).

    This transformation stays entirely within the ITRS and merely converts
    between ITRS, AltAz, and HADec coordinates. It treats the ITRS position
    as time invariant.
    """
    # if the data are UnitSphericalRepresentation, we can skip the distance calculations
    is_unitspherical = (isinstance(itrs_coo.data, UnitSphericalRepresentation) or
                        itrs_coo.cartesian.x.unit == u.one)

    # form the Topocentric ITRS position
    topocentric_itrs_repr = (itrs_coo.cartesian
                             - observed_frame.location.get_itrs().cartesian)

    # form the matrix to transform from ITRS to the observed frame
    mat = itrs_to_observed_mat(observed_frame)
    topocentric_coo = topocentric_itrs_repr.transform(mat)

    # Handle refraction if needed
    if observed_frame.pressure.value != 0:
        # Apply refraction correction
        usrepr = topocentric_coo.represent_as(UnitSphericalRepresentation)
        lon = usrepr.lon.to_value(u.radian)
        lat = usrepr.lat.to_value(u.radian)

        if isinstance(observed_frame, AltAz):
            # Get the refraction correction using ERFA
            refa, refb = erfa.refco(
                observed_frame.pressure.to_value(u.hPa),
                observed_frame.temperature.to_value(u.deg_C),
                observed_frame.relative_humidity.value,
                observed_frame.obswl.to_value(u.micron)
            )
            # Apply refraction to altitude
            alt = lat
            # tan(z) where z is zenith angle
            tanz = np.tan(PIOVER2 - alt)
            # Refraction correction (approximate formula)
            dalt = (refa + refb * tanz**2) * tanz
            alt = alt + dalt
            lat = alt
        else:
            # For HADec, apply refraction to declination
            refa, refb = erfa.refco(
                observed_frame.pressure.to_value(u.hPa),
                observed_frame.temperature.to_value(u.deg_C),
                observed_frame.relative_humidity.value,
                observed_frame.obswl.to_value(u.micron)
            )
            # Convert HA/Dec to Alt/Az to apply refraction, then back
            # This is more complex, so we use ERFA's approach
            # For now, we apply a simplified refraction model
            # Get the latitude of the observer
            obslat = observed_frame.location.to_geodetic('WGS84')[1].to_value(u.radian)
            # Calculate altitude from HA and Dec
            ha = lon
            dec = lat
            alt = np.arcsin(np.sin(dec) * np.sin(obslat) +
                           np.cos(dec) * np.cos(obslat) * np.cos(ha))
            # Apply refraction
            tanz = np.tan(PIOVER2 - alt)
            dalt = (refa + refb * tanz**2) * tanz
            # Convert back to Dec (simplified - assumes small refraction)
            # The refraction changes the apparent altitude, which affects Dec
            # For small angles, the change in Dec is approximately:
            # dDec = dalt / cos(parallactic_angle)
            # But for simplicity, we apply a direct correction
            az = np.arctan2(-np.sin(ha) * np.cos(dec),
                           np.cos(obslat) * np.sin(dec) - np.sin(obslat) * np.cos(dec) * np.cos(ha))
            # Parallactic angle
            sinp = np.sin(az) * np.cos(obslat) / np.cos(dec)
            cosp = (np.sin(obslat) - np.sin(dec) * np.sin(alt)) / (np.cos(dec) * np.cos(alt))
            # Change in Dec due to refraction
            ddec = dalt * cosp
            lat = dec + ddec

        if is_unitspherical:
            rep = UnitSphericalRepresentation(lat=u.Quantity(lat, u.radian, copy=False),
                                              lon=u.Quantity(lon, u.radian, copy=False),
                                              copy=False)
        else:
            rep = SphericalRepresentation(lat=u.Quantity(lat, u.radian, copy=False),
                                          lon=u.Quantity(lon, u.radian, copy=False),
                                          distance=topocentric_coo.norm(),
                                          copy=False)
    else:
        # No refraction
        rep = topocentric_coo

    return observed_frame.realize_frame(rep)


@frame_transform_graph.transform(FunctionTransformWithFiniteDifference, AltAz, ITRS)
@frame_transform_graph.transform(FunctionTransformWithFiniteDifference, HADec, ITRS)
def observed_to_itrs(observed_coo, itrs_frame):
    """
    Transform from an observed frame (AltAz or HADec) to ITRS.

    This transformation stays entirely within the ITRS and merely converts
    between ITRS, AltAz, and HADec coordinates. It treats the ITRS position
    as time invariant.
    """
    # if the data are UnitSphericalRepresentation, we can skip the distance calculations
    is_unitspherical = (isinstance(observed_coo.data, UnitSphericalRepresentation) or
                        observed_coo.cartesian.x.unit == u.one)

    # Handle refraction if needed
    if observed_coo.pressure.value != 0:
        usrepr = observed_coo.represent_as(UnitSphericalRepresentation)
        lon = usrepr.lon.to_value(u.radian)
        lat = usrepr.lat.to_value(u.radian)

        if isinstance(observed_coo, AltAz):
            # Remove refraction correction
            refa, refb = erfa.refco(
                observed_coo.pressure.to_value(u.hPa),
                observed_coo.temperature.to_value(u.deg_C),
                observed_coo.relative_humidity.value,
                observed_coo.obswl.to_value(u.micron)
            )
            # Iteratively remove refraction
            alt = lat
            for _ in range(10):
                tanz = np.tan(PIOVER2 - alt)
                dalt = (refa + refb * tanz**2) * tanz
                alt = lat - dalt
            lat = alt
        else:
            # For HADec, remove refraction from declination
            refa, refb = erfa.refco(
                observed_coo.pressure.to_value(u.hPa),
                observed_coo.temperature.to_value(u.deg_C),
                observed_coo.relative_humidity.value,
                observed_coo.obswl.to_value(u.micron)
            )
            obslat = observed_coo.location.to_geodetic('WGS84')[1].to_value(u.radian)
            ha = lon
            dec = lat
            # Calculate altitude
            alt = np.arcsin(np.sin(dec) * np.sin(obslat) +
                           np.cos(dec) * np.cos(obslat) * np.cos(ha))
            # Iteratively remove refraction
            for _ in range(10):
                tanz = np.tan(PIOVER2 - alt)
                dalt = (refa + refb * tanz**2) * tanz
                alt_unref = alt - dalt
                # Recalculate with unrefracted altitude
                az = np.arctan2(-np.sin(ha) * np.cos(dec),
                               np.cos(obslat) * np.sin(dec) - np.sin(obslat) * np.cos(dec) * np.cos(ha))
                sinp = np.sin(az) * np.cos(obslat) / np.cos(dec)
                cosp = (np.sin(obslat) - np.sin(dec) * np.sin(alt)) / (np.cos(dec) * np.cos(alt))
                ddec = dalt * cosp
                dec = lat - ddec
                alt = np.arcsin(np.sin(dec) * np.sin(obslat) +
                               np.cos(dec) * np.cos(obslat) * np.cos(ha))
            lat = dec

        if is_unitspherical:
            rep = UnitSphericalRepresentation(lat=u.Quantity(lat, u.radian, copy=False),
                                              lon=u.Quantity(lon, u.radian, copy=False),
                                              copy=False)
        else:
            rep = SphericalRepresentation(lat=u.Quantity(lat, u.radian, copy=False),
                                          lon=u.Quantity(lon, u.radian, copy=False),
                                          distance=observed_coo.distance,
                                          copy=False)
        topocentric_itrs_repr = rep.to_cartesian()
    else:
        # No refraction - use cartesian directly
        topocentric_itrs_repr = observed_coo.cartesian

    # form the matrix to transform from the observed frame to ITRS
    mat = itrs_to_observed_mat(observed_coo)
    topocentric_itrs_repr = topocentric_itrs_repr.transform(matrix_transpose(mat))

    # form the Geocentric ITRS position
    rep = topocentric_itrs_repr + observed_coo.location.get_itrs().cartesian
    return itrs_frame.realize_frame(rep)
