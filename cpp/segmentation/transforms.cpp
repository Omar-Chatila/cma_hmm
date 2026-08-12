#include "transforms.h"

#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
* Constructor for objects of class Point with conversion from lat, lon to x,y based on given lonDeg0
* convert lat, lon to x, y (utm). formulas from wikipedia Universal_Transverse_Mercator_coordinate_system
* for a more accurate solution use http://geographiclib.sourceforge.net/ or http://sourceforge.net/projects/jmapprojlib/
*/
void convertLatLontoUTM(double lonDeg0, double lon, double lat, double &x, double &y)
{
       double lonRad = lon*M_PI/180;
       double latRad = lat*M_PI/180;
       const double lonRad0 = lonDeg0*M_PI/180; // longitude of central meridian
       const double e = 0.0818192; // eccentricity
       const double a = 6378.137; // equatorial radius in km
       const double E0 = 500; // in km
       const double N0 = 0;  // in the northern hemisphere (TODO: check for hemisphere)
       const double K0 = 0.9996; //
       const double nu = 1/sqrt(1-e*e*sin(latRad)*sin(latRad));
       const double A = (lonRad - lonRad0)*cos(latRad);
       const double S = (1-(e*e/4)-(3*e*e*e*e/64)-(5*e*e*e*e*e*e/256))*latRad
                           - ((3*e*e/8)+(3*e*e*e*e/32)+(45*e*e*e*e*e*e/1024))*sin(2*latRad)
                           + ((15*e*e*e*e/256)+(45*e*e*e*e*e*e/1024))*sin(4*latRad)
                           - (35*e*e*e*e*e*e/3072)*sin(6*latRad);
       double T = tan(latRad)*tan(latRad);
       double C = ((e*e)/(1-e*e))*cos(latRad)*cos(latRad);
       double E = E0 + K0*a*nu*(A+(1-T+C)*A*A*A/6+(5-18*T+T*T)*A*A*A*A*A/120); // easting
       double N = N0 + K0*a*(S+nu*tan((A*A/2)+(5-T+9*C+4*C*C)*A*A*A*A/24+(61-58*T+T*T)*A*A*A*A*A*A/720)); // northing
       x = E*1000; // in m
       y = N*1000; // in m
};

void utmToLatLng(double lonDeg0, double easting, double northing, bool northernHemisphere, double &lat, double &lng){
    if (!northernHemisphere)
        northing = 10000000 - northing;

    double a = 6378137;
    double e = 0.081819191;
    double e1sq = 0.006739497;
    double k0 = 0.9996;

    double arc = northing / k0;
    double mu = arc / (a * (1 - pow(e, 2) / 4.0 - 3 * pow(e, 4) / 64.0 - 5 * pow(e, 6) / 256.0));

    double ei = (1 - pow((1 - e * e), (1 / 2.0))) / (1 + pow((1 - e * e), (1 / 2.0)));

    double ca = 3 * ei / 2 - 27 * pow(ei, 3) / 32.0;

    double cb = 21 * pow(ei, 2) / 16 - 55 * pow(ei, 4) / 32;
    double cc = 151 * pow(ei, 3) / 96;
    double cd = 1097 * pow(ei, 4) / 512;
    double phi1 = mu + ca * sin(2 * mu) + cb * sin(4 * mu) + cc * sin(6 * mu) + cd * sin(8 * mu);

    double n0 = a / pow((1 - pow((e * sin(phi1)), 2)), (1 / 2.0));

    double r0 = a * (1 - e * e) / pow((1 - pow((e * sin(phi1)), 2)), (3 / 2.0));
    double fact1 = n0 * tan(phi1) / r0;

    double _a1 = 500000 - easting;
    double dd0 = _a1 / (n0 * k0);
    double fact2 = dd0 * dd0 / 2;

    double t0 = pow(tan(phi1), 2);
    double Q0 = e1sq * pow(cos(phi1), 2);
    double fact3 = (5 + 3 * t0 + 10 * Q0 - 4 * Q0 * Q0 - 9 * e1sq) * pow(dd0, 4) / 24;

    double fact4 = (61 + 90 * t0 + 298 * Q0 + 45 * t0 * t0 - 252 * e1sq - 3 * Q0 * Q0) * pow(dd0, 6) / 720;

    double lof1 = _a1 / (n0 * k0);
    double lof2 = (1 + 2 * t0 + Q0) * pow(dd0, 3) / 6.0;
    double lof3 = (5 - 2 * Q0 + 28 * t0 - 3 * pow(Q0, 2) + 8 * e1sq + 24 * pow(t0, 2)) * pow(dd0, 5) / 120;
    double _a2 = (lof1 - lof2 + lof3) / cos(phi1);
    double _a3 = _a2 * 180 / M_PI;

    lat = 180 * (phi1 - fact1 * (fact2 + fact3 + fact4)) / M_PI;

    if (!northernHemisphere)
        lat = -lat;

    lng = lonDeg0 - _a3;
};

