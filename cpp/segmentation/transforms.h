#ifndef TRANSFORMS_H
#define TRANSFORMS_H

void convertLatLontoUTM(double lonDeg0, double lon, double lat, double &x, double &y);
void utmToLatLng(double lonDeg0, double easting, double northing, bool northernHemisphere, double &lat, double &lng);

#endif // TRANSFORMS_H
