#ifndef Vec2_h
#define Vec2_h

#include <iostream>
#include <cmath>
#include <cassert>
#include <string>
#include <sstream>

class Vec2
{
private:
    double v[2];
public:
    //constructors
    Vec2();
    Vec2(double x, double y);

    //equality tests
    bool operator==(const Vec2 &rhs) const;
    bool operator!=(const Vec2 &rhs) const;

    //element-access
    double & operator[](int index);
    double operator[](int index) const;
    double &  x();
    double &  y();
    double x() const;
    double y() const;

    //operators
    const Vec2 operator*(double scale) const;
    Vec2 & operator*=(const double scale);
    const Vec2 operator/(double scale) const;
    Vec2 & operator/=(const double scale);
    const Vec2 operator+(const Vec2 &rhs) const;
    Vec2 & operator+=(const Vec2 &rhs);
    const Vec2 operator-(const Vec2 &rhs) const;
    Vec2 & operator-=(const Vec2 &rhs);
    const Vec2 operator-() const;

    //dot product
    double operator*(const Vec2 &rhs) const;

    Vec2 rotate(double angleRad) const;
    double length() const;
    double length2() const;
    double normalize();

    std::string toString();
};

std::ostream & operator<<(std::ostream &output, const Vec2 &v);

#endif
