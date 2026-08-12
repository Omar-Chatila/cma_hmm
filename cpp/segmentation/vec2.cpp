#include "vec2.h"

using namespace std;

Vec2::Vec2()
{
    v[0] = v[1] = 0;
}

Vec2::Vec2(double x, double y)
{
    v[0] = x;
    v[1] = y;
}

bool Vec2::operator==(const Vec2& rhs) const
{
    return (v[0] == rhs[0] && v[1] == rhs[1]);
}

bool Vec2::operator!=(const Vec2& rhs) const
{
    return (v[0] != rhs[0] || v[1] != rhs[1]);
}

double & Vec2::operator[](int index)
{
		assert("index out of bounds in Vec3" && (index>=0 && index<=1) );
    return v[index];
}

double Vec2::operator[](int index) const
{
		assert("index out of bounds in Vec3" && (index>=0 && index<=1) );
    return v[index];
}

double & Vec2::x()
{
    return v[0];
}

double & Vec2::y()
{
    return v[1];
}

double Vec2::x() const
{
    return v[0];
}

double Vec2::y() const
{
    return v[1];
}

const Vec2 Vec2::operator*(double scale) const
{
    return Vec2(v[0] * scale, v[1] * scale);
}

Vec2 & Vec2::operator*=(const double scale)
{
    v[0] *= scale;
    v[1] *= scale;
    return *this;
}

const Vec2 Vec2::operator/(double scale) const
{
		assert("divide by zero" && (scale!=0) );
    return Vec2(v[0] / scale, v[1] / scale);
}

Vec2 & Vec2::operator/=(const double scale)
{
		assert("divide by zero" && (scale!=0) );
    v[0] /= scale;
    v[1] /= scale;
    return *this;
}

double Vec2::operator*(const Vec2& rhs) const
{
    return v[0] * rhs.v[0] + v[1] * rhs.v[1];
}

const Vec2 Vec2::operator+(const Vec2& rhs) const
{
    return Vec2(v[0] + rhs.v[0], v[1] + rhs.v[1]);
}

Vec2 & Vec2::operator+=(const Vec2& rhs)
{
    v[0] += rhs.v[0];
    v[1] += rhs.v[1];
    return *this;
}

const Vec2 Vec2::operator-(const Vec2& rhs) const
{
    return Vec2(v[0] - rhs.v[0], v[1] - rhs.v[1]);
}

Vec2 & Vec2::operator-=(const Vec2& rhs)
{
    v[0] -= rhs.v[0];
    v[1] -= rhs.v[1];
    return *this;
}

const Vec2 Vec2::operator-() const
{
    return Vec2(-v[0], -v[1]);
}

double Vec2::length() const
{
    return sqrt(length2());
}

double Vec2::length2() const
{
    return v[0] * v[0] + v[1] * v[1];
}

double Vec2::normalize()
{
    double m = length();
    v[0] /= m;
    v[1] /= m;
    return m;
}

string Vec2::toString()
{
	stringstream s;
	s << '(' << v[0] << ", " << v[1] << ')';
	return s.str();
}

Vec2 Vec2::rotate(double angleRad) const
{
	double cs = cos(angleRad);
	double sn = sin(angleRad);

	double x = v[0] * cs - v[1] * sn;
	double y = v[0] * sn + v[1] * cs;
	return Vec2(x, y);
}

ostream & operator<<(ostream &output, const Vec2 &v)
{
    output << '(' << v[0] << ", " << v[1] << ')';
    return output;
}
