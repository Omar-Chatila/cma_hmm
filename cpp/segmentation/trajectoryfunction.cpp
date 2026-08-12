#include "trajectoryfunction.h"

double getCanonValuet(double v, double m)
{
    while (v<0) v += m;
    while (v>m) v -=m;
    return v;
}

double Speed::getFunctionAt(const Trajectory * tj, int i)
{
        assert("index out of bounds" && (i>=0) && (i<tj->getSize()));
	//code for forward differentiation to obtain speed
	Vec2 v1, v2, vi;
	double t1, t2;
        if (i==tj->getSize()-1)
	{
                return getFunctionAt(tj, i-1);
	}
	else
	{
                LocationTime lt1 = tj->getPoint(i);
		v1 = lt1.getLocation();
		t1 = lt1.getTime();
                LocationTime lt2 = tj->getPoint(i+1);
		v2 = lt2.getLocation();
		t2 = lt2.getTime();
	}
	vi = v2-v1;
	return vi.length()/(t2-t1);
}

double Time::getFunctionAt(const Trajectory * tj, int i)
{
    assert("index out of bounds" && (i>=0) && (i<tj->getSize()));
    return tj->getTime(i);
}

double HopIndex::getFunctionAt(const Trajectory *tj, int i)
{
    assert("index out of bounds" && (i>=0) && (i<tj->getSize()));
    return i;
}

double Heading::getFunctionAt(const Trajectory *tj, int i)
{
    Vec2 p1, p2, pd1;
    if (i==tj->getSize()-1)
    {
        return -1;
    }
    else
    {
        LocationTime lt1 = tj->getPoint(i);
        p1 = lt1.getLocation();
        LocationTime lt2 = tj->getPoint(i+1);
        p2 = lt2.getLocation();
    }
    pd1 = p2-p1;
    pd1.normalize();
    return atan2(pd1[1], pd1[0]);
}

double HeadingLatLong::getFunctionAt(const Trajectory *tj, int i)
{
    Vec2 p1, p2, pd1;
    if (i==tj->getSize()-1)
    {
        return -1;
    }
    else
    {
        LocationTime lt1 = tj->getPoint(i);
        p1 = lt1.getLatLong();
        LocationTime lt2 = tj->getPoint(i+1);
        p2 = lt2.getLatLong();
    }
    pd1 = p2-p1;
    pd1.normalize();
    return atan2(pd1[1], pd1[0]);
}

double RelHeading::getFunctionAt(const Trajectory *tj, int i)
{
    assert(tj->getSize()>=3);
    Vec2 p1, p2, p0, pd1, pd2;
    if (i==tj->getSize()-1)
    {
        return -1;
    }
    else if (i==0)
    {
        return -1;
    }
    else
    {
        LocationTime lt0 = tj->getPoint(i-1);
        p0 = lt0.getLocation();
        LocationTime lt1 = tj->getPoint(i);
        p1 = lt1.getLocation();
        LocationTime lt2 = tj->getPoint(i+1);
        p2 = lt2.getLocation();
    }
    pd1 = p1-p0;
    pd2 = p2-p1;
    pd1.normalize();
    pd2.normalize();
    return getCanonValuet(atan2(pd2.y(),pd2.x()) - atan2(pd1.y(),pd1.x()),2*M_PI);
}
