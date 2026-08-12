#include "trajectory.h"

void Trajectory::assertIndexPValid(int i) const
{
    assert("index out of bounds in trajectory" && (i>=0 && i<getSize()));
}

void Trajectory::assertIndexPValidBridge(int i) const
{
    assert("index out of bounds" && (i-1>=0) && (i+1<getSize()));
}

void Trajectory::addLocationTime(LocationTime lt)
{
    if (!p.empty() && p.back().getTime()==lt.getTime())
    {
        return;
    }
    assert("must add points in chronological order" && (p.empty() || p.back().getTime()<=lt.getTime()));
    p.push_back(lt);
}

LocationTime Trajectory::getPoint(int i) const
{
    assertIndexPValid(i);
    return p[i];
}

int Trajectory::getIndexClosest(Vec2 p) const
{
    double minDist = numeric_limits<double>::infinity();
    int index = -1;
    assert("Trajectory is empty" && getSize() > 0);
    for (int i=0; i<getSize(); i++)
    {
        Vec2 cur = getPoint(i).getLocation();
        Vec2 dif = cur - p;
        if (dif.length2()<minDist)
        {
            minDist = dif.length2();
            index = i;
        }
    }
    return index;
}

Vec2 Trajectory::getCenterBoundingBox() const
{
    double minx, miny, maxx, maxy;
    minx = miny = numeric_limits<double>::infinity();
    maxx = maxy = -numeric_limits<double>::infinity();
    for (int i=0; i<getSize(); i++)
    {
        Vec2 cur = getPoint(i).getLocation();
        minx = min(minx, cur.x());
        miny = min(miny, cur.y());
        maxx = min(maxx, cur.x());
        maxy = min(maxy, cur.y());
    }
    return Vec2(maxx-minx/2.0, maxy-miny/2.0);
}

void Trajectory::shiftTimeToZero()
{
	double startTime = p[0].getTime();
	for (int i=0; i<getSize(); i++)
	{
		p[i].setTime(p[i].getTime() - startTime);
	}
}

double Trajectory::getDuration(int trajIndex) const
{
        assertIndexPValidBridge(trajIndex);
        double tprev = getTime(trajIndex-1);
        double tnext = getTime(trajIndex+1);
	return tnext - tprev;
}

double Trajectory::getTimeFraction(int trajIndex) const
{
        assertIndexPValidBridge(trajIndex);
        double tprev = getTime(trajIndex-1);
        double tcur = getTime(trajIndex);
        double tnext = getTime(trajIndex+1);
	return (tcur-tprev)/(tnext-tprev);
}

Vec2 Trajectory::getMeanLocation(int trajIndex) const
{
        assertIndexPValidBridge(trajIndex);
        Vec2 lprev = getLocation(trajIndex-1);
        Vec2 lnext = getLocation(trajIndex+1);
	Vec2 ldif = lnext-lprev;
        double alpha = getTimeFraction(trajIndex);
	Vec2 mean = lprev + ldif*alpha;
	return mean;
}

double Trajectory::getSqDistToMean(int trajIndex) const
{
    assertIndexPValidBridge(trajIndex);
    Vec2 h = getLocation(trajIndex);
    Vec2 dif = h-getMeanLocation(trajIndex);
    return dif.length2();
}

double Trajectory::getVariance(int trajIndex, double bmvar) const
{
        assertIndexPValidBridge(trajIndex);
	assert("variance >= 0" && bmvar>=0);
        double tprev = getTime(trajIndex-1);
        double tcur = getTime(trajIndex);
        double tnext = getTime(trajIndex+1);
        double eprev = getError(trajIndex-1);
        double enext = getError(trajIndex+1);
	double alpha = (tcur-tprev)/(tnext-tprev);
        return (tcur-tprev)*(1-alpha)*bmvar+(1-alpha)*(1-alpha)*eprev+alpha*alpha*enext;
}

double Trajectory::getLogLikelyhood(int trajIndex, double bmvar) const
{
        assertIndexPValidBridge(trajIndex);
	assert("variance >= 0" && bmvar>=0);
        double var = getVariance(trajIndex, bmvar);
        return (-getSqDistToMean(trajIndex)/(2.0*var))-log(var)-LOG2M_PI;
}

int Trajectory::BridgeIndex2CenterTrajIndex(int bi) //gives trajectory index of center of 0-based bi-th bridge
{
    return 2*bi+1;
};
int Trajectory::BridgeIndex2LeftTrajIndex(int bi)
{
    return 2*bi;
};
int Trajectory::TrajIndex2LeftBridgeIndex(int ti)
{
    return ti<0?-1:ti/2;
};
int Trajectory::TrajIndex2RightBridgeIndex(int ti)
{
    assert(ti>=0);
    return (ti+1)/2;
};
int Trajectory::getNrofBridges() const
{
    int n = getSize();
    if (n%2==0)
    {
        return n/2;
    }
    else
    {
        return (n+1)/2;
    }
};
