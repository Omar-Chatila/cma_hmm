#ifndef trajectory_h
#define trajectory_h

#include <cassert>
#include <vector>
#include <limits>
#include <cmath>

#include "vec2.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const double LOG2M_PI = log(2*M_PI);

using namespace std;

class LocationTime
{
private:
    Vec2 latlong;
    Vec2 location;
    double time;
    double error;
public:
    LocationTime(Vec2 ll, Vec2 l, double t) : latlong(ll), location(l), time(t), error(0) {};
    LocationTime(Vec2 ll, Vec2 l, double t, double e) : latlong(ll), location(l), time(t), error(e) {};
    LocationTime(Vec2 l, double t) : latlong(l), location(l), time(t), error(0) {};
    LocationTime(Vec2 l, double t, double e) : latlong(l), location(l), time(t), error(e) {};
    void setLatlong(Vec2 newlatlong) { latlong = newlatlong; };
    void setLocation(Vec2 newloc) { location = newloc; };
    void setTime(double t) { time = t; };
    void setError(double e) { error = e; };
    double getLatitude() const { return latlong[0]; };
    double getLongitude() const { return latlong[1]; };
    Vec2 getLatLong() const { return latlong; };
    Vec2 getLocation() const { return location; };
    double getTime() const { return time; };
    double getError() const { return error; };
};

class Trajectory
{
private:
    void assertIndexPValid(int i) const;
    void assertIndexPValidBridge(int i) const;
protected:
    vector<LocationTime> p;
public:
    Trajectory() {};
    ~Trajectory() {};
    void clear() { p.clear(); };
    void addLocationTime(LocationTime lt);
    int getSize() const { return p.size(); };
    LocationTime getPoint(int i) const;
    double getTime(int i) const { assertIndexPValid(i); return p[i].getTime(); };
    Vec2 getLocation(int i) const { assertIndexPValid(i); return p[i].getLocation(); };
    Vec2 getLatLong(int i) const { assertIndexPValid(i); return p[i].getLatLong(); };
    double getLatitude(int i) const { assertIndexPValid(i); return p[i].getLatitude(); };
    double getLongitude(int i) const { assertIndexPValid(i); return p[i].getLongitude(); };
    double getError(int i) const { assertIndexPValid(i); return p[i].getError(); };
    int getIndexClosest(Vec2 p) const;
    Vec2 getCenterBoundingBox() const;
    void shiftTimeToZero();
    static int BridgeIndex2CenterTrajIndex(int bi); //gives trajectory index of center of 0-based bi-th bridge
    static int BridgeIndex2LeftTrajIndex(int bi);
    static int TrajIndex2LeftBridgeIndex(int ti);
    static int TrajIndex2RightBridgeIndex(int ti);
    int getNrofBridges() const;
    //note: in following function index is index of point in trajectory, not nrof bridge!
    double getDuration(int trajIndex) const;
    double getTimeFraction(int trajIndex) const;
    Vec2 getMeanLocation(int trajIndex) const;
    double getSqDistToMean(int trajIndex) const;
    double getVariance(int trajIndex, double bmvar) const;
    double getLogLikelyhood(int trajIndex, double bmvar) const;

    double getDurationBridge(int bIndex) const { return getDuration(BridgeIndex2CenterTrajIndex(bIndex)); };
    double getTimeFractionBridge(int bIndex) const { return getTimeFraction(BridgeIndex2CenterTrajIndex(bIndex)); };
    Vec2 getMeanLocationBridge(int bIndex) const { return getMeanLocation(BridgeIndex2CenterTrajIndex(bIndex)); };
    double getSqDistToMeanBridge(int bIndex) const { return getSqDistToMean(BridgeIndex2CenterTrajIndex(bIndex)); };
    double getVarianceBridge(int bIndex, double bmvar) const { return getVariance(BridgeIndex2CenterTrajIndex(bIndex), bmvar); };
    double getLogLikelyhoodBridge(int bIndex, double bmvar) const { return getLogLikelyhood(BridgeIndex2CenterTrajIndex(bIndex), bmvar); };

    void truncate(int mini, int maxi) { p.erase(p.begin()+maxi, p.end()); p.erase(p.begin(), p.begin()+mini); };
};

#endif // trajectory_h
