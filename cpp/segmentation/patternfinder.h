#ifndef PATTERNFINDER_H
#define PATTERNFINDER_H

#include "trajectory.h"

class PatternFinder
{
protected:
    Trajectory * trajectory;
public:
    vector<bool> forbidden;
    PatternFinder(Trajectory * tj) : trajectory(tj) {};
    virtual void computeForbidden() = 0;
};

class ClusterPatternFinder : public PatternFinder
{
private:
    double headingf;
public:
    ClusterPatternFinder(Trajectory * tj, double forbheading) : PatternFinder(tj), headingf(forbheading) {};
    void computeForbidden();
};

#endif // PATTERNFINDER_H
