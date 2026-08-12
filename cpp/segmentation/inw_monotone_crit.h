#ifndef inw_mon_crit_h
#define inw_mon_crit_h

#include <cmath>
#include <vector>

#include "trajectoryfunction.h"
#include "trajectory.h"
#include "startstop.h"
#include "dynamic_smallest_encl_disk.h"
#include "criterion.h"
#include "wrap.h"

#define INCLUDE_LAST

class Inw_Monotone_Criterion : public Criterion
{
public:
	/*
		returns a vector for which
		LeftmostStart[i] contains index j, such that
		[j,i] is the largest valid interval ending at i
		j=-1 if no such index exists
	*/
        virtual vector<int> LeftmostStart(const Trajectory * tj) = 0;
        StartStop getStartStop(const Trajectory *tj);
};

class RangeCriterion : public Inw_Monotone_Criterion
{
	protected:
		double range;
		TrajectoryFunction * trajectoryFunction;
                bool includeLeft;
                bool includeRight;
	public:
                RangeCriterion(TrajectoryFunction * tf, double r) : range(r), trajectoryFunction(tf), includeLeft(false), includeRight(false) {};
                void setIncludeLeft(bool b) { includeLeft = b; };
                void setIncludeRight(bool b) { includeRight = b; };
                vector<int> LeftmostStart(const Trajectory * tj);
};

class WrappedRangeCriterion : public Inw_Monotone_Criterion
{
        protected:
                double range;
                double wraparound;
                bool includeLeft;
                bool includeRight;
                TrajectoryFunction * trajectoryFunction;
        public:
                WrappedRangeCriterion(TrajectoryFunction * tf, double r, double w) : range(r), wraparound(w), trajectoryFunction(tf) {};
                void setIncludeLeft(bool b) { includeLeft = b; };
                void setIncludeRight(bool b) { includeRight = b; };
                vector<int> LeftmostStart(const Trajectory * tj);
};

class PiWrappedRangeCriterion : public WrappedRangeCriterion
{
    public:
    PiWrappedRangeCriterion(TrajectoryFunction * tf, double r) : WrappedRangeCriterion(tf, r, 2*M_PI) {};
};

class RangeCriterionOutliers : public Inw_Monotone_Criterion
{
        protected:
                double range;
                TrajectoryFunction * trajectoryFunction;
                bool includeLeft;
                bool includeRight;
                unsigned int out;
        public:
                RangeCriterionOutliers(TrajectoryFunction * tf, double r, unsigned int outl) : range(r), trajectoryFunction(tf), includeLeft(false), includeRight(false), out(outl) {};
                void setIncludeLeft(bool b) { includeLeft = b; };
                void setIncludeRight(bool b) { includeRight = b; };
                vector<int> LeftmostStart(const Trajectory * tj);
};

class WrappedRangeCriterionOutliers : public Inw_Monotone_Criterion
{
        protected:
                unsigned int outl;
                double range;
                double wraparound;
                bool includeLeft;
                bool includeRight;
                TrajectoryFunction * trajectoryFunction;
        public:
                WrappedRangeCriterionOutliers(TrajectoryFunction * tf, double r, double w, unsigned int o) : outl(o), range(r), wraparound(w), trajectoryFunction(tf) {};
                void setIncludeLeft(bool b) { includeLeft = b; };
                void setIncludeRight(bool b) { includeRight = b; };
                vector<int> LeftmostStart(const Trajectory * tj);
};

class PiWrappedRangeCriterionOutliers : public WrappedRangeCriterionOutliers
{
    public:
    PiWrappedRangeCriterionOutliers(TrajectoryFunction * tf, double r, unsigned int o) : WrappedRangeCriterionOutliers(tf, r, 2*M_PI, o) {};
};


class SpeedCriterionOutliers : public RangeCriterionOutliers
{
public:
        SpeedCriterionOutliers(double r, int o) : RangeCriterionOutliers(new Speed(), r, o) { setIncludeLeft(true); setIncludeRight(false); } ;
        ~SpeedCriterionOutliers() { delete trajectoryFunction; };
};

class Max_Hops_Criterion : public RangeCriterion
{
public:
        Max_Hops_Criterion(double r) : RangeCriterion(new HopIndex(), r) { setIncludeLeft(true); setIncludeRight(true); };
        ~Max_Hops_Criterion() { delete trajectoryFunction; };
};

class SpeedCriterion : public RangeCriterion
{
public:
        SpeedCriterion(double r) : RangeCriterion(new Speed(), r) { setIncludeLeft(true); setIncludeRight(false); } ;
        ~SpeedCriterion() { delete trajectoryFunction; };
};

class TurningAngleCriterion : public PiWrappedRangeCriterion
{
public:
        TurningAngleCriterion(double r) : PiWrappedRangeCriterion(new RelHeading(), r) { setIncludeLeft(false); setIncludeRight(false); };
        ~TurningAngleCriterion() { delete trajectoryFunction; };
};

class HeadingCriterion : public PiWrappedRangeCriterion
{
public:
    HeadingCriterion(double r) : PiWrappedRangeCriterion(new Heading(), r) { setIncludeLeft(true), setIncludeRight(false);};
    ~HeadingCriterion() { delete trajectoryFunction; };
};

class HeadingCriterionOutliers : public PiWrappedRangeCriterionOutliers
{
public:
    HeadingCriterionOutliers(double r, unsigned int o) : PiWrappedRangeCriterionOutliers(new Heading(), r, o) { setIncludeLeft(true), setIncludeRight(false);};
    ~HeadingCriterionOutliers() { delete trajectoryFunction; };
};

class TurningAngleCriterionOutliers : public PiWrappedRangeCriterionOutliers
{
public:
    TurningAngleCriterionOutliers(double r, unsigned int o) : PiWrappedRangeCriterionOutliers(new RelHeading(), r, o) { setIncludeLeft(true), setIncludeRight(false);};
    ~TurningAngleCriterionOutliers() { delete trajectoryFunction; };
};


class Disk_Criterion : public Inw_Monotone_Criterion
{
private:
    double radius;
public:
    Disk_Criterion(double r) : radius(r) {};
    vector<int> LeftmostStart(const Trajectory * tj);
};

#endif // inw_mon_crit_h

