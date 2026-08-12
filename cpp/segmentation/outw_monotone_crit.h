#ifndef outw_mon_crit_h
#define outw_mon_crit_h

#include <cmath>
#include <vector>

#include "trajectory.h"
#include "startstop.h"
#include "criterion.h"

class Outw_Monotone_Criterion : public Criterion
{
public:
	/*
		returns a vector for which
		RightmostStart[i] contains index j, such that
		[j,i] is the smallest valid interval ending at i
		j=-1 if no such index exists
	*/
        virtual vector<int> RightmostStart(const Trajectory * tj) = 0;
        StartStop getStartStop(const Trajectory *tj);
};

class Min_Hops_Criterion : public Outw_Monotone_Criterion
{
private:
	int minHops;
	Trajectory * trajectory;
public:
        Min_Hops_Criterion(int mh) : minHops(mh) { assert(minHops>=0); };
	//Running Time O(n)
        vector<int> RightmostStart(const Trajectory * tj);
};

class Min_Time_Criterion : public Outw_Monotone_Criterion
{
private:
	double minTime;
public:
        Min_Time_Criterion(double mt) : minTime(mt) { assert(minTime>=0); };
	//Running Time O(n)
        vector<int> RightmostStart(const Trajectory * tj);
};

#endif // outw_mon_crit_h
