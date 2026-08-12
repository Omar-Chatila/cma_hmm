#ifndef trajectoryfunction_h
#define trajectoryfunction_h

#include "trajectory.h"

using namespace std;

class TrajectoryFunction
{
	public:
                virtual ~TrajectoryFunction() = default;
                virtual double getFunctionAt(const Trajectory * tj, int i) = 0;
};

class Speed : public TrajectoryFunction
{
	public:
                Speed() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

class Time : public TrajectoryFunction
{
	public:
                Time() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

class HopIndex : public TrajectoryFunction
{
        public:
                HopIndex() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

class Heading : public TrajectoryFunction
{
        public:
                Heading() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

class HeadingLatLong : public TrajectoryFunction
{
        public:
                HeadingLatLong() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

class RelHeading : public TrajectoryFunction
{
        public:
                RelHeading() {};
                double getFunctionAt(const Trajectory * tj, int i);
};

#endif // trajectoryfunction_h
