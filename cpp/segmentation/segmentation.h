#ifndef SEGMENTATION_H
#define SEGMENTATION_H

#include <deque>
#include <string>
#include <sstream>
#include <iomanip>

#include "trajectory.h"

std::string showVar(double var);
double getErrorVarValue();

class SegmentationBase
{
protected:
    vector<string> colors;
public:
    virtual ~SegmentationBase() = default;
    void addColors(vector<string> cols);
    virtual std::string getString() const = 0;
    virtual int getSize() const = 0;
    virtual int getStartIndex(int i) const = 0;
};

class dBBMMSegmentation : public SegmentationBase
{
private:
    const Trajectory * trajectory;
    deque<pair<int, double> > startIndices;
    void assertIndexValid(int i) const;
public:
    dBBMMSegmentation(const Trajectory * tj) : trajectory(tj) {};
    std::string getString() const;

    void prependSegment(int index, double var);
    void appendSegment(int index, double var);
    int getSize() const;
    int getStartIndex(int i) const;
    int getEndIndex(int i) const;
    void setVar(int i, double var);
    double getVar(int i) const;
    double getLogLikelyhood(int i) const;
    double getLogLikelyhood() const;
    const Trajectory * getTrajectory() const { return trajectory; };
};

class CriterionSegmentation : public SegmentationBase
{
private:

    const Trajectory * trajectory;
    deque<pair<int, int> > startIndices;
    void assertIndexValid(int i) const;
public:
    CriterionSegmentation(const Trajectory * tj) : trajectory(tj) {};
    std::string getString() const;
    void prependSegment(int index, int state);
    void appendSegment(int index, int state);
    int getSize() const;
    int getStartIndex(int i) const;
    int getEndIndex(int i) const;
    void setState(int i, int state);
    int getState(int i) const;
    const Trajectory * getTrajectory() const { return trajectory; };
};
#endif // SEGMENTATION_H
