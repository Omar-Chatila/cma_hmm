#ifndef DYNAMIC_RANGE_H
#define DYNAMIC_RANGE_H

#include <iostream>
#include <vector>
#include <algorithm>
#include <set>
#include <cassert>
#include <limits>

using namespace std;

class DynamicEnclRange
{
private:
    multiset<double> vals;
public:
    DynamicEnclRange() {};
    void Insert(double v);
    void Delete(double v);
    unsigned int Size();
    pair<double, double> getSmallestRange();
};

class DynamicEnclRangeOutliers
{
private:
    unsigned int outl;
    multiset<double> vals;
public:
    DynamicEnclRangeOutliers(unsigned int o) : outl(o) {};
    void Insert(double v);
    void Delete(double v);
    unsigned int Size();
    pair<double, double> getSmallestRange();
};

#endif // DYNAMIC_RANGE_H
