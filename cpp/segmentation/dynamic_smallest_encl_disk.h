#ifndef DYNAMIC_SMALLEST_ENCL_DISK_H
#define DYNAMIC_SMALLEST_ENCL_DISK_H

#include <iostream>
#include <vector>
#include <algorithm>
#include <set>

using namespace std;

#include "smallestcircle.h"

typedef pair<Vec2, double> Circle;
typedef pair<double, Vec2> DirPoint;


class DynamicEnclDisk
{
public:
    DynamicEnclDisk() {};
    virtual void Insert(Vec2 p) = 0;
    virtual void Delete(Vec2 p) = 0;
    virtual unsigned int Size() = 0;
    virtual Circle getSmallestEnclDisk() = 0;
};

class ApproximateDynamicEnclDisk : DynamicEnclDisk
{

struct Classcomp {
    bool operator() (const DirPoint& lhs, const DirPoint& rhs) const
    {return lhs.first<rhs.first;}
};

protected:
    int k;
    vector<Vec2> angles;
    vector<multiset<DirPoint, Classcomp > > points;
public:
    ApproximateDynamicEnclDisk(int dirs);
    void Insert(Vec2 p);
    void Delete(Vec2 p);
    unsigned int Size() { return points[0].size(); };
    void ShowSets();
    Circle getSmallestEnclDisk();
};


#endif // DYNAMIC_SMALLEST_ENCL_DISK_H
