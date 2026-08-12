#include "dynamic_range.h"

using namespace std;

void DynamicEnclRange::Insert(double v)
{
    vals.insert(v);
}

void DynamicEnclRange::Delete(double v)
{
    multiset<double>::iterator it = vals.find(v);
    assert(it!=vals.end());
    vals.erase(it);
}

unsigned int DynamicEnclRange::Size()
{
    return vals.size();
}

pair<double, double> DynamicEnclRange::getSmallestRange()
{
    return make_pair(*vals.begin(), *vals.rbegin());
}

void DynamicEnclRangeOutliers::Insert(double v)
{
    vals.insert(v);
}

void DynamicEnclRangeOutliers::Delete(double v)
{
    multiset<double>::iterator it = vals.find(v);
    assert(it!=vals.end());
    vals.erase(it);
}

unsigned int DynamicEnclRangeOutliers::Size()
{
    return vals.size();
}

pair<double, double> DynamicEnclRangeOutliers::getSmallestRange()
{
    if (Size()<=outl) return make_pair(0,0);
    double smallestRange = numeric_limits<double>::infinity();
    double lb, ub;
    multiset<double>::iterator it1 = vals.begin();
    multiset<double>::reverse_iterator it2 = vals.rbegin();
    for (unsigned int i=0; i<outl; i++)
    {
        //cout << *it1 << endl;
        ++it1;
    }
    for (unsigned int i=0; i<=outl; i++)
    {
        //cout << *it2 << " " << *it1 << endl;
        if (*it2-*it1 < smallestRange)
        {
            smallestRange = *it2-*it1;
            lb = *it1; ub = *it2;
        }
        --it1;
        ++it2;
    }
    return make_pair(lb, ub);
}
