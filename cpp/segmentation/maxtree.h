#ifndef maxtree_h
#define maxtree_h

#include <limits>
#include <cassert>

#include "AugRBTree.h"

/*
    Construction requires a slope
    Given two points in the plane the compare returns
    whether point a lies below the line with slope slope through b
*/
using namespace std;

typedef pair<int, double> PID;
typedef pair<pair<int, int>, double > PPID;

class IntCompare : public Comparer<PID> {
public:
    IntCompare() : Comparer<PID>() { }
    int compare(PID a, PID b)
    {
			if (a.first>b.first) return -1;
			if (a.first<b.first) return 1;
			if (a.first==b.first) return 0;
                        return 0;
    };
};

PPID maxDouble(AugRBNode<PID, PPID>* me, AugRBNode<PID, PPID>* left, AugRBNode<PID, PPID>* right);

class MaxTree : public AugRBTree<PID, PPID>
{
public:
    MaxTree() : AugRBTree<PID, PPID>(new IntCompare(), maxDouble, make_pair(make_pair(-1,-1),-numeric_limits<double>::infinity()) )  { };
    PID MaxBetweenMin(int low, int high);
    PID MaxBetweenMax(int low, int high);
};
//AugRBTree(Comparer<T>* comp, U (*af)(AugRBNode<T, U>*, AugRBNode<T, U>*, AugRBNode<T, U>*), U fnil);



#endif


