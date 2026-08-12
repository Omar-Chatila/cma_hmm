#ifndef leftmosth
#define leftmosth

#include "AugRBTree.h"
#include "vec2.h"

/*
    Construction requires a slope
    Given two points in the plane the compare returns
    whether point a lies below the line with slope slope through b
*/
class LineCompare : public Comparer<IndexedVec2> {
private:
    double slope;
public:
    LineCompare(double s) : Comparer<IndexedVec2>(), slope(s) { }
    int compare(IndexedVec2 a, IndexedVec2 b)
    {
        double a_int_axis = a[0]-a[1]/slope;
        double b_int_axis = b[0]-b[1]/slope;
        if (a_int_axis<b_int_axis)
        {
            return 1;
        }
        else if (a_int_axis==b_int_axis)
        {
            if (a[0]-b[0]<0)
            {
                return 1;
            }
            else if (a[0]-b[0]==0)
            {
                return 0;
            }
            else
            {
                return -1;
            }
        }
        else return -1;
    }
};

IndexedVec2 leftMost(AugRBNode<IndexedVec2, IndexedVec2>* me, AugRBNode<IndexedVec2, IndexedVec2>* left, AugRBNode<IndexedVec2, IndexedVec2>* right);
// sets the field of the node recursively to the point with minimal x co over all points in the tree rooted at me
// which has left and right as child nodes


class LeftMostAboveTree : public AugRBTree<IndexedVec2, IndexedVec2>
{
public:
    LeftMostAboveTree(double s) : AugRBTree<IndexedVec2, IndexedVec2>(new LineCompare(s), leftMost, IndexedVec2(INFINITY,INFINITY, -1))  { }
    IndexedVec2 LeftMostAbove(IndexedVec2 p);
    // returns the point in the tree with minimal x-co which lies above the line through p
};




#endif

