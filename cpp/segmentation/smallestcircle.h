#ifndef smallestencl_h
#define smallestencl_h

#include "vec2.h"
#include <utility>
#include <vector>
#include <algorithm>
#include <cassert>


#define EPS 0.001

using namespace std;

typedef pair<Vec2, double> Circle;

double cross( const Vec2 & q, const Vec2 & p );
Vec2 RotateCW90(const Vec2 &p);
Vec2 ComputeLineIntersection( Vec2 a , Vec2 b , Vec2 c , Vec2 d );
double LengthDif( Vec2 a, Vec2 b);
bool PointInCircle( Vec2 p, Circle c);


Circle ComputeCircle( Vec2 a, Vec2 b , Vec2 c );
Circle ComputeCircle( Vec2 a, Vec2 b);

Circle MiniDiscWithPoint(vector<Vec2> &p, unsigned int n, Vec2 q);
Circle MiniDiscWith2Points(vector<Vec2> &p, unsigned int n, Vec2 q1, Vec2 q2);

Circle ComputeSmallestEnclosingCircle(vector<Vec2> &p);




#endif
