#include "smallestcircle.h"

#include <random>

namespace
{
std::mt19937 &shuffleGenerator()
{
    static std::mt19937 generator(0xC1AC1E);
    return generator;
}
}

double cross( const Vec2 & q, const Vec2 & p )
{
	return q.x() * p.y() - q.y() * p.x();
}

Vec2 RotateCW90(const Vec2 &p)
{
	return Vec2(p[1], -p[0]);
}

Vec2 ComputeLineIntersection( Vec2 a , Vec2 b , Vec2 c , Vec2 d ) {
  b =b - a ; d =c - d ; c =c - a ;
  return a + b * cross(c,d) / cross(b,d);
}

double LengthDif( Vec2 a, Vec2 b) {
	Vec2 d = a - b;
	return d.length();
}

bool PointInCircle( Vec2 p, Circle c)
{
	Vec2 d = p - c.first;
	double l2 = d.length2() - EPS;
	return (l2<=c.second*c.second);
}

Circle ComputeCircle( Vec2 a, Vec2 b , Vec2 c ) {
  if(a.x()==b.x() && a.y()==b.y())
  {
    return ComputeCircle(a,c);
  }
  if(c.x()==b.x() && c.y()==b.y())
  {
    return ComputeCircle(a,c);
  }
  if(a.x()==c.x() && a.y()==c.y())
  {
    return ComputeCircle(a,b);
  }
  b =( a + b ) /2;
  c =( a + c ) /2;
  assert(cross(RotateCW90(a - b),RotateCW90 (a - c ))!=0);
  Vec2 center = ComputeLineIntersection(b , b + RotateCW90(a - b) , c , c + RotateCW90 (a - c ) ) ;
  double rad = LengthDif(center, a);
  return make_pair(center, rad);
}

Circle ComputeCircle( Vec2 a, Vec2 b ) {
  Vec2 center =  (a+b)/2;
  double rad = LengthDif(center, a);
  return make_pair(center, rad);
}

Circle MiniDiscWithPoint(vector<Vec2> &p, unsigned int n, Vec2 q)
{
        std::shuffle(p.begin(), p.begin() + n, shuffleGenerator());
	Circle disk = ComputeCircle(p[0], q);
	for (unsigned int j=1; j<n; j++)
	{
		if (PointInCircle(p[j], disk))
		{
			//nothing changes
		}
		else
		{
			disk = MiniDiscWith2Points(p, j, p[j], q);
		}
	}
	return disk;
}


Circle MiniDiscWith2Points(vector<Vec2> &p, unsigned int n, Vec2 q1, Vec2 q2)
{
	Circle disk = ComputeCircle(q1, q2);
	for (unsigned int k=0; k<n; k++)
	{
		if (PointInCircle(p[k], disk))
		{
			//nothing changes
		}
		else
		{
			disk = ComputeCircle(q1, q2, p[k]);
		}
	}
	return disk;
}

Circle ComputeSmallestEnclosingCircle(vector<Vec2> &p)
{
	assert(p.size()>=2);
	std::shuffle(p.begin(), p.end(), shuffleGenerator());
	Circle disk = ComputeCircle(p[0], p[1]);
	if (p.size()==2) return disk;

	for (unsigned int i=2; i<p.size(); i++)
	{
		if (PointInCircle(p[i],disk))
		{
			//nothing changes
		}
		else
		{
			disk = MiniDiscWithPoint(p, i, p[i]);
		}
	}
/*
        for (unsigned int i=0; i<p.size(); i++)
        {
            Circle dubbledisk;
            dubbledisk = disk;
            dubbledisk.second *= 2;
            assert(PointInCircle(p[i], dubbledisk));
        }
*/
	return disk;
}
