#include "dynamic_smallest_encl_disk.h"

#define EPS2 0.0000001

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

ApproximateDynamicEnclDisk::ApproximateDynamicEnclDisk(int dirs) : k(dirs)
{
		double angle = M_PI/k;
		points.resize(k);
		for (int i=0; i<k; i++)
		{
				Vec2 temp = Vec2(1,0);
				angles.push_back(temp.rotate(i*angle));
		}
}; //k is the number of directions
void ApproximateDynamicEnclDisk::Insert(Vec2 p)
{
		for (int i=0; i<k; i++)
		{
				double dot = p*angles[i];
				points[i].insert(make_pair(dot, p));
		}
}

void ApproximateDynamicEnclDisk::Delete(Vec2 p)
{
		for (int i=0; i<k; i++)
		{
				double dot = p*angles[i];
                                dot -= EPS2;
                                multiset<DirPoint, Classcomp >::iterator it = points[i].lower_bound(make_pair(dot, p));
                                //cout << "from set " << i << " remove " << dot << endl;
                                //ShowSets();
                                assert(it != points[i].end());
                                points[i].erase(it);
                                //cout << endl << endl;
		}
}

void ApproximateDynamicEnclDisk::ShowSets()
{
	for (int i=0; i<k; i++)
	{
		cout << "set " << angles[i] << endl;
		multiset<DirPoint, Classcomp >::iterator it;
		for(it = points[i].begin(); it!=points[i].end(); it++)
		{
			cout << (*it).first << "," << (*it).second << endl;
		}
	}
}

Circle ApproximateDynamicEnclDisk::getSmallestEnclDisk()
{
		vector<Vec2> pointVec;
    for (int i=0; i<k; i++)
    {
			pointVec.push_back((*points[i].begin()).second);
			pointVec.push_back((*points[i].rbegin()).second);
    }
		return ComputeSmallestEnclosingCircle(pointVec);
}
