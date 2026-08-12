#include "outw_monotone_crit.h"

StartStop Outw_Monotone_Criterion::getStartStop(const Trajectory *tj)
{
    vector<int> ar = RightmostStart(tj);
    StartStop s;
    s.m.resize(ar.size());
    for (unsigned int i=1; i<ar.size(); i++)
    {
        //cout << "rightmost["<< i<< "]=" << ar[i] << endl;
        if (ar[i]>=0)
            s.m[i].push_back(make_pair(0,ar[i]));
    }
    return s;
}


vector<int> Min_Hops_Criterion::RightmostStart(const Trajectory * tj)
{
	vector<int> result;
        int s = tj->getSize();
	result.resize(s);

	for (int i=0; i<s; i++)
	{
                result[i]=min(i-minHops, i-1);
                if (result[i]<0) result[i] = -1;
	}

	return result;
}

vector<int> Min_Time_Criterion::RightmostStart(const Trajectory * tj)
{
    vector<int> result;
    int s = tj->getSize();
    result.resize(s);

    int p = s-1;

    for (int i=s-1; i>=0; i--)
    {
        bool invalid = true;
        double time_i = tj->getTime(i);
        double time_p;
        while (p>=0 && invalid)
        {
            time_p = tj->getTime(p);
            invalid = (time_i-time_p) <= minTime;\
            if (invalid) p--;
        }
        result[i] = p;
    }

    return result;
}
