#include "inw_monotone_crit.h"
#include <set>

using namespace std;

StartStop Inw_Monotone_Criterion::getStartStop(const Trajectory *tj)
{
    vector<int> ar = LeftmostStart(tj);
    StartStop s;
    s.m.resize(ar.size());
    for (unsigned int i=1; i<ar.size(); i++)
    {
        //cout << "leftmost["<< i<< "]=" << ar[i] << endl;
        if (ar[i]<((int) i))
            s.m[i].push_back(make_pair(ar[i], i-1));
    }
    return s;
}

vector<int> RangeCriterion::LeftmostStart(const Trajectory * tj)
{
	vector<int> result;
        int s = tj->getSize();
	result.resize(s);

        multiset<double> valsInSeg;
        multiset<double>::iterator it;

        int left = s-1;
        int right = s-1;
        valsInSeg.insert(trajectoryFunction->getFunctionAt(tj, right));

        for (;right>=0; right--)
        {
            bool valid = true;
            while (valid && left>0)
            {
                left--;
                valsInSeg.insert(trajectoryFunction->getFunctionAt(tj, left));
                if (valsInSeg.empty())
                {
                    valid = true;
                }
                else
                {
                    valid = ((*valsInSeg.rbegin()-(*valsInSeg.begin()))<= range);
                }
            }
            if (!valid)
            {
                it = valsInSeg.find(trajectoryFunction->getFunctionAt(tj, left));
                assert(it!=valsInSeg.end());
                valsInSeg.erase(it);
                left++;
                result[right]=left;
                if (!includeLeft) result[right]--;
            }
            else if (left==0 && valid)
            {
                result[right]=0;
            }

            it = valsInSeg.find(trajectoryFunction->getFunctionAt(tj, right));
            if (it!=valsInSeg.end())
            {
                valsInSeg.erase(it);
            }
        }


        if (!includeRight)
        {
            for (unsigned int i=result.size()-1; i>0; i--)
            {
                result[i] = result[i-1];
            }
            result[0]=0;
        }


	return result;
}

vector<int> RangeCriterionOutliers::LeftmostStart(const Trajectory * tj)
{
        vector<int> result;
        int s = tj->getSize();
        result.resize(s);

        multiset<double> valsInSeg;
        multiset<double>::iterator it;

        int left = s-1;
        int right = s-1;
        valsInSeg.insert(trajectoryFunction->getFunctionAt(tj, right));

        for (;right>=0; right--)
        {
            bool valid = true;
            while (valid && left>0)
            {
                left--;
                valsInSeg.insert(trajectoryFunction->getFunctionAt(tj, left));
                if (valsInSeg.size()<=out)
                {
                    valid = true;
                }
                else
                {
                    valid = false;
                    multiset<double>::iterator itt = valsInSeg.begin();
                    multiset<double>::reverse_iterator ritt = valsInSeg.rbegin();
                    for (unsigned int i=0; i<out; i++)
                    {
                        ++itt;
                    }
                    for (unsigned int i=0; i<out; i++)
                    {
                        //cout << ((*(ritt))-(*(itt))) << endl;
                        valid = valid || (((*(ritt))-(*(itt)))<= range);
                        if (i<out-1)
                        {
                            --itt;
                            ++ritt;
                        }
                    }
                }
            }
            if (!valid)
            {
                it = valsInSeg.find(trajectoryFunction->getFunctionAt(tj, left));
                assert(it!=valsInSeg.end());
                valsInSeg.erase(it);
                left++;
                result[right]=left;
                if (!includeLeft) result[right]--;
            }
            else if (left==0 && valid)
            {
                result[right]=0;
            }

            it = valsInSeg.find(trajectoryFunction->getFunctionAt(tj, right));
            if (it!=valsInSeg.end())
            {
                valsInSeg.erase(it);
            }
        }


        if (!includeRight)
        {
            for (unsigned int i=result.size()-1; i>0; i--)
            {
                result[i] = result[i-1];
            }
            result[0]=0;
        }


        return result;
}

bool isNotNan(double v)
{
    return (v==v);
}

vector<int> WrappedRangeCriterion::LeftmostStart(const Trajectory * tj)
{
        vector<int> result;
        int s = tj->getSize();
        result.resize(s);

        DynamicWrapRange dw(wraparound);


        int left = s-1;
        int right = s-1;

        dw.Insert(trajectoryFunction->getFunctionAt(tj, right));

        for (;right>=0; right--)
        {
            bool valid = true;
            while (valid && left>0)
            {

                left--;
                assert(left<=right);
                double tobeins = trajectoryFunction->getFunctionAt(tj, left);
                if (isNotNan(tobeins))
                {
                    //dw.ShowSet();
                    dw.Insert(tobeins);
                }
                double diff = dw.GetRange();
                valid = (diff<= range);
            }
            if (!valid)
            {
                if (isNotNan(trajectoryFunction->getFunctionAt(tj, left)))
                    dw.Delete(trajectoryFunction->getFunctionAt(tj, left));
                left++;
                result[right]=left;
                if (!includeLeft) result[right]--;
            }
            else if (left==0 && valid)
            {
                result[right]=0;
            }
            if (isNotNan(trajectoryFunction->getFunctionAt(tj, right)))
                dw.Delete(trajectoryFunction->getFunctionAt(tj, right));
        }

        if (!includeRight)
        {
            for (unsigned int i=result.size()-1; i>0; i--)
            {
                result[i] = result[i-1];
            }
            result[0]=0;
        }

        return result;
}

vector<int> WrappedRangeCriterionOutliers::LeftmostStart(const Trajectory * tj)
{
        vector<int> result;
        int s = tj->getSize();
        result.resize(s);

        DynamicWrapRangeOutliers dw(wraparound, outl);


        int left = s-1;
        int right = s-1;

        dw.Insert(trajectoryFunction->getFunctionAt(tj, right));

        for (;right>=0; right--)
        {
            bool valid = true;
            while (valid && left>0)
            {

                left--;
                assert(left<=right);
                double tobeins = trajectoryFunction->getFunctionAt(tj, left);
                if (isNotNan(tobeins))
                {
                    //dw.ShowSet();
                    dw.Insert(tobeins);
                }
                double diff = dw.GetRange();
                valid = (diff<= range);
            }
            if (!valid)
            {
                if (isNotNan(trajectoryFunction->getFunctionAt(tj, left)))
                    dw.Delete(trajectoryFunction->getFunctionAt(tj, left));
                left++;
                result[right]=left;
                if (!includeLeft) result[right]--;
            }
            else if (left==0 && valid)
            {
                result[right]=0;
            }
            if (isNotNan(trajectoryFunction->getFunctionAt(tj, right)))
                dw.Delete(trajectoryFunction->getFunctionAt(tj, right));
        }

        if (!includeRight)
        {
            for (unsigned int i=result.size()-1; i>0; i--)
            {
                result[i] = result[i-1];
            }
            result[0]=0;
        }

        return result;
}

vector<int> Disk_Criterion::LeftmostStart(const Trajectory * tj)
{
    vector<int> result;
    int s = tj->getSize();
    result.resize(s);

    ApproximateDynamicEnclDisk d(5);

    int left = s-1;
    int right = s-1;

    /*
    vector<bool> present;
    present.resize(s);
    for (int i=0; i<s; i++)
    {
        present[i] = false;
    }
    */

    d.Insert(tj->getLocation(right));
    //present[right]=true;



    for (;right>=0; right--)
    {
        bool valid = true;
        while (valid && left>0)
        {
            left--;
            d.Insert(tj->getLocation(left));
            //present[left]=true;
            if (d.Size()<2)
            {
                valid = true;
            }
            else
            {
                Circle sed = d.getSmallestEnclDisk();
                valid = sed.second<=radius;
            }
        }
        if (!valid)
        {
            //assert(present[left]);
            //present[left]=false;
            d.Delete(tj->getLocation(left));
            left++;
            result[right]=left;
            //assert(present[right]);
            //present[right]=false;
            d.Delete(tj->getLocation(right));
        }
        else if (left==0 && valid)
        {
            result[right]=0;
        }
    }
    return result;
}
