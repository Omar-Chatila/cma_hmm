#include "wrap.h"

#define EPS3 0.0000000001

double getCanonValue(double v, double m)
{
    while (v<0) v += m;
    while (v>m) v -=m;
    return v;
}

void DynamicWrapRange::Insert(double v)
{
        v = getCanonValue(v, m);
        assert(v==v);
        if (vals.count(v)>0)
        {
            return;
        }
        //assert(vals.count(v)==0 && "double values not supported");
	if (vals.empty())
	{
		vals.insert(v);
		intervals.insert(m);
	}
	else
	{
                        multiset<double>::iterator itu = vals.upper_bound(v);
                        multiset<double>::reverse_iterator itl(itu);
                        if (itl==vals.rend())
                        {
                            itl=vals.rbegin();
                        }
                        if (itu==vals.end())
                        {
                            itu=vals.begin();
                        }
                        double ins1 = getCanonValue(v-*itl, m);
                        double ins2 = getCanonValue(*itu-v, m);
                        double intdel = getCanonValue(*itu-*itl, m);
                        if (intdel<EPS3) intdel = m;
                        vals.insert(v);
                        multiset<double>::iterator it(intervals.lower_bound(intdel-EPS3));
                        assert(it!=intervals.end());
                        intervals.erase(it);
                        intervals.insert(ins1);
                        intervals.insert(ins2);
	}
}

void DynamicWrapRange::Delete(double v)
{
        v = getCanonValue(v, m);
        assert(v==v);
        if (vals.count(v)==0)
        {
            return;
        }

	if (vals.size()<=1)
	{
		vals.erase(v);
		intervals.erase(m);
	}
	else
	{

                        multiset<double>::iterator it = vals.find(v);
                        multiset<double>::reverse_iterator itl(it);
                        multiset<double>::iterator itu(it);
                        ++itu;
                        if (itu==vals.end())
                        {
                                itu=vals.begin();
                        }
                        if (itl==vals.rend())
                        {
                                itl=vals.rbegin();
                        }
                        //cout << *itl << "," << *itu << endl;
                        double del1 = getCanonValue(v-*itl, m);
                        double del2 = getCanonValue(*itu-v, m);
                        double ins = del1+del2;
                        vals.erase(it);
                        intervals.insert(ins);
                        multiset<double>::iterator it1(intervals.lower_bound(del1-EPS3));
                        assert(*it1<del1+EPS3);
                        intervals.erase(it1);
                        multiset<double>::iterator it2(intervals.lower_bound(del2-EPS3));
                        assert(*it2<del2+EPS3);
                        intervals.erase(it2);
	}
}

double DynamicWrapRange::GetRange()
{
	if (vals.empty()) return 0;
	return m - *intervals.rbegin();
}

void DynamicWrapRangeOutliers::Insert(double v)
{
        v = getCanonValue(v, m);
        assert(v==v);
        if (vals.count(v)>0)
        {
            return;
        }
        if (vals.size()<=outl)
        {
                vals.insert(v);
        }
        else
        {
                vals.insert(v);
                multiset<double>::iterator itu, itl, itpu;
                itpu = itu = itl = vals.find(v);

                CircTrick ct(&vals);
                ct.Inc(itu);
                ct.Dec(itl);
                //cout << "pointers " << *itl << " " << *itu << endl;

                for (unsigned int i=0; i<outl; i++)
                {
                   ct.Dec(itl);
                   //cout << *itl << "dec" << endl;
                }

                for (unsigned int i=0; i<=outl; i++)
                {
                    //cout << "pointers " << *itl << " " << *itu << endl;
                    double ins = getCanonValue(*itpu-*itl, m);
                    double intdel = getCanonValue(*itu-*itl, m);
                    if (intdel<EPS3) intdel = m;
                    //cout <<  ins << " " << intdel << endl;
                    multiset<double>::iterator it(intervals.lower_bound(intdel-EPS3));
                    assert(it!=intervals.end());
                    intervals.erase(it);
                    intervals.insert(ins);
                    ct.Inc(itu);
                    ct.Inc(itpu);
                    ct.Inc(itl);
                    //ShowSet();
                }
                double insnew = getCanonValue(*itpu-*itl, m);
                intervals.insert(insnew);
                //ShowSet();
        }
}

void DynamicWrapRangeOutliers::Delete(double v)
{
        v = getCanonValue(v, m);
        assert(v==v);
        if (vals.count(v)==0)
        {
            return;
        }
        if (vals.size()<=outl+1)
        {
                vals.erase(v);
        }
        else
        {
            multiset<double>::iterator itu, itl, itpu;
            itpu = itu = itl = vals.find(v);

            CircTrick ct(&vals);
            ct.Inc(itu);
            ct.Dec(itl);
            //cout << "pointers " << *itl << " " << *itu << endl;

            for (unsigned int i=0; i<outl; i++)
            {
               ct.Dec(itl);
               //cout << *itl << "dec" << endl;
            }

            for (unsigned int i=0; i<=outl; i++)
            {
                //cout << "pointers " << *itl << " " << *itu << endl;
                double intdel = getCanonValue(*itpu-*itl, m);
                double intins = getCanonValue(*itu-*itl, m);
                if (intins<EPS3) intins = m;
                //cout <<  ins << " " << intdel << endl;
                multiset<double>::iterator it(intervals.lower_bound(intdel-EPS3));
                assert(it!=intervals.end());
                intervals.erase(it);
                intervals.insert(intins);
                ct.Inc(itu);
                ct.Inc(itpu);
                ct.Inc(itl);
                //ShowSet();
            }
            //cout << "ppppointers " << *itpu << " " << *itl << endl;
            double delold = getCanonValue(*itpu-*itl, m);
            multiset<double>::iterator oldit(intervals.lower_bound(delold-EPS3));
            intervals.erase(oldit);
            multiset<double>::iterator oldval(vals.find(v));
            vals.erase(oldval);
            //ShowSet();
        }
}

double DynamicWrapRangeOutliers::GetRange()
{
        if (vals.size()<=outl) return 0;
        return m - *intervals.rbegin();
}
