#ifndef WRAPRANGE_H
#define WRAPRANGE_H

#include <iostream>
#include <set>
#include <cassert>

using namespace std;

double getCanonValue(double v, double m);

class CircTrick
{
private:
    multiset<double> * ms;
public:
    CircTrick(multiset<double> * multiset) : ms(multiset) { };
    void Inc(multiset<double>::iterator &it)
    {
        ++it;
        if (it==ms->end())
            it = ms->begin();
    }

    void Inc(multiset<double>::reverse_iterator &it)
    {
        if (it==ms->rbegin())
            it=ms->rend();
        --it;
    }

    void Dec(multiset<double>::iterator &it)
    {
        if (it==ms->begin())
            it=ms->end();
        --it;
    }
    void Dec(multiset<double>::reverse_iterator &it)
    {
        ++it;
        if (it==ms->rend())
            it = ms->rbegin();
    }

};

class DynamicWrapRange
{
private:
	double m;
	multiset<double> vals;
	multiset<double> intervals;
public:
	DynamicWrapRange(double w) : m(w) {};
	void Insert(double v);
	void Delete(double v);
	void ShowSet()
	{
		cout << "vals" << endl;
		for (multiset<double>::iterator it = vals.begin(); it!=vals.end(); ++it)
		{
			cout << *it << endl;
		}
		cout << endl;

		cout << "intervals" << endl;
		for (multiset<double>::iterator it = intervals.begin(); it!=intervals.end(); ++it)
		{
			cout << *it << endl;
		}
		cout << endl;
	}
	double GetRange();
};

class DynamicWrapRangeOutliers
{
private:
        double m;
        unsigned int outl;
        multiset<double> vals;
        multiset<double> intervals;
public:
        DynamicWrapRangeOutliers(double w, unsigned int o) : m(w), outl(o) { for (unsigned int i=0; i<=o; i++) intervals.insert(m); };
        void Insert(double v);
        void Delete(double v);
        void ShowSet()
        {
                cout << "vals" << endl;
                for (multiset<double>::iterator it = vals.begin(); it!=vals.end(); ++it)
                {
                        cout << *it << endl;
                }
                cout << endl;

                cout << "intervals" << endl;
                for (multiset<double>::iterator it = intervals.begin(); it!=intervals.end(); ++it)
                {
                        cout << *it << endl;
                }
                cout << endl;
        }
        double GetRange();
};

#endif // WRAPRANGE_H
