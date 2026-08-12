#include "startstop.h"

StartStop Conjunction(StartStop &m1, StartStop &m2)
{
    assert(m1.m.size() == m2.m.size());
    StartStop r;
    unsigned int n = m1.m.size();
    r.m.resize(n);
    for (unsigned int i=0; i<n; i++)
    {
        unsigned int i1, i2; i1 = i2 = 0;
        while (i1 != m1.m[i].size() && i2 != m2.m[i].size())
        {
            int start = max(m1.m[i][i1].first, m2.m[i][i2].first);
            int end = min(m1.m[i][i1].second, m2.m[i][i2].second);
            if (start<=end)
            {
                r.m[i].push_back(make_pair(start, end));
            }
            if (m1.m[i][i1].second < m2.m[i][i2].second)
            {
                i1++;
            }
            else
            {
                i2++;
            }
        }
    }
    return r;
}

StartStop Disjunction(StartStop &m1, StartStop &m2)
{
    assert(m1.m.size() == m2.m.size());
    StartStop r;
    unsigned int n = m1.m.size();
    r.m.resize(n);
    for (unsigned int i=0; i<n; i++)
    {
        unsigned int i1 = 0; unsigned int i2 = 0;
        int coveredTill = -10;
        int coveredFrom = -10;
        while (i1 != m1.m[i].size() || i2 != m2.m[i].size())
        {
            if ((i1 != m1.m[i].size() && i2 != m2.m[i].size() && m1.m[i][i1].first < m2.m[i][i2].first)
                ||
                (i1 != m1.m[i].size() && i2 == m2.m[i].size()))
            {
                if (m1.m[i][i1].first<=coveredTill+1)
                {
                    coveredTill = max(m1.m[i][i1].second,coveredTill);
                    i1++;
                }
                else
                {
                    if (coveredFrom != -10)
                        r.m[i].push_back(make_pair(coveredFrom, coveredTill));
                    coveredFrom = m1.m[i][i1].first;
                    coveredTill = m1.m[i][i1].second;
                    i1++;
                }
            }
            else
            {
                if (m2.m[i][i2].first<=coveredTill+1)
                {
                    coveredTill = max(m2.m[i][i2].second,coveredTill);
                    i2++;
                }
                else
                {
                    if (coveredFrom != -10)
                        r.m[i].push_back(make_pair(coveredFrom, coveredTill));
                    coveredFrom = m2.m[i][i2].first;
                    coveredTill = m2.m[i][i2].second;
                    i2++;
                }
            }
        }
        if (coveredFrom != -10)
            r.m[i].push_back(make_pair(coveredFrom, coveredTill));
    }
    return r;
}

StartStop Negation(StartStop &m)
{
    StartStop r;
    unsigned int n = m.m.size();
    r.m.resize(n);
    for (unsigned int i=0; i<n; i++)
    {
        int start = 0;
        for (unsigned int j=0; j<m.m[i].size(); j++)
        {
            if (m.m[i][j].first>start)
            {
                r.m[i].push_back(make_pair(start, m.m[i][j].first-1));
            }
            start = m.m[i][j].second+1;
        }
        if (start < static_cast<int>(i))
        {
            r.m[i].push_back(make_pair(start, i-1));
        }
    }
    return r;
}

void Show(StartStop &ss)
{
    for (unsigned int i=0; i<ss.m.size(); i++)
    {
    cout << "row " << i << endl;
        for (unsigned int j=0; j< ss.m[i].size(); j++)
        {
            cout << ss.m[i][j].first << "-" << ss.m[i][j].second << endl;
        }
    }
    cout << endl;
}
