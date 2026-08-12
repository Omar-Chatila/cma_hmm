#include "patternfinder.h"
#include "inw_monotone_crit.h"
#include "trajectoryfunction.h"

void ClusterPatternFinder::computeForbidden()
{
    double maxh = headingf*M_PI;
    unsigned int clustersize = 1;//20;//1//6
    unsigned int minoutl = 1;//3;//1//4
    forbidden.clear();
    forbidden.resize(trajectory->getSize(), false);
    RelHeading h;
    for (unsigned int i=1; i<trajectory->getSize()-1-clustersize; i++)
    {
        vector<int> tforb;
        for (unsigned int j=0; j<clustersize; j++)
        {
            double ta = h.getFunctionAt(trajectory, i+j)-M_PI;
            if (ta==ta)
            {
            if (fabs(ta)<maxh)
            {
                tforb.push_back(i+j);
            }
            }
        }
        if (tforb.size()>=minoutl)
        {
            for (unsigned int j=0; j<tforb.size(); j++)
            {
                if (forbidden[tforb[j]]==false)
                {
                    forbidden[tforb[j]] = true;
                }
            }
        }
    }
}
