#include "solver.h"
#include <cmath>

SegmentationBase * segmentAlgo(Trajectory *tj, AlgoParams *ap)
{
    SegmentationBase * seg;
    if (ap->getAlgorithm()==0) //info algo
    {
        InfoAlgoParams * iap = static_cast<InfoAlgoParams*>(ap);
        if (iap->outwCrit==NULL && iap->inwCrit==NULL)
        {
            seg = BrownianBridgeCriterion::getSegmentation(iap->vars, tj, iap->penalty);
        }
        else
        {
            if(iap->inwCrit==NULL)
            {
                seg = BrownianBridgeCriterion::getSegmentation(iap->vars, tj, iap->penalty, iap->outwCrit);
            }
            else if (iap->outwCrit==NULL)
            {
                Min_Hops_Criterion * stupidCrit = new Min_Hops_Criterion(1);
                seg = BrownianBridgeCriterion::getSegmentation(iap->vars, tj, iap->penalty, stupidCrit, iap->inwCrit);
                delete stupidCrit;
            }
            else
            {
                seg = BrownianBridgeCriterion::getSegmentation(iap->vars, tj, iap->penalty, iap->outwCrit, iap->inwCrit);
            }
        }
    }
    if (ap->getAlgorithm()==1) //dBBMM
    {
        dBBMMAlgoParams * dap = static_cast<dBBMMAlgoParams*>(ap);
        WindowingAlgo wa = WindowingAlgo(tj, dap->minVar, dap->maxVar, dap->stepVar, dap->margSize, dap->windSize);
        seg = wa.getSegmentation();
    }
    if (ap->getAlgorithm()==2) //fixed
    {
        FixedAlgoParams * fap = static_cast<FixedAlgoParams*>(ap);
        seg = fap->ibbc->getSegmentation(fap->nrofSegments);
    }
    if (ap->getAlgorithm()==3) //start stop based segmentation
    {
        StartStopAlgoParams * sap = static_cast<StartStopAlgoParams*>(ap);
        seg = getSegmentation(tj, sap->ss);
    }
    if (ap->getAlgorithm()==4) //start stop based segmentation + classification on disjunction
    {
        ClassStStAlgoParams * sap = static_cast<ClassStStAlgoParams*>(ap);
        seg = getSegmentation(tj, sap->ssv);
    }
    return seg;
};
