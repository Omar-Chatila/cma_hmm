#include "window_algo.h"

OneVarResult WindowingAlgo::getBest1VarFit(int start, int end, vector<double> &sigmas)
{
    OneVarResult res;
    res.loglikelyhood = -numeric_limits<double>::infinity();
    res.var = -1;
    for (unsigned int i=0; i<sigmas.size(); i++)
    {
        double curLLH = 0;
        for (int j=start+1; j<end; j+=2)
        {
            curLLH += trajectory->getLogLikelyhood(j,sigmas[i]);
        }
        if (curLLH>res.loglikelyhood)
        {
            res.loglikelyhood = curLLH;
            res.var = sigmas[i];
        }
    }
    return res;
}

TwoVarResult WindowingAlgo::getBest2VarFit(int start, int end, vector<double> &sigmas)
{
    TwoVarResult res;
    res.loglikelyhood = -numeric_limits<double>::infinity();
    res.var1 = -1;
    res.var2 = -1;
    res.split = -1;
    for (int i=start+marginSize-1; i<=end-marginSize+1; i+=2)
    {
        OneVarResult firstHalf = getBest1VarFit(start, i, sigmas);
        OneVarResult secondHalf = getBest1VarFit(i, end, sigmas);
        double curLLH = firstHalf.loglikelyhood + secondHalf.loglikelyhood;
        if (curLLH>res.loglikelyhood)
        {
            res.loglikelyhood = curLLH;
            res.var1 = firstHalf.var;
            res.var2 = secondHalf.var;
            res.split = i;
        }
    }
    return res;
}

dBBMMSegmentation * WindowingAlgo::getSegmentation()
{
    vector<double> sigmas;
    double var = minVar;
    for (int i=0; i<steps; i++)
    {
        sigmas.push_back(var);
        var += stepSize;
    }
    return getSegmentation(sigmas);
}

dBBMMSegmentation * WindowingAlgo::getSegmentation(vector<double> &sigmas)
{
    dBBMMSegmentation * seg = new dBBMMSegmentation(trajectory);
    vector<double> sumVars(trajectory->getSize()-1, 0); //sumVars[i] stores sumvar of motion between i and i+1
    vector<double> sumCount(trajectory->getSize()-1, 0); //sumVars[i] stores var of motion between i and i+1
    for (int i=0; i<trajectory->getSize()-windowSize; i++)
    {
        int j=i+windowSize;
        OneVarResult one = getBest1VarFit(i, j, sigmas);
        TwoVarResult two = getBest2VarFit(i, j, sigmas);
        if (one.loglikelyhood > two.loglikelyhood+penaltyFactor)
        {
            //fitting with one var is better
            for (int k=i; k<j; k++)
            {
                sumVars[k] += one.var;
                sumCount[k] += 1;
            }
        }
        else
        {
            //fitting with two vars is better
            for (int k=i; k<two.split; k++)
            {
                sumVars[k] += two.var1;
                sumCount[k] += 1;
            }
            for (int k=two.split; k<j; k++)
            {
                sumVars[k] += two.var2;
                sumCount[k] += 1;
            }
        }
    }
    for (int i=0; i<trajectory->getSize()-1; i++)
    {
        assert(sumCount[i]>0);
        seg->appendSegment(i, sumVars[i]/sumCount[i]);
    }
    return seg;
}

