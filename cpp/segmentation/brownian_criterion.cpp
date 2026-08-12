#include "brownian_criterion.h"

#define FAKE_VAR 1

SegData getNotPossibleSegData()
{
    SegData result;
    result.start = -1;
    result.varIndex = -1;
    result.LLH = -numeric_limits<double>::infinity();
    return result;
};

SegData getEmptySegData()
{
    SegData result;
    result.start = -1;
    result.varIndex = -1;
    result.LLH = 0;
    return result;
};


SegDataExt getNotPossibleSegDataExt()
{
    SegDataExt result;
    result.start = -1;
    result.varIndex = -1;
    result.LLH = -numeric_limits<double>::infinity();
    result.prevTable = -1;
    return result;
};

SegDataExt getEmptySegDataExt()
{
    SegDataExt result;
    result.start = -1;
    result.varIndex = -1;
    result.LLH = 0;
    result.prevTable = -1;
    return result;
};

vector<VarType> computeVars(double minVar, double maxVar, int steps)
{
    vector<VarType> vars;
    VarType var = minVar;
    VarType stepSize = (maxVar-minVar)/(steps-1);

    for (int i=0; i<steps; i++)
    {
        vars.push_back(var);
        var += stepSize;
    }
    return vars;
};

dBBMMSegmentation * BrownianBridgeCriterion::readSegFromTable(const vector<double> &vars, const Trajectory * trajectory, const vector<SegData> &best)
{
    dBBMMSegmentation * result = new dBBMMSegmentation(trajectory);

    int nextStart = best.size()-1;
    int currentVarIndex = best[nextStart].varIndex;
    if (currentVarIndex==-1)
    {
        cerr << "No valid segmentation exists." << endl;
        result->prependSegment(0, getErrorVarValue());
        return result;
    }
    while (nextStart!=0)
    {
        nextStart = best[nextStart].start;
        result->prependSegment(Trajectory::BridgeIndex2LeftTrajIndex(nextStart), vars[currentVarIndex]);
        currentVarIndex = best[nextStart].varIndex;
    }
    return result;
}


dBBMMSegmentation * BrownianBridgeCriterion::getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor)
{
    int s = trajectory->getNrofBridges();
    assert(s>1);

    //init tables
    vector<SegData> best; //stores best seg info
    vector<vector<pair<double, int> > > LLH;

    best.resize(s);
    LLH.resize(s);
    for (int i=0; i<s; i++)
    {
        LLH[i].resize(vars.size());
    }

    //fill tables
    for (int i=1; i<s; i++)
    {
        best[i] = getNotPossibleSegData();
        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLH[i][j].first = -numeric_limits<double>::infinity();
            LLH[i][j].second = -1;
            double lastllh = trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
            if (i>=2) //stretching possible
            {
                LLH[i][j].first = LLH[i-1][j].first + lastllh; //in case of stretching segment
                LLH[i][j].second = LLH[i-1][j].second;
            }
            double nextOption = lastllh - 0.5*penaltyFactor;
            if (i-1==0)
            {
                //nextOption += 0;
            }
            else
            {
                nextOption += LLH[i-1][best[i-1].varIndex].first;
            }
            if (LLH[i][j].first<nextOption)
            {
                    LLH[i][j].first = nextOption;
                    LLH[i][j].second = i-1;
            }
            if ( LLH[i][j].first > best[i].LLH )
            {
                best[i].LLH = LLH[i][j].first;
                best[i].start = LLH[i][j].second;
                best[i].varIndex = j;
            }
        }
    }

    return readSegFromTable(vars, trajectory, best);
}

dBBMMSegmentation * BrownianBridgeCriterion::getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor, Outw_Monotone_Criterion * crit)
{
    int s = trajectory->getNrofBridges();
    assert(s>1);

    vector<SegData> best; //stores best seg info
    vector<vector<pair<double, int> > > LLH;

    //init table sizes
    best.resize(s);
    LLH.resize(s);
    for (int i=0; i<s; i++)
    {
        LLH[i].resize(vars.size());
    }

    //precompute aux tables

    vector<int> rightmostStart = crit->RightmostStart(trajectory);
    vector<int> rightmostBridgeStart;

    for (int i=0; i<s; i++)
    {
        rightmostBridgeStart.push_back(Trajectory::TrajIndex2LeftBridgeIndex(rightmostStart[Trajectory::BridgeIndex2LeftTrajIndex(i)]));
    }

    //cumulSum[i][j] stores for var (with index i) the sum of llhs of bridges 0..j
    vector<vector<double> > cumulSum;
    cumulSum.resize(vars.size());
    for (unsigned int i=0; i<vars.size(); i++)
    {
        cumulSum[i].resize(s);
    }

    for (unsigned int j=0; j<vars.size(); j++)
    {
            cumulSum[j][0] = 0;
            for (int i=1; i<s; i++)
            {
                    cumulSum[j][i] = cumulSum[j][i-1]+trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
            }
    }

    //first round
    for (unsigned int j=0; j<vars.size(); j++)
    {
        LLH[0][j] = make_pair(-numeric_limits<double>::infinity(), -1);
    }
    best[0] = getNotPossibleSegData();

    //other rounds
    for (int i=1; i<s; i++)
    {
        best[i] = getNotPossibleSegData();
        //note: -1 convention in return of RightmostStart is really needed here!
        int leftValid = rightmostBridgeStart[i-1];
        int rightValid = rightmostBridgeStart[i];
        assert(leftValid>=-1); //check -1 convention
        assert(rightValid>=-1); //check -1 convention
        assert(leftValid<=rightValid);
        assert(rightValid<s);

        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLH[i][j].first = -numeric_limits<double>::infinity();
            LLH[i][j].second = -1;
            if (rightValid<0) //no segmentation possible
            {

            }
            else{
                    if (leftValid>=0) //stretching possible
                    {
                        double lastllh = trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
                        LLH[i][j].first = LLH[i-1][j].first + lastllh; //in case of stretching segment
                        LLH[i][j].second = LLH[i-1][j].second;
                    }
                    for (int k=leftValid+1; k<=rightValid; k++)
                    {
                            double LLHbetween = cumulSum[j][i] - cumulSum[j][k];
                            double nextOption = LLHbetween - 0.5*penaltyFactor;
                            if (k==0)
                            {
                                //nextOption += 0;
                            }
                            else if (rightmostBridgeStart[k]<0) //not possible
                            {
                                nextOption += -numeric_limits<double>::infinity();
                            }
                            else
                            {
                                nextOption += LLH[k][best[k].varIndex].first;
                            }
                            if (LLH[i][j].first<nextOption)
                            {
                                    LLH[i][j].first = nextOption;
                                    LLH[i][j].second = k;
                            }
                    }
            }
            if ( LLH[i][j].first > best[i].LLH)
            {
                best[i].LLH = LLH[i][j].first;
                best[i].start = LLH[i][j].second;
                best[i].varIndex = j;
            }
        }
    }
    return readSegFromTable(vars, trajectory, best);
}


dBBMMSegmentation * BrownianBridgeCriterion::getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor, Outw_Monotone_Criterion * outcrit, Inw_Monotone_Criterion * incrit)
{
    int s = trajectory->getNrofBridges();
    assert(s>1);

    //init tables
    vector<SegData> best; //stores best seg info
    vector<MaxTree*> LLHTree;
    vector<vector<pair<double, int> > > LLH;

    LLHTree.resize(vars.size());
    for (unsigned int j=0; j<vars.size(); j++)
        LLHTree[j] = new MaxTree();

    best.resize(s);
    LLH.resize(s);
    for (int i=0; i<s; i++)
    {
        LLH[i].resize(vars.size());
    }

    //precompute aux tables

    vector<int> rightmostStart = outcrit->RightmostStart(trajectory);
    vector<int> rightmostSigmaStart;

    for (int i=0; i<s; i++)
    {
        rightmostSigmaStart.push_back(Trajectory::TrajIndex2LeftBridgeIndex(rightmostStart[Trajectory::BridgeIndex2LeftTrajIndex(i)]));
    }

    vector<int> leftmostStart = incrit->LeftmostStart(trajectory);
    vector<int> leftmostSigmaStart;

    for (int i=0; i<s; i++)
    {
        leftmostSigmaStart.push_back(Trajectory::TrajIndex2RightBridgeIndex(leftmostStart[Trajectory::BridgeIndex2LeftTrajIndex(i)]));
    }

    //cumulSum[i][j] stores for var (with index i) the sum of llhs of bridges j,..,s-1
    vector<vector<double> > cumulSum;
    cumulSum.resize(vars.size());
    for (unsigned int i=0; i<vars.size(); i++)
    {
        cumulSum[i].resize(s);
    }

    for (unsigned int j=0; j<vars.size(); j++)
    {
            cumulSum[j][0] = 0;
            for (int i=1; i<s; i++)
            {
                cumulSum[j][i] = cumulSum[j][i-1]+trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
            }
    }

    //first round
    for (unsigned int j=0; j<vars.size(); j++)
    {
        LLH[0][j] = make_pair(-numeric_limits<double>::infinity(), -1);
    }
    best[0] = getEmptySegData();

    //other rounds

    for (int i=1; i<s; i++)
    {
        best[i] = getNotPossibleSegData();
        //TODO switch depending on whether last should be included as well
        int leftValid = leftmostSigmaStart[i];
        int rightValid = rightmostSigmaStart[i];

        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLHTree[j]->Insert(make_pair(i-1, cumulSum[j][s-1] - cumulSum[j][i-1] + best[i-1].LLH - 0.5*penaltyFactor));


            if (leftValid<rightValid)
            {
                pair<int, double> maxbetween = LLHTree[j]->MaxBetweenMin(leftValid, rightValid);
                LLH[i][j] = make_pair(maxbetween.second -(cumulSum[j][s-1]-cumulSum[j][i]), maxbetween.first);
            }
            else if (leftValid==rightValid)
            {
                LLH[i][j] = make_pair(best[leftValid].LLH+cumulSum[j][i]-cumulSum[j][leftValid]- 0.5*penaltyFactor, leftValid);
            }
            else
            {
                LLH[i][j] = make_pair(-numeric_limits<double>::infinity(), -1);
            }
            if ( LLH[i][j].first > best[i].LLH )
            {
                best[i].LLH = LLH[i][j].first;
                best[i].start = LLH[i][j].second;
                best[i].varIndex = j;
            }
        }
    }
    return readSegFromTable(vars, trajectory, best);
}


void IncrementalBrownianBridgeCriterion::reset()
{
    kmax = 0;
    bestSegmentation.clear();
    SegData startdata = getNotPossibleSegData();
    vector<SegData> newBest(trajectory->getNrofBridges(), startdata);
    if (trajectory->getNrofBridges()>0)
        newBest[0] = getEmptySegData();
    bestSegmentation.push_back(newBest);
}


void IncrementalBrownianBridgeCriterion::computeExtraRow()
{
    computeRightMostArr();
    computeLeftMostArr();
    if (outwCrit==NULL)
    {
        computeExtraRowNoCrit();
    }
    else if (outwCrit!=NULL && inwCrit==NULL)
    {
        computeExtraRowOnlyOutwCrit();
    }
    else if (outwCrit!=NULL && inwCrit!=NULL)
    {
        computeExtraRowCrit();
    }
}


void IncrementalBrownianBridgeCriterion::computeExtraRowNoCrit()
{
    int s = trajectory->getNrofBridges();
    vector<vector<pair<double, int> > > LLH;
    LLH.resize(s);
    for (int i=0; i<s; i++)
        LLH[i].resize(vars.size());

    vector<SegData> newBest;
    newBest.resize(s);

    for (int i=1; i<s; i++)
    {
        newBest[i] = getNotPossibleSegData();
        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLH[i][j].first = -numeric_limits<double>::infinity();
            LLH[i][j].second = -1;
            double lastllh = trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
            if (i>=2) //stretching possible
            {
                LLH[i][j].first = LLH[i-1][j].first + lastllh; //in case of stretching segment
                LLH[i][j].second = LLH[i-1][j].second;
            }
            double nextOption = lastllh;
            if (i-1==0)
            {
                //nextOption += 0;
            }
            else
            {
                nextOption += bestSegmentation.back()[i-1].LLH; //LLH[i-1][bestVarLLH[i-1]].first;
            }
            if (LLH[i][j].first<nextOption)
            {
                    LLH[i][j].first = nextOption;
                    LLH[i][j].second = i-1;
            }
            if ( LLH[i][j].first > newBest[i].LLH )
            {
                newBest[i].start = LLH[i][j].second;
                newBest[i].varIndex = j;
                newBest[i].LLH = LLH[i][j].first;
            }
        }
    }

    bestSegmentation.push_back(newBest);
    kmax++;
}


void IncrementalBrownianBridgeCriterion::setVars(vector<double> _vars)
{
    vars = _vars;
    cumulSum.clear();
    int s = trajectory->getNrofBridges();

    if (s>0)
    {
        //cumulSum[i][j] stores for var (with index i) the sum of llhs of bridges 0..j
        cumulSum.resize(vars.size());
        for (unsigned int i=0; i<vars.size(); i++)
        {
            cumulSum[i].resize(s);
        }

        for (unsigned int j=0; j<vars.size(); j++)
        {
                cumulSum[j][0] = 0;
                for (int i=1; i<s; i++)
                {
                        cumulSum[j][i] = cumulSum[j][i-1]+trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
                }
        }
    }
    reset();
};


void IncrementalBrownianBridgeCriterion::setOutwCrit(Outw_Monotone_Criterion * oc)
{
    outwCrit = oc;
    reset();
};


void IncrementalBrownianBridgeCriterion::setInwCrit(Inw_Monotone_Criterion * ic)
{
    if (outwCrit==NULL)
    {
        outwCrit = new Min_Hops_Criterion(1);
    }
    inwCrit = ic;
    reset();
};


void IncrementalBrownianBridgeCriterion::computeExtraRowOnlyOutwCrit()
{
    int s = trajectory->getNrofBridges();
    vector<vector<pair<double, int> > > LLH;
    LLH.resize(s);
    for (int i=0; i<s; i++)
        LLH[i].resize(vars.size());

    vector<SegData> newBest;
    newBest.resize(s);

    for (int i=1; i<s; i++)
    {
        newBest[i] = getNotPossibleSegData();
        //note: -1 convention in return of RightmostStart is really needed here!
        int leftValid = rightmostSigmaStart[i-1];
        int rightValid = rightmostSigmaStart[i];
        assert(leftValid<=rightValid);

        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLH[i][j].first = -numeric_limits<double>::infinity();
            LLH[i][j].second = -1;
            if (rightValid<0) //no segmentation possible
            {

            }
            else{
                    if (leftValid>=0) //stretching possible
                    {
                        double lastllh = trajectory->getLogLikelyhoodBridge(i-1, vars[j]);
                        LLH[i][j].first = LLH[i-1][j].first + lastllh; //in case of stretching segment
                        LLH[i][j].second = LLH[i-1][j].second;
                    }
                    for (int k=leftValid+1; k<=rightValid; k++)
                    {
                            double LLHbetween = cumulSum[j][i] - cumulSum[j][k];
                            double nextOption = LLHbetween;
                            if (k==0)
                            {
                                //nextOption += 0;
                            }
                            else if (rightmostSigmaStart[k]<0) //not possible
                            {
                                nextOption += -numeric_limits<double>::infinity();
                            }
                            else
                            {
                                nextOption += bestSegmentation.back()[k].LLH;
                            }
                            if (LLH[i][j].first<nextOption)
                            {
                                    LLH[i][j].first = nextOption;
                                    LLH[i][j].second = k;
                            }
                    }
            }
            if ( LLH[i][j].first > newBest[i].LLH )
            {
                newBest[i].start = LLH[i][j].second;
                newBest[i].varIndex = j;
                newBest[i].LLH = LLH[i][j].first;
            }
        }
    }
    bestSegmentation.push_back(newBest);
    kmax++;
}


void IncrementalBrownianBridgeCriterion::computeExtraRowCrit()
{
    int s = trajectory->getNrofBridges();
    assert(s>1);

    vector<SegData> newBest;
    newBest.resize(s);

    vector<MaxTree*> LLHTree;
    LLHTree.resize(vars.size());
    for (unsigned int j=0; j<vars.size(); j++)
        LLHTree[j] = new MaxTree();

    vector<vector<pair<double, int> > > LLH;
    LLH.resize(s);
    for (int i=0; i<s; i++)
    {
        LLH[i].resize(vars.size());
    }

    //other rounds

    for (int i=1; i<s; i++)
    {
        newBest[i] = getNotPossibleSegData();
        //note: -1 convention in return of RightmostStart is really needed here!
        int leftValid = leftmostSigmaStart[i];
        int rightValid = rightmostSigmaStart[i];
        assert(leftValid>=-1); //check -1 convention
        assert(rightValid>=-1); //check -1 convention
        assert(rightValid<s);
        assert(leftValid<s);

        for (unsigned int j=0; j<vars.size(); j++)
        {
            LLHTree[j]->Insert(make_pair(i-1, cumulSum[j][s-1] - cumulSum[j][i-1] + bestSegmentation.back()[i-1].LLH));


            if (leftValid<rightValid)
            {
                pair<int, double> maxbetween = LLHTree[j]->MaxBetweenMin(leftValid, rightValid);
                LLH[i][j] = make_pair(maxbetween.second -(cumulSum[j][s-1]-cumulSum[j][i]), maxbetween.first);
            }
            else if (leftValid==rightValid)
            {
                LLH[i][j] = make_pair(bestSegmentation.back()[leftValid].LLH+cumulSum[j][i]-cumulSum[j][leftValid], leftValid);
            }
            else
            {
                LLH[i][j] = make_pair(-numeric_limits<double>::infinity(), -1);
            }
            if ( LLH[i][j].first > newBest[i].LLH )
            {
                newBest[i].start = LLH[i][j].second;
                newBest[i].varIndex = j;
                newBest[i].LLH = LLH[i][j].first;
            }
        }
    }

    bestSegmentation.push_back(newBest);
    kmax++;
}


void IncrementalBrownianBridgeCriterion::computeRightMostArr()
{
    rightmostSigmaStart.clear();
    if (outwCrit!=NULL)
    {
        vector<int> rightmostStart = outwCrit->RightmostStart(trajectory);

        int s = trajectory->getNrofBridges();
        for (int i=0; i<s; i++)
        {
            rightmostSigmaStart.push_back(Trajectory::TrajIndex2LeftBridgeIndex(rightmostStart[Trajectory::BridgeIndex2LeftTrajIndex(i)]));
        }
    }
}


void IncrementalBrownianBridgeCriterion::computeLeftMostArr()
{
    leftmostSigmaStart.clear();
    if (inwCrit!=NULL)
    {
        vector<int> leftmostStart = inwCrit->LeftmostStart(trajectory);

        int s = trajectory->getNrofBridges();
        for (int i=0; i<s; i++)
        {
            leftmostSigmaStart.push_back(Trajectory::TrajIndex2RightBridgeIndex(leftmostStart[Trajectory::BridgeIndex2LeftTrajIndex(i)]));
        }
    }

}


double IncrementalBrownianBridgeCriterion::getPenaltyEqualIJ(int i, int j)
{
    if (i>j) swap(i,j);
    return 2.0*(getbestLLH(j)-getbestLLH(i))/(j-i);
}


double IncrementalBrownianBridgeCriterion::getbestLLH(int k)
{
    int s = trajectory->getNrofBridges();
    return bestSegmentation[k][s-1].LLH;
}


void IncrementalBrownianBridgeCriterion::setKmax(int k)
{
    if (k<=kmax)
        return;
    for (int i=kmax+1; i<=k; i++)
        computeExtraRow();
}


dBBMMSegmentation * IncrementalBrownianBridgeCriterion::getSegmentation(int k)
{
    setKmax(k);
    assert(k<=kmax);

    dBBMMSegmentation * result = new dBBMMSegmentation(trajectory);

    int s = trajectory->getNrofBridges();
    int nextStart = s-1;
    while (nextStart != 0 && bestSegmentation[k][nextStart].start != -1)
    {
        double currentVar = vars[bestSegmentation[k][nextStart].varIndex];
        nextStart = bestSegmentation[k][nextStart].start;
        result->prependSegment(Trajectory::BridgeIndex2LeftTrajIndex(nextStart), currentVar);
        k--;
    }
    if (k>0)
    {
        cerr << "No valid segmentation exists." << endl;
        delete result;
        result = new dBBMMSegmentation(trajectory);
        result->appendSegment(0, getErrorVarValue());
    }
    return result;
}

CriterionSegmentation * getSegmentation(const Trajectory * trajectory, StartStop &ss)
{
    int s = trajectory->getSize()-1;
    assert(s>1);

    //init tables
    vector<SegData> best; //stores best seg info
    MaxTree* Tree = new MaxTree();

    best.resize(s);

    //precompute aux tables

    //first round
    best[0] = getEmptySegData();

    //other rounds
    for (int i=1; i<s; i++)
    {
        best[i] = getNotPossibleSegData();
        Tree->Insert(make_pair(i-1, best[i-1].LLH - 0.5));

        for (unsigned int j=0; j<ss.m[i].size(); j++)
        {
            int leftValid = ss.m[i][j].first;
            int rightValid = ss.m[i][j].second;

            if (leftValid<rightValid)
            {
                pair<int, double> maxbetween = Tree->MaxBetweenMin(leftValid, rightValid);
                if (best[i].LLH < maxbetween.second)
                {
                    best[i].LLH = maxbetween.second;
                    best[i].start = maxbetween.first;
                    best[i].varIndex = 0;
                }
            }
            else if (leftValid==rightValid)
            {
                if (best[i].LLH < best[leftValid].LLH-0.5)
                {
                    best[i].LLH = best[leftValid].LLH-0.5;
                    best[i].start = leftValid;
                    best[i].varIndex = 0;
                }
            }
        }
    }
    CriterionSegmentation * result = new CriterionSegmentation(trajectory);

    int nextStart = best.size()-1;
    if (best[nextStart].LLH==-numeric_limits<double>::infinity())
    {
        cerr << "No valid segmentation exists." << endl;
        result->prependSegment(0, getErrorVarValue());
        return result;
    }
    while (nextStart!=0)
    {
        nextStart = best[nextStart].start;
        result->prependSegment(nextStart, FAKE_VAR);
    }
    return result;
}

CriterionSegmentation * getSegmentation(const Trajectory * trajectory, vector<pair<StartStop, bool> > &ssv)
{
    int s = trajectory->getSize()-1;
    assert(s>1);

    //init tables
    vector<SegData> best; //stores best seg info
    MaxTree* Tree = new MaxTree();

    best.resize(s);

    //precompute aux tables

    //first round
    best[0] = getEmptySegData();

    //other rounds
    for (int i=1; i<s; i++)
    {
        best[i] = getNotPossibleSegData();
        Tree->Insert(make_pair(i-1, best[i-1].LLH - 0.5));

        for (unsigned int ii=0; ii<ssv.size(); ii++)
        {
            StartStop ss = ssv[ii].first;
            for (unsigned int jj=0; jj<ss.m[i].size(); jj++)
            {
                unsigned int j;
                if (ssv[ii].second)
                {
                    j=jj;
                }
                else
                {
                    j=ss.m[i].size()-jj-1;
                }
                int leftValid = ss.m[i][j].first;
                int rightValid = ss.m[i][j].second;

                if (leftValid<rightValid)
                {
                    pair<int, double> maxbetween;
                    if (ssv[ii].second)
                    {
                        maxbetween = Tree->MaxBetweenMin(leftValid, rightValid);
                    }
                    else
                    {
                        maxbetween = Tree->MaxBetweenMax(leftValid, rightValid);
                    }
                    if (best[i].LLH < maxbetween.second)
                    {
                        best[i].LLH = maxbetween.second;
                        best[i].start = maxbetween.first;
                        best[i].varIndex = ii;
                    }
                }
                else if (leftValid==rightValid)
                {
                    if (best[i].LLH < best[leftValid].LLH-0.5)
                    {
                        best[i].LLH = best[leftValid].LLH-0.5;
                        best[i].start = leftValid;
                        best[i].varIndex = ii;
                    }
                }
            }
        }
    }
    CriterionSegmentation * result = new CriterionSegmentation(trajectory);

    int nextStart = best.size()-1;
    if (best[nextStart].LLH==-numeric_limits<double>::infinity())
    {
        cerr << "No valid segmentation exists." << endl;
        result->prependSegment(0, getErrorVarValue());
        return result;
    }
    while (nextStart!=0)
    {
        double varthing = best[nextStart].varIndex + 1;
        nextStart = best[nextStart].start;
        result->prependSegment(nextStart, varthing );
    }
    return result;
}
