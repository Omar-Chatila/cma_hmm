#ifndef browcrit2_h
#define browcrit2_h

#include <vector>
#include <algorithm>
#include <utility>
#include <limits>
#include <iomanip>
#include <time.h>  //for debugging

#include "trajectory.h"
#include "segmentation.h"
#include "outw_monotone_crit.h"
#include "inw_monotone_crit.h"
#include "maxtree.h"

typedef double VarType;

using namespace std;

struct SegData
{
    int start; //start index of last segment
    int varIndex;
    double LLH; //log likelyhood of best segmentation
};

struct SegDataExt
{
    int start; //start index of last segment
    int varIndex;
    double LLH; //log likelyhood of best segmentation
    int prevTable;
};

SegData getEmptySegData();
SegData getNotPossibleSegData();

SegDataExt getEmptySegDataExt();
SegDataExt getNotPossibleSegDataExt();

vector<double> computeVars(double minVar, double maxVar, int steps);

class BrownianBridgeCriterion
{
private:
    static dBBMMSegmentation * readSegFromTable(const vector<double> &vars, const Trajectory * trajectory, const vector<SegData> &best);
public:
    static dBBMMSegmentation * getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor);
    static dBBMMSegmentation * getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor, Outw_Monotone_Criterion * crit);
    static dBBMMSegmentation * getSegmentation(const vector<double> &vars, const Trajectory * trajectory, double penaltyFactor, Outw_Monotone_Criterion * outcrit, Inw_Monotone_Criterion * incrit);
};

//BIC: penalty = log(bbt->getSize)
//AIC: penalty = 2

class IncrementalBrownianBridgeCriterion
{
private:
    Trajectory * trajectory;
    int kmax;
    vector<double> vars;
    vector<vector<double> > cumulSum;
    vector<vector<SegData> > bestSegmentation;
    Outw_Monotone_Criterion * outwCrit;
    Inw_Monotone_Criterion * inwCrit;
    vector<int> rightmostSigmaStart;
    vector<int> leftmostSigmaStart;

    void computeExtraRow();
    void computeExtraRowNoCrit();
    void computeExtraRowOnlyOutwCrit();
    void computeExtraRowCrit();
    void reset();
    void computeRightMostArr();
    void computeLeftMostArr();
    void computeCumulSum();
public:
    IncrementalBrownianBridgeCriterion(Trajectory * bbt) : trajectory(bbt), outwCrit(NULL), inwCrit(NULL) { reset(); };
    void setVars(vector<double> _vars);
    void setOutwCrit(Outw_Monotone_Criterion * oc);
    void setInwCrit(Inw_Monotone_Criterion * ic);
    void setTrajectory(Trajectory * bbt) { trajectory = bbt; reset(); if (!vars.empty()) setVars(vars); if (outwCrit!=NULL) setOutwCrit(outwCrit); };
    int getKmax() const { return kmax; };
    double getPenaltyEqualIJ(int i, int j);
    double getbestLLH(int k);
    void setKmax(int k); //note: k<kmax are ignored invariant: POST: kmax == bestSegmentation.size()
    dBBMMSegmentation * getSegmentation(int k);
};

CriterionSegmentation * getSegmentation(const Trajectory * trajectory, StartStop &ss); //assigned vars are all 1
CriterionSegmentation * getSegmentation(const Trajectory * trajectory, vector<pair<StartStop, bool> > &ssv); //assigned vars correspond to clause of the disjunction, bool indicates whether long or short is prefered

#endif
