#ifndef SOLVER_H
#define SOLVER_H

#include "brownian_criterion.h"
#include "outw_monotone_crit.h"
#include "inw_monotone_crit.h"
#include "window_algo.h"
#include "trajectory.h"
#include "segmentation.h"

class AlgoParams
{
protected:
    int algorithm;
public:
    int getAlgorithm() { return algorithm; };
};

class InfoAlgoParams : public AlgoParams
{
public:
    vector<double> vars;
    double penalty;
    Outw_Monotone_Criterion * outwCrit;
    Inw_Monotone_Criterion * inwCrit;
    InfoAlgoParams(vector<double> v, double p, Outw_Monotone_Criterion * oc, Inw_Monotone_Criterion *ic) :
            vars(v), penalty(p), outwCrit(oc), inwCrit(ic) { algorithm = 0; };
};

class dBBMMAlgoParams : public AlgoParams
{
public:
    double minVar;
    double maxVar;
    int stepVar;
    int margSize;
    int windSize;
    dBBMMAlgoParams(double mi, double ma, int st, int _margSize, int _windSize) :
            minVar(mi), maxVar(ma), stepVar(st), margSize(_margSize), windSize(_windSize) { algorithm = 1; };
};


class FixedAlgoParams : public AlgoParams
{
public:
    int nrofSegments;
    IncrementalBrownianBridgeCriterion * ibbc;
    FixedAlgoParams(int ns, IncrementalBrownianBridgeCriterion * i) :
            nrofSegments(ns), ibbc(i) { algorithm = 2; };
};

class StartStopAlgoParams : public AlgoParams
{
public:
    StartStop ss;
    StartStopAlgoParams(StartStop sss) : ss(sss) { algorithm = 3; };
};

class ClassStStAlgoParams : public AlgoParams
{
public:
    vector<pair<StartStop, bool> > ssv;
    ClassStStAlgoParams(vector<pair<StartStop, bool> > &ssvv) : ssv(ssvv) { algorithm = 4; };
};

SegmentationBase * segmentAlgo(Trajectory * tj, AlgoParams * ap);

#endif // SOLVER_H
