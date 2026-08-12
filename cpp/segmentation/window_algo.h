#ifndef window_algo_h
#define window_algo_h

#include <vector>
#include <algorithm>
#include <limits>
#include <iomanip>
#include <time.h>  //for debugging

#include "trajectory.h"
#include "segmentation.h"

using namespace std;

struct OneVarResult
{
    double loglikelyhood;
    double var;
};

struct TwoVarResult
{
    double loglikelyhood;
    double var1;
    double var2;
    int split;
};

class WindowingAlgo
{
private:
    Trajectory * trajectory;
    double minVar;
    double maxVar;
    int steps;
    double stepSize;
    int marginSize;
    int windowSize;
    double penaltyFactor;

    OneVarResult getBest1VarFit(int start, int end, vector<double> &sigmas); //including start, excluding end
    TwoVarResult getBest2VarFit(int start, int end, vector<double> &sigmas); //including start, excluding end

public:
    WindowingAlgo(Trajectory * bbt, double _minVar, double _maxVar, int _steps, int _marg, int _wind, double _pen) : trajectory(bbt), minVar(_minVar), maxVar(_maxVar), steps(_steps), stepSize((maxVar-minVar)/(steps-1)), marginSize(_marg), windowSize(_wind), penaltyFactor(_pen) { assert("window size must be odd" && windowSize%2==1); assert("margin size must be odd" && marginSize%2==1); };
    WindowingAlgo(Trajectory * bbt, double _minVar, double _maxVar, int _steps, int _marg, int _wind) : trajectory(bbt), minVar(_minVar), maxVar(_maxVar), steps(_steps), stepSize((maxVar-minVar)/(steps-1)), marginSize(_marg), windowSize(_wind), penaltyFactor(-log((double)_wind)) { assert("window size must be odd" && windowSize%2==1); assert("margin size must be odd" && marginSize%2==1); };
    dBBMMSegmentation * getSegmentation();
    dBBMMSegmentation * getSegmentation(vector<double> &sigmas);
};

#endif
