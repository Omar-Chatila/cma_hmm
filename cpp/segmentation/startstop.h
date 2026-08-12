
#ifndef STARTSTOP_H
#define STARTSTOP_H

#include <iostream>
#include <vector>
#include <utility>
#include <algorithm>
#include <cassert>

using namespace std;

struct StartStop
{
    vector<vector<pair<int,int> > > m; //pair contain start index, end index
};

StartStop Conjunction(StartStop &m1, StartStop &m2);

StartStop Disjunction(StartStop &m1, StartStop &m2);

StartStop Negation(StartStop &m);

void Show(StartStop &ss);

#endif // STARTSTOP_H
