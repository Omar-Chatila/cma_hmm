#ifndef PARSECRIT_H
#define PARSECRIT_H

#include <string>
#include <cmath>
#include <stdlib.h>
#include <iostream>
#include "inw_monotone_crit.h"
#include "outw_monotone_crit.h"
#include "criterion.h"

using namespace std;

bool isWhiteSpace(const char c);
bool isDigit(const char c);
double degreeToRadians( double d );

void parseSeparator(unsigned int &i, const string &c);
void parseWhiteSpace(unsigned int &i, const string &c);
double parseDouble(unsigned int &i, const string &c);
unsigned int parseUInt(unsigned int &i, const string &c);
Criterion* parseCrit(unsigned int &i, const string &c);
string parseColor(unsigned int &i, const string &c);
bool parseBool(unsigned int &i, const string &c);
pair<vector<pair<StartStop, bool> >, vector<string> > parseMultiCrit(unsigned int &i, const string &c, const Trajectory * trajectory);



#endif // PARSECRIT_H
