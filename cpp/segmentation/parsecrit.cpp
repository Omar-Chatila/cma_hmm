#include "parsecrit.h"

const char sep = ',';

bool isWhiteSpace(const char c)
{
    if (c==' ' || c=='\t' || c=='\n')
        return true;
    else
        return false;
}

bool isDigit(const char c)
{
    return ( '0' <= c && c <= '9' );
}

double parseDouble(unsigned int &i, const string &c)
{
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && (isDigit(c[i]) || c[i]=='-' || c[i]=='.'))
    {
        i++;
        len++;
    }
    string d = c.substr(start,len);
    return atof(d.c_str());
}

unsigned int parseUInt(unsigned int &i, const string &c)
{
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && isDigit(c[i]))
    {
        i++;
        len++;
    }
    string d = c.substr(start,len);
    return atoi(d.c_str());
}

void parseWhiteSpace(unsigned int &i, const string &c)
{
    while (i<c.size() && isWhiteSpace(c[i]))
        i++;
    return;
}

void parseSeparator(unsigned int &i, const string &c)
{
    parseWhiteSpace(i,c);
    if (c[i]==sep)
    {
        i++;
        parseWhiteSpace(i,c);
        return;
    }
    else
    {
        cerr << "error while parsing comma at " << i << endl; return;
    }
}

Criterion* parseCrit(unsigned int &i, const string &c)
{
    parseWhiteSpace(i,c);
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && c[i]!='(')
    {
        i++;
        len++;
    }
    string name = c.substr(start,len);

    i++;
    parseWhiteSpace(i,c);
    Criterion* cr = NULL;
    if (name=="conj")
    {
        ConjCriterion * cj = new ConjCriterion();
        while (true)
        {
            cj->addCriterion(parseCrit(i,c));
            parseWhiteSpace(i,c);
            if (c[i]==sep)
            {
                i++;
                parseWhiteSpace(i,c);
            }
            else if (c[i]==')')
            {
                i++;
                return cj;
            }
            else
            {
                cerr << "error while parsing criterion " << name << " at " << i << endl; return NULL;
            }
        }
    }
    else if (name=="disj")
    {
        DisjCriterion * dj = new DisjCriterion();
        while (true)
        {
            dj->addCriterion(parseCrit(i,c));
            parseWhiteSpace(i,c);
            if (c[i]==sep)
            {
                i++;
                parseWhiteSpace(i,c);
            }
            else if (c[i]==')')
            {
                i++;
                return dj;
            }
            else
            {
                cerr << "error while parsing criterion " << name << " at " << i << endl; return NULL;
            }
        }
    }
    else if (name=="hops")
    {
        cr = new Min_Hops_Criterion(parseUInt(i,c));
    }
    else if (name=="duration")
    {
        cr = new Min_Time_Criterion(parseDouble(i,c));
    }
    else if (name=="speed")
    {
        cr = new SpeedCriterion(parseDouble(i,c));
    }
    else if (name=="speedoutl")
    {
        double d = parseDouble(i,c);
        parseSeparator(i,c);
        int o = parseUInt(i,c);
        cr = new SpeedCriterionOutliers(d,o);
    }
    else if (name=="turningangle")
    {
        cr = new TurningAngleCriterion(degreeToRadians(parseDouble(i,c)));
    }
    else if (name=="turningangleoutl")
    {
        double d = degreeToRadians(parseDouble(i,c));
        parseSeparator(i,c);
        int o = parseUInt(i,c);
        cr = new TurningAngleCriterionOutliers(d,o);
    }
    else if (name=="heading")
    {
        double h = degreeToRadians(parseDouble(i,c));
        cr = new HeadingCriterion(h);
    }
    else if (name=="headingoutl")
    {
        double d = degreeToRadians(parseDouble(i,c));
        parseSeparator(i,c);
        int o = parseUInt(i,c);
        cr = new HeadingCriterionOutliers(d,o);
    }
    else if (name=="disk")
    {
        double r = parseDouble(i,c);
        cr = new Disk_Criterion(r);
    }
    if (cr == NULL)
    {
        cerr << "unknown criterion " << name << " at " << i << endl;
        return NULL;
    }
    parseWhiteSpace(i,c);
    if (i < c.size() && c[i]==')')
    {
        i++;
        return cr;
    }
    else
    {
        cerr << "error while parsing criterion " << name << " at " << i << endl; return NULL;
    }
}

pair<vector<pair<StartStop, bool> >, vector<string> > parseMultiCrit(unsigned int &i, const string &c, const Trajectory * trajectory)
{
    vector<pair<StartStop, bool> > ss;
    vector<string> colors;
    parseWhiteSpace(i,c);
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && c[i]!='(')
    {
        i++;
        len++;
    }
    string name = c.substr(start,len);
    i++;

    if (name=="singleCrit")
    {
        Criterion * crit = parseCrit(i,c);
        ss.push_back(make_pair(crit->getStartStop(trajectory), true));
        colors.push_back(string("#FF0000"));
        parseWhiteSpace(i,c);
        if (c[i]==')')
        {
            i++;
            return make_pair(ss,colors);
        }
        else
        {
            cerr << "error while parsing outer formula " << name << " at " << i << endl; return {};
        }
    }
    else if (name=="multiCrit")
    {
        while (true)
        {
            Criterion * crit = parseCrit(i,c);
            ss.push_back(make_pair(crit->getStartStop(trajectory), true));
            parseSeparator(i,c);
            string col = parseColor(i,c);
            colors.push_back(col);
            parseWhiteSpace(i,c);
            if (c[i]==sep)
            {
                i++;
                parseWhiteSpace(i,c);
            }
            else if (c[i]==')')
            {
                i++;
                return make_pair(ss,colors);
            }
            else
            {
                cerr << "error while parsing outer formula " << name << " at " << i << endl; return {};
            }
        }
    }
    else if (name=="multiCritExt")
    {
        while (true)
        {
            Criterion * crit = parseCrit(i,c);
            parseSeparator(i,c);
            bool b = parseBool(i,c);
            ss.push_back(make_pair(crit->getStartStop(trajectory), b));
            parseSeparator(i,c);
            string col = parseColor(i,c);
            colors.push_back(col);
            parseWhiteSpace(i,c);


            if (c[i]==sep)
            {
                i++;
                parseWhiteSpace(i,c);
            }
            else if (c[i]==')')
            {
                i++;
                return make_pair(ss,colors);
            }
            else
            {
                cerr << "error while parsing outer formula " << name << " at " << i << endl; return {};
            }
        }
    }
    cerr << "unknown outer formula " << name << " at " << i << endl;
    return {};
}

string parseColor(unsigned int &i, const string &c)
{
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && !isWhiteSpace(c[i]) && c[i]!=sep && c[i]!=')')
    {
        i++;
        len++;
    }
    string color = c.substr(start,len);
    return color;
}

bool parseBool(unsigned int &i, const string &c)
{
    unsigned int start = i;
    unsigned int len = 0;
    while (i<c.size() && !isWhiteSpace(c[i]))
    {
        i++;
        len++;
    }
    string boolstr = c.substr(start,len);
    if (boolstr == "true" || boolstr == "True" || boolstr == "TRUE" || boolstr == "1")
    {
        return true;
    }
    else if (boolstr == "false" || boolstr == "False" || boolstr == "FALSE" || boolstr == "0")
    {
        return false;
    }
    else
    {
        cerr << "error while parsing bool " << boolstr << " at " << i << endl; return false;
    }
}

double degreeToRadians( double d ) { return (M_PI*d)/180; };
