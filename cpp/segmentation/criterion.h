#ifndef CRITERION_H
#define CRITERION_H

#include "trajectory.h"
#include "startstop.h"
#include <cassert>


class Criterion
{
public:
    virtual ~Criterion() = default;
    virtual StartStop getStartStop(const Trajectory *tj) = 0;
};

class ConjCriterion : public Criterion
{
    private:
        vector<Criterion*> clauses;
    public:
        ConjCriterion() {};
        void addCriterion(Criterion* c) {clauses.push_back(c);};
        StartStop getStartStop(const Trajectory *tj)
        {
            assert(clauses.size()>0);
            StartStop result = clauses[0]->getStartStop(tj);
            for (unsigned int i=0; i<clauses.size(); i++)
            {
                StartStop conj;
                StartStop cl = clauses[i]->getStartStop(tj);
                conj = Conjunction(result, cl);
                result = conj;
            }
            return result;
        }
};

class DisjCriterion : public Criterion
{
    private:
        vector<Criterion*> clauses;
    public:
        DisjCriterion() {};
        void addCriterion(Criterion* c) {clauses.push_back(c);};
        StartStop getStartStop(const Trajectory *tj)
        {
            assert(clauses.size()>0);
            StartStop result = clauses[0]->getStartStop(tj);
            for (unsigned int i=0; i<clauses.size(); i++)
            {
                StartStop disj;
                StartStop cl = clauses[i]->getStartStop(tj);
                disj = Disjunction(result, cl);
                result = disj;
            }
            return result;
        }
};

class NegCriterion : public Criterion
{
private:
    Criterion * crit;
public:
    NegCriterion(Criterion * c) : crit(c) {};
    StartStop getStartStop(const Trajectory *tj)
    {
        StartStop orig = crit->getStartStop(tj);
        StartStop result = Negation(orig);
        return result;
    }
};


#endif // CRITERION_H
