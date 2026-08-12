#include "segmentation.h"

#include <cassert>

std::string showVar(double var)
{
    if (var == getErrorVarValue())
        return "Error";
    std::stringstream ss;
    ss << var;
    return ss.str();
}

double getErrorVarValue()
{
    return 0;
}

void SegmentationBase::addColors(vector<string> cols)
{
    colors = cols;
}

double dBBMMSegmentation::getLogLikelyhood(int i) const
{
    assertIndexValid(i);
    double var = getVar(i);
    if (var == getErrorVarValue())
        return 0;

    int start = getStartIndex(i);
    int end = i + 1 < getSize() ? getStartIndex(i + 1) : trajectory->getSize() - 1;
    double sumSoFar = 0;
    for (int j = start + 1; j < end; j += 2)
        sumSoFar += trajectory->getLogLikelyhood(j, var);
    return sumSoFar;
}

double dBBMMSegmentation::getLogLikelyhood() const
{
    double sum = 0;
    for (int i = 0; i < getSize(); ++i)
        sum += getLogLikelyhood(i);
    return sum;
}

std::string dBBMMSegmentation::getString() const
{
    std::stringstream ss;
    ss << std::setprecision(3);
    ss << "index\tvar\n";
    for (int i = 0; i < getSize(); ++i)
        ss << getStartIndex(i) << "\t" << showVar(getVar(i) / 10000) << "\n";
    return ss.str();
}

void dBBMMSegmentation::assertIndexValid(int i) const
{
    assert("index out of bounds in dBBMMSegmentation" && i >= 0 && i < getSize());
}

void dBBMMSegmentation::prependSegment(int index, double var)
{
    assert(index >= 0);
    startIndices.push_front(make_pair(index, var));
}

void dBBMMSegmentation::appendSegment(int index, double var)
{
    assert(index >= 0);
    startIndices.push_back(make_pair(index, var));
}

int dBBMMSegmentation::getSize() const
{
    return static_cast<int>(startIndices.size());
}

int dBBMMSegmentation::getStartIndex(int i) const
{
    assertIndexValid(i);
    return startIndices[i].first;
}

int dBBMMSegmentation::getEndIndex(int i) const
{
    assertIndexValid(i);
    if (i == getSize() - 1)
        return trajectory->getSize() % 2 == 1 ? trajectory->getSize() - 1 : trajectory->getSize() - 2;
    return startIndices[i + 1].first;
}

double dBBMMSegmentation::getVar(int i) const
{
    assertIndexValid(i);
    return startIndices[i].second;
}

void dBBMMSegmentation::setVar(int i, double var)
{
    assertIndexValid(i);
    startIndices[i].second = var;
}

std::string CriterionSegmentation::getString() const
{
    std::stringstream ss;
    ss << std::setprecision(3);
    ss << "index\tstate\n";
    for (int i = 0; i < getSize(); ++i)
        ss << getStartIndex(i) << "\t" << getState(i) << "\n";
    return ss.str();
}

void CriterionSegmentation::assertIndexValid(int i) const
{
    assert("index out of bounds in CriterionSegmentation" && i >= 0 && i < getSize());
}

void CriterionSegmentation::prependSegment(int index, int state)
{
    assert(index >= 0);
    startIndices.push_front(make_pair(index, state));
}

void CriterionSegmentation::appendSegment(int index, int state)
{
    assert(index >= 0);
    startIndices.push_back(make_pair(index, state));
}

int CriterionSegmentation::getSize() const
{
    return static_cast<int>(startIndices.size());
}

int CriterionSegmentation::getStartIndex(int i) const
{
    assertIndexValid(i);
    return startIndices[i].first;
}

int CriterionSegmentation::getEndIndex(int i) const
{
    assertIndexValid(i);
    if (i == getSize() - 1)
        return trajectory->getSize() % 2 == 1 ? trajectory->getSize() - 1 : trajectory->getSize() - 2;
    return startIndices[i + 1].first;
}

int CriterionSegmentation::getState(int i) const
{
    assertIndexValid(i);
    return startIndices[i].second;
}

void CriterionSegmentation::setState(int i, int state)
{
    assertIndexValid(i);
    startIndices[i].second = state;
}
