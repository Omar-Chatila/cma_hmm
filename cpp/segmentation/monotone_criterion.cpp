#include "monotone_criterion.h"
#include "trajectory.h"

vector<int> MonCriterion::getSegmentation()
{
	vector<int> result;
	int start = 0;
	int last = getSize();
	do
	{
		result.push_back(start);
		start = getFurthestFrom(start)+1;
	}
	while(start<last);
	return result;
}

int RangeCriterion::getFurthestFrom(int i)
{
	int last = getSize();
	assert("not a valid starting point" && (i>=0 && i<last));
	double f = trajectoryFunction->getFunctionAt(i);
	double minF, maxF;
	minF = f;
	maxF = f;
	while (i<last && (maxF-minF<=range) )
	{
		f = trajectoryFunction->getFunctionAt(i);
		if (f<minF)
		{
			minF = f;
		}
		if (f>maxF)
		{
			maxF = f;
		}
		i++;
	}
	if (i==last && (maxF-minF<=range))
	{
		//cout << "returning i-1 " << i-1 << endl;
		return i-1;
	}
	else
	{
		//cout << "returning i-2 " << i-2 << endl;
		return i-2;
	}
}

int DisjCriterion::getFurthestFrom(int i)
{
	assert("empty disjunction" && terms.size()>0);
	int maxIndex = i;
	for (unsigned int j=0; j<terms.size(); j++)
	{
		maxIndex = max(terms[j]->getFurthestFrom(i), maxIndex);
	}
	return maxIndex;
}

void DisjCriterion::addCriterion(MonCriterion* c)
{
	assert("criteria on different trajectory in disjunction" && (c->getSize()==sizeCrit || sizeCrit==-1));
	if (sizeCrit==-1) sizeCrit = c->getSize();
	terms.push_back(c);
}

int ConjCriterion::getFurthestFrom(int i)
{
	assert("empty conjunction" && terms.size()>0);
	int minIndex = getSize()+10;
	for (unsigned int j=0; j<terms.size(); j++)
	{
		minIndex = min(terms[j]->getFurthestFrom(i), minIndex);
	}
	return minIndex;
}

void ConjCriterion::addCriterion(MonCriterion* c)
{
	assert("criteria on different trajectory in conjunction" && (c->getSize()==sizeCrit || sizeCrit==-1));
	if (sizeCrit==-1) sizeCrit = c->getSize();
	terms.push_back(c);
}

void RangeCriterionPrecomputed::initializeArrays()
{
	int n = getSize();
	int logn = (int)log2(n);
	minArray.resize(n);
	maxArray.resize(n);
	for (int i=0; i<getSize(); i++)
	{
		minArray[i].resize(logn+1);
		maxArray[i].resize(logn+1);
	}

	for (int i=0; i<getSize(); i++)
	{
		minArray[i][0] = trajectoryFunction->getFunctionAt(i);
		maxArray[i][0] = trajectoryFunction->getFunctionAt(i);
	}

	int pow2p = 1;
	for (int p=1; p<=logn; p++)
	{
		for (int i=0; i<getSize()-pow2p; i++)
		{
			minArray[i][p] = min(minArray[i][p-1], minArray[i+pow2p][p-1]);
			maxArray[i][p] = max(maxArray[i][p-1], maxArray[i+pow2p][p-1]);
		}
		for (int i=getSize()-pow2p; i<getSize(); i++)
		{
			minArray[i][p] = minArray[i][p-1];
			maxArray[i][p] = maxArray[i][p-1];
		}
		pow2p *= 2;
	}
}

double RangeCriterionPrecomputed::getMinArray(int i, int p)
{
	int n = getSize();
	int logn = (int)log2(n);
	assert("min out of bounds" && (i>=0) && (i<n) && (p>=0) && (p<=logn));
	return minArray[i][p];
}

double RangeCriterionPrecomputed::getMaxArray(int i, int p)
{
	int n = getSize();
	int logn = (int)log2(n);
	assert("max out of bounds" && (i>=0) && (i<n) && (p>=0) && (p<=logn));
	return maxArray[i][p];
}


int RangeCriterionPrecomputed::getFurthestFrom(int i)
{
	int n = getSize();
	int a=1;
	int log2a = 0;
	while (i-1+a<n && (getMaxArray(i, log2a) - getMinArray(i, log2a)) <= range)
	{
		a*=2;
		log2a++;
	}
	assert("range criterion always valid for one point" && log2a>0);
	if (log2a==1) { return i; };

	log2a--; a/=2;
	double minSoFar, maxSoFar;
	minSoFar = getMinArray(i,log2a);
	maxSoFar = getMaxArray(i,log2a);
	int low = i+a;
	int step = log2a-1;
	int pow2step = a/2;
	double newMin, newMax;

	while(low<n && step>=0)
	{
		assert("invariant pow2step=2^step violated" && pow(2, step)==pow2step);
		newMin = min(minSoFar, getMinArray(low,step));
		newMax = max(minSoFar, getMaxArray(low,step));
		if (newMax-newMin<= range)
		{
			low += pow2step;
			minSoFar = newMin;
			maxSoFar = newMax;
		}
		step--;
		pow2step/=2;
	}
  if (low>=n)
  {
		return n-1;
  }
  else
  {
		return low-1;
  }
}
