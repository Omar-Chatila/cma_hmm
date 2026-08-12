#ifndef moncrit_h
#define moncrit_h

#include <vector>
#include <limits>

#include "trajectoryfunction.h"


using namespace std;

class MonCriterion
{
	public:
		virtual int getSize() = 0;
		//get maximal j for which [i,j] is valid
		virtual int getFurthestFrom(int i) = 0;
		//result contains the indices of the first point included in every segment
		vector<int> getSegmentation();
};

class RangeCriterion : public MonCriterion
{
	protected:
		double range;
		TrajectoryFunction * trajectoryFunction;
	public:
		RangeCriterion(TrajectoryFunction * tf, double r) : range(r), trajectoryFunction(tf) {};
		int getSize() { return trajectoryFunction->getSize(); };
		void setRange(double r) { range = r; };
		int getFurthestFrom(int i);
};

class RangeCriterionPrecomputed : public MonCriterion
{
	private:
		vector<vector<double> > minArray; //minArray[i][p] is the minimum over f[i], ..., f[i-1+2^p]
		vector<vector<double> > maxArray;
		double getMinArray(int i, int p);
		double getMaxArray(int i, int p);
	protected:
		double range;
		TrajectoryFunction * trajectoryFunction;
	public:
		RangeCriterionPrecomputed(TrajectoryFunction * tf, double r) : range(r), trajectoryFunction(tf) { initializeArrays(); };
		int getSize() { return trajectoryFunction->getSize(); };
		void setRange(double r) { range = r; };
		void initializeArrays();
		int getFurthestFrom(int i);
};

class DisjCriterion : public MonCriterion
{
  private:
		int sizeCrit;
		vector<MonCriterion*> terms;
	public:
		DisjCriterion() : sizeCrit(-1) {};
		int getSize() { return sizeCrit; };
		int getFurthestFrom(int i);
		void addCriterion(MonCriterion* c);
};

class ConjCriterion : public MonCriterion
{
  private:
		int sizeCrit;
		vector<MonCriterion*> terms;
	public:
		ConjCriterion() : sizeCrit(-1) {};
		int getSize() { return sizeCrit; };
		int getFurthestFrom(int i);
		void addCriterion(MonCriterion* c);
};

#endif
