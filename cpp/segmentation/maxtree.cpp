#include "maxtree.h"

PID maxPairMin(PID a, PID b) //max count minimum index
{
	if (a.second > b.second)
	{
		return a;
	}
	else if (b.second > a.second)
	{
		return b;
	}
	else if (a.second == b.second)
	{
		if (a.first<b.first)
		{
			return a;
		}
		else
		{
			return b;
		}
	}
	return b;
}

PID maxPairMin(PID a, PPID b) //max count minimum index
{
	if (a.second > b.second)
	{
		return a;
	}
	else if (b.second > a.second)
	{
		return make_pair(b.first.first, b.second);
	}
	else if (a.second == b.second)
	{
		if (a.first<b.first.first)
		{
			return a;
		}
		else
		{
			return make_pair(b.first.first, b.second);
		}
	}
	return make_pair(b.first.first, b.second);
}

PID maxPairMax(PID a, PID b) //max count max index
{
	if (a.second > b.second)
	{
		return a;
	}
	else if (b.second > a.second)
	{
		return b;
	}
	else if (a.second == b.second)
	{
		if (a.first<b.first)
		{
			return b;
		}
		else
		{
			return a;
		}
	}
	return b;
}

PID maxPairMax(PID a, PPID b) //max count minimum index
{
	if (a.second > b.second)
	{
		return a;
	}
	else if (b.second > a.second)
	{
		return make_pair(b.first.second, b.second);
	}
	else if (a.second == b.second)
	{
		if (a.first>b.first.second)
		{
			return a;
		}
		else
		{
			return make_pair(b.first.second, b.second);
		}
	}
	return make_pair(b.first.second, b.second);
}


PPID maxDouble(AugRBNode<PID, PPID>* me, AugRBNode<PID, PPID>* left, AugRBNode<PID, PPID>* right)
{
	double bestDouble;
	int bestMinIndex;
	int bestMaxIndex;
	if (left->field.second > right->field.second)
	{
		bestDouble = left->field.second;
		bestMinIndex = left->field.first.first;
		bestMaxIndex = left->field.first.second;
	}
	else if (left->field.second < right->field.second)
	{
		bestDouble = right->field.second;
		bestMinIndex = right->field.first.first;
		bestMaxIndex = right->field.first.second;
	}
	else if (left->field.second == right->field.second)
	{
		bestDouble = right->field.second;
		bestMinIndex = min(right->field.first.first, left->field.first.first);
		bestMaxIndex = max(right->field.first.second, left->field.first.second);
	}
	if (me->key.second > bestDouble )
	{
		bestDouble = me->key.second;
		bestMinIndex = me->key.first;
		bestMaxIndex = me->key.first;
	}
	else if (me->key.second == bestDouble)
	{
		bestMinIndex = min(me->key.first, bestMinIndex);
		bestMaxIndex = max(me->key.first, bestMaxIndex);
	}
	return make_pair(make_pair(bestMinIndex, bestMaxIndex), bestDouble);
};

PID MaxTree::MaxBetweenMin(int low, int high)
{
                assert(low<high);
		AugRBNode<PID, PPID>* spl = root;

		//find the node where two search paths split
    while (spl!=nil && spl->key.first!=low && spl->key.first!=high &&
			(
			(low<spl->key.first && high<spl->key.first)
			||
			(low>spl->key.first && high>spl->key.first)
			)
		)
		{
    	if (low<spl->key.first)
    	{
            spl = spl->left;
    	}
    	else
    	{
            spl = spl->right;
    	}
		}
		PID best = spl->key;

                //cout << "split " << spl->key.first << endl;

		//check all non-traversed right subtrees in the left search path
		AugRBNode<PID, PPID>* x = spl;
		if (x->key.first!=low)
		{
			x = x->left;
			while (x!=nil && x->key.first!=low )
			{
				if (low<x->key.first)
				{
							best = maxPairMin(best, x->key);
							if (x->right!=nil)
							{
								best = maxPairMin(best, x->right->field);
							}
							x = x->left;
                                                        //cout << x->key.first << endl;
				}
				else
				{
                                                        x = x->right;
                                                        //cout << x->key.first << endl;
				}
			}
			if (x!=nil && x->key.first==low)
			{
				best = maxPairMin(best, x->key);
				if (x->right!=nil)
				{
					best = maxPairMin(best, x->right->field);
				}
			}
		}

		//check all non-traversed left subtrees in the right search path
		x = spl;
		if (x->key.first!=high)
		{
			x = x->right;
			while (x!=nil && x->key.first!=high )
			{
				if (high<x->key.first)
				{
							x = x->left;
                                                        //cout << x->key.first << endl;
				}
				else
				{
							best = maxPairMin(best, x->key);
							if (x->left!=nil)
							{
								best = maxPairMin(best, x->left->field);
							}
							x = x->right;
                                                        //cout << x->key.first << endl;
				}
			}
			if (x!=nil && x->key.first==high)
			{
				best = maxPairMin(best, x->key);
				if (x->left!=nil)
				{
					best = maxPairMin(best, x->left->field);
				}
			}
		}
		return best;
};

PID MaxTree::MaxBetweenMax(int low, int high)
{
                assert(low<high);
		AugRBNode<PID, PPID>* spl = root;

		//find the node where two search paths split
    while (spl!=nil && spl->key.first!=low && spl->key.first!=high &&
			(
			(low<spl->key.first && high<spl->key.first)
			||
			(low>spl->key.first && high>spl->key.first)
			)
		)
		{
    	if (low<spl->key.first)
    	{
            spl = spl->left;
    	}
    	else
    	{
            spl = spl->right;
    	}
		}
		PID best = spl->key;

                //cout << "split " << spl->key.first << endl;

		//check all non-traversed right subtrees in the left search path
		AugRBNode<PID, PPID>* x = spl;
		if (x->key.first!=low)
		{
			x = x->left;
			while (x!=nil && x->key.first!=low )
			{
				if (low<x->key.first)
				{
							best = maxPairMax(best, x->key);
							if (x->right!=nil)
							{
								best = maxPairMax(best, x->right->field);
							}
							x = x->left;
                                                        //cout << x->key.first << endl;
				}
				else
				{
                                                        x = x->right;
                                                        //cout << x->key.first << endl;
				}
			}
			if (x!=nil && x->key.first==low)
			{
				best = maxPairMax(best, x->key);
				if (x->right!=nil)
				{
					best = maxPairMax(best, x->right->field);
				}
			}
		}

		//check all non-traversed left subtrees in the right search path
		x = spl;
		if (x->key.first!=high)
		{
			x = x->right;
			while (x!=nil && x->key.first!=high )
			{
				if (high<x->key.first)
				{
							x = x->left;
                                                        //cout << x->key.first << endl;
				}
				else
				{
							best = maxPairMax(best, x->key);
							if (x->left!=nil)
							{
								best = maxPairMax(best, x->left->field);
							}
							x = x->right;
                                                        //cout << x->key.first << endl;
				}
			}
			if (x!=nil && x->key.first==high)
			{
				best = maxPairMax(best, x->key);
				if (x->left!=nil)
				{
					best = maxPairMax(best, x->left->field);
				}
			}
		}
		return best;
};
