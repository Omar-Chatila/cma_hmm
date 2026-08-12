#include "LeftMostAboveTree.h"

IndexedVec2 leftMost(AugRBNode<IndexedVec2, IndexedVec2>* me, AugRBNode<IndexedVec2, IndexedVec2>* left, AugRBNode<IndexedVec2, IndexedVec2>* right)
{
    double x_me = me->key[0];
    double x_left = left->field[0];
    double x_right = right->field[0];
    double x_best;
    IndexedVec2 best;
    if ( x_me < x_left || (x_me==x_left && me->key[1]<left->field[1]) )
    {
        best = me->key;
        x_best = best[0];
    }
    else
    {
        best = left->field;
        x_best = best[0];
    }
    if ( x_best < x_right || (x_best==x_right && best[1]<right->field[1]) )
    {
        return best;
    }
    else
    {
        return right->field;
    }
};

IndexedVec2 LeftMostAboveTree::LeftMostAbove(IndexedVec2 p)
{
    AugRBNode<IndexedVec2, IndexedVec2>* c = Search(root, p);
    IndexedVec2 lm = IndexedVec2(INFINITY, INFINITY, -1);
    if (c->left != nil)
    {
        lm = c->left->field;
    }
    while ( c != root )
    {

        if ( c == c->parent->right )
        {
            //check the point with minimal x-co in left sibling's subtree (field)
            AugRBNode<IndexedVec2, IndexedVec2>* s = c->parent->left;
            if (s->field[0] < lm[0] || ( s->field[0] == lm[0] && s->field[1] < lm[1]) )
            {
                lm = s->field;
            }
        }
        c = c->parent;
        //check the point (key) of parent
        if (c->key[0] < lm[0] || ( c->key[0] == lm[0] && c->key[1] < lm[1]) )
        {
            lm = c->key;
        }
    }
    return lm;
};
/*
int main()
{
    LeftMostAboveTree henk(1);
    henk.Insert(IndexedVec2(0, 0 , 0));
    henk.Insert(IndexedVec2(1, 0.5 , 1));
    henk.Insert(IndexedVec2(2, 0.8 , 2));
    std::cout << henk.LeftMostAbove(IndexedVec2(1,0.5, 1)) << '\n';

    henk.InorderTreeWalk();
    return 0;
};
*/

