#ifndef augrbtreeh
#define augrbtreeh

#include <iostream>
#include <math.h>

//Comparer=====================================================================

template<class T>
class Comparer {
public:
    virtual int compare(T a, T b) = 0;
};

//Color========================================================================

enum Color
{
	red,
	black
};

//RBNodeStruct===================================================================

template <class T, class U>
class AugRBNode
{
public:
    AugRBNode* parent;
    AugRBNode* left;
    AugRBNode* right;
    T key;
    U field;
    Color color;
    AugRBNode();
    ~AugRBNode();
};

template <class T, class U>
/*
    T is the node type on which the tree is sorted,
    U is the extra field of a node n that is defined as f(n, left(n), right(n))
    IMPORTANT: rotations may NOT result in changes of the U values above!!!
*/
class AugRBTree
{
public://======================================================================

//Create/Destroy---------------------------------------------------------------

    AugRBTree(Comparer<T>* comp, U (*af)(AugRBNode<T, U>*, AugRBNode<T, U>*, AugRBNode<T, U>*), U fnil);
//  Create empty binary search tree with comparison function acompare,
//  the field values are recursively defined using f=af, f(nil) = fnil

//TreeWalks--------------------------------------------------------------------

    void InorderTreeWalk();
//  Inorder tree walk, for each AugRBNode outputting the data in commandline

    void PreorderTreeWalk();
//  Preorder tree walk, for each AugRBNode outputting the data in commandline

    void PostorderTreeWalk();
//  Postorder tree walk, for each AugRBNode outputting the data in commandline

//Queries----------------------------------------------------------------------

    bool Search(T k);
//	returns wether the key is present in the tree
//  runningtime: O(log n)

    T Minimum();
//  Return the minimal key of the tree
//  runningtime: O(log n)

    T Maximum();
//  Return the minimal key of the tree
//  runningtime: O(log n)

//Insert/Delete----------------------------------------------------------------

    void Insert(T k);
//  Insert a AugRBNode with key k in the tree
//  runningtime: O(log n)

    T Delete(T k);
//  Delete a AugRBNode with key k from the tree
//  runningtime: O(log n)

protected://=====================================================================

//TreeWalks--------------------------------------------------------------------

    void InorderTreeWalk(AugRBNode<T, U>* x);

    void PreorderTreeWalk(AugRBNode<T, U>* x);

    void PostorderTreeWalk(AugRBNode<T, U>* x);

//Queries----------------------------------------------------------------------

    AugRBNode<T, U>* Search(AugRBNode<T, U>* x, T k);

    AugRBNode<T, U>* Minimum(AugRBNode<T, U>* x);

    AugRBNode<T, U>* Maximum(AugRBNode<T, U>* x);

    AugRBNode<T, U>* Successor(AugRBNode<T, U>* x);

    AugRBNode<T, U>* Predecessor(AugRBNode<T, U>* x);

//Insert/Delete----------------------------------------------------------------

    void Insert(AugRBNode<T, U>* z);

    AugRBNode<T, U>* Delete(AugRBNode<T, U>* z);

//Rotations--------------------------------------------------------------------

    void RotateLeft(AugRBNode<T, U>* x);

    void RotateRight(AugRBNode<T, U>* x);

//Fixups-----------------------------------------------------------------------

    void InsertFixup(AugRBNode<T, U>* z);

    void DeleteFixup(AugRBNode<T, U>* x);

    void FieldFixupToRoot(AugRBNode<T, U>* z);

    void FieldFixup(AugRBNode<T, U>* z);

//Data-------------------------------------------------------------------------

    AugRBNode<T, U>* nil;
//  nilpointer (is black)

    AugRBNode<T, U>* root;
//  rootpointer

	Comparer<T>* c;
//	function that compares two elements
//  equals -1 if stricly smaller, equals 0 if equal, equals 1 if strictly larger

    U (*f)(AugRBNode<T, U>*, AugRBNode<T, U>*, AugRBNode<T, U>*);
//  function that computes the field of the current node given
//  respectively, the node itself, its left child and its right child
};

#endif
