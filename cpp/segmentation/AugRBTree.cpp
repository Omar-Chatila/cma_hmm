#include "AugRBTree.h"

using namespace std;

//public=======================================================================

//Create/Destroy---------------------------------------------------------------

template <class T, class U>
AugRBNode<T, U>::AugRBNode()
{
    left = NULL;
    right = NULL;
    color = red;
}

template <class T, class U>
AugRBNode<T, U>::~AugRBNode()
{
    delete parent;
    delete left;
    delete right;
    return;
}

template <class T, class U>
AugRBTree<T, U>::AugRBTree(Comparer<T>* comp, U (*af)(AugRBNode<T, U>*, AugRBNode<T, U>*, AugRBNode<T, U>*), U fnil)
{
    nil = new AugRBNode<T, U>();
    nil->field = fnil;
    nil->color = black;
    nil->parent = nil;
    root = nil;
    c = comp;
    f = af;
    return;
}

//TreeWalks--------------------------------------------------------------------

template <class T, class U>
void AugRBTree<T, U>::InorderTreeWalk()
{
    InorderTreeWalk(root);
    return;
};

template <class T, class U>
void AugRBTree<T, U>::InorderTreeWalk(AugRBNode<T, U>* x)
{
    if (x!=nil)
    {
        cout << "(";
        InorderTreeWalk(x->left);
        //cout << " " << x->key.first << "," <<  x->key.second << "{" << x->field.first << "," << x->field.second << "}";
        InorderTreeWalk(x->right);
        cout << ")";
    }
    return;
};

template <class T, class U>
void AugRBTree<T, U>::PreorderTreeWalk()
{
    PreorderTreeWalk(root);
    return;
};

template <class T, class U>
void AugRBTree<T, U>::PreorderTreeWalk(AugRBNode<T, U>* x)
{
    if (x!=nil)
    {
    	cout << x->key.first << "," << x->key.second << " ";
    	PreorderTreeWalk(x->left);
    	PreorderTreeWalk(x->right);
    }
    return;
};

template <class T, class U>
void AugRBTree<T, U>::PostorderTreeWalk()
{
    PostorderTreeWalk(root);
    return;
};

template <class T, class U>
void AugRBTree<T, U>::PostorderTreeWalk(AugRBNode<T, U>* x)
{
    if (x!=nil)
    {
    	PostorderTreeWalk(x->left);
    	PostorderTreeWalk(x->right);
    	//cout << x->key << " ";
    }
    return;
};

//Queries----------------------------------------------------------------------

template <class T, class U>
bool AugRBTree<T, U>::Search(T k)
{
    return (Search(root, k)!=NULL);
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Search(AugRBNode<T, U>* x, T k)
{
    while (x!=nil && c->compare(k,x->key)!=0)
    {
    	if (c->compare(x->key, k)<0)
    	{
            x = x->left;
    	}
    	else
    	{
            x = x->right;
    	}
    }
    return x;
};

template <class T, class U>
T AugRBTree<T, U>::Minimum()
{
    return (Minimum(root)->key);
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Minimum(AugRBNode<T, U>* x)
{
    while (x->left!=nil)
    {
    	x = x->left;
    }
    return x;
};

template <class T, class U>
T AugRBTree<T, U>::Maximum()
{
    return (Maximum(root)->key);
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Maximum(AugRBNode<T, U>* x)
{
    while (x->right!=nil)
    {
    	x = x->right;
    }
    return x;
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Successor(AugRBNode<T, U>* x)
{
    if (x->right!=nil)
    {
    	return Minimum(x->right);
    }
    AugRBNode<T, U>* y = x->parent;
    while (y!=nil && x==y->right)
    {
        x = y;
        y = x->parent;
    }
	return y;
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Predecessor(AugRBNode<T, U>* x)
{
    if (x->left!=nil)
    {
    	return Maximum(x->left);
    }
    AugRBNode<T, U>* y = x->parent;
    while (y!=nil && x==y->left)
    {
        x = y;
        y = x->parent;
    }
	return y;
};

//Insert/Delete----------------------------------------------------------------

template <class T, class U>
void AugRBTree<T, U>::Insert(T k)
{
    AugRBNode<T, U>* z;
    z = new AugRBNode<T, U>();
    z->key = k;
    z->left = nil;
    z->right = nil;
    z->parent = nil;
    Insert(z);
    return;
};

template <class T, class U>
void AugRBTree<T, U>::Insert(AugRBNode<T, U>* z)
{
    AugRBNode<T, U>* y = nil;
    AugRBNode<T, U>* x = root;
    while (x!=nil) //find future parent of z
    {
        y = x;
        if (c->compare(x->key, z->key)<0)
        {
            x = x->left;
        }
        else
        {
            x = x->right;
        }
    }
    z->parent = y;
    if (y==nil) //tree was empty
    {
    	root = z;
    }
    else //connect z to left or right of parent
    {
        if (c->compare(y->key, z->key)<0)
        {
        	y->left = z;
        }
        else
        {
            y->right = z;
        }
    }
    z->color = red;
    //fix the fields of z and all ancestors
    FieldFixupToRoot(z);
    //rebalance
    InsertFixup(z);
    return;
};

template <class T, class U>
T AugRBTree<T, U>::Delete(T k)
{
    AugRBNode<T, U>* z = Search(root, k);
    Delete(z);
    return k;
};

template <class T, class U>
AugRBNode<T, U>* AugRBTree<T, U>::Delete(AugRBNode<T, U>* z)
{
    AugRBNode<T, U>* y;
    AugRBNode<T, U>* x;

    if (z->left==nil || z->right==nil) //at most 1 child, so delete z=y
    {
        y = z;
    }
    else
    {
        y = Successor(z); //2 children, so delete successor(z)=y
    }
    if (y->left!=nil)
    {
    	x = y->left;
    }
    else
    {
    	x = y->right;
    }
   	x->parent = y->parent;
    if (y->parent==nil)
    {
        root = x;
    }
    else
    {
        if (y==(y->parent)->left)
        {
        	(y->parent)->left = x;
        }
        else
        {
            (y->parent)->right = x;
        }
    }
    if (y!=z)
    {
    	z->key = y->key;
    	//copy satellite data into z
    }
    //fix the fields of x and all its ancestors
    FieldFixupToRoot(x);
    if (y!=z)
    {
        //fix the fields of z and all its ancestors if necessary
    	FieldFixupToRoot(z);
    }

    if (y->color==black)
    {
    	DeleteFixup(x);
    }

    return y;
};

template <class T, class U>
void AugRBTree<T, U>::RotateLeft(AugRBNode<T, U>* x)
{
    AugRBNode<T, U>* y;
    y = x->right;
    x->right = y->left;
    if (y->left!=nil)
    {
    	(y->left)->parent = x;
    }
    y->parent = x->parent;
    if (x->parent==nil)
    {
    	root = y;
    }
    else
    {
        if (x==(x->parent)->left)
        {
        	(x->parent)->left = y;
        }
        else
        {
        	(x->parent)->right = y;
        }
    }
    y->left = x;
    x->parent = y;
    //fix fields of x and y
    FieldFixup(x);
    FieldFixup(y);
};

template <class T, class U>
void AugRBTree<T, U>::RotateRight(AugRBNode<T, U>* y)
{
    AugRBNode<T, U>* x;
    x = y->left;
    y->left = x->right;
    if (x->right!=nil)
    {
    	(x->right)->parent = y;
    }
    x->parent = y->parent;
    if (y->parent==nil)
    {
    	root = x;
    }
    else
    {
        if (y==(y->parent)->left)
        {
        	(y->parent)->left = x;
        }
        else
        {
        	(y->parent)->right = x;
        }
    }
    x->right = y;
    y->parent = x;
    //fix fields of x and y
    FieldFixup(y);
    FieldFixup(x);
};

template <class T, class U>
void AugRBTree<T, U>::InsertFixup(AugRBNode<T, U>* z)
{
    AugRBNode<T, U>* y; // uncle of z
    while ((z->parent)->color==red)
    {
    	if (z->parent==((z->parent)->parent)->left)
    	{
    		y = ((z->parent)->parent)->right;
            if (y->color==red)
            {
                // Case1: uncle is red
            	(z->parent)->color = black;
            	y->color = black;
            	((z->parent)->parent)->color = red;
            	z = ((z->parent)->parent);
            }
            else
            {
                // Case2: uncle is black and z is a right child
                if (z==(z->parent)->right)
                {
                	z = z->parent;
                	RotateLeft(z);
                }
                // Case3: uncle is black and z is a left child
                (z->parent)->color = black;
                ((z->parent)->parent)->color = red;
                RotateRight((z->parent)->parent);
            }
    	}
    	else
    	{
            y = ((z->parent)->parent)->left;
            if (y->color==red)
            {
                // Case1: uncle is red
            	(z->parent)->color = black;
            	y->color = black;
            	((z->parent)->parent)->color = red;
            	z = ((z->parent)->parent);
            }
            else
            {
                // Case2: uncle is black and z is a left child
                if (z==(z->parent)->left)
                {
                	z = z->parent;
                	RotateRight(z);
                }
                // Case3: uncle is black and z is a right child
                (z->parent)->color = black;
                ((z->parent)->parent)->color = red;
                RotateLeft((z->parent)->parent);
            }
    	}
    }
    root->color = black;
};

template <class T, class U>
void AugRBTree<T, U>::DeleteFixup(AugRBNode<T, U>* x)
{
    AugRBNode<T, U>* w; // sibling of z

    while (x!=root && x->color==black)
    {
    	if (x==(x->parent)->left)
    	{
            w = (x->parent)->right;
    		if (w->color==red)
    		{
                // Case1: x's sibling w is red
                w->color = black;
                (x->parent)->color = red;
                RotateLeft(x->parent);
                w = (x->parent)->right;
    		}

            if ((w->left)->color==black && (w->right)->color==black)
            {
                // Case2: x's sibling w is black,
                // and both of w's children are black
                w->color = red;
                x = x->parent;
            }
            else
            {
                if ((w->right)->color==black)
                {
                    // Case3: x's sibling w is black, w's left child is red,
                    // and w's right child is black
                    (w->left)->color = black;
                    w->color = red;
                    RotateRight(w);
                    w = (x->parent)->right;
                }
                // Case4: x's sibling w is black, w's right child is red
                w->color = (x->parent)->color;
                (x->parent)->color = black;
                (w->right)->color = black;
                RotateLeft(x->parent);
                x = root;
            }
    	}
    	else
    	{
    		w = (x->parent)->left;
    		if (w->color==red)
    		{
                // Case1: x's sibling w is red
                w->color = black;
                (x->parent)->color = red;
                RotateRight(x->parent);
                w = (x->parent)->left;
    		}
            if ((w->right)->color==black && (w->left)->color==black)
            {
                // Case2: x's sibling w is black, and both of w's children are black
                w->color = red;
                x = x->parent;
            }
            else
            {
               if ((w->left)->color==black)
                {
                    // Case3: x's sibling w is black, w's right child is red,
                    // and w's left child is black
                    (w->right)->color = black;
                    w->color = red;
                    RotateLeft(w);
                    w = (x->parent)->left;
                }
                // Case4: x's sibling w is black, w's left child is red
                w->color = (x->parent)->color;
                (x->parent)->color = black;
                (w->left)->color = black;
                RotateRight(x->parent);
                x = root;
            }

    	}
    }
    x->color = black;
    return;
}

template <class T, class U>
void AugRBTree<T, U>::FieldFixupToRoot(AugRBNode<T, U>* z)
{
    while (z != nil)
    {
        FieldFixup(z);
        z = z->parent;
    }
    return;
}

template <class T, class U>
void AugRBTree<T, U>::FieldFixup(AugRBNode<T, U>* z)
{
    z->field = f(z, z->left, z->right);
    return;
}

template class AugRBNode<pair<int, double> , pair<pair<int, int>, double> >;
template class AugRBTree<pair<int, double> , pair<pair<int, int>, double> >;
