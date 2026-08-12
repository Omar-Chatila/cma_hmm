#ifndef reader_h
#define reader_h

#include "trajectory.h"
#include "segmentation.h"
#include "transforms.h"
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>


using namespace std;

Trajectory * readTrajectory(string filename, double er);

#endif
