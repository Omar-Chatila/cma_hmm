#include "reader.h"

using namespace std;

// for all data
// time, latitude, longitude



/* input format
  first line of data consists of keyword UMT, or CUSTOM, in case of UMT followed by a longitude
 case UMT:
   first line provides the base-longitued for the UMT projection (double)
   following lines consist of triples: time latitude longitude (seperated by spaces or tabs)
 case CUSTOM:
   following lines consist of pentuples: time latitude longitude x y (separated by spaces or tabs)
*/
Trajectory * readTrajectory(string filename, double er)
{
    Trajectory * result = new Trajectory();
    string curLine;
    ifstream infile;
    infile.open (filename.c_str());
    if (!infile)
    {
        cerr << "could not open trajectory file: " << filename << endl;
        return result;
    }
    getline(infile,curLine);
    istringstream sss(curLine);
    string projectiontype;
    sss >> projectiontype;

    if (projectiontype == "UMT")
    {
        double baselong;
        sss >> baselong;
        while(getline(infile, curLine))
        {
            if (curLine.empty())
                continue;
            double time, locLong, locLat;
            istringstream ss(curLine);
            if (!(ss >> time >> locLat >> locLong))
                continue;
            double x,y;
            convertLatLontoUTM(baselong, locLong, locLat, x,y);
            result->addLocationTime(LocationTime(Vec2(locLat, locLong), Vec2(x, y), time, er));
        }
    }
    else if (projectiontype == "CUSTOM")
    {
        while(getline(infile, curLine))
        {
            if (curLine.empty())
                continue;
            double time, locLong, locLat, x, y;
            istringstream ss(curLine);
            if (!(ss >> time >> locLat >> locLong >> x >> y))
                continue;
            result->addLocationTime(LocationTime(Vec2(locLat, locLong), Vec2(x, y), time, er));
        }
    }
    else
    {
        cerr << "input format not supported: " << projectiontype << endl;
    }


    infile.close();
    return result;
}
