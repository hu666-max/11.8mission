#include"pose.h"
#include"armor.h"

using namespace std;
using namespace cv;

// static const double W = 0.135;   // 米
// static const double H = 0.056;   // 米

PoseResult solvePose(const Point2f corners[4],double W, double H){
    PoseResult res;

    vector<Point3d> obj={
        {-W/2,-H/2,0},
        {W/2,-H/2,0},
        {W/2,H/2,0},
        {-W/2,H/2,0}
    };

    vector<Point2f>img{
        corners[0],corners[1],corners[2],corners[3]
    };

    Mat K=(Mat_<double>(3, 3) <<
        1769.321404, 0,           762.985097,
        0,           1768.461805, 572.3718881,
        0,           0,           1);
    Mat D=(Mat_<double>(1, 5) <<
        0.1301456438, -3.237695144,
        -0.0007849919824, 0.001116547072, 17.43296795);

    Mat rvec,tvec;
    bool ok=solvePnP(obj,img,K,D,rvec,tvec);
    if(!ok) return res;
    
    res.ok = true;
    res.rvec = Vec3d(rvec.at<double>(0),rvec.at<double>(1),rvec.at<double>(2));
    res.tvec = Vec3d(tvec.at<double>(0),tvec.at<double>(1),tvec.at<double>(2));
    res.distance = sqrt(res.tvec[0]*res.tvec[0] + res.tvec[1]*res.tvec[1] + res.tvec[2]*res.tvec[2]);

    vector<Point2d>proj;
    projectPoints(obj,rvec,tvec,K,D,proj);
    double sum = 0;
    for(int i=0;i<4;i++){
        sum+=norm(Point2d(corners[i])-proj[i]);
    }
    res.reprojErr=sum/4.0;
    res.reprojPoints=proj;
    return res;
}