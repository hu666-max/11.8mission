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

    // 第三阶段（前哨站旋转状态估计）给出的相机参数，勿与上一阶段混用
    Mat K=(Mat_<double>(3, 3) <<
        1781.053454, 0,           510.5751561,
        0,           1781.686873, 472.9735763,
        0,           0,           1);
    Mat D=(Mat_<double>(1, 5) <<
        -0.04420740074, -0.1081537096,
        -0.0006506219039, 0.0002357380215, 0.466737247);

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