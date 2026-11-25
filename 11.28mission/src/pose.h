#pragma once
#include<iostream>
#include<string>
#include<vector>
#include<opencv2/opencv.hpp>
#include<algorithm>
#include<cmath>

struct PoseResult {
    bool ok = false ;
    cv::Vec3d tvec{0,0,0};
    cv::Vec3d rvec{0,0,0};
    double distance = 0.0;
    double reprojErr = 0.0;
    std::vector<cv::Point2d> reprojPoints;
};

PoseResult solvePose(const cv::Point2f corner[4],double W = 0.135, double H = 0.056);