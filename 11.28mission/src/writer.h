#pragma once
#include<iostream>
#include<string>
#include<vector>
#include<opencv2/opencv.hpp>
#include<algorithm>
#include<cmath>
#include <fstream>

struct ObservationRecord{
    int frame_id =0;
    double time_s = 0.0;
    int candidate_id = 0;

    cv::Point2f corners[4];
    cv::Point2f center;

    std::string plate_id = "unknown";
    bool pnp_valid = false;

    cv::Vec3d tvec={0,0,0};
    double reproj = 0.0;
    double distance_raw = 0.0;

    bool used_for_state = false;
    bool used_for_distance = false;

    bool has_filtered = false ;
    double distance_filtered = 0.0;

    std::string reason;
};

class ObservationWriter{
    public:
     bool open(const std::string&path);
     void write(const ObservationRecord& r);
     void close();

    private:
     std::ofstream ofs_;
};