#pragma once
#include<iostream>
#include<string>
#include<vector>
#include<opencv2/opencv.hpp>
#include<algorithm>
#include<cmath>

enum class LightColor {UNKNOWN,RED,BLUE};
struct LightBar {
    LightColor  color = LightColor::UNKNOWN;
    cv::RotatedRect rect;

    cv::Point2f center() const { return rect.center; }

    float length() const { return std::max(rect.size.width, rect.size.height); }
    float width()  const { return std::min(rect.size.width, rect.size.height); }

    float aspect() const {
        float w = width();
        return (w > 1e-6f) ? (length() / w) : 0.0f;
    }
    float area() const { return length() * width(); }

   
    cv::Point2f direction() const {
    cv::Point2f pts[4];
    rect.points(pts);                      // 取旋转矩形的 4 个角点
    float   bestL = -1.0f;
    cv::Point2f bestV(0.0f, 1.0f);
    for (int i = 0; i < 4; i++) {
        cv::Point2f v = pts[(i + 1) % 4] - pts[i];
        float   d = (float)cv::norm(v);
        if (d > bestL) { bestL = d; bestV = v; }
    }
    return (bestL > 1e-6f) ? (bestV / bestL) : cv::Point2f(0.0f, 1.0f);
};
};
struct ArmorPlate {
    LightColor color = LightColor::UNKNOWN;  
    cv::Rect       bbox;                          
    cv::Point2f    center;                        
    cv::Point2f    corners[4];                    
    bool       valid = false;                 
    int        leftIdx  = -1;                 
    int        rightIdx = -1;                 
    float      span = 0;                      
};
namespace PairParam {
    const float MAX_LEN_RATIO  = 1.6f;   // 长度比上限
    const float MIN_DIR_DOT    = 0.85f;  // 方向点积下限
    const float MAX_DY_RATIO   = 0.6f;   // 上下偏差 / 平均长度
    const float MIN_SPAN_RATIO = 0.3f;   // 间距 / 平均长度 下限
    const float MAX_SPAN_RATIO = 4.0f;   // 间距 / 平均长度 上限
}

inline const char* toStr(LightColor c){
    switch(c){
        case LightColor::RED: return "RED";
        case LightColor::BLUE: return "BLUE";
        default: return "UNKNOWN";
    }
}
std::vector<ArmorPlate> pairArmors(const std::vector<LightBar>& bars);
cv::Mat drawArmors(const cv::Mat& image, const std::vector<LightBar>& bars, const std::vector<ArmorPlate>& armors);

// 一帧的完整检测结果：灯条 + 装甲板
struct DetectResult {
    std::vector<LightBar>   bars;
    std::vector<ArmorPlate> armors;
};

// 输入一帧彩色图，返回这一帧的所有候选；没检测到就返回空 vector
DetectResult detectArmors(const cv::Mat& bgr);
