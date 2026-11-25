// detect.cpp
// 把原来写在 main() 里的检测流程搬到这里，变成可重复调用的函数。
// 输入一帧彩色图，输出这一帧的灯条和装甲板候选。
#include "armor.h"

using namespace std;
using namespace cv;

DetectResult detectArmors(const Mat& bgr) {
    DetectResult result;
    if (bgr.empty()) return result;

    // 1. 去噪
    Mat blur;
    medianBlur(bgr, blur, 5);

    // 2. 转 HSV，红色分两段（色相跨 0 和 180）
    Mat hsv;
    cvtColor(blur, hsv, COLOR_BGR2HSV);

    Mat red1, red2, mask;
    inRange(hsv, Scalar(0,   90, 120), Scalar(40,  255, 255), red1);
    inRange(hsv, Scalar(170, 90, 120), Scalar(180, 255, 255), red2);
    bitwise_or(red1, red2, mask);

    // 3. 开运算去掉小噪点
    Mat opened;
    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    morphologyEx(mask, opened, MORPH_OPEN, kernel);

    // 4. 找轮廓，筛选出像灯条的
    vector<vector<Point>> contours;
    findContours(opened, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (auto& c : contours) {
        if (contourArea(c) < 30) continue;

        LightBar bar;
        bar.color = LightColor::RED;   // 目前只做红色
        bar.rect  = minAreaRect(c);

        if (bar.aspect() < 1.8f) continue;              // 太胖的不是灯条
        if (bar.length() < 8.0f) continue;              // 太短的不是灯条
        if (std::fabs(bar.direction().y) < 0.5f) continue;  // 要求接近竖直

        result.bars.push_back(bar);
    }

    // 5. 两两配对成装甲板
    result.armors = pairArmors(result.bars);
    return result;
}
