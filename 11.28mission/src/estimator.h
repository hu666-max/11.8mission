#pragma once
// 前哨站旋转状态估计：从 observations.csv 反推 C、a、theta0、omega
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

// 一条 PnP 观测
struct Observation {
    int       frame_id = 0;
    double    time_s   = 0.0;
    cv::Point2d center_px;      // 图像中心，仅用于诊断
    cv::Vec3d tvec{0, 0, 0};    // 板中心在相机坐标系的坐标，m
    double    reproj = 0.0;
};

// 拟合结果
struct StateFit {
    bool      ok = false;

    cv::Vec3d C{0, 0, 0};       // 旋转中心（中层圆心）
    cv::Vec3d a{0, 0, 0};       // 轴方向，单位向量，已按题目约定取号
    cv::Vec3d e0{0, 0, 0};      // 零角方向
    cv::Vec3d e90{0, 0, 0};     // 正方向

    double    theta0 = 0.0;     // t0 时刻相位，rad
    double    omega  = 0.0;     // 角速度，rad/s
    double    t0     = 0.0;     // 拟合窗口起始时刻

    int       mapping = -1;     // 0 或 1，对应两种相位映射
    bool      mapping_decided = false;
    double    rmse_map[2] = {0, 0};   // 两种映射的 RMSE，m
    int       n_map[2]    = {0, 0};

    double    rmse = 0.0;       // 最终采用映射的 RMSE，m
    int       nObs = 0;

    // 诊断量
    cv::Vec3d layer_center[3];  // 三层圆心
    double    layer_radius[3] = {0, 0, 0};   // 自由拟合半径（诊断用）
    int       layer_count[3]  = {0, 0, 0};
    double    phase_span[3]   = {0, 0, 0};   // 各层展开后的相位跨度，rad
};

// 读 observations.csv（只取 pnp_valid=1 的行）
std::vector<Observation> loadObservations(const std::string& path);

// 主拟合：给定观测集合，估 C、a、theta0、omega，并比较两种相位映射
// forcedMapping >= 0 时强制使用该映射（题目要求映射选定后保持本次运行不变）
StateFit estimateState(const std::vector<Observation>& obs, bool verbose = true,
                       int forcedMapping = -1);

// 逐帧因果拟合：fits[f] 只用“第 f 帧及之前、且落在窗口内”的观测
// 返回长度 maxFrame+1 的数组；尚无有效拟合的帧 ok=false
std::vector<StateFit> causalFits(const std::vector<Observation>& obs,
                                 int maxFrame, int win = 240, int stride = 30);

// 残差计算（单独暴露，便于逐帧更新时复用）
double computeRmse(const std::vector<Observation>& obs, const StateFit& fit, double R,
                   const double h[3], const double delta[3]);
