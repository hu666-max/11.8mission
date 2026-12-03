#include "estimator.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>

using namespace std;
using namespace cv;

// ---------------------------------------------------------------- 读 CSV
vector<Observation> loadObservations(const string& path) {
    vector<Observation> v;
    ifstream in(path);
    if (!in.is_open()) return v;

    string line;
    getline(in, line);                       // 表头
    while (getline(in, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        vector<string> f;
        string t;
        while (getline(ss, t, ',')) f.push_back(t);
        if (f.size() < 23) continue;         // 末尾空字段会被吃掉，所以用 23
        if (f[14] != "1") continue;          // 只要 pnp_valid = 1

        Observation o;
        o.frame_id  = stoi(f[0]);
        o.time_s    = stod(f[1]);
        o.center_px = Point2d(stod(f[11]), stod(f[12]));
        o.tvec      = Vec3d(stod(f[15]), stod(f[16]), stod(f[17]));
        o.reproj    = stod(f[18]);
        v.push_back(o);
    }
    return v;
}

// ---------------------------------------------------------------- 一维三层聚类
static void splitLayers(const vector<Observation>& obs, vector<int>& layer) {
    double ymin = 1e18, ymax = -1e18;
    for (auto& o : obs) { ymin = min(ymin, o.tvec[1]); ymax = max(ymax, o.tvec[1]); }

    double c[3] = {ymin, (ymin + ymax) / 2, ymax};
    for (int it = 0; it < 30; ++it) {
        double s[3] = {0, 0, 0};
        int    n[3] = {0, 0, 0};
        for (auto& o : obs) {
            int k = 0;
            double best = fabs(o.tvec[1] - c[0]);
            for (int j = 1; j < 3; ++j) {
                double d = fabs(o.tvec[1] - c[j]);
                if (d < best) { best = d; k = j; }
            }
            s[k] += o.tvec[1]; n[k]++;
        }
        for (int j = 0; j < 3; ++j) if (n[j]) c[j] = s[j] / n[j];
    }

    layer.resize(obs.size());
    for (size_t i = 0; i < obs.size(); ++i) {
        int k = 0;
        double best = fabs(obs[i].tvec[1] - c[0]);
        for (int j = 1; j < 3; ++j) {
            double d = fabs(obs[i].tvec[1] - c[j]);
            if (d < best) { best = d; k = j; }
        }
        layer[i] = k;
    }
}

// ---------------------------------------------------------------- 平面法向（SVD）
static Vec3d planeNormal(const vector<Vec3d>& pts) {
    Vec3d m(0, 0, 0);
    for (auto& p : pts) m += p;
    m /= (double)pts.size();

    Mat A((int)pts.size(), 3, CV_64F);
    for (int i = 0; i < (int)pts.size(); ++i) {
        A.at<double>(i, 0) = pts[i][0] - m[0];
        A.at<double>(i, 1) = pts[i][1] - m[1];
        A.at<double>(i, 2) = pts[i][2] - m[2];
    }
    Mat w, u, vt;
    SVD::compute(A, w, u, vt);
    Vec3d n(vt.at<double>(2, 0), vt.at<double>(2, 1), vt.at<double>(2, 2));
    double L = norm(n);
    return (L > 1e-12) ? Vec3d(n / L) : Vec3d(0, 1, 0);
}

// ---------------------------------------------------------------- 平面内基向量
static void planeBasis(const Vec3d& a, Vec3d& e1, Vec3d& e2) {
    Vec3d tmp = (fabs(a[2]) < 0.9) ? Vec3d(0, 0, 1) : Vec3d(1, 0, 0);
    e1 = a.cross(tmp);
    e1 /= norm(e1);
    e2 = a.cross(e1);
}

// ---------------------------------------------------------------- 平面内圆拟合（Kåsa，自由半径）
// 返回圆心，radius 传出拟合半径
static Vec3d circleCenter(const vector<Vec3d>& pts, const Vec3d& a,
                          const Vec3d& e1, const Vec3d& e2, double& radius) {
    Vec3d m(0, 0, 0);
    for (auto& p : pts) m += p;
    m /= (double)pts.size();

    Mat A((int)pts.size(), 3, CV_64F), b((int)pts.size(), 1, CV_64F);
    for (int i = 0; i < (int)pts.size(); ++i) {
        Vec3d d = pts[i] - m;
        double u = d.dot(e1), v = d.dot(e2);
        A.at<double>(i, 0) = u;
        A.at<double>(i, 1) = v;
        A.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = -(u * u + v * v);
    }
    Mat x;
    solve(A, b, x, DECOMP_SVD);
    double D = x.at<double>(0), E = x.at<double>(1), F = x.at<double>(2);
    double cu = -D / 2.0, cv = -E / 2.0;
    double r2 = cu * cu + cv * cv - F;
    radius = (r2 > 0) ? sqrt(r2) : 0.0;
    return m + e1 * cu + e2 * cv;
}

// ---------------------------------------------------------------- 残差
static double rmseFor(const vector<Observation>& obs, const vector<int>& layer,
                      const StateFit& fit, double R, const double h[3],
                      const double delta[3], vector<double>* thetaOut) {
    double se = 0.0;
    int n = 0;
    for (size_t i = 0; i < obs.size(); ++i) {
        int li = layer[i];
        double th = fit.theta0 + fit.omega * (obs[i].time_s - fit.t0);
        Vec3d P = fit.C + fit.a * h[li]
                + (fit.e0 * cos(th + delta[li]) + fit.e90 * sin(th + delta[li])) * R;
        Vec3d d = obs[i].tvec - P;
        se += d.dot(d);
        ++n;
    }
    return (n > 0) ? sqrt(se / n) : 0.0;
}

// 按时间顺序展开相位
static vector<double> unwrapPhase(vector<double> th) {
    for (size_t i = 1; i < th.size(); ++i) {
        while (th[i] - th[i - 1] >  CV_PI) th[i] -= 2 * CV_PI;
        while (th[i] - th[i - 1] < -CV_PI) th[i] += 2 * CV_PI;
    }
    return th;
}

// ---------------------------------------------------------------- 主拟合
StateFit estimateState(const vector<Observation>& obsIn, bool verbose, int forcedMapping) {
    StateFit fit;
    if (obsIn.size() < 60) return fit;

    // 按时间排序（CSV 本身有序，这里保证）
    vector<Observation> obs = obsIn;
    stable_sort(obs.begin(), obs.end(),
                [](const Observation& a, const Observation& b) { return a.time_s < b.time_s; });

    vector<int> layer;
    splitLayers(obs, layer);

    vector<Vec3d> pts[3];
    for (size_t i = 0; i < obs.size(); ++i) {
        pts[layer[i]].push_back(obs[i].tvec);
        fit.layer_count[layer[i]]++;
    }
    for (int k = 0; k < 3; ++k) if (pts[k].size() < 10) return fit;

    // 1) 轴方向：三层平面法向平均
    Vec3d n0 = planeNormal(pts[0]);
    Vec3d a(0, 0, 0);
    for (int k = 0; k < 3; ++k) {
        Vec3d n = planeNormal(pts[k]);
        a += (n.dot(n0) > 0) ? n : Vec3d(-n);
    }
    a /= norm(a);

    // 2) 每层圆拟合
    Vec3d e1, e2;
    planeBasis(a, e1, e2);
    for (int k = 0; k < 3; ++k)
        fit.layer_center[k] = circleCenter(pts[k], a, e1, e2, fit.layer_radius[k]);

    // 3) 按沿轴投影排序，重定轴与中心
    double proj[3];
    for (int k = 0; k < 3; ++k) proj[k] = fit.layer_center[k].dot(a);
    int idx[3] = {0, 1, 2};
    sort(idx, idx + 3, [&](int x, int y) { return proj[x] < proj[y]; });

    fit.a = fit.layer_center[idx[2]] - fit.layer_center[idx[0]];
    double La = norm(fit.a);
    if (La < 1e-6) return fit;
    fit.a /= La;
    fit.C = fit.layer_center[idx[1]];

    // 4) 按题目约定固定轴的正负号
    for (int c = 0; c < 3; ++c) {
        int comp = (c == 0) ? 1 : (c == 1 ? 0 : 2);   // a_y, a_x, a_z
        if (fabs(fit.a[comp]) > 1e-6) {
            if (fit.a[comp] > 0) fit.a = Vec3d(-fit.a);
            break;
        }
    }

    // 5) e0、e90
    Vec3d X(1, 0, 0);
    Vec3d pr = X - fit.a * X.dot(fit.a);
    if (norm(pr) < 1e-6) {
        Vec3d Z(0, 0, 1);
        pr = Z - fit.a * Z.dot(fit.a);
    }
    fit.e0 = pr / norm(pr);
    fit.e90 = fit.a.cross(fit.e0);

    // 6) 重排层号：使其沿 fit.a 的投影依次为 -0.102 / 0 / +0.102
    int remap[3];
    for (int j = 0; j < 3; ++j) remap[idx[2 - j]] = j;   // 投影最大 → j=0
    // j=0 对应沿 a 最负的一端（因为 a 已取号）
    vector<int> layerNew(obs.size());
    for (size_t i = 0; i < obs.size(); ++i) layerNew[i] = remap[layer[i]];

    // 检查重排后的顺序是否真的单调（投影小 → 层 0）
    for (int k = 0; k < 3; ++k) fit.layer_center[k] = fit.layer_center[k];

    const double h[3] = {-0.102, 0.0, 0.102};
    const double R = 0.275;
    fit.t0 = obs.front().time_s;
    fit.nObs = (int)obs.size();

    // 7) 两种相位映射各拟合一次
    const double deltaA[3] = {-2.0 * CV_PI / 3.0, 0.0, 2.0 * CV_PI / 3.0};
    const double deltaB[3] = { 2.0 * CV_PI / 3.0, 0.0, -2.0 * CV_PI / 3.0};
    const double* maps[2] = {deltaA, deltaB};

    StateFit best;
    double bestRmse = 1e18;
    for (int m = 0; m < 2; ++m) {
        if (forcedMapping >= 0 && m != forcedMapping) continue;   // 映射已锁定
        // 逐点相位
        vector<double> th(obs.size());
        for (size_t i = 0; i < obs.size(); ++i) {
            Vec3d d = obs[i].tvec - fit.C;
            double phi = atan2(d.dot(fit.e90), d.dot(fit.e0));
            th[i] = phi - maps[m][layerNew[i]];
        }
        th = unwrapPhase(th);

        // 线性最小二乘 theta = theta0 + omega*(t - t0)
        double S1 = 0, S2 = 0, Sth = 0, Stth = 0, n = (double)obs.size();
        for (size_t i = 0; i < obs.size(); ++i) {
            double dt = obs[i].time_s - fit.t0;
            S1 += dt; S2 += dt * dt;
            Sth += th[i]; Stth += dt * th[i];
        }
        double den = n * S2 - S1 * S1;
        if (fabs(den) < 1e-12) continue;
        double omega  = (n * Stth - S1 * Sth) / den;
        double theta0 = (Sth - omega * S1) / n;

        StateFit cand = fit;
        cand.theta0 = theta0;
        cand.omega  = omega;

        double e = rmseFor(obs, layerNew, cand, R, h, maps[m], nullptr);
        fit.rmse_map[m] = e;
        fit.n_map[m]    = (int)obs.size();

        if (verbose)
            printf("  映射 %c: theta0=%+8.4f  omega=%+8.4f rad/s  周期 %6.3f s  RMSE=%8.2f mm\n",
                   m == 0 ? 'A' : 'B', theta0, omega,
                   (fabs(omega) > 1e-9) ? 2 * CV_PI / fabs(omega) : 0.0, e * 1000);

        if (e < bestRmse) { bestRmse = e; best = cand; best.mapping = m; }
    }
    if (bestRmse > 1e17) return fit;

    // 8) 映射判定：已锁定时直接沿用
    if (forcedMapping >= 0) {
        fit.mapping_decided = true;
        fit.rmse_map[forcedMapping] = bestRmse;
    } else {
        double lo = min(fit.rmse_map[0], fit.rmse_map[1]);
        double hi = max(fit.rmse_map[0], fit.rmse_map[1]);
        fit.mapping_decided = (lo < hi) && (lo <= 0.9 * hi);
        if (!fit.mapping_decided) best.mapping = -1;   // 不作判定
    }

    best.ok      = true;
    best.rmse    = bestRmse;
    best.mapping_decided = fit.mapping_decided;
    if (!fit.mapping_decided) best.mapping = -1;

    // 各层相位跨度（用于初始化门槛检查）
    {
        int m = (best.mapping >= 0) ? best.mapping : 0;
        vector<double> th(obs.size());
        for (size_t i = 0; i < obs.size(); ++i) {
            Vec3d d = obs[i].tvec - best.C;
            double phi = atan2(d.dot(best.e90), d.dot(best.e0));
            th[i] = phi - maps[m][layerNew[i]];
        }
        th = unwrapPhase(th);
        double lo3[3] = {1e9, 1e9, 1e9}, hi3[3] = {-1e9, -1e9, -1e9};
        for (size_t i = 0; i < obs.size(); ++i) {
            int L = layerNew[i];
            lo3[L] = min(lo3[L], th[i]);
            hi3[L] = max(hi3[L], th[i]);
        }
        for (int k = 0; k < 3; ++k) best.phase_span[k] = (lo3[k] < 1e8) ? (hi3[k] - lo3[k]) : 0.0;
    }
    best.nObs    = (int)obs.size();
    for (int k = 0; k < 3; ++k) best.layer_count[k] = fit.layer_count[k];
    for (int k = 0; k < 3; ++k) best.layer_center[k] = fit.layer_center[k];
    for (int k = 0; k < 3; ++k) best.layer_radius[k] = fit.layer_radius[k];
    best.rmse_map[0] = fit.rmse_map[0];
    best.rmse_map[1] = fit.rmse_map[1];
    return best;
}

// 逐帧因果拟合：每个窗口只用截至当帧的观测，供 states 与 assoc 共用
vector<StateFit> causalFits(const vector<Observation>& obs, int maxFrame,
                            int win, int stride) {
    vector<StateFit> fits(maxFrame + 1);
    StateFit cur;
    bool have = false;
    int  chosen = -1;      // 首次判定后锁定，符合“映射选定后保持不变”

    for (int f = 0; f <= maxFrame; ++f) {
        if (!have || f % stride == 0) {
            vector<Observation> w;
            for (auto& o : obs) {
                if (o.frame_id > f) break;
                if (o.frame_id >= f - win + 1) w.push_back(o);
            }
            if (w.size() >= 60) {
                StateFit s = estimateState(w, false, chosen);
                // 只接受几何合理的窗口：三层都有足够样本、轴确实朝 -Y
                bool sane = s.ok
                         && s.layer_count[0] >= 10
                         && s.layer_count[1] >= 10
                         && s.layer_count[2] >= 10
                         && s.a[1] < -0.9;
                // 恒角速度装置：相邻窗口的 omega 不应突变
                if (sane && have && fabs(s.omega - cur.omega) > 2.0) sane = false;
                if (sane) {
                    cur = s;
                    have = true;
                    if (chosen < 0 && s.mapping_decided) chosen = s.mapping;
                }
            }
        }
        if (have) fits[f] = cur;
    }
    return fits;
}

// 供外部调用：给定 fit 算 RMSE（R 与 h 由调用者决定）
double computeRmse(const vector<Observation>& obs, const StateFit& fit, double R,
                   const double h[3], const double delta[3]) {
    double se = 0.0; int n = 0;
    for (auto& o : obs) {
        // 层号由沿轴投影决定
        double hp = (o.tvec - fit.C).dot(fit.a);
        int li = (hp < -0.051) ? 0 : (hp > 0.051 ? 2 : 1);
        double th = fit.theta0 + fit.omega * (o.time_s - fit.t0);
        Vec3d P = fit.C + fit.a * h[li]
                + (fit.e0 * cos(th + delta[li]) + fit.e90 * sin(th + delta[li])) * R;
        Vec3d d = o.tvec - P;
        se += d.dot(d); ++n;
    }
    return n ? sqrt(se / n) : 0.0;
}
