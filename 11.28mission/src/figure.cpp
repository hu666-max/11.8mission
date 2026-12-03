#include "figure.h"
#include "armor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

namespace {

// ---------- 数据 ----------
struct StRow {
    int    frame = 0;
    double t = 0;
    int    segment = 0;
    string plate;
    string mapping = "B";       // 本次运行锁定的相位映射
    double theta = 0, omega = 0;
    Vec3d  C{0, 0, 0}, a{0, 0, 0};
};

struct ObsRow {
    int    frame = 0;
    double t = 0;
    string plate;
    Vec3d  tvec{0, 0, 0};
    double distRaw = 0;
    bool   hasFilt = false;
    double distFilt = 0;
    bool   usedState = false, usedDist = false;
};

vector<string> splitCsv(const string& line) {
    vector<string> f;
    stringstream ss(line);
    string t;
    while (getline(ss, t, ',')) f.push_back(t);
    return f;
}

vector<StRow> loadStates() {
    vector<StRow> v;
    ifstream in("output/states.csv");
    if (!in.is_open()) return v;
    string line;
    getline(in, line);
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f = splitCsv(line);
        while (f.size() < 13) f.push_back("");
        if (f[2] != "valid") continue;
        StRow r;
        r.frame = stoi(f[0]);
        r.t     = stod(f[1]);
        r.segment = f[3].empty() ? 0 : stoi(f[3]);
        r.plate = f[4];
        r.mapping = (f.size() > 13 && !f[13].empty()) ? f[13] : "B";
        r.C = Vec3d(stod(f[5]), stod(f[6]), stod(f[7]));
        r.a = Vec3d(stod(f[8]), stod(f[9]), stod(f[10]));
        r.theta = stod(f[11]);
        r.omega = stod(f[12]);
        v.push_back(r);
    }
    return v;
}

vector<ObsRow> loadObs() {
    vector<ObsRow> v;
    ifstream in("output/observations.csv");
    if (!in.is_open()) return v;
    string line;
    getline(in, line);
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f = splitCsv(line);
        while (f.size() < 24) f.push_back("");
        if (f[14] != "1") continue;
        ObsRow o;
        o.frame = stoi(f[0]);
        o.t     = stod(f[1]);
        o.plate = f[13];
        o.tvec  = Vec3d(stod(f[15]), stod(f[16]), stod(f[17]));
        o.distRaw = stod(f[21]);
        o.usedState = (f[19] == "1");
        o.usedDist  = (f[20] == "1");
        if (!f[22].empty()) { o.hasFilt = true; o.distFilt = stod(f[22]); }
        v.push_back(o);
    }
    return v;
}

// ---------- 画布 ----------
struct Canvas {
    Mat img;
    int L = 90, R = 40, Tp = 50, B = 70;
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;

    Canvas(int W, int H) : img(H, W, CV_8UC3, Scalar(255, 255, 255)) {}

    int px(double x) const {
        double w = img.cols - L - R;
        return L + (int)std::lround((x - x0) / (x1 - x0) * w);
    }
    int py(double y) const {
        double h = img.rows - Tp - B;
        return img.rows - B - (int)std::lround((y - y0) / (y1 - y0) * h);
    }
    void axes(const char* title, const char* xl, const char* yl, int yTicks) {
        rectangle(img, Point(L, Tp), Point(img.cols - R, img.rows - B), Scalar(0, 0, 0), 1);
        for (int i = 0; i <= yTicks; ++i) {
            double v = y0 + (y1 - y0) * i / yTicks;
            int yy = py(v);
            line(img, Point(L, yy), Point(img.cols - R, yy), Scalar(225, 225, 225), 1);
            char b[32];
            snprintf(b, sizeof(b), "%.2f", v);
            putText(img, b, Point(6, yy + 5), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(60, 60, 60), 1);
        }
        for (int i = 0; i <= 10; ++i) {
            double v = x0 + (x1 - x0) * i / 10;
            int xx = px(v);
            line(img, Point(xx, Tp), Point(xx, img.rows - B), Scalar(240, 240, 240), 1);
            char b[32];
            snprintf(b, sizeof(b), "%.1f", v);
            putText(img, b, Point(xx - 14, img.rows - B + 22), FONT_HERSHEY_SIMPLEX, 0.45,
                    Scalar(60, 60, 60), 1);
        }
        putText(img, title, Point(L, 30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 0), 2);
        putText(img, xl, Point(img.cols / 2 - 40, img.rows - 20), FONT_HERSHEY_SIMPLEX, 0.55,
                Scalar(0, 0, 0), 1);
        putText(img, yl, Point(8, Tp - 12), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
    }
    void polyline(const vector<Point>& ps, Scalar c, int th = 2) {
        for (size_t i = 1; i < ps.size(); ++i) line(img, ps[i - 1], ps[i], c, th, LINE_AA);
    }
};

Scalar plateColor(const string& p) {
    if (p == "minus")  return Scalar(200, 80, 0);     // 蓝
    if (p == "middle") return Scalar(0, 150, 0);      // 绿
    if (p == "plus")   return Scalar(0, 0, 210);      // 红
    return Scalar(120, 120, 120);
}

void buildBasis(const Vec3d& a, Vec3d& e0, Vec3d& e90) {
    Vec3d X(1, 0, 0), pr = X - a * X.dot(a);
    if (norm(pr) < 1e-6) { Vec3d Z(0, 0, 1); pr = Z - a * Z.dot(a); }
    e0 = pr / norm(pr);
    e90 = a.cross(e0);
}

double wrapPi(double x) {
    while (x >=  CV_PI) x -= 2 * CV_PI;
    while (x <  -CV_PI) x += 2 * CV_PI;
    return x;
}

}  // namespace

// ---------- 图①：各板径向角 ----------
static bool figRadial(const vector<StRow>& st, const vector<ObsRow>& obs) {
    map<int, const StRow*> byFrame;
    for (auto& s : st) byFrame[s.frame] = &s;

    struct Pt3 { double t; double phi; string plate; };
    vector<Pt3> pts;
    for (auto& o : obs) {
        if (!o.usedState || o.plate == "unknown") continue;
        auto it = byFrame.find(o.frame);
        if (it == byFrame.end()) continue;
        const StRow* s = it->second;
        Vec3d e0, e90;
        buildBasis(s->a, e0, e90);
        Vec3d d = o.tvec - s->C;
        pts.push_back({o.t, wrapPi(atan2(d.dot(e90), d.dot(e0))), o.plate});
    }
    if (pts.empty()) return false;
    sort(pts.begin(), pts.end(), [](const Pt3& a, const Pt3& b) { return a.t < b.t; });

    Canvas c(1400, 700);
    c.x0 = 0; c.x1 = pts.back().t;
    c.y0 = -CV_PI; c.y1 = CV_PI;
    c.axes("radial angle of each plate (rad, wrapped to [-pi,pi))",
           "time (s)", "angle (rad)", 4);

    // 换板位置
    for (size_t i = 1; i < pts.size(); ++i)
        if (pts[i].plate != pts[i - 1].plate) {
            int xx = c.px(pts[i].t);
            for (int y = c.Tp; y < c.img.rows - c.B; y += 14)
                line(c.img, Point(xx, y), Point(xx, min(y + 7, c.img.rows - c.B)),
                     Scalar(180, 180, 180), 1);
        }

    // 分色画线（板号变化、时间断档、跨 ±pi 回绕处都断开）
    for (size_t i = 1; i < pts.size(); ++i) {
        if (pts[i].plate != pts[i - 1].plate) continue;
        if (pts[i].t - pts[i - 1].t > 0.2) continue;
        if (fabs(pts[i].phi - pts[i - 1].phi) > CV_PI) continue;   // 回绕，不连线
        line(c.img, Point(c.px(pts[i - 1].t), c.py(pts[i - 1].phi)),
             Point(c.px(pts[i].t), c.py(pts[i].phi)), plateColor(pts[i].plate), 2, LINE_AA);
    }

    // 图例
    int ly = 60;
    for (const char* nm : {"minus", "middle", "plus"}) {
        rectangle(c.img, Point(c.img.cols - 150, ly - 10), Point(c.img.cols - 130, ly + 2),
                  plateColor(nm), -1);
        putText(c.img, nm, Point(c.img.cols - 122, ly + 2), FONT_HERSHEY_SIMPLEX, 0.5,
                Scalar(0, 0, 0), 1);
        ly += 26;
    }
    return imwrite("output/fig_radial.png", c.img);
}

// ---------- 图②：整体 theta 与 omega ----------
static bool figThetaOmega(const vector<StRow>& st) {
    if (st.empty()) return false;
    double tmax = st.back().t;
    double thMin = 1e9, thMax = -1e9, wMin = 1e9, wMax = -1e9;
    for (auto& s : st) {
        thMin = min(thMin, s.theta); thMax = max(thMax, s.theta);
        wMin = min(wMin, s.omega);   wMax = max(wMax, s.omega);
    }
    if (thMax - thMin < 1e-6) { thMax += 1; thMin -= 1; }
    if (wMax - wMin < 1e-6)   { wMax += 1; wMin -= 1; }

    Canvas c(1400, 900);
    // 上半：theta
    Mat top = c.img(Rect(0, 0, c.img.cols, 450)).clone();
    {
        Canvas c1(1400, 450);
        c1.x0 = 0; c1.x1 = tmax; c1.y0 = thMin; c1.y1 = thMax;
        c1.axes("overall rotation angle theta (rad)", "time (s)", "theta (rad)", 5);
        vector<Point> ps;
        for (auto& s : st) ps.push_back(Point(c1.px(s.t), c1.py(s.theta)));
        c1.polyline(ps, Scalar(0, 0, 220), 2);
        c1.img.copyTo(c.img(Rect(0, 0, c.img.cols, 450)));
    }
    {
        Canvas c2(1400, 450);
        c2.x0 = 0; c2.x1 = tmax; c2.y0 = wMin; c2.y1 = wMax;
        c2.axes("overall angular velocity omega (rad/s)", "time (s)", "omega (rad/s)", 5);
        vector<Point> ps;
        for (auto& s : st) ps.push_back(Point(c2.px(s.t), c2.py(s.omega)));
        c2.polyline(ps, Scalar(180, 0, 180), 2);
        c2.img.copyTo(c.img(Rect(0, 450, c.img.cols, 450)));
    }
    return imwrite("output/fig_theta_omega.png", c.img);
}

// ---------- 图③：原始与滤波距离 ----------
static bool figDistance(const vector<ObsRow>& obs) {
    // 选样本最多的板
    map<string, int> cnt;
    for (auto& o : obs) if (o.usedDist && o.hasFilt) cnt[o.plate]++;
    if (cnt.empty()) return false;
    string best;
    int bestN = -1;
    for (auto& kv : cnt) if (kv.second > bestN) { bestN = kv.second; best = kv.first; }

    vector<const ObsRow*> sel;
    for (auto& o : obs) if (o.usedDist && o.plate == best) sel.push_back(&o);
    if (sel.empty()) return false;

    double dMin = 1e9, dMax = -1e9;
    for (auto* o : sel) {
        dMin = min(dMin, min(o->distRaw, o->distFilt));
        dMax = max(dMax, max(o->distRaw, o->distFilt));
    }
    double pad = max(0.02, (dMax - dMin) * 0.1);
    dMin -= pad; dMax += pad;

    Canvas c(1400, 700);
    c.x0 = 0; c.x1 = sel.back()->t;
    c.y0 = dMin; c.y1 = dMax;
    c.axes(("distance of plate \"" + best + "\": raw vs filtered (m)").c_str(),
           "time (s)", "distance (m)", 5);

    vector<Point> ra, fi;
    for (auto* o : sel) {
        ra.push_back(Point(c.px(o->t), c.py(o->distRaw)));
        fi.push_back(Point(c.px(o->t), c.py(o->distFilt)));
    }
    c.polyline(ra, Scalar(170, 170, 170), 1);
    c.polyline(fi, Scalar(0, 0, 220), 2);

    int ly = 60;
    line(c.img, Point(c.img.cols - 150, ly), Point(c.img.cols - 120, ly), Scalar(170, 170, 170), 1);
    putText(c.img, "raw", Point(c.img.cols - 112, ly + 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
    line(c.img, Point(c.img.cols - 150, ly + 26), Point(c.img.cols - 120, ly + 26), Scalar(0, 0, 220), 2);
    putText(c.img, "filtered", Point(c.img.cols - 112, ly + 31), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
    return imwrite("output/fig_distance.png", c.img);
}

// ---------- 图④：换板帧的角点与模型中心投影 ----------
static bool figProjection() {
    vector<StRow> st = loadStates();
    if (st.empty()) return false;

    // 找板号发生变化的第一帧
    int target = -1;
    for (size_t i = 1; i < st.size(); ++i) {
        if (st[i].plate != st[i - 1].plate &&
            st[i].segment == st[i - 1].segment &&
            st[i].t - st[i - 1].t <= 0.10) { target = st[i].frame; break; }
    }
    if (target < 0) target = st[st.size() / 2].frame;

    const StRow* s = nullptr;
    for (auto& r : st) if (r.frame == target) { s = &r; break; }
    if (!s) return false;

    VideoCapture cap("videos/outpost.avi");
    if (!cap.isOpened()) return false;
    cap.set(CAP_PROP_POS_FRAMES, target);
    Mat frame;
    if (!cap.read(frame)) return false;

    DetectResult det = detectArmors(frame);

    // 与 pose.cpp 一致的相机内参
    Mat K = (Mat_<double>(3, 3) << 1781.053454, 0, 510.5751561,
                                   0, 1781.686873, 472.9735763,
                                   0, 0, 1);
    Mat D = (Mat_<double>(1, 5) << -0.04420740074, -0.1081537096,
                                    -0.0006506219039, 0.0002357380215, 0.466737247);

    const double R = 0.275;
    const double H[3] = {-0.102, 0.0, 0.102};
    const double DA[3] = {-2.0 * CV_PI / 3.0, 0.0, 2.0 * CV_PI / 3.0};   // 映射 A
    const double DB[3] = { 2.0 * CV_PI / 3.0, 0.0, -2.0 * CV_PI / 3.0};  // 映射 B
    const double* D3 = (s->mapping == "A") ? DA : DB;

    Vec3d e0, e90;
    buildBasis(s->a, e0, e90);

    // 画检测到的角点
    for (auto& a : det.armors)
        for (int k = 0; k < 4; ++k)
            circle(frame, a.corners[k], 5, Scalar(0, 255, 255), 2);

    // 三层模型中心投影
    const char* nm[3] = {"minus", "middle", "plus"};
    for (int k = 0; k < 3; ++k) {
        double ang = s->theta + D3[k];
        Vec3d P = s->C + s->a * H[k] + (e0 * cos(ang) + e90 * sin(ang)) * R;
        vector<Point3d> obj{P};
        vector<Point2d> img;
        projectPoints(obj, Mat::zeros(3, 1, CV_64F), Mat::zeros(3, 1, CV_64F), K, D, img);
        Point p((int)lround(img[0].x), (int)lround(img[0].y));
        if (p.x < 0 || p.y < 0 || p.x >= frame.cols || p.y >= frame.rows) continue;
        circle(frame, p, 9, plateColor(nm[k]), -1);
        putText(frame, nm[k], p + Point(12, -8), FONT_HERSHEY_SIMPLEX, 0.6,
                plateColor(nm[k]), 2);
    }

    char buf[128];
    snprintf(buf, sizeof(buf), "frame %d  theta=%.3f rad  omega=%.3f rad/s",
             s->frame, s->theta, s->omega);
    putText(frame, buf, Point(20, 40), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);

    return imwrite("output/fig_projection.png", frame);
}

int writeFigures() {
    vector<StRow>  st  = loadStates();
    vector<ObsRow> obs = loadObs();
    if (st.empty() || obs.empty()) {
        printf("缺少 states.csv 或 observations.csv，先运行 all\n");
        return -1;
    }
    printf("载入 valid 状态 %zu 条，观测 %zu 条\n", st.size(), obs.size());

    bool a = figRadial(st, obs);
    bool b = figThetaOmega(st);
    bool c = figDistance(obs);
    bool d = figProjection();

    printf("fig_radial.png      %s\n", a ? "OK" : "失败");
    printf("fig_theta_omega.png %s\n", b ? "OK" : "失败");
    printf("fig_distance.png    %s\n", c ? "OK" : "失败");
    printf("fig_projection.png  %s\n", d ? "OK" : "失败");
    return (a && b && c && d) ? 0 : -1;
}
