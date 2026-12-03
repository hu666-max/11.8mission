#include "report.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

namespace {

// states.csv 的一行
struct StateRow {
    int    frame_id = 0;
    double time_s = 0.0;
    string status;
    int    segment_id = 0;
    string plate;              // valid 行才有
    string mapping = "B";      // 本次运行锁定的相位映射
    double theta = 0.0;
    double omega = 0.0;
    Vec3d  C{0, 0, 0};
    Vec3d  a{0, 0, 0};
    bool   valid() const { return status == "valid"; }
};

// observations.csv 中 used_for_state=1 的行
struct UsedObs {
    int    frame_id = 0;
    string plate;
    Vec3d  tvec{0, 0, 0};
};

// 题目给定：半径与三层轴向偏移
const double R = 0.275;
const double H[3] = {-0.102, 0.0, 0.102};

// 程序选定的相位映射为 B：minus = +2pi/3，plus = -2pi/3
// 两种相位映射：B 为默认，A 与之相反
const double DELTA[3]   = { 2.0 * CV_PI / 3.0, 0.0, -2.0 * CV_PI / 3.0 };   // B
const double DELTA_A[3] = {-2.0 * CV_PI / 3.0, 0.0,  2.0 * CV_PI / 3.0 };   // A

int plateIndex(const string& s) {
    if (s == "minus")  return 0;
    if (s == "middle") return 1;
    if (s == "plus")   return 2;
    return -1;
}

vector<string> splitCsv(const string& line) {
    vector<string> f;
    stringstream ss(line);
    string t;
    while (getline(ss, t, ',')) f.push_back(t);
    return f;
}

bool loadStates(const string& path, vector<StateRow>& v) {
    ifstream in(path);
    if (!in.is_open()) return false;
    string line;
    getline(in, line);                       // 表头
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f = splitCsv(line);
        // 无效行末尾字段为空，切分后 token 会变少，补齐到 13 个再取
        while (f.size() < 13) f.push_back("");

        StateRow r;
        r.frame_id   = stoi(f[0]);
        r.time_s     = stod(f[1]);
        r.status     = f[2];
        if (r.valid()) {
            r.segment_id = stoi(f[3]);
            r.plate      = f[4];
            r.mapping    = (f.size() > 13 && !f[13].empty()) ? f[13] : "B";
            r.C = Vec3d(stod(f[5]), stod(f[6]), stod(f[7]));
            r.a = Vec3d(stod(f[8]), stod(f[9]), stod(f[10]));
            r.theta = stod(f[11]);
            r.omega = stod(f[12]);
        }
        v.push_back(r);
    }
    return true;
}

bool loadUsedObs(const string& path, vector<UsedObs>& v) {
    ifstream in(path);
    if (!in.is_open()) return false;
    string line;
    getline(in, line);
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f = splitCsv(line);
        if (f.size() < 23) continue;
        if (f[19] != "1") continue;          // used_for_state
        UsedObs o;
        o.frame_id = stoi(f[0]);
        o.plate    = f[13];
        o.tvec     = Vec3d(stod(f[15]), stod(f[16]), stod(f[17]));
        v.push_back(o);
    }
    return true;
}

// 由 axis 重建 e0、e90（题目第 48 行的定义）
void buildBasis(const Vec3d& a, Vec3d& e0, Vec3d& e90) {
    Vec3d X(1, 0, 0);
    Vec3d pr = X - a * X.dot(a);
    if (norm(pr) < 1e-6) {
        Vec3d Z(0, 0, 1);
        pr = Z - a * Z.dot(a);
    }
    e0 = pr / norm(pr);
    e90 = a.cross(e0);
}

void reportCoverage(const vector<StateRow>& v, ostream& os) {
    int nValid = 0;
    for (auto& r : v) if (r.valid()) ++nValid;
    os << "=== 状态估计覆盖率 ===\n";
    os << "有效帧数 " << nValid << " / 解码总帧数 " << v.size()
       << " = " << (100.0 * nValid / v.size()) << " %\n\n";
    printf("覆盖率: %d / %zu = %.1f%%\n", nValid, v.size(), 100.0 * nValid / v.size());
}

void reportHandover(const vector<StateRow>& v, ostream& os) {
    os << "=== 板间交接样例 ===\n";
    int found = -1;
    for (size_t i = 1; i < v.size(); ++i) {
        if (!v[i].valid() || !v[i - 1].valid()) continue;
        if (v[i].plate == v[i - 1].plate) continue;
        if (v[i].segment_id != v[i - 1].segment_id) continue;
        if (v[i].time_s - v[i - 1].time_s > 0.10) continue;
        found = (int)i;
        break;
    }
    if (found < 0) {
        os << "未找到满足条件的交接（相邻 valid、板号不同、段号相同、间隔 <= 0.10 s）\n\n";
        printf("交接样例: 未找到\n");
        return;
    }
    const StateRow& A = v[found - 1];
    const StateRow& B = v[found];
    os << "交接: 帧 " << A.frame_id << " " << A.plate
       << " -> 帧 " << B.frame_id << " " << B.plate
       << "   间隔 " << (B.time_s - A.time_s) << " s"
       << "   段号 " << A.segment_id << "\n";
    os << "frame_id,primary_plate_id,theta_rad,omega_rad_s\n";
    for (int i = found - 1; i <= found; ++i)
        os << v[i].frame_id << ',' << v[i].plate << ','
           << v[i].theta << ',' << v[i].omega << '\n';
    os << '\n';
    printf("交接样例: 帧 %d %s -> 帧 %d %s\n",
           A.frame_id, A.plate.c_str(), B.frame_id, B.plate.c_str());
}

void reportRecovery(const vector<StateRow>& normal, const vector<StateRow>& masked, ostream& os) {
    const int MARK = 1260;
    auto firstValidAfter = [&](const vector<StateRow>& v) -> const StateRow* {
        for (auto& r : v) if (r.frame_id >= MARK && r.valid()) return &r;
        return nullptr;
    };
    const StateRow* fn = firstValidAfter(normal);
    const StateRow* fm = firstValidAfter(masked);

    // 屏蔽前最后一个 valid 的段号
    int segBefore = -1;
    for (auto& r : masked) {
        if (r.frame_id < 1200 && r.valid()) segBefore = r.segment_id;
    }

    os << "=== 屏蔽运行恢复表现 ===\n";
    if (fn) os << "基准运行首个有效帧 " << fn->frame_id << "  时间 " << fn->time_s
               << "  段号 " << fn->segment_id << "\n";
    else    os << "基准运行 1260 帧后无有效状态\n";
    if (fm) os << "屏蔽运行首个有效帧 " << fm->frame_id << "  时间 " << fm->time_s
               << "  段号 " << fm->segment_id << "\n";
    else    os << "屏蔽运行 1260 帧后未恢复\n";

    if (fn && fm) {
        os << "恢复时长 " << (fm->time_s - fn->time_s) << " s\n";
        os << "屏蔽前最后有效段号 " << segBefore
           << "  恢复后段号 " << fm->segment_id
           << "  " << (fm->segment_id == segBefore ? "沿用原段" : "重新初始化") << "\n";
        printf("恢复: 基准 %d -> 屏蔽 %d, 时长 %.3f s, 段号 %d/%d\n",
               fn->frame_id, fm->frame_id, fm->time_s - fn->time_s, segBefore, fm->segment_id);
    }
    os << '\n';
}

void reportCompare(const vector<StateRow>& normal, const vector<StateRow>& masked,
                   int f0, int f1, ostream& os) {
    os << "=== 第 " << f0 << "~" << f1 << " 帧两次运行对照 ===\n";
    os << "frame_id,status_normal,status_masked\n";
    size_t j = 0;
    int cnt = 0;
    for (auto& r : normal) {
        if (r.frame_id < f0 || r.frame_id > f1) continue;
        while (j < masked.size() && masked[j].frame_id < r.frame_id) ++j;
        const string& sm = (j < masked.size() && masked[j].frame_id == r.frame_id)
                         ? masked[j].status : string("N/A");
        os << r.frame_id << ',' << r.status << ',' << sm << '\n';
        ++cnt;
    }
    os << "共 " << cnt << " 帧\n\n";
    printf("对照表: %d 帧\n", cnt);
}

void reportResidual(const vector<UsedObs>& obs, const vector<StateRow>& v, ostream& os) {
    // 帧号 -> 状态
    vector<const StateRow*> byFrame(v.size() ? v.back().frame_id + 1 : 0, nullptr);
    for (auto& r : v) {
        if (!r.valid()) continue;
        if (r.frame_id >= 0 && r.frame_id < (int)byFrame.size())
            byFrame[r.frame_id] = &r;
    }

    vector<double> res;
    int skipped = 0;
    for (auto& o : obs) {
        if (o.frame_id < 0 || o.frame_id >= (int)byFrame.size()) { ++skipped; continue; }
        const StateRow* s = byFrame[o.frame_id];
        if (!s) { ++skipped; continue; }
        int li = plateIndex(o.plate);
        if (li < 0) { ++skipped; continue; }

        Vec3d e0, e90;
        buildBasis(s->a, e0, e90);
        double ang = s->theta + ((s->mapping == "A") ? DELTA_A[li] : DELTA[li]);
        Vec3d P = s->C + s->a * H[li]
                + (e0 * cos(ang) + e90 * sin(ang)) * R;
        res.push_back(norm(o.tvec - P));
    }

    os << "=== 模型拟合残差 ===\n";
    if (res.empty()) {
        os << "无可用样本\n\n";
        return;
    }
    vector<double> t = res;
    sort(t.begin(), t.end());
    double med = (t.size() % 2) ? t[t.size() / 2]
                                : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
    double mean = 0;
    for (double x : res) mean += x;
    mean /= res.size();

    int nValid = 0;
    for (auto& r : v) if (r.valid()) ++nValid;

    os << "残差中位数 " << med << " m\n";
    os << "残差平均值 " << mean << " m\n";
    os << "参与计算的观测数 " << res.size() << "\n";
    os << "有效状态帧数 " << nValid << "\n";
    os << "跳过（无状态或板号未知） " << skipped << " 条\n\n";
    printf("残差中位数 %.4f m  样本 %zu\n", med, res.size());
}

}  // namespace

int writeReport() {
    vector<StateRow> normal, masked;
    vector<UsedObs>  used;

    if (!loadStates("output/states.csv", normal)) {
        printf("读不到 output/states.csv\n");
        return -1;
    }
    if (!loadStates("output/states_masked.csv", masked)) {
        printf("读不到 output/states_masked.csv，恢复对照将跳过\n");
    }
    if (!loadUsedObs("output/observations.csv", used)) {
        printf("读不到 output/observations.csv\n");
        return -1;
    }
    printf("载入 states %zu 行，masked %zu 行，used 观测 %zu 条\n",
           normal.size(), masked.size(), used.size());

    ofstream os("output/verify_report.txt");
    if (!os.is_open()) {
        printf("无法写入 output/verify_report.txt\n");
        return -1;
    }

    reportCoverage(normal, os);
    reportHandover(normal, os);
    if (!masked.empty()) {
        reportRecovery(normal, masked, os);
        reportCompare(normal, masked, 1080, 1379, os);
    }
    reportResidual(used, normal, os);
    os.close();

    printf("已写出 output/verify_report.txt\n");
    return 0;
}
