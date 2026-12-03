#include "postproc.h"
#include "estimator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using namespace cv;

namespace {

struct Row {
    int         frame_id = 0;
    double      time_s = 0.0;
    int         candidate_id = 0;
    Point2f     corners[4];
    Point2f     center;
    string      plate_id = "unknown";
    bool        pnp_valid = false;
    Vec3d       tvec{0, 0, 0};
    double      reproj = 0.0;
    double      distance_raw = 0.0;
    int         used_state = 0;
    int         used_dist = 0;
    bool        has_filt = false;
    double      filt = 0.0;
    string      reason;
};

bool loadRows(const char* path, vector<Row>& rows) {
    ifstream in(path);
    if (!in.is_open()) return false;
    string line;
    getline(in, line);                 // 表头
    while (getline(in, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        vector<string> f;
        string t;
        while (getline(ss, t, ',')) f.push_back(t);
        if (f.size() < 23) continue;

        Row r;
        r.frame_id     = stoi(f[0]);
        r.time_s       = stod(f[1]);
        r.candidate_id = stoi(f[2]);
        for (int k = 0; k < 4; ++k) {
            r.corners[k].x = (float)stod(f[3 + 2 * k]);
            r.corners[k].y = (float)stod(f[4 + 2 * k]);
        }
        r.center.x = (float)stod(f[11]);
        r.center.y = (float)stod(f[12]);
        r.pnp_valid = (f[14] == "1");
        if (r.pnp_valid) {
            r.tvec        = Vec3d(stod(f[15]), stod(f[16]), stod(f[17]));
            r.reproj      = stod(f[18]);
            r.distance_raw = stod(f[21]);
        }
        rows.push_back(r);
    }
    return true;
}

}  // namespace

int postProcessObservations(const char* inPath, const char* outPath,
                            const char* statesPath, int maskStart, int maskEnd) {
    vector<Row> rows;
    if (!loadRows(inPath, rows)) {
        printf("读不到 %s\n", inPath);
        return -1;
    }
    printf("载入候选 %zu 条\n", rows.size());

    // 供状态估计用的观测（只要 pnp_valid）
    vector<Observation> obs;
    obs.reserve(rows.size());
    for (auto& r : rows) {
        if (!r.pnp_valid) continue;
        Observation o;
        o.frame_id  = r.frame_id;
        o.time_s    = r.time_s;
        o.center_px = Point2d(r.center.x, r.center.y);
        o.tvec      = r.tvec;
        o.reproj    = r.reproj;
        obs.push_back(o);
    }
    stable_sort(obs.begin(), obs.end(),
                [](const Observation& a, const Observation& b) { return a.time_s < b.time_s; });

    int maxFrame = 0;
    for (auto& r : rows) maxFrame = max(maxFrame, r.frame_id);

    // ---- 逐帧滚动拟合，得到当帧可用的 C、a（因果，只用当前及历史观测）
    const int WIN = 240, STRIDE = 30;
    const double H_SPAN = 0.051;      // 判定属于某一层的半宽，m
    const double ALPHA  = 0.10;       // 视频侧 EWMA 系数

    vector<Vec3d> Cof(maxFrame + 1), Aof(maxFrame + 1);
    vector<char>  okOf(maxFrame + 1, 0);

    // 逐帧因果拟合（与 states 模式共用同一份实现）
    vector<StateFit> fits = causalFits(obs, maxFrame, WIN, STRIDE);
    for (int f = 0; f <= maxFrame; ++f) {
        if (!fits[f].ok) continue;
        Cof[f] = fits[f].C;
        Aof[f] = fits[f].a;
        okOf[f] = 1;
    }

    // ---- 逐帧分配板号
    const char* name[3] = {"minus", "middle", "plus"};
    auto maskedFrame = [&](int f) {
        return (maskStart >= 0 && f >= maskStart && f < maskEnd);
    };
    const double target[3] = {-0.102, 0.0, 0.102};
    int cntPlate[3] = {0, 0, 0}, cntUnknown = 0;

    for (auto& r : rows) {
        int f = r.frame_id;
        if (maskedFrame(f)) { r.plate_id = "unknown"; continue; }   // 屏蔽帧不参与关联
        if (!r.pnp_valid || !okOf[f]) { r.plate_id = "unknown"; ++cntUnknown; continue; }

        double h = (r.tvec - Cof[f]).dot(Aof[f]);
        int best = -1;
        double bestD = 1e9;
        for (int k = 0; k < 3; ++k) {
            double d = fabs(h - target[k]);
            if (d < bestD) { bestD = d; best = k; }
        }
        if (bestD <= H_SPAN) { r.plate_id = name[best]; cntPlate[best]++; }
        else                 { r.plate_id = "unknown"; ++cntUnknown; }
    }

    // 读取 states.csv，只有状态为 valid 的帧，其候选才算“参与状态估计”
    vector<char> validFrame(maxFrame + 1, 0);
    {
        ifstream st(statesPath);
        if (st.is_open()) {
            string line;
            getline(st, line);
            while (getline(st, line)) {
                if (line.empty()) continue;
                size_t c1 = line.find(',');
                size_t c2 = line.find(',', c1 + 1);
                size_t c3 = line.find(',', c2 + 1);
                if (c1 == string::npos || c3 == string::npos) continue;
                int  f = stoi(line.substr(0, c1));
                string status = line.substr(c2 + 1, c3 - c2 - 1);
                if (f >= 0 && f <= maxFrame && status == "valid") validFrame[f] = 1;
            }
        } else {
            printf("提示：未找到 states.csv，used_for_state 将全部置 0\n");
        }
    }

    // ---- 每帧每板选一个候选：状态估计与距离滤波分别选重投影误差最小者
    // 按 (frame, plate) 分组
    vector<int> idx(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) idx[i] = (int)i;
    stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (rows[a].frame_id != rows[b].frame_id) return rows[a].frame_id < rows[b].frame_id;
        return rows[a].plate_id < rows[b].plate_id;
    });

    // 独立 EWMA 状态，按板分开
    bool   fInit[3] = {false, false, false};
    double fVal[3]  = {0, 0, 0};
    int    filtN[3] = {0, 0, 0};

    size_t p = 0;
    while (p < idx.size()) {
        int f = rows[idx[p]].frame_id;
        string plate = rows[idx[p]].plate_id;

        // 找出本帧本板的所有候选
        size_t q = p;
        int best = -1;
        while (q < idx.size() && rows[idx[q]].frame_id == f &&
               rows[idx[q]].plate_id == plate) {
            int ri = idx[q];
            if (rows[ri].pnp_valid && (best < 0 || rows[ri].reproj < rows[best].reproj))
                best = ri;
            ++q;
        }

        if (plate != "unknown" && best >= 0) {
            int k = (plate == "minus") ? 0 : (plate == "middle" ? 1 : 2);
            rows[best].used_state = validFrame[f] ? 1 : 0;
            rows[best].used_dist  = 1;

            // 视频侧滤波：同一种 EWMA，初始化 y[0]=x[0]
            double x = rows[best].distance_raw;
            if (!fInit[k]) { fVal[k] = x; fInit[k] = true; }
            else           { fVal[k] = ALPHA * x + (1.0 - ALPHA) * fVal[k]; }
            rows[best].has_filt = true;
            rows[best].filt = fVal[k];
            ++filtN[k];
        }
        p = q;
    }

    // ---- 写回
    ofstream out(outPath);
    if (!out.is_open()) { printf("无法写入 %s\n", outPath); return -1; }
    out << "frame_id,time_s,candidate_id,"
           "corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,"
           "corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,"
           "center_u_px,center_v_px,plate_id,pnp_valid,"
           "tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,"
           "used_for_state,used_for_distance_filter,"
           "distance_raw_m,distance_filtered_m,reason\n";

    for (auto& r : rows) {
        if (maskedFrame(r.frame_id)) continue;   // 屏蔽帧不写候选记录
        char line[512];
        char f14[16];
        snprintf(f14, sizeof(f14), "%.6f", r.filt);

        string tail;
        if (r.pnp_valid) {
            tail = to_string(r.used_state) + "," + to_string(r.used_dist) + ","
                 + to_string(r.distance_raw) + ","
                 + (r.has_filt ? f14 : string("")) + "," + r.reason;
        } else {
            tail = "0,0,,," + r.reason;
        }

        snprintf(line, sizeof(line),
                 "%d,%.6f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s,%d,",
                 r.frame_id, r.time_s, r.candidate_id,
                 r.corners[0].x, r.corners[0].y,
                 r.corners[1].x, r.corners[1].y,
                 r.corners[2].x, r.corners[2].y,
                 r.corners[3].x, r.corners[3].y,
                 r.center.x, r.center.y,
                 r.plate_id.c_str(), r.pnp_valid ? 1 : 0);
        out << line;

        if (r.pnp_valid) {
            char num[160];
            snprintf(num, sizeof(num), "%.6f,%.6f,%.6f,%.6f,",
                     r.tvec[0], r.tvec[1], r.tvec[2], r.reproj);
            out << num;
        } else {
            out << ",,,,";
        }
        out << tail << "\n";
    }
    out.close();

    printf("板号统计: minus %d  middle %d  plus %d  unknown %d\n",
           cntPlate[0], cntPlate[1], cntPlate[2], cntUnknown);
    printf("进入距离滤波: minus %d  middle %d  plus %d\n", filtN[0], filtN[1], filtN[2]);
    printf("已写出 %s\n", outPath);
    return 0;
}
