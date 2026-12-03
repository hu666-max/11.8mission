#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>
#include "armor.h"
#include "pose.h"
#include "writer.h"
#include "estimator.h"
#include "filter_test.h"
#include "postproc.h"
#include "report.h"
#include "figure.h"
#include <fstream>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <set>

using namespace std;
using namespace cv;

// 四角点算术平均，题目要求的 center_u_px / center_v_px
static Point2f cornerMean(const ArmorPlate& a) {
    return Point2f((a.corners[0].x + a.corners[1].x + a.corners[2].x + a.corners[3].x) / 4.0f,
                   (a.corners[0].y + a.corners[1].y + a.corners[2].y + a.corners[3].y) / 4.0f);
}

// 静态图片模式
static int runImage(const string& path) {
    Mat image = imread(path);
    if (image.empty()) {
        cout << "未读出图片: " << path << endl;
        return -1;
    }
    cout << "图片 " << image.cols << "x" << image.rows << endl;

    DetectResult r = detectArmors(image);
    cout << "灯条候选 " << r.bars.size() << " 个，装甲板候选 " << r.armors.size() << " 个" << endl;

    Mat vis = drawArmors(image, r.bars, r.armors);
    imwrite("output/result2.png", vis);
    return 0;
}

// 视频模式：逐帧检测，写 observations.csv 与结果视频
static int runVideo(const string& path, int maxFrames) {
    VideoCapture cap(path);
    if (!cap.isOpened()) {
        cout << "未读取到视频: " << path << endl;
        return -1;
    }

    const int w     = (int)cap.get(CAP_PROP_FRAME_WIDTH);
    const int h     = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
    double    fps   = cap.get(CAP_PROP_FPS);
    const int total = (int)cap.get(CAP_PROP_FRAME_COUNT);

    // 题目要求：读不到有效帧率时用参考帧率 119.997728 并注明
    if (!(fps > 1.0)) {
        fps = 119.997728;
        cout << "警告：未能读取有效帧率，改用参考帧率 119.997728" << endl;
    }
    cout << "分辨率 " << w << "x" << h << "  fps " << fps << "  总帧数 " << total << endl;

    VideoWriter writer("output/result.avi", VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, Size(w, h));
    if (!writer.isOpened()) {
        cout << "结果视频无法创建（检查 output 目录是否存在）" << endl;
        return -1;
    }

    ObservationWriter obsWriter;
    if (!obsWriter.open("output/observations.csv")) {
        cout << "无法创建 observations.csv" << endl;
        return -1;
    }

    const bool show = (maxFrames <= 0);

    Mat frame;
    int frame_id = 0;
    int written  = 0;
    int hit_frames = 0;
    int hit_armors = 0;
    const std::set<int> dumpFrames = {0, 1, 616, 1817, 2816, 3891};

    while (cap.read(frame)) {
        DetectResult r = detectArmors(frame);

        // 候选编号：先 center_u_px 升序，再 center_v_px，并列保持检测顺序
        stable_sort(r.armors.begin(), r.armors.end(),
                    [](const ArmorPlate& a, const ArmorPlate& b) {
                        Point2f ca = cornerMean(a), cb = cornerMean(b);
                        if (fabs(ca.x - cb.x) > 0.5f) return ca.x < cb.x;
                        return ca.y < cb.y;
                    });

        Mat vis = drawArmors(frame, r.bars, r.armors);

        for (size_t i = 0; i < r.armors.size(); ++i) {
            const ArmorPlate& A = r.armors[i];
            PoseResult p = solvePose(A.corners);
            bool ok = p.ok
                   && std::isfinite(p.tvec[0])
                   && std::isfinite(p.tvec[1])
                   && std::isfinite(p.tvec[2])
                   && p.tvec[2] > 0;

            if (ok) {
                bool suspicious = (p.reprojErr > 3.0);
                for (int k = 0; k < 4; ++k)
                    circle(vis, p.reprojPoints[k], 4,
                           suspicious ? Scalar(0, 0, 255) : Scalar(0, 255, 0), 2);
                char buf[64];
                snprintf(buf, sizeof(buf), "#%zu d=%.2fm%s", i, p.distance, suspicious ? "?" : "");
                putText(vis, buf, A.center, FONT_HERSHEY_SIMPLEX, 0.5,
                        suspicious ? Scalar(0, 0, 255) : Scalar(0, 255, 0), 2);
            }

            ObservationRecord rec;
            rec.frame_id     = (int)frame_id;
            rec.time_s       = frame_id / fps;
            rec.candidate_id = (int)i;
            for (int k = 0; k < 4; ++k) rec.corners[k] = A.corners[k];
            rec.center       = cornerMean(A);
            rec.plate_id     = "unknown";
            rec.pnp_valid    = ok;
            rec.tvec         = p.tvec;
            rec.reproj       = p.reprojErr;
            rec.distance_raw = p.distance;
            rec.reason       = ok ? "" : "pnp_failed";
            obsWriter.write(rec);
        }

        if (dumpFrames.count((int)frame_id)) {
            char name[128];
            snprintf(name, sizeof(name), "output/verify_%04d.png", (int)frame_id);
            imwrite(name, vis);
            printf("已保存验证图: %s\n", name);
        }

        writer.write(vis);
        ++written;

        if (!r.armors.empty()) {
            ++hit_frames;
            hit_armors += (int)r.armors.size();
        }

        if (show) {
            imshow("out", vis);
            if (waitKey(1) == 'q') break;
        }

        ++frame_id;
        if (frame_id % 100 == 0)
            cout << "已处理 " << frame_id << " 帧，命中 " << hit_frames << " 帧" << endl;

        if (maxFrames > 0 && frame_id >= maxFrames) break;
    }

    obsWriter.close();
    writer.release();

    cout << "读入 " << frame_id << " 帧，写出 " << written
         << " 帧，命中 " << hit_frames << " 帧" << endl;
    if (frame_id < total)
        cout << "注意：视频总帧数 " << total
             << "，实际只处理了 " << frame_id << " 帧" << endl;

    return 0;
}

// 深度核对与敏感性实验
static int runAnalysis() {
    const double fx = 1781.053454;
    const double W0 = 0.135;
    const int frames[] = {1, 1817, 4209};

    VideoCapture cap("videos/outpost.avi");
    if (!cap.isOpened()) return -1;

    printf("%-6s %-4s %8s %9s %8s %9s %8s\n",
           "帧号", "候选", "p(px)", "Z_rough", "tz", "相对差异", "重投影");
    printf("----------------------------------------------------------\n");

    for (int f : frames) {
        cap.set(CAP_PROP_POS_FRAMES, f);
        Mat frame;
        if (!cap.read(frame)) { printf("%-6d 读帧失败\n", f); continue; }

        DetectResult r = detectArmors(frame);
        if (r.armors.empty()) { printf("%-6d 无候选\n", f); continue; }

        int best = 0;
        for (size_t i = 1; i < r.armors.size(); ++i)
            if (contourArea(vector<Point2f>(r.armors[i].corners, r.armors[i].corners + 4)) >
                contourArea(vector<Point2f>(r.armors[best].corners, r.armors[best].corners + 4)))
                best = (int)i;

        const Point2f* c = r.armors[best].corners;
        double p = 0.5 * (norm(c[1] - c[0]) + norm(c[2] - c[3]));
        double Z_rough = fx * W0 / p;

        PoseResult base = solvePose(c);
        double rel = (base.tvec[2] - Z_rough) / Z_rough * 100.0;

        printf("%-6d %-4d %8.1f %9.3f %8.3f %8.1f%% %8.2f\n",
               f, best, p, Z_rough, base.tvec[2], rel, base.reprojErr);

        Point2f c2[4] = {c[0], c[1], c[2], c[3]};
        c2[0].x += 2.0f;
        PoseResult pert = solvePose(c2);
        printf("       [角点+2px]   tz %8.3f -> %8.3f  (%+.2f%%)   重投影 %.2f\n",
               base.tvec[2], pert.tvec[2],
               (pert.tvec[2] - base.tvec[2]) / base.tvec[2] * 100.0, pert.reprojErr);

        PoseResult wide = solvePose(c, W0 * 1.05, 0.056);
        printf("       [宽度+5%%]    tz %8.3f -> %8.3f  (%+.2f%%)   重投影 %.2f\n",
               base.tvec[2], wide.tvec[2],
               (wide.tvec[2] - base.tvec[2]) / base.tvec[2] * 100.0, wide.reprojErr);
    }
    return 0;
}

// 状态估计：读 observations.csv，拟合 C、a、theta0、omega
static int runEstimate() {
    vector<Observation> obs = loadObservations("output/observations.csv");
    cout << "载入观测 " << obs.size() << " 条" << endl;
    if (obs.empty()) { cout << "没有观测，先跑 video 模式" << endl; return -1; }

    StateFit s = estimateState(obs, true);
    if (!s.ok) { cout << "拟合失败：样本不足或几何退化" << endl; return -1; }

    printf("\n--- 状态估计结果 ---\n");
    printf("C  = (%8.4f, %8.4f, %8.4f) m\n", s.C[0], s.C[1], s.C[2]);
    printf("a  = (%8.4f, %8.4f, %8.4f)   与 Y 轴夹角 %.2f 度\n",
           s.a[0], s.a[1], s.a[2], acos(min(1.0, fabs(s.a[1]))) * 180.0 / CV_PI);
    printf("theta0 = %+9.5f rad    omega = %+9.5f rad/s   周期 %.4f s\n",
           s.theta0, s.omega,
           (fabs(s.omega) > 1e-9) ? 2 * CV_PI / fabs(s.omega) : 0.0);
    printf("RMSE   = %.2f mm   N = %d\n", s.rmse * 1000, s.nObs);

    printf("\n--- 两种相位映射 ---\n");
    printf("映射 A RMSE = %8.2f mm\n", s.rmse_map[0] * 1000);
    printf("映射 B RMSE = %8.2f mm\n", s.rmse_map[1] * 1000);
    double lo = min(s.rmse_map[0], s.rmse_map[1]);
    double hi = max(s.rmse_map[0], s.rmse_map[1]);
    printf("比值 大/小 = %.3f  门槛 1/0.9 = 1.111  -> %s\n",
           (lo > 0) ? hi / lo : 0.0,
           s.mapping_decided ? "可判定" : "不可判定（association_uncertain）");
    if (s.mapping_decided) printf("采用映射 %c\n", s.mapping == 0 ? 'A' : 'B');

    printf("\n--- 诊断 ---\n");
    for (int k = 0; k < 3; ++k)
        printf("层%d 样本 %4d   圆心 (%7.4f, %7.4f, %7.4f)   自由拟合半径 %.4f m\n",
               k, s.layer_count[k],
               s.layer_center[k][0], s.layer_center[k][1], s.layer_center[k][2],
               s.layer_radius[k]);
    return 0;
}

// 状态序列：逐帧输出 states.csv（滑动窗口，只用当前及历史观测）
static int runStates(int maskStart, int maskEnd) {
    vector<Observation> obs = loadObservations("output/observations.csv");
    if (obs.empty()) { cout << "没有观测，先跑 video 模式" << endl; return -1; }
    stable_sort(obs.begin(), obs.end(),
                [](const Observation& a, const Observation& b) { return a.time_s < b.time_s; });

    int maxFrame = 0;
    for (auto& o : obs) maxFrame = max(maxFrame, o.frame_id);
    const int totalFrames = maxFrame + 1;

    VideoCapture cap("videos/outpost.avi");
    double fps = cap.isOpened() ? cap.get(CAP_PROP_FPS) : 0.0;
    if (!(fps > 1.0)) fps = 119.997728;

    vector<char> hasObs(totalFrames, 0);
    for (auto& o : obs) hasObs[o.frame_id] = 1;

    ofstream out("output/states.csv");
    out << "frame_id,time_s,state_status,segment_id,primary_plate_id,"
           "rotation_center_x_m,rotation_center_y_m,rotation_center_z_m,"
           "axis_x,axis_y,axis_z,theta_rad,omega_rad_s,phase_mapping\n";

    const int WIN = 240;
    const int STRIDE = 30;
    const char* plateName[3] = {"minus", "middle", "plus"};

    StateFit cur;
    bool have = false;
    double offset = 0.0;
    bool firstValid = true;
    int segment = 0, lastValidFrame = -1;
    int cnt[5] = {0, 0, 0, 0, 0};

    // 逐帧因果拟合（与 assoc 模式共用同一份实现）
    vector<StateFit> fits = causalFits(obs, totalFrames - 1, WIN, STRIDE);

    for (int f = 0; f < totalFrames; ++f) {
        const double t = f / fps;

        if (fits[f].ok && (!have || f % STRIDE == 0)) {
            const StateFit& s = fits[f];
            double thNew = s.theta0 + s.omega * (t - s.t0);
            if (have) offset = (cur.theta0 + cur.omega * (t - cur.t0) + offset) - thNew;
            cur = s;
            have = true;
        }

        const bool masked = (maskStart >= 0 && f >= maskStart && f < maskEnd);
        const char* status = nullptr;
        double thetaOut = 0.0;

        if (masked) {
            status = "masked";
        } else if (!have) {
            status = "initializing";
        } else if (!hasObs[f]) {
            status = "no_observation";
        } else if (!cur.mapping_decided) {
            status = "association_uncertain";
        } else {
            bool initOk = cur.layer_count[0] >= 10 && cur.layer_count[1] >= 10 && cur.layer_count[2] >= 10
                       && cur.phase_span[0] >= CV_PI / 2 && cur.phase_span[1] >= CV_PI / 2
                       && cur.phase_span[2] >= CV_PI / 2;
            if (!initOk) {
                status = "initializing";
            } else {
                // 当前帧的候选必须能判出板号，才算成功关联
                int li = -1;
                for (auto& o : obs) {
                    if (o.frame_id != f) continue;
                    double hp = (o.tvec - cur.C).dot(cur.a);
                    int k = 0;
                    double bd = fabs(hp + 0.102);
                    for (int j = 1; j < 3; ++j) {
                        double tg[3] = {-0.102, 0.0, 0.102};
                        double d = fabs(hp - tg[j]);
                        if (d < bd) { bd = d; k = j; }
                    }
                    if (bd <= 0.051) li = k;
                    break;
                }
                if (li < 0) {
                    status = "association_uncertain";
                } else {
                    status = "valid";
                    thetaOut = cur.theta0 + cur.omega * (t - cur.t0) + offset;
                    if (firstValid) {
                        double wrapped = atan2(sin(thetaOut), cos(thetaOut));
                        offset += wrapped - thetaOut;
                        thetaOut = wrapped;
                        firstValid = false;
                    }
                }
            }
        }

        if (strcmp(status, "valid") == 0) {
            // 只有长时间断档（>1 s）才视为重新初始化、开新段
            if (lastValidFrame >= 0 && (f - lastValidFrame) > (int)(fps * 1.0)) ++segment;
            lastValidFrame = f;
        }

        char line[512];
        if (strcmp(status, "valid") == 0) {
            int li = 1;
            for (auto& o : obs) {
                if (o.frame_id != f) continue;
                double hp = (o.tvec - cur.C).dot(cur.a);
                li = (hp < -0.051) ? 0 : (hp > 0.051 ? 2 : 1);
                break;
            }
            snprintf(line, sizeof(line),
                     "%d,%.6f,valid,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n",
                     f, t, segment, plateName[li],
                     cur.C[0], cur.C[1], cur.C[2],
                     cur.a[0], cur.a[1], cur.a[2], thetaOut, cur.omega,
                     cur.mapping == 0 ? "A" : "B");
            cnt[0]++;
        } else {
            snprintf(line, sizeof(line), "%d,%.6f,%s,,,,,,,,,,,\n", f, t, status);
            if (!strcmp(status, "initializing")) cnt[1]++;
            else if (!strcmp(status, "no_observation")) cnt[2]++;
            else if (!strcmp(status, "association_uncertain")) cnt[3]++;
            else cnt[4]++;
        }
        out << line;
    }
    out.close();

    int tot = cnt[0] + cnt[1] + cnt[2] + cnt[3] + cnt[4];
    printf("states.csv 写出 %d 行\n", tot);
    printf("  valid                 %5d  (%.1f%%)\n", cnt[0], 100.0 * cnt[0] / tot);
    printf("  initializing          %5d  (%.1f%%)\n", cnt[1], 100.0 * cnt[1] / tot);
    printf("  no_observation        %5d  (%.1f%%)\n", cnt[2], 100.0 * cnt[2] / tot);
    printf("  association_uncertain %5d  (%.1f%%)\n", cnt[3], 100.0 * cnt[3] / tot);
    printf("  masked                %5d  (%.1f%%)\n", cnt[4], 100.0 * cnt[4] / tot);
    return 0;
}

// 滤波测试：人工序列 + 滤波 + 三项指标
static int runFilterTest() {
    vector<double> obs = genObserved();
    vector<double> ref = genReference();
    vector<double> filt = filterAll(obs, 0.1);
    report(obs, ref, filt);
    return 0;
}

// 一键流水线：按正确顺序跑完全部阶段，产出全部交付文件
static int runAll() {
    namespace fs = std::filesystem;
    const fs::copy_options OW = fs::copy_options::overwrite_existing;

    printf("=== 1/7 视频处理：检测 + PnP → observations.csv ===\n");
    if (runVideo("videos/outpost.avi", 1000000) != 0) return -1;

    printf("\n=== 2/7 状态估计（正常运行）→ states.csv ===\n");
    if (runStates(-1, -1) != 0) return -1;
    fs::copy_file("output/states.csv", "output/states_normal.csv", OW);

    printf("\n=== 3/7 状态估计（屏蔽 1200~1259）→ states_masked.csv ===\n");
    if (runStates(1200, 1260) != 0) return -1;
    fs::copy_file("output/states.csv", "output/states_masked.csv", OW);
    fs::copy_file("output/states_normal.csv", "output/states.csv", OW);
    fs::remove("output/states_normal.csv");

    printf("\n=== 4/7 板号关联 + 距离滤波 → observations(_masked).csv ===\n");
    if (postProcessObservations("output/observations.csv",
                                "output/observations_filled.csv",
                                "output/states.csv") != 0) return -1;
    fs::copy_file("output/observations_filled.csv", "output/observations.csv", OW);
    fs::remove("output/observations_filled.csv");

    // 屏蔽运行：用 states_masked.csv 作状态来源，且 1200~1259 帧不写候选记录
    if (postProcessObservations("output/observations.csv",
                                "output/observations_masked.csv",
                                "output/states_masked.csv", 1200, 1260) != 0) return -1;

    printf("\n=== 5/7 滤波定量测试 → filter_test.csv ===\n");
    if (runFilterTest() != 0) return -1;

    printf("\n=== 6/7 验证统计 → verify_report.txt ===\n");
    if (writeReport() != 0) return -1;

    printf("\n=== 7/7 验证图表 → fig_*.png ===\n");
    return writeFigures();
}

int main(int argc, char** argv) {
    system("chcp 65001>nul");

    string mode = (argc > 1) ? argv[1] : "image";

    if (mode == "image")
        return runImage("image/outpost1_frame.png");

    if (mode == "video") {
        int maxFrames = (argc > 2) ? atoi(argv[2]) : 0;
        return runVideo("videos/outpost.avi", maxFrames);
    }
    if (mode == "pose") {
        Mat img = imread("image/outpost1_frame.png");
        DetectResult r = detectArmors(img);

        if (r.armors.empty()) { cout << "没检测到装甲板" << endl; return -1; }

        PoseResult p = solvePose(r.armors[0].corners);
        bool ok = p.ok
               && std::isfinite(p.tvec[0])
               && std::isfinite(p.tvec[1])
               && std::isfinite(p.tvec[2])
               && p.tvec[2] > 0;
        if (!ok) { cout << "solvePnP 失败" << endl; return -1; }

        cout << "tvec = (" << p.tvec[0] << ", " << p.tvec[1] << ", " << p.tvec[2] << ") m" << endl;
        cout << "rvec = (" << p.rvec[0] << ", " << p.rvec[1] << ", " << p.rvec[2] << ") rad" << endl;
        cout << "tz = " << p.tvec[2] << ", distance = " << p.distance << " m" << endl;
        cout << "重投影误差 = " << p.reprojErr << " px" << endl;
        return 0;
    }

    if (mode == "all")        return runAll();
    if (mode == "analysis")   return runAnalysis();
    if (mode == "estimate")   return runEstimate();
    if (mode == "filtertest") return runFilterTest();
    if (mode == "report")     return writeReport();
    if (mode == "figure")     return writeFigures();
    if (mode == "assoc") {
        // 用法：prog assoc [输出文件] [状态文件] [maskStart] [maskEnd]
        const char* in  = "output/observations.csv";
        const char* out = (argc > 2) ? argv[2] : "output/observations_filled.csv";
        const char* st  = (argc > 3) ? argv[3] : "output/states.csv";
        int ms = (argc > 4) ? atoi(argv[4]) : -1;
        int me = (argc > 5) ? atoi(argv[5]) : -1;
        return postProcessObservations(in, out, st, ms, me);
    }
    if (mode == "states") {
        int ms = (argc > 2) ? atoi(argv[2]) : -1;
        int me = (argc > 3) ? atoi(argv[3]) : -1;
        return runStates(ms, me);
    }

    cout << "用法：\n"
         << "  prog all              一键生成全部交付文件（约 3 分钟）\n"
         << "\n"
         << "  单阶段运行：\n"
         << "  prog video            处理整段视频并弹出窗口（按 q 退出）\n"
         << "  prog video 200        只处理前 200 帧，不弹窗，用于自检\n"
         << "  prog states           逐帧输出 states.csv\n"
         << "  prog states 1200 1260 屏蔽运行（1200~1259 标 masked）\n"
         << "  prog assoc            板号关联 + 距离滤波，写 observations.csv\n"
         << "  prog filtertest       滤波定量测试，写 filter_test.csv\n"
         << "\n"
         << "  自检工具：\n"
         << "  prog image            处理单张图片\n"
         << "  prog pose             单帧位姿\n"
         << "  prog analysis         深度核对与敏感性实验\n"
         << "  prog estimate         全局拟合诊断（C、a、RMSE、两种映射）\n";
    return 0;
}
