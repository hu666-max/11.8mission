#pragma once

// 后处理：给候选表补上 plate_id、used_for_state、
// used_for_distance_filter、distance_filtered_m 四列。
//   inPath      原始候选表（video 模式的输出）
//   outPath     写出路径
//   statesPath  用哪一份状态表（正常用 states.csv，屏蔽用 states_masked.csv）
//   maskStart/maskEnd  人工屏蔽区间 [maskStart, maskEnd)；屏蔽帧不写候选记录
int postProcessObservations(const char* inPath, const char* outPath,
                            const char* statesPath,
                            int maskStart = -1, int maskEnd = -1);
