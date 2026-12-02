#pragma once
#include <vector>

// 任务书第 94-98 行规定的人工测试序列
std::vector<double> genObserved();   // 带噪声与野值的观测
std::vector<double> genReference();  // 参考真值

// 指数加权滤波：y[0]=x[0]，y[n]=alpha*x[n]+(1-alpha)*y[n-1]
std::vector<double> filterAll(const std::vector<double>& x, double alpha);

// 计算三项指标并写 output/filter_test.csv
void report(const std::vector<double>& obs,
            const std::vector<double>& ref,
            const std::vector<double>& filt);
