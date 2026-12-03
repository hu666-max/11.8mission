#include<iostream>
#include<fstream>
#include<sstream>
#include<vector>
#include<cmath>

using namespace std;

vector<double> genObserved(){
    vector<double>x;
    for(int n = 0 ; n <= 600 ;n++){
        double t = n/100.0;
        double ref = (n < 200) ? 2.50:3.00;
        double v = ref +0.02*sin(6*M_PI*t)+0.01*sin(34*M_PI*t);
        if(n == 150) v+=0.4;
        x.push_back(v);
    }
    return x;
};
vector<double> genReference(){
    vector<double>r;
    for(int n = 0;n<=600;n++){
        r.push_back((n<200) ? 2.50:3.00);

    }
    return r;
};
vector<double> filterAll(const vector<double>& x,double alpha){
    vector<double> y(x.size());
    y[0]=x[0];
    for(size_t n=1;n<x.size();n++){
        y[n] = alpha * x[n]+(1.0-alpha)*y[n-1];
    }
    return y;
};
void report(const vector<double>& obs, const vector<double>& ref, const vector<double>& filt){
    // 写 filter_test.csv
    ofstream out("output/filter_test.csv");
    out << "n,time_s,reference_m,observed_m,filtered_m\n";
    for (size_t n = 0; n < obs.size(); ++n) {
        char line[256];
        snprintf(line, sizeof(line), "%zu,%.4f,%.6f,%.6f,%.6f\n",
                 n, n / 100.0, ref[n] , obs[n], filt[n]);
        out << line;
    }
    out.close();
    printf("\n已写出 output/filter_test.csv(%zu 行)\n", obs.size());
};
