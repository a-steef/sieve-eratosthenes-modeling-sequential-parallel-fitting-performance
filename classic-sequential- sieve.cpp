
//classic sieve

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <string>

using namespace std;
using namespace std::chrono;

double t_critical_95(int df) {
    switch (df) {
        case 1: return 12.706;
        case 2: return 4.303;
        case 3: return 3.182;
        case 4: return 2.776; 
        case 5: return 2.571;
        default: return 1.960;
    }
}

long long classic_sieve(long long n) {
    vector<char> is_prime((size_t)(n + 1), 0);
    
    long long limit = (long long)std::sqrt((double)n);

    for (long long p = 2; p <= limit; p++) {
        if (is_prime[p] == 0) {
            for (long long i = p * p; i <= n; i += p)
                is_prime[i] = 1;
        }
    }

    long long count = 0;
    for (long long i = 2; i <= n; i++) {
        if (is_prime[i] == 0) count++;
    }
    return count;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cout << "Usage: ./sieve_classic <n>" << endl;
        return 0;
    }

    long long n = std::stoll(string(argv[1]));
    const int NUM_RUNS = 5;
    
    vector<double> times(NUM_RUNS);
    long long prime_count = 0;

    cout << "========================================" << endl;
    cout << "Classic Sequential Sieve" << endl;
    cout << "N = " << n << " | Runs = " << NUM_RUNS << endl;
    cout << "========================================" << endl;

    for (int run = 0; run < NUM_RUNS; run++) {
        auto start = high_resolution_clock::now();
        prime_count = classic_sieve(n);
        auto stop = high_resolution_clock::now();
        
        duration<double> elapsed = stop - start;
        times[run] = elapsed.count();
    }

    double mean_time = 0.0;
    for (double t : times) mean_time += t;
    mean_time /= NUM_RUNS;

    double variance = 0.0;
    for (double t : times) {
        variance += (t - mean_time) * (t - mean_time);
    }
    variance /= (NUM_RUNS - 1); 
    double sd = std::sqrt(variance);

    double t_crit = t_critical_95(NUM_RUNS - 1);
    double se = sd / std::sqrt((double)NUM_RUNS);
    double margin = t_crit * se;
    double ci_lower = mean_time - margin;
    double ci_upper = mean_time + margin;

    cout << left << setw(10) << "Run" << setw(15) << "Time (s)" << endl;
    cout << "------------------------" << endl;
    for (int i = 0; i < NUM_RUNS; i++) {
        cout << left << setw(10) << (i + 1) << setw(15) << fixed << setprecision(6) << times[i] << endl;
    }
    cout << "------------------------" << endl;
    cout << left << setw(15) << "Mean:" << mean_time << " s" << endl;
    cout << left << setw(15) << "Sample SD:" << sd << " s" << endl;
    cout << left << setw(15) << "95% CI:" << "[" << ci_lower << ", " << ci_upper << "] s" << endl;
    cout << "Primes found: " << prime_count << endl;
    cout << "========================================" << endl;

    cout << "CSV_ROW_CLASSIC: " << n << "," << mean_time << "," << sd << "," << ci_lower << "," << ci_upper << endl;

    return 0;
}
