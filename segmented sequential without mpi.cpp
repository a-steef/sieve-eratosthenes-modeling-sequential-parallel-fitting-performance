
 //  segmented sequential without mpi 
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <string>

using namespace std;
using namespace std::chrono;

long long integer_sqrt(long long n) {
    long long r = (long long)std::sqrt((double)n);
    while ((r + 1) * (r + 1) <= n) r++;
    while (r * r > n) r--;
    return r;
}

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

long long segmented_sieve_sequential(long long n) {
    long long root = integer_sqrt(n);
    
    vector<char> is_prime_small((size_t)(root + 1), 1);
    vector<int> small_primes;
    for (int p = 2; p <= root; p++) {
        if (is_prime_small[p]) {
            small_primes.push_back(p);
            for (long long i = (long long)p * p; i <= root; i += p)
                is_prime_small[i] = 0;
        }
    }
    
    const long long SEGMENT_SIZE = 128 * 1024;
    long long count = 0;
    
    for (long long seg_low = root + 1; seg_low <= n; seg_low += SEGMENT_SIZE) {
        long long seg_high = min(seg_low + SEGMENT_SIZE - 1, n);
        vector<char> segment((size_t)(seg_high - seg_low + 1), 1);
        
        for (int p : small_primes) {
            long long start = max((long long)p * p, ((seg_low + p - 1) / p) * (long long)p);
            for (long long j = start; j <= seg_high; j += p) {
                segment[j - seg_low] = 0;
            }
        }
        
        for (size_t i = 0; i < segment.size(); i++) {
            if (segment[i]) count++;
        }
    }
    
    return count + small_primes.size(); 
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cout << "Usage: ./sieve_seq_segmented <n>" << endl;
        return 0;
    }

    long long n = std::stoll(string(argv[1]));
    const int NUM_RUNS = 5;
    
    vector<double> times(NUM_RUNS);
    long long prime_count = 0;

    cout << "========================================" << endl;
    cout << "Segmented Sequential Sieve (No MPI)" << endl;
    cout << "N = " << n << " | Runs = " << NUM_RUNS << endl;
    cout << "========================================" << endl;

    for (int run = 0; run < NUM_RUNS; run++) {
        auto start = high_resolution_clock::now();
        prime_count = segmented_sieve_sequential(n);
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

    cout << "CSV_ROW_SEQ_SEG: " << n << "," << mean_time << "," << sd << "," << ci_lower << "," << ci_upper << endl;

    return 0;
}____________________________________________________________





