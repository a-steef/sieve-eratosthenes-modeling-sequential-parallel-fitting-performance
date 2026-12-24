//parallel sieve

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>

using namespace std;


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

void segmented_sieve_mpi(long long n, int rank, int size, double& exec_time, double& idle_time) {
    double local_start = MPI_Wtime();

    long long root = integer_sqrt(n);
   
    vector<char> is_prime_small(root + 1, 1);
    vector<int> small_primes;
    for (int p = 2; p <= root; p++) {
        if (is_prime_small[p]) {
            small_primes.push_back(p);
            for (long long i = (long long)p * p; i <= root; i += p)
                is_prime_small[i] = 0;
        }
    }
   
    long long range_per_proc = (n - root) / size;
    long long low = root + 1 + (long long)rank * range_per_proc;
    long long high = (rank == size - 1) ? n : low + range_per_proc - 1;

    const long long SEGMENT_SIZE = 128 * 1024;
    long long local_count = 0;

    for (long long seg_low = low; seg_low <= high; seg_low += SEGMENT_SIZE) {
        long long seg_high = min(seg_low + SEGMENT_SIZE - 1, high);
        vector<char> segment(seg_high - seg_low + 1, 1);

        for (int p : small_primes) {
            long long start = max((long long)p * p, ((seg_low + p - 1) / p) * (long long)p);
            for (long long j = start; j <= seg_high; j += p) {
                segment[j - seg_low] = 0;
            }
        }

        for (size_t i = 0; i < segment.size(); i++) {
            if (segment[i]) local_count++;
        }
    }

    long long global_count = 0;
    MPI_Reduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
   
    double my_time = MPI_Wtime() - local_start;
    double max_time = 0, min_time = 0;
    
    MPI_Reduce(&my_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_time, &min_time, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    
    exec_time = max_time;
    idle_time = max_time - min_time; 
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 2) {
        if (rank == 0) {
            cerr << "Usage: mpiexec -np <p> " << argv[0] << " <N>" << endl;
        }
        MPI_Finalize();
        return 1;
    }

    long long n = atoll(argv[1]);
    if (n < 2) {
        if (rank == 0) cerr << "Error: N must be >= 2" << endl;
        MPI_Finalize();
        return 1;
    }

    const int NUM_RUNS = 5;
    vector<double> exec_times(NUM_RUNS);
    vector<double> idle_times(NUM_RUNS);

    for (int run = 0; run < NUM_RUNS; run++) {
        double exec_time = 0.0, idle_time = 0.0;
        segmented_sieve_mpi(n, rank, size, exec_time, idle_time);
        
        if (rank == 0) {
            exec_times[run] = exec_time;
            idle_times[run] = idle_time;
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (rank == 0) {
        double mean_time = 0.0, mean_idle = 0.0;
        for (int i = 0; i < NUM_RUNS; i++) {
            mean_time += exec_times[i];
            mean_idle += idle_times[i];
        }
        mean_time /= NUM_RUNS;
        mean_idle /= NUM_RUNS;
       
        double variance = 0.0;
        for (int i = 0; i < NUM_RUNS; i++) variance += pow(exec_times[i] - mean_time, 2);
        variance /= (NUM_RUNS - 1);
        double sd = sqrt(variance);

        double t_crit = t_critical_95(NUM_RUNS - 1); 
        double se = sd / sqrt(NUM_RUNS);             
        double margin = t_crit * se;                 
        double ci_lower = mean_time - margin;
        double ci_upper = mean_time + margin;
       
        cout << "\n================================================================" << endl;
        cout << "RESULTS FOR N = " << n << " | p = " << size << endl;
        cout << "================================================================" << endl;
        cout << left << setw(10) << "Run" 
             << setw(15) << "Time (s)" 
             << setw(15) << "Idle Time (s)" << endl;
        cout << "----------------------------------------------------------------" << endl;
        for (int i = 0; i < NUM_RUNS; i++) {
            cout << left << setw(10) << (i + 1)
                 << setw(15) << fixed << setprecision(6) << exec_times[i]
                 << setw(15) << idle_times[i] << endl;
        }
        cout << "----------------------------------------------------------------" << endl;
        cout << left << setw(15) << "Mean:" << mean_time << " s" << endl;
        cout << left << setw(15) << "Sample SD:" << sd << " s" << endl;
        cout << left << setw(15) << "95% CI:" << "[" << ci_lower << ", " << ci_upper << "] s" << endl;
        cout << left << setw(15) << "Avg Idle:" << mean_idle << " s" << endl;
        cout << "================================================================" << endl;

        cout << "CSV_ROW: " << n << "," << size << "," 
             << mean_time << "," << sd << "," 
             << ci_lower << "," << ci_upper << "," 
             << mean_idle << endl;
    }

    MPI_Finalize();
    return 0;
}

