// g++ -fopenmp lab6.cpp -o prog.pyc && ./prog.pyc

#include <omp.h>
#include <stdio.h>
#include <cstdlib>
#include <ctime>
#include <chrono>

const long long int N = 100;

void randomize(int A[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = std::rand() % 1000 + 1;;
        }
    }
}

void multiply(int A[N][N], int B[N][N], int C[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

void multiply_openmp(
    int A[N][N],
    int B[N][N],
    int C[N][N],
    int threads_counter,
    long double default_process_time
) {
    double start = omp_get_wtime();
    #pragma omp parallel for collapse(3) num_threads(threads_counter)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                #pragma omp atomic
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    double end = omp_get_wtime();
    double precision = omp_get_wtick();
    printf(
        "threads=%d, time=%.6f, effectivity=%.6Lf, precision=%.10f\n",
        threads_counter, end - start, default_process_time/(end - start), precision
    );
}

int main(void) {
    std::srand(std::time(nullptr));
    int A[N][N], B[N][N], T[N][N], C[N][N];
    randomize(A);
    randomize(B);
    int errors = 0;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) T[i][j] = 0;

    auto start = std::chrono::steady_clock::now();
    multiply(A, B, T);
    auto end = std::chrono::steady_clock::now();
    long double usual_time = std::chrono::duration<long double, std::milli>(end - start).count() / 1000.0;
    printf("work time by 1 thread: %Lf\n", usual_time);

    for (int tr = 1; tr <= 100; tr++) {
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) C[i][j] = 0;
        multiply_openmp(A, B, C, tr, usual_time);
        errors = 0;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) errors += (C[i][j] != T[i][j]);
        }
        if (errors) {
            printf("errors in computing: %d", errors);
            printf("true matrix: %d", errors);
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++)
                    printf("%4d ", T[i][j]);
                printf("\n");
            }
            printf("computed matrix: %d", errors);
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++)
                    printf("%4d ", T[i][j]);
                printf("\n");
            }
        }
        
    }

    return 0;
}


/*
выводы:
work time by 1 thread: 0.002699
threads=1, time=0.007426, effectivity=0.363414, precision=0.0000000010
threads=2, time=0.005154, effectivity=0.523605, precision=0.0000000010
threads=3, time=0.002525, effectivity=1.068917, precision=0.0000000010
threads=4, time=0.001726, effectivity=1.563763, precision=0.0000000010
threads=5, time=0.002095, effectivity=1.288286, precision=0.0000000010
threads=6, time=0.001988, effectivity=1.357719, precision=0.0000000010
threads=7, time=0.001705, effectivity=1.582462, precision=0.0000000010
threads=8, time=0.001690, effectivity=1.596426, precision=0.0000000010
threads=9, time=0.001723, effectivity=1.566057, precision=0.0000000010
threads=10, time=0.001389, effectivity=1.942987, precision=0.0000000010
threads=11, time=0.008588, effectivity=0.314236, precision=0.0000000010
threads=12, time=0.011850, effectivity=0.227737, precision=0.0000000010
threads=13, time=0.001402, effectivity=1.925010, precision=0.0000000010
threads=14, time=0.001573, effectivity=1.715884, precision=0.0000000010
threads=15, time=0.001440, effectivity=1.874036, precision=0.0000000010
threads=16, time=0.001388, effectivity=1.943656, precision=0.0000000010
threads=17, time=0.001572, effectivity=1.717290, precision=0.0000000010
threads=18, time=0.001539, effectivity=1.753906, precision=0.0000000010
threads=19, time=0.001431, effectivity=1.886247, precision=0.0000000010
threads=20, time=0.001946, effectivity=1.386976, precision=0.0000000010
threads=21, time=0.001394, effectivity=1.936099, precision=0.0000000010
threads=22, time=0.001616, effectivity=1.670217, precision=0.0000000010
threads=23, time=0.001471, effectivity=1.834059, precision=0.0000000010
threads=24, time=0.001434, effectivity=1.881851, precision=0.0000000010
threads=25, time=0.001503, effectivity=1.795654, precision=0.0000000010
threads=26, time=0.001481, effectivity=1.822646, precision=0.0000000010
threads=27, time=0.001458, effectivity=1.850601, precision=0.0000000010
threads=28, time=0.001488, effectivity=1.814192, precision=0.0000000010
threads=29, time=0.001487, effectivity=1.814498, precision=0.0000000010
threads=30, time=0.001463, effectivity=1.844436, precision=0.0000000010
threads=31, time=0.001859, effectivity=1.451478, precision=0.0000000010
threads=32, time=0.001454, effectivity=1.855541, precision=0.0000000010
threads=33, time=0.001397, effectivity=1.931615, precision=0.0000000010
threads=34, time=0.001661, effectivity=1.624672, precision=0.0000000010
threads=35, time=0.001424, effectivity=1.895191, precision=0.0000000010
threads=36, time=0.001456, effectivity=1.853755, precision=0.0000000010
threads=37, time=0.001382, effectivity=1.952518, precision=0.0000000010
threads=38, time=0.001316, effectivity=2.050728, precision=0.0000000010
threads=39, time=0.001415, effectivity=1.907384, precision=0.0000000010
threads=40, time=0.001492, effectivity=1.808697, precision=0.0000000010
threads=41, time=0.001686, effectivity=1.600579, precision=0.0000000010
threads=42, time=0.001588, effectivity=1.698960, precision=0.0000000010
threads=43, time=0.001753, effectivity=1.539348, precision=0.0000000010
threads=44, time=0.001456, effectivity=1.853042, precision=0.0000000010
threads=45, time=0.001463, effectivity=1.844756, precision=0.0000000010
threads=46, time=0.001398, effectivity=1.929972, precision=0.0000000010
threads=47, time=0.001579, effectivity=1.708854, precision=0.0000000010
threads=48, time=0.001561, effectivity=1.729090, precision=0.0000000010
threads=49, time=0.001473, effectivity=1.831571, precision=0.0000000010
threads=50, time=0.001588, effectivity=1.699171, precision=0.0000000010
threads=51, time=0.001898, effectivity=1.421528, precision=0.0000000010
threads=52, time=0.001461, effectivity=1.846921, precision=0.0000000010
threads=53, time=0.001865, effectivity=1.447230, precision=0.0000000010
threads=54, time=0.001440, effectivity=1.873465, precision=0.0000000010
threads=55, time=0.001529, effectivity=1.765193, precision=0.0000000010
threads=56, time=0.001390, effectivity=1.941305, precision=0.0000000010
threads=57, time=0.001730, effectivity=1.560208, precision=0.0000000010
threads=58, time=0.001568, effectivity=1.720974, precision=0.0000000010
threads=59, time=0.001711, effectivity=1.577130, precision=0.0000000010
threads=60, time=0.001611, effectivity=1.675565, precision=0.0000000010
threads=61, time=0.002139, effectivity=1.261927, precision=0.0000000010
threads=62, time=0.001742, effectivity=1.548794, precision=0.0000000010
threads=63, time=0.001838, effectivity=1.468067, precision=0.0000000010
threads=64, time=0.001633, effectivity=1.652989, precision=0.0000000010
threads=65, time=0.001638, effectivity=1.647693, precision=0.0000000010
threads=66, time=0.001597, effectivity=1.690245, precision=0.0000000010
threads=67, time=0.001842, effectivity=1.465255, precision=0.0000000010
threads=68, time=0.001798, effectivity=1.500830, precision=0.0000000010
threads=69, time=0.001864, effectivity=1.448003, precision=0.0000000010
threads=70, time=0.001741, effectivity=1.549784, precision=0.0000000010
threads=71, time=0.002345, effectivity=1.150888, precision=0.0000000010
threads=72, time=0.001917, effectivity=1.407914, precision=0.0000000010
threads=73, time=0.001677, effectivity=1.609523, precision=0.0000000010
threads=74, time=0.001623, effectivity=1.662901, precision=0.0000000010
threads=75, time=0.001741, effectivity=1.550127, precision=0.0000000010
threads=76, time=0.001336, effectivity=2.019278, precision=0.0000000010
threads=77, time=0.002052, effectivity=1.315190, precision=0.0000000010
threads=78, time=0.001941, effectivity=1.390386, precision=0.0000000010
threads=79, time=0.002491, effectivity=1.083355, precision=0.0000000010
threads=80, time=0.001829, effectivity=1.475772, precision=0.0000000010
threads=81, time=0.002679, effectivity=1.007268, precision=0.0000000010
threads=82, time=0.002185, effectivity=1.235359, precision=0.0000000010
threads=83, time=0.001979, effectivity=1.363820, precision=0.0000000010
threads=84, time=0.001608, effectivity=1.678455, precision=0.0000000010
threads=85, time=0.002156, effectivity=1.251448, precision=0.0000000010
threads=86, time=0.001982, effectivity=1.361949, precision=0.0000000010
threads=87, time=0.002229, effectivity=1.210801, precision=0.0000000010
threads=88, time=0.003144, effectivity=0.858315, precision=0.0000000010
threads=89, time=0.002016, effectivity=1.338944, precision=0.0000000010
threads=90, time=0.002248, effectivity=1.200380, precision=0.0000000010
threads=91, time=0.002284, effectivity=1.181449, precision=0.0000000010
threads=92, time=0.002169, effectivity=1.244506, precision=0.0000000010
threads=93, time=0.001979, effectivity=1.363541, precision=0.0000000010
threads=94, time=0.002744, effectivity=0.983525, precision=0.0000000010
threads=95, time=0.002624, effectivity=1.028401, precision=0.0000000010
threads=96, time=0.002469, effectivity=1.093229, precision=0.0000000010
threads=97, time=0.002510, effectivity=1.075145, precision=0.0000000010
threads=98, time=0.002525, effectivity=1.068615, precision=0.0000000010
threads=99, time=0.001982, effectivity=1.361364, precision=0.0000000010
threads=100, time=0.002307, effectivity=1.169855, precision=0.0000000010
*/