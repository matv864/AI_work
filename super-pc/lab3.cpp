// g++ -fopenmp lab3.cpp -o prog.pyc && ./prog.pyc

#include <omp.h>
#include <stdio.h>
#include <cstdlib>
#include <ctime>

int main(){
    std::srand(std::time(nullptr));
    int N = 10, vmin, vmax;
    // N = 1000000;
    int V[N];
    for (int i=0;i<N;i++) {
        V[i] = std::rand() % 1000000 + 1;
    }
    vmin = vmax = V[0];
    for (int i=0;i<N;i++) {
        if (V[i] < vmin) vmin = V[i];
        if (V[i] > vmax) vmax = V[i];
    }
    int vminTrue = vmin, vmaxTrue = vmax;

    for (int nt = 1; nt <= 10; nt++) {
        vmin = V[0], vmax = V[0];

        double start = omp_get_wtime();

        #pragma omp parallel for num_threads(nt) \
            reduction(min:vmin) reduction(max:vmax)
        for (int i = 0; i < N; i++) {
            if (V[i] < vmin) vmin = V[i];
            if (V[i] > vmax) vmax = V[i];
        }

        double end = omp_get_wtime();
        double precision = omp_get_wtick();

        printf(
            "result=%B, threads=%d, vmin=%d, vmax=%d, time=%.6f, precision=%.10f\n",
            (vminTrue == vmin && vmaxTrue == vmax), nt, vmin, vmax, end - start, precision
        );
    }

    return 0;

}


/*
выводы:
result=1, threads=1, vmin=12763, vmax=982013, time=0.000005, precision=0.0000000010
result=1, threads=2, vmin=12763, vmax=982013, time=0.000071, precision=0.0000000010
result=1, threads=3, vmin=12763, vmax=982013, time=0.000064, precision=0.0000000010
result=1, threads=4, vmin=12763, vmax=982013, time=0.000084, precision=0.0000000010
result=1, threads=5, vmin=12763, vmax=982013, time=0.000093, precision=0.0000000010
result=1, threads=6, vmin=12763, vmax=982013, time=0.000098, precision=0.0000000010
result=1, threads=7, vmin=12763, vmax=982013, time=0.000120, precision=0.0000000010
result=1, threads=8, vmin=12763, vmax=982013, time=0.000063, precision=0.0000000010
result=1, threads=9, vmin=12763, vmax=982013, time=0.000055, precision=0.0000000010
result=1, threads=10, vmin=12763, vmax=982013, time=0.000081, precision=0.0000000010
*/