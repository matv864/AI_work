// g++ -fopenmp lab4.cpp -o prog.pyc && ./prog.pyc

#include <omp.h>
#include <stdio.h>
#include <cstdlib>
#include <ctime>

const long long int mod = 1000*1000*1000+7;

int main(){
    printf(
        "для того, чтобы не было переполнений и неверных результатов"
        "я буду проводить все операции под модулем от 10^9+7"
    );
    std::srand(std::time(nullptr));
    int N = 10;
    long long int res = 0;
    N = 1000000;
    int A[N], B[N];

    for (int i=0;i<N;i++) {
        A[i] = std::rand() % 10 + 1;
        B[i] = std::rand() % 10 + 1;
        res = (res + ((A[i] * B[i]) % mod)) % mod;
    }
    long long int resTrue = res;

    for (int nt = 1; nt <= 10; nt++) {
        res = 0;

        double start = omp_get_wtime();

        #pragma omp parallel for num_threads(nt) \
            reduction(+:res)
        for (int i = 0; i < N; i++) {
            res = (res + ((A[i] * B[i]) % mod)) % mod;
        }

        double end = omp_get_wtime();
        double precision = omp_get_wtick();

        printf(
            "result=%B, threads=%d, res=%lld, time=%.6f, precision=%.10f\n",
            (res == resTrue), nt, res, end - start, precision
        );
        
    }

    return 0;

}


/*
выводы:
hreads=1, res=30231757, time=0.003015, precision=0.0000000010
result=1, threads=2, res=30231757, time=0.002041, precision=0.0000000010
result=1, threads=3, res=30231757, time=0.001224, precision=0.0000000010
result=1, threads=4, res=30231757, time=0.001166, precision=0.0000000010
result=1, threads=5, res=30231757, time=0.001153, precision=0.0000000010
result=1, threads=6, res=30231757, time=0.000959, precision=0.0000000010
result=1, threads=7, res=30231757, time=0.000814, precision=0.0000000010
result=1, threads=8, res=30231757, time=0.000793, precision=0.0000000010
result=1, threads=9, res=30231757, time=0.000689, precision=0.0000000010
result=1, threads=10, res=30231757, time=0.000681, precision=0.0000000010
*/