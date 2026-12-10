// g++ -fopenmp lab5.cpp -o prog.pyc && ./prog.pyc

#include <omp.h>
#include <stdio.h>
#include <cmath>


#define _USE_MATH_DEFINES

long double count_pi(long long int N){
    long double res = 0, N_ld = N;
    #pragma omp parallel for \
        reduction(+:res)
    for (int i = 0; i < N; i++) {
        res += (
            (long double)4.0 / (
                (long double)1.0
                +
                pow(
                    (
                        (long double)i + (long double)0.5
                    )/N_ld,
                    2
                )
            )
            )/N_ld;
    }
    return res;
}

int main(){
    long long int N = 1000000000;
    long double pi = count_pi(N);
    printf("is_my_pi=%.65Lf\n", pi);
    printf("real__pi=%.65Lf\n", M_PIl);
    return 0;
}


/*
выводы:
is_my_pi=3.14159265358979313616412387677456763412919826805591583251953125000
real__pi=3.14159265358979323851280895940618620443274267017841339111328125000
(compare)0.000000000000000111111111111111111111111111111111111111111111111111
*/