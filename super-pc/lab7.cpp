// g++ -fopenmp lab7.cpp -o prog.pyc && ./prog.pyc

/*
2. Подсчет количества четных чисел: Параллельно проверьте все элементы массива на четность.
Используйте замок для увеличения счетчика количества четных чисел.
*/

#include <iostream>
#include <omp.h>
#include <unistd.h>
#include <cstdlib>
#include <ctime>

omp_lock_t lock;
int main(){
    int N = 1000000, counter = 0;
    std::srand(std::time(nullptr));
    int A[N];

    for (int i=0;i<N;i++) {
        A[i] = std::rand() % 10000 + 1;
    }

    omp_init_lock(&lock);
    #pragma omp parallel for
    for (int i=0;i<N;i++) {
        omp_set_lock(&lock);
        counter += (1 - A[i]%2);
        omp_unset_lock(&lock);
    }
    omp_destroy_lock(&lock);
    printf("количество чётных чисел в массиве: %d\n", counter);
}

// жду задания
