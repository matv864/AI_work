// g++ -fopenmp lab7.cpp -o prog.pyc && ./prog.pyc

#include <stdio.h>
#include <omp.h>
#include <unistd.h>

omp_lock_t lock;
int main(){
    int n;
    omp_init_lock(&lock);
    #pragma omp parallel private (n)
    {
        n = omp_get_thread_num();
        omp_set_lock(&lock);
        printf("Начало закрытой секции, нить %d\n", n);
        sleep(5);
        printf("Конец закрытой секции, нить %d\n", n);
        omp_unset_lock(&lock);
    }
    omp_destroy_lock(&lock);
}

// жду задания
