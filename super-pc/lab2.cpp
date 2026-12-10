// g++ -fopenmp lab2.cpp -o prog.pyc && ./prog.pyc

#include <omp.h>
#include <stdio.h>

int main(){
    // ---
    int A[10], sum=0, n=10;
    for (int i=0; i<n; i++){
        A[i]=1;
    }

    #pragma omp parallel shared(sum)
    {
        #pragma omp for
        for (int i=0; i<n; i++){
            sum += A[i];
            printf("i=%d, sum=%d\n", i, sum);
        }
    }
    printf("получили sum=%d\n", sum);

    printf(" Ответ: такое происходит из-за data racing\n");
    printf("потоки параллельно и несогласованно читают и записывают переменную\n");


    sum=0;
    #pragma omp parallel for reduction(+:sum)
    for (int i=0; i<n; i++){
        sum = A[i];
    }
    printf("с reduction получили sum=%d\n", sum);


    sum=0;
    #pragma omp parallel for
    for (int i=0; i<n; i++){
        #pragma omp atomic
            sum += A[i];
    }
    printf("с прагмой atomic получили sum=%d\n", sum);

    sum=0;
    #pragma omp parallel for
    for (int i=0; i<n; i++){
        #pragma omp critical
        {
            sum += A[i];
        }
    }
    printf("с прагмой critical получили sum=%d\n", sum);
     
}


/*
выводы:
i=0, sum=1
i=4, sum=2
i=2, sum=2
i=7, sum=2
i=5, sum=3
i=8, sum=4
i=9, sum=3
i=6, sum=3
i=3, sum=3
i=1, sum=5
получили sum=5
 Ответ: такое происходит из-за data racing
потоки параллельно и несогласованно читают и записывают переменную
с reduction получили sum=10
с прагмой atomic получили sum=10
с прагмой critical получили sum=10
*/