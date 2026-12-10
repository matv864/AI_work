// g++ -fopenmp lab8.cpp -o prog.pyc && ./prog.pyc

#include <iostream>
#include <omp.h>
#include <unistd.h>
#include <string>
#include <array>

omp_lock_t lock;

std::string task;
int res = 0;
bool evaluated = true;
bool isEnd = false;

std::string tasks[] = {
    "5 + 3",
    "res / 2",
    "24 / res",
    "res * res",
    "res - 6",
    "NULL"
};

int evaluate(std::string task, int res) {
    // обязательно переписать перед продакшеном

    std::string cmd =
        "bash -c 'e=\" " + task + "\"; "
        "e=${e//res/" + std::to_string(res) + "}; "
        "echo $(( $e )) 2>/dev/null'"
    ;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return -1;
    char buf[4096];
    std::string output = "";
    while (fgets(buf, sizeof buf, p)) output += buf;
    return std::stoi(output);
}

void server(){
    while (true)
    {
        while (evaluated) {
            if (isEnd) {
                return;
            }
            usleep(0.000001);
        }
        omp_set_lock(&lock);
        res = evaluate(task, res);
        evaluated = true;
        omp_unset_lock(&lock);
    }
    
    
}

void client(std::string *tasks){
    for (int i = 0; tasks[i] != "NULL"; i++) {
        task = tasks[i];
        evaluated = false;
        while (!evaluated) {
            usleep(0.000001);
        }
        std::cout << res << "\n";
    }
    isEnd = true;
}


int main(){
    omp_init_lock(&lock);
    #pragma omp parallel num_threads(2)
    {
        #pragma omp sections
        {
            #pragma omp section
            {
                server();
            }
            #pragma omp section
            {
                client(tasks);
            }
        }
    }
    omp_destroy_lock(&lock);
}
