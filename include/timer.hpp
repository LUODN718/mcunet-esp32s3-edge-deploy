#pragma once //这里就是c语言的#ifndef.....

#include <chrono>
#include <iostream>
#include <string>

class ScopedTimer{
public:
    explicit ScopedTimer(const std::string& name)
    :name(name),start(std::chrono::high_resolution_clock::now()){}

    ~ScopedTimer(){
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout <<"[Timer]"<< name <<":"<< ms << "ms\n";
    }
private:
    std::string name;
    std::chrono::high_resolution_clock::time_point start;
};







