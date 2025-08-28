#pragma once
#include <chrono>
#include <iostream>
#include <string>

class ScopedTimer {
public:
    explicit ScopedTimer(std::string label)
        : label_(std::move(label)), t0_(std::chrono::high_resolution_clock::now()) {}
    ~ScopedTimer() {
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0_).count();
        std::cout << "[TIMER] " << label_ << ": " << ms << " ms" << std::endl;
    }
private:
    std::string label_;
    std::chrono::high_resolution_clock::time_point t0_;
};

class Stopwatch {
public:
    explicit Stopwatch(std::string label) : label_(std::move(label)) { reset(); }
    void reset(){ t0_ = last_ = std::chrono::high_resolution_clock::now(); }
    void lap(const std::string& what){
        auto now = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - last_).count();
        std::cout << "[TIMER] " << label_ << " | " << what << ": " << ms << " ms" << std::endl; 
        last_ = now;
    }
    void total(){
        auto now = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - t0_).count();
        std::cout << "[TIMER] " << label_ << " | total: " << ms << " ms" << std::endl;
    }
private:
    std::string label_;
    std::chrono::high_resolution_clock::time_point t0_, last_;
};

// 편의 매크로 (스코프 자동 측정)
#define TIME_BLOCK(label) ScopedTimer __scoped_timer__##__LINE__{label}