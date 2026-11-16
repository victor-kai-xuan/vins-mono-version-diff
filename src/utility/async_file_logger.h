#pragma once
// 异步写文件: 调用方只把字符串放进队列(微秒级), 由独立线程落盘并批量 flush。
// 目的: 日志/结果文件写 eMMC 时会进入 D 状态数十毫秒, 不能发生在后端线程(尤其是持有 mBuf 时)。
// 语义: 每个路径以追加方式打开; 每处理完一批数据 flush 一次(进程被 kill -9 时最多丢最近几毫秒的数据)。
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <sched.h>
#include <string>
#include <thread>
#include <pthread.h>

class AsyncFileLogger
{
  public:
    // 故意不析构(避免与全局 Estimator 的析构顺序冲突); 退出时由 atexit 钩子排空并停止工作线程
    static AsyncFileLogger &instance()
    {
        static AsyncFileLogger *p = new AsyncFileLogger();
        return *p;
    }

    void write(const std::string &path, std::string data)
    {
        push(Item{path, std::move(data), false});
    }
    void close(const std::string &path)
    {
        push(Item{path, std::string(), true});
    }
    // 等待队列排空(阻塞调用, 只在退出/重置时使用)
    void flush()
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_idle_.wait(lk, [&] { return (queue_.empty() && !busy_) || stopped_; });
    }
    size_t droppedBytes() const { return dropped_; }

  private:
    struct Item
    {
        std::string path;
        std::string data;
        bool close;
    };

    AsyncFileLogger()
    {
        worker_ = std::thread([this] { run(); });
        std::atexit([] { AsyncFileLogger::instance().shutdown(); });
    }

    void push(Item &&it)
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (stopped_)
        {
            // 工作线程已停止(进程退出阶段): 同步写
            lk.unlock();
            std::lock_guard<std::mutex> g(file_mu_);
            handle(it);
            flushAll();
            return;
        }
        if (pending_bytes_ + it.data.size() > kMaxPendingBytes)
        {
            dropped_ += it.data.size();
            return;
        }
        pending_bytes_ += it.data.size();
        queue_.push_back(std::move(it));
        cv_work_.notify_one();
    }

    void shutdown()
    {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (stopped_)
                return;
            stop_ = true;
            cv_work_.notify_one();
        }
        if (worker_.joinable())
            worker_.join();
    }

    void handle(const Item &it)
    {
        if (it.close)
        {
            auto f = files_.find(it.path);
            if (f != files_.end())
            {
                f->second.close();
                files_.erase(f);
            }
            return;
        }
        auto f = files_.find(it.path);
        if (f == files_.end())
            f = files_.emplace(it.path, std::ofstream(it.path, std::ios::out | std::ios::app)).first;
        if (f->second.is_open())
            f->second << it.data;
    }
    void flushAll()
    {
        for (auto &kv : files_)
            if (kv.second.is_open())
                kv.second.flush();
    }

    void run()
    {
        // 放到 A55 小核(0-3), 不与固定在 4-7 的后端/前端线程争核
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 0; c < 4; c++)
            CPU_SET(c, &set);
        sched_setaffinity(0, sizeof(set), &set);
        pthread_setname_np(pthread_self(), "vins_logw");

        std::deque<Item> batch;
        while (true)
        {
            {
                std::unique_lock<std::mutex> lk(mu_);
                busy_ = false;
                cv_idle_.notify_all();
                cv_work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty() && stop_)
                {
                    stopped_ = true;
                    cv_idle_.notify_all();
                    break;
                }
                busy_ = true;
                batch.swap(queue_);
                pending_bytes_ = 0;
            }
            std::lock_guard<std::mutex> g(file_mu_);
            for (auto &it : batch)
                handle(it);
            flushAll();
            batch.clear();
        }
        std::lock_guard<std::mutex> g(file_mu_);
        flushAll();
        files_.clear();
    }

    static constexpr size_t kMaxPendingBytes = 256u * 1024u * 1024u;
    std::mutex mu_, file_mu_;
    std::condition_variable cv_work_, cv_idle_;
    std::deque<Item> queue_;
    std::map<std::string, std::ofstream> files_;
    size_t pending_bytes_{0};
    size_t dropped_{0};
    bool stop_{false}, stopped_{false}, busy_{false};
    std::thread worker_;
};
