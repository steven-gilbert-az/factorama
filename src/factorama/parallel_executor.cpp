#include "factorama/parallel_executor.hpp"

#include <algorithm>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace factorama
{
    namespace
    {
        void pin_current_thread_to_core(int core_id)
        {
            if (core_id < 0) {
                return;
            }
#if defined(__linux__)
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            if (core_id < CPU_SETSIZE) {
                CPU_SET(core_id, &cpuset);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
#elif defined(_WIN32)
            if (core_id < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
                SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << core_id);
            }
#endif
        }

        inline void compute_chunk_bounds(size_t worker_id,
                                         size_t total_chunks,
                                         size_t count,
                                         size_t& begin_out,
                                         size_t& end_out)
        {
            const size_t base = count / total_chunks;
            const size_t rem = count % total_chunks;
            begin_out = worker_id * base + std::min(worker_id, rem);
            end_out = begin_out + base + (worker_id < rem ? 1 : 0);
        }
    } // namespace

    ThreadPoolExecutor::ThreadPoolExecutor(size_t num_threads)
    {
        if (num_threads == 0) {
            const unsigned int hw = std::thread::hardware_concurrency();
            num_threads = hw > 0 ? static_cast<size_t>(hw) : 1;
        }
        num_workers_ = std::max<size_t>(1, num_threads);
        caller_participates_ = true;

        // Caller runs worker_id == 0; spawn (num_workers_ - 1) background workers for 1..num_workers_-1
        if (num_workers_ > 1) {
            start_workers(num_workers_ - 1, {});
        }
    }

    ThreadPoolExecutor::ThreadPoolExecutor(std::vector<int> cpu_cores)
    {
        if (cpu_cores.empty()) {
            num_workers_ = 1;
            caller_participates_ = true;
            return;
        }
        num_workers_ = cpu_cores.size();
        caller_participates_ = false;
        start_workers(num_workers_, cpu_cores);
    }

    void ThreadPoolExecutor::start_workers(size_t count, const std::vector<int>& core_ids)
    {
        workers_.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t worker_id = caller_participates_ ? (i + 1) : i;
            const int core = (i < core_ids.size()) ? core_ids[i] : -1;
            workers_.emplace_back(&ThreadPoolExecutor::worker_loop, this, worker_id, core);
        }
    }

    ThreadPoolExecutor::~ThreadPoolExecutor()
    {
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void ThreadPoolExecutor::parallel_for(size_t count, const RangeFn& fn)
    {
        if (count == 0) {
            return;
        }
        if (num_workers_ <= 1 && caller_participates_) {
            fn(0, 0, count);
            return;
        }

        std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);

        const size_t chunks = std::min(num_workers_, count);
        if (chunks <= 1 && caller_participates_) {
            fn(0, 0, count);
            return;
        }

        const size_t bg_needed = caller_participates_ ? (chunks - 1) : chunks;

        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            current_count_ = count;
            current_chunks_ = chunks;
            current_fn_ = &fn;
            current_exception_ = nullptr;
            active_bg_workers_ = bg_needed;
            remaining_bg_workers_ = bg_needed;
            ++generation_;
        }
        work_cv_.notify_all();

        // In unpinned mode, the caller runs chunk 0 inline while background workers run 1..chunks-1
        if (caller_participates_) {
            size_t begin = 0;
            size_t end = 0;
            compute_chunk_bounds(0, chunks, count, begin, end);
            try {
                fn(0, begin, end);
            } catch (...) {
                std::lock_guard<std::mutex> lock(work_mutex_);
                if (!current_exception_) {
                    current_exception_ = std::current_exception();
                }
            }
        }

        std::exception_ptr ex;
        {
            std::unique_lock<std::mutex> lock(work_mutex_);
            done_cv_.wait(lock, [this]() { return remaining_bg_workers_ == 0; });
            ex = current_exception_;
            current_fn_ = nullptr;
        }

        if (ex) {
            std::rethrow_exception(ex);
        }
    }

    void ThreadPoolExecutor::worker_loop(size_t worker_id, int pinned_core)
    {
        if (pinned_core >= 0) {
            pin_current_thread_to_core(pinned_core);
        }

        const size_t bg_index = caller_participates_ ? (worker_id - 1) : worker_id;
        uint64_t seen_gen = 0;

        for (;;) {
            const RangeFn* fn = nullptr;
            size_t count = 0;
            size_t chunks = 0;
            bool participate = false;

            {
                std::unique_lock<std::mutex> lock(work_mutex_);
                work_cv_.wait(lock, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
                if (stop_) {
                    return;
                }
                seen_gen = generation_;
                participate = (bg_index < active_bg_workers_);
                if (participate) {
                    fn = current_fn_;
                    count = current_count_;
                    chunks = current_chunks_;
                }
            }

            if (!participate) {
                continue;
            }

            size_t begin = 0;
            size_t end = 0;
            compute_chunk_bounds(worker_id, chunks, count, begin, end);

            try {
                (*fn)(worker_id, begin, end);
            } catch (...) {
                std::lock_guard<std::mutex> lock(work_mutex_);
                if (!current_exception_) {
                    current_exception_ = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lock(work_mutex_);
                if (--remaining_bg_workers_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

} // namespace factorama
