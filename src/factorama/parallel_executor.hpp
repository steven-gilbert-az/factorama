#pragma once

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace factorama
{
    /**
     * @brief Minimal fork-join parallel execution interface for factorama solvers
     *
     * External applications that manage their own thread pools (or pin threads to
     * specific CPU cores) can implement this 2-method interface and pass a pointer
     * via OptimizerSettings::executor.
     */
    class ParallelExecutor
    {
    public:
        using RangeFn = std::function<void(size_t worker_id, size_t begin, size_t end)>;

        virtual ~ParallelExecutor() = default;

        /// Number of workers (worker_id passed to fn is always in [0, num_workers()))
        virtual size_t num_workers() const = 0;

        /// Partition [0, count) across workers and invoke fn(worker_id, begin, end),
        /// blocking until all chunks complete.
        virtual void parallel_for(size_t count, const RangeFn& fn) = 0;
    };

    /**
     * @brief Run a range loop in parallel when executor is provided and work exceeds threshold;
     *        otherwise run inline on the caller's thread with worker_id = 0.
     */
    template <typename Fn>
    inline void run_parallel_for(ParallelExecutor* executor,
                                 size_t count,
                                 size_t min_items_for_parallel,
                                 const Fn& fn)
    {
        if (count == 0) {
            return;
        }
        if (executor == nullptr || executor->num_workers() <= 1 || count < min_items_for_parallel) {
            fn(0, 0, count);
            return;
        }
        executor->parallel_for(count, fn);
    }

    /**
     * @brief Lightweight persistent C++17 thread pool with optional CPU core pinning
     *
     * Two modes:
     *  - Unpinned (num_threads constructor): spawns (num_threads - 1) background threads
     *    and runs worker 0 on the calling thread to minimize dispatch latency and keep
     *    total active threads <= num_threads.
     *  - Pinned (cpu_cores constructor): spawns cpu_cores.size() worker threads, each
     *    pinned to the corresponding logical CPU core (Linux pthread_setaffinity_np /
     *    Windows SetThreadAffinityMask) so work stays strictly on the requested cores.
     */
    class ThreadPoolExecutor final : public ParallelExecutor
    {
    public:
        /// Create an unpinned pool with num_threads total workers (0 = hardware_concurrency)
        explicit ThreadPoolExecutor(size_t num_threads);

        /// Create a pinned pool with one worker per specified CPU core ID
        explicit ThreadPoolExecutor(std::vector<int> cpu_cores);

        ~ThreadPoolExecutor() override;

        ThreadPoolExecutor(const ThreadPoolExecutor&) = delete;
        ThreadPoolExecutor& operator=(const ThreadPoolExecutor&) = delete;

        size_t num_workers() const override { return num_workers_; }
        void parallel_for(size_t count, const RangeFn& fn) override;

    private:
        void start_workers(size_t count, const std::vector<int>& core_ids);
        void worker_loop(size_t worker_id, int pinned_core);

        size_t num_workers_ = 1;
        bool caller_participates_ = true;

        std::vector<std::thread> workers_;
        std::mutex dispatch_mutex_;

        std::mutex work_mutex_;
        std::condition_variable work_cv_;
        std::condition_variable done_cv_;

        uint64_t generation_ = 0;
        size_t active_bg_workers_ = 0;
        size_t remaining_bg_workers_ = 0;
        size_t current_count_ = 0;
        size_t current_chunks_ = 0;
        const RangeFn* current_fn_ = nullptr;
        std::exception_ptr current_exception_;
        bool stop_ = false;
    };

} // namespace factorama
