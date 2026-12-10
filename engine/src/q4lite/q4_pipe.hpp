// src/q4lite/q4_pipe.hpp - the two-card layer pipeline in one process (--pipe-front DEV --pipe-split L).
//
// A second engine (the "front") on another card runs layers [0, L) of every prompt chunk on its own thread and writes, per chunk: int32 n, the residual streams
// (n x hc x D floats) and the K / V cells of that chunk (uint64 bytes + blob); after the last chunk: uint64 bytes + the rest of its state of layers [0, L) (GDN state and
// history, indexer state, PLE history).  The main engine reads that through Q4Engine::set_pipe_source (q4_engine.cu): it runs layers [L, n) + the head of each chunk while
// the front is already on the next one, imports the state after the last chunk and decodes alone, as the stock engine does.  The bytes go through an anonymous pipe
// between the two threads, the same format as the two-process harness (--pipe-part a|b).
#pragma once

#include "q4_engine.hpp"

#if !defined(_WIN32)
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {

class PipeFront {
public:
    Q4Engine* eng = nullptr;   // the front engine (its own card)
    int dev = -1;              // its card
    int L = 0;                 // layers [0, L) run on it
    int chunk = 1024;          // prompt chunk (must match the main engine's chunks)
    double busy_s = 0;         // last run: time the front card spent on its layers
    double sent_s = 0;         // last run: seconds until the last chunk was written

    ~PipeFront() { abort(); close_fds(); if (hb_) cudaFreeHost(hb_); }

    // the read end for Q4Engine::set_pipe_source (valid until the next abort())
    int read_fd() const { return rfd_; }

    // start the front pass over ids[from .. to) on the worker thread.  from == 0: from an empty state.  from > 0: the front continues at position from; when sync is
    // not empty it first takes that state (Q4Engine::export_state(0, L, sync, err, 3, sync_from) of the main engine at position from: the K / V cells of [sync_from, from)
    // and the rest of the state of layers [0, L)); when it is empty the front must already be at from (the previous pass ended there).
    bool start(const int* ids, int from, int to, std::vector<uint8_t>&& sync, int sync_from, std::string& err) {
        if (th_.joinable()) { err = "pipe front: a pass is still running"; return false; }
        if (!eng || dev < 0 || L < 1) { err = "pipe front: not set up"; return false; }
        if (from < 0 || to <= from) { err = "pipe front: empty range"; return false; }
        if (rfd_ < 0 && !open_fds(err)) return false;
        if (!hb_) {   // pinned host memory is usable from every card; allocated with the caller's current device (which stays as it is)
            if (cudaMallocHost(&hb_, static_cast<size_t>(chunk) * eng->streams_width() * sizeof(float)) != cudaSuccess) { err = "pipe front: host buffer"; return false; }
        }
        ids_.assign(ids, ids + to);
        from_ = from;
        sync_ = std::move(sync);
        sync_from_ = sync_from;
        ok_ = true;
        terr_.clear();
        th_ = std::thread([this] { run(); });
        return true;
    }
    bool start(const int* ids, int P, std::string& err) { return start(ids, 0, P, {}, 0, err); }

    // wait for the pass (after the main engine has read everything); false = the front failed (its error in err)
    bool join(std::string& err) {
        if (th_.joinable()) th_.join();
        if (!ok_) { err = "pipe front: " + terr_; abort(); return false; }
        return true;
    }

    // a pass that will not be read to its end (cancel, main engine error): close the pipe so the writer stops, wait for it; the next start() opens a new pipe
    void abort() {
        if (rfd_ >= 0) { ::close(rfd_); rfd_ = -1; }
        if (th_.joinable()) th_.join();
        close_fds();
    }

private:
    int rfd_ = -1, wfd_ = -1;
    float* hb_ = nullptr;
    std::thread th_;
    std::vector<int> ids_;
    int from_ = 0, sync_from_ = 0;
    std::vector<uint8_t> sync_;
    bool ok_ = true;
    std::string terr_;

    bool open_fds(std::string& err) {
        static const bool sig = [] { std::signal(SIGPIPE, SIG_IGN); return true; }();   // a closed read end gives the writer EPIPE, not a signal
        (void) sig;
        int fds[2];
        if (::pipe2(fds, O_CLOEXEC) != 0) { err = "pipe front: pipe2"; return false; }
        ::fcntl(fds[1], F_SETPIPE_SZ, 1 << 20);
        rfd_ = fds[0];
        wfd_ = fds[1];
        return true;
    }
    void close_fds() {
        if (rfd_ >= 0) { ::close(rfd_); rfd_ = -1; }
        if (wfd_ >= 0) { ::close(wfd_); wfd_ = -1; }
    }
    static bool wr(int fd, const void* p, size_t n) {
        const char* c = static_cast<const char*>(p);
        while (n) { const ssize_t r = ::write(fd, c, n); if (r <= 0) return false; c += r; n -= static_cast<size_t>(r); }
        return true;
    }
    void run() {
        const auto t0 = std::chrono::steady_clock::now();
        auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        std::string err;
        cudaSetDevice(dev);
        Q4Engine& E = *eng;
        const int P = static_cast<int>(ids_.size()), HD = E.streams_width();
        bool ok = true;
        busy_s = 0;
        if (from_ == 0) E.reset();
        else if (!sync_.empty()) {   // no reset: the K / V cells of [0, sync_from) the front already holds stay
            E.set_sequence(from_, from_ >= 2 ? ids_[from_ - 2] : -1, ids_[from_ - 1]);
            ok = E.import_state(0, L, sync_.data(), sync_.size(), err, 3, sync_from_);
            sync_.clear();
            sync_.shrink_to_fit();
        } else if (E.pos() != from_) { ok = false; err = "front at position " + std::to_string(E.pos()) + ", pass starts at " + std::to_string(from_); }
        std::vector<uint8_t> kvd;
        for (int done = from_; ok && done < P;) {
            const int n = std::min(chunk, P - done);
            const double tb = secs();
            if (done + n < P) E.hint_next(ids_.data() + done + n, std::min(chunk, P - done - n));
            ok = E.forward_part(ids_.data() + done, n, 0, L, nullptr, hb_, err);
            busy_s += secs() - tb;
            kvd.clear();
            ok = ok && E.export_state(0, L, kvd, err, 1, done);   // the K / V cells of this chunk go with it
            const int32_t nn = n;
            const uint64_t kb = kvd.size();
            if (ok && !(wr(wfd_, &nn, 4) && wr(wfd_, hb_, static_cast<size_t>(n) * HD * sizeof(float)) && wr(wfd_, &kb, 8) && wr(wfd_, kvd.data(), kvd.size()))) { ok = false; err = "pipe write"; }
            done += n;
        }
        sent_s = secs();
        std::vector<uint8_t> blob;
        ok = ok && E.export_state(0, L, blob, err, 2);
        const uint64_t sb = blob.size();
        if (ok && !(wr(wfd_, &sb, 8) && wr(wfd_, blob.data(), blob.size()))) { ok = false; err = "pipe write (state)"; }
        if (!ok) { terr_ = err; ok_ = false; ::close(wfd_); wfd_ = -1; }   // the reader sees the end of the pipe and fails instead of waiting
    }
};

}  // namespace strata::q4lite
#endif
