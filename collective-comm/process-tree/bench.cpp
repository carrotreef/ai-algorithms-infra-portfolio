// Linux, one process per rank. Edge r connects child r to (r-1)/2.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
using Clock = std::chrono::steady_clock;
constexpr int warm = 10, samples = 100;
struct Shared {
    pthread_barrier_t barrier;
    double comm[4], step[4];
};
Shared *shared;
int edge[4][2];

void check(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "IPC, setup or numerical check failed\n");
        std::abort();
    }
}
void sync_all() {
    int rc = pthread_barrier_wait(&shared->barrier);
    check(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
}
void transfer(int fd, void *data, size_t bytes, bool send) {
    auto p = static_cast<char *>(data);
    while (bytes) {
        ssize_t done = send ? write(fd, p, bytes) : read(fd, p, bytes);
        check(done > 0);
        p += done;
        bytes -= done;
    }
}

template<class T>
void run(int r, int ranks, int n, int batch, int buckets) {
    std::vector<T> x(batch*n), w(n), g(n), tmp(n);
    std::vector<double> expected(n);
    for (int i=0; i<batch*n; ++i)
        x[i] = ((i*17 + r*13)%101 - 50)/51.0;
    // Independent serial FP64 gradient at w=0 for target 1.
    for (int k=0; k<ranks; ++k)
        for (int i=0; i<batch*n; ++i)
            expected[i%n] -= ((i*17 + k*13)%101 - 50)/51.0 / batch;

    for (int it=-warm-1; it<samples; ++it) {
        std::fill(w.begin(), w.end(), T(0));
        std::fill(g.begin(), g.end(), T(0));
        sync_all();
        auto start = Clock::now();
        for (int b=0; b<batch; ++b) {
            T residual = -1;
            for (int j=0; j<n; ++j) residual += x[b*n+j]*w[j];
            for (int j=0; j<n; ++j) g[j] += residual*x[b*n+j]/batch;
        }
        auto begin = Clock::now();
        for (int b=0; b<buckets; ++b) {
            int lo = n*b/buckets, len = n*(b+1)/buckets - lo;
            size_t bytes = len*sizeof(T);
            int first = 2*r+1, end = std::min(first+2, ranks);
            for (int c=first; c<end; ++c) {
                transfer(edge[c][0], tmp.data(), bytes, false);
                for (int j=0; j<len; ++j) g[lo+j] += tmp[j];
            }
            if (r) {
                transfer(edge[r][1], g.data()+lo, bytes, true);
                transfer(edge[r][1], g.data()+lo, bytes, false);
            }
            for (int c=first; c<end; ++c)
                transfer(edge[c][0], g.data()+lo, bytes, true);
        }
        auto finish = Clock::now();
        for (int j=0; j<n; ++j) w[j] -= T(0.01)*g[j]/ranks;
        auto stop = Clock::now();
        using Us = std::chrono::duration<double, std::micro>;
        shared->comm[r] = Us(finish-begin).count();
        shared->step[r] = Us(stop-start).count();
        sync_all();
        double tol = sizeof(T)==4 ? 2e-6 : 1e-12;
        for (int j=0; j<n; ++j) {
            double bound = tol*(1+std::abs(expected[j]));
            check(std::abs(g[j]-expected[j]) <= bound);
            check(std::abs(w[j]*100.0*ranks+expected[j]) <= bound);
        }
        if (!r && it>=0) {
            auto slowest = [ranks](double *v){return *std::max_element(v,v+ranks);};
            std::printf("%d,%zu,%d,%d,%d,%d,%.3f,%.3f\n", ranks,
                        sizeof(T)*8,n,batch,buckets,it,slowest(shared->comm),
                        slowest(shared->step));
        }
    }
}

int main() {
    shared = static_cast<Shared *>(mmap(nullptr,sizeof(Shared),PROT_READ|PROT_WRITE,
                                        MAP_SHARED|MAP_ANONYMOUS,-1,0));
    check(shared != MAP_FAILED);
    pthread_barrierattr_t attr;
    check(!pthread_barrierattr_init(&attr));
    check(!pthread_barrierattr_setpshared(&attr,PTHREAD_PROCESS_SHARED));
    for (int p : {2,3,4}) {
        check(!pthread_barrier_init(&shared->barrier,&attr,p));
        for (int i=1;i<p;++i) check(!socketpair(AF_UNIX,SOCK_STREAM,0,edge[i]));
        std::fflush(stdout);
        int r=0;
        for (int i=1;i<p;++i) {
            pid_t pid=fork();
            check(pid>=0);
            if (!pid) { r=i; break; }
        }
        for (int i=1;i<p;++i) {
            if (r!=(i-1)/2) close(edge[i][0]);
            if (r!=i) close(edge[i][1]);
        }
        run<double>(r,p,1,1,1);
        for (int n : {17,65537})
            for (int batch : {1,32})
                for (int buckets : {1,8})
                    run<float>(r,p,n,batch,buckets);
        if (r) _exit(0);
        for (int i=1;i<p;++i) {
            int status;
            check(wait(&status)>0 && status==0);
            if (i<=2) close(edge[i][0]);
        }
        check(!pthread_barrier_destroy(&shared->barrier));
    }
}
