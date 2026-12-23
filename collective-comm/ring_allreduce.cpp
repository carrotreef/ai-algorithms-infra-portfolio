// Educational CPU-only ring all-reduce over real local UNIX stream sockets.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using Vec=std::vector<double>;
using Clock=std::chrono::steady_clock;

class Barrier {
    std::mutex m_; std::condition_variable cv_; size_t remaining_, total_, epoch_=0;
public:
    explicit Barrier(size_t n):remaining_(n),total_(n){}
    void wait(){
        std::unique_lock<std::mutex> lock(m_);
        auto e=epoch_;
        if(--remaining_==0){remaining_=total_;++epoch_;cv_.notify_all();}
        else cv_.wait(lock,[&]{return epoch_!=e;});
    }
};

struct Link {
    int tx=-1,rx=-1;
    Link(){
        int fds[2];
        if(socketpair(AF_UNIX,SOCK_STREAM,0,fds)<0)
            throw std::runtime_error("socketpair failed");
        tx=fds[0];rx=fds[1];
        for(int fd:{tx,rx}){
            if(fcntl(fd,F_SETFL,O_NONBLOCK)<0){
                close(tx);close(rx);tx=rx=-1;
                throw std::runtime_error("fcntl failed");
            }
        }
    }
    ~Link(){if(tx>=0)close(tx);if(rx>=0)close(rx);}
    Link(const Link&)=delete;
    Link& operator=(const Link&)=delete;
    Link(Link&& other) noexcept:tx(std::exchange(other.tx,-1)),rx(std::exchange(other.rx,-1)){}
};

void exchange(int tx,int rx,const double* sendbuf,size_t ns,double* recvbuf,size_t nr){
    auto* sb=reinterpret_cast<const char*>(sendbuf);
    auto* rb=reinterpret_cast<char*>(recvbuf);
    size_t s=0,r=0;ns*=sizeof(double);nr*=sizeof(double);
    // Nonblocking full-duplex progress: sending entire chunks first can deadlock
    // if the kernel socket buffers fill. Poll only unfinished directions.
    while(s<ns || r<nr){
        pollfd fds[2]={{s<ns?tx:-1,POLLOUT,0},{r<nr?rx:-1,POLLIN,0}};
        int rc=poll(fds,2,30000);
        if(rc<0&&errno==EINTR)continue;
        if(rc<=0)throw std::runtime_error("exchange poll failed or timed out");
        if((fds[0].revents|fds[1].revents)&(POLLERR|POLLNVAL|POLLHUP))
            throw std::runtime_error("peer socket failed");
        if(fds[0].revents&POLLOUT){
            auto n=send(tx,sb+s,ns-s,MSG_NOSIGNAL);
            if(n>0)s+=static_cast<size_t>(n);
            else if(n==0 || (errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR))
                throw std::runtime_error("send failed");
        }
        if(fds[1].revents&POLLIN){
            auto n=recv(rx,rb+r,nr-r,0);
            if(n>0)r+=static_cast<size_t>(n);
            else if(n==0 || (errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR))
                throw std::runtime_error("recv failed or peer closed");
        }
    }
}

struct Chunks{
    std::vector<size_t> offsets,count;
    Chunks(size_t n,size_t p):offsets(p),count(p){
        size_t start=0;
        for(size_t i=0;i<p;++i){
            offsets[i]=start;count[i]=n/p+(i<n%p);start+=count[i];
        }
    }
};

void ring_allreduce(Vec& data,Vec& scratch,size_t rank,size_t p,const Chunks& c,int tx,int rx){
    if(p==1)return;
    // P-1 reduce-scatter steps: each rank finishes with chunk (rank+1)%P.
    for(size_t step=0;step<p-1;++step){
        size_t send=(rank+p-step)%p,recv=(rank+p-step-1)%p;
        exchange(tx,rx,data.data()+c.offsets[send],c.count[send],scratch.data(),c.count[recv]);
        for(size_t j=0;j<c.count[recv];++j)data[c.offsets[recv]+j]+=scratch[j];
    }
    // P-1 allgather steps: forward the newly reduced chunk around the ring.
    for(size_t step=0;step<p-1;++step){
        size_t send=(rank+p+1-step)%p,recv=(rank+p-step)%p;
        exchange(tx,rx,data.data()+c.offsets[send],c.count[send],
                 data.data()+c.offsets[recv],c.count[recv]);
    }
}

size_t parse(const std::string& s,const char* name,size_t min,size_t max){
    if(s.empty()||!std::all_of(s.begin(),s.end(),[](char c){return c>='0'&&c<='9';}))
        throw std::invalid_argument(std::string(name)+" must be an unsigned integer");
    size_t end=0; auto v=std::stoull(s,&end);
    if(end!=s.size()||v<min||v>max)throw std::invalid_argument(std::string(name)+" outside permitted range");
    return static_cast<size_t>(v);
}

struct Result{double median_us=0,max_error=0,algo_gbs=0,ring_gbs=0;size_t payload_bytes=0;};
Result run(size_t ranks,size_t n,size_t reps,size_t warmup,bool random_input){
    if(n>10000000/ranks)throw std::invalid_argument("ranks*elements > 10,000,000 (memory guard)");
    Chunks chunks(n,ranks);
    std::vector<Link> links;links.reserve(ranks);
    if(ranks>1)for(size_t i=0;i<ranks;++i)links.emplace_back();
    std::vector<Vec> inputs(ranks,Vec(n)),results(ranks,Vec(n)),buffers(ranks,Vec(n/ranks+1));
    Vec reference(n,0.);
    std::mt19937 rng(42);std::uniform_int_distribution<int> dist(-100,100);
    for(size_t r=0;r<ranks;++r)
        for(size_t i=0;i<n;++i){
            inputs[r][i]=random_input?dist(rng):double(r+1)+double(i%17);
            reference[i]+=inputs[r][i];
        }
    Barrier prepared(ranks+1),ready(ranks+1),done(ranks+1);
    std::vector<std::thread> workers;
    workers.reserve(ranks);
    for(size_t rank=0;rank<ranks;++rank)
        workers.emplace_back([&,rank]{
            try{
                for(size_t iter=0;iter<reps+warmup;++iter){
                    std::copy(inputs[rank].begin(),inputs[rank].end(),results[rank].begin());
                    // Complete buffer reset before the coordinator starts timing.
                    prepared.wait();
                    ready.wait();
                    ring_allreduce(results[rank],buffers[rank],rank,ranks,chunks,
                                   ranks>1?links[rank].tx:-1,ranks>1?links[(rank+ranks-1)%ranks].rx:-1);
                    done.wait();
                    // Validate every rank and every iteration outside the timer.
                    if(results[rank]!=reference)throw std::runtime_error("oracle mismatch");
                }
            }catch(const std::exception& e){
                // Fail fast instead of leaving other worker threads at barriers.
                std::cerr<<"rank "<<rank<<": "<<e.what()<<"\n";std::abort();
            }
        });
    std::vector<double> us;us.reserve(reps);
    for(size_t iter=0;iter<reps+warmup;++iter){
        // Exclude buffer resets and prior verification; include two barriers and
        // worker scheduling as part of collective orchestration overhead.
        prepared.wait();
        auto t0=Clock::now();ready.wait();done.wait();auto t1=Clock::now();
        if(iter>=warmup)us.push_back(std::chrono::duration<double,std::micro>(t1-t0).count());
    }
    for(auto& t:workers)t.join();
    double maxerr=0;
    for(const auto& v:results)for(size_t i=0;i<n;++i)maxerr=std::max(maxerr,std::abs(v[i]-reference[i]));
    if(maxerr!=0)throw std::runtime_error("all-rank sum mismatch (max error="+std::to_string(maxerr)+")");
    std::sort(us.begin(),us.end());
    auto med=us.size()%2?us[us.size()/2]:(us[us.size()/2-1]+us[us.size()/2])/2;
    double alg=n*sizeof(double)/(med*1000);
    return {med,maxerr,alg,alg*2*(ranks-1)/ranks,n*sizeof(double)};
}

void selftest(){
    size_t cases=0;
    for(size_t p:{1u,2u,4u})
        for(size_t n:{1u,3u,16u,1025u})
            for(bool random_input:{false,true}){
                run(p,n,2,1,random_input);++cases;
            }
    // Force chunks to exceed default socket buffers; exercises partial I/O.
    run(4,262147,2,1,true);++cases;
    std::cout<<"PASS "<<cases<<" oracle cases; every rank exactly equals reference sum\n";
}

int main(int argc,char** argv){
    try{
        size_t ranks=4,n=65537,iters=30,warmup=5;bool random_input=true;
        if(argc==2&&std::string(argv[1])=="--self-test"){selftest();return 0;}
        if(argc==2&&std::string(argv[1])=="--help"){
            std::cout<<"ring_allreduce [--ranks N] [--elements N] [--iterations N] [--warmup N] [--fixed] | --self-test\n";
            return 0;
        }
        for(int i=1;i<argc;++i){
            std::string arg=argv[i];
            if(arg=="--fixed"){random_input=false;continue;}
            if(i+1>=argc)throw std::invalid_argument("missing value: "+arg);
            std::string val=argv[++i];
            if(arg=="--ranks")ranks=parse(val,"ranks",1,64);
            else if(arg=="--elements")n=parse(val,"elements",1,10000000);
            else if(arg=="--iterations")iters=parse(val,"iterations",1,10000);
            else if(arg=="--warmup")warmup=parse(val,"warmup",0,1000);
            else throw std::invalid_argument("unknown option: "+arg);
        }
        auto result=run(ranks,n,iters,warmup,random_input);
        std::cout<<std::fixed<<std::setprecision(6)
                 <<"{\"transport\":\"AF_UNIX SOCK_STREAM (local CPU threads)\","
                 <<"\"ranks\":"<<ranks<<",\"elements\":"<<n
                 <<",\"payload_bytes_per_rank\":"<<result.payload_bytes
                 <<",\"iterations\":"<<iters<<",\"warmup\":"<<warmup
                 <<",\"input\":\""<<(random_input?"seed42 integer-valued doubles":"fixed")<<"\""
                 <<",\"median_latency_us\":"<<result.median_us
                 <<",\"algorithm_GBps\":"<<result.algo_gbs
                 <<",\"normalized_ring_GBps\":"<<result.ring_gbs
                 <<",\"max_abs_error\":"<<result.max_error<<"}\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<"\n";return 2;}
}
