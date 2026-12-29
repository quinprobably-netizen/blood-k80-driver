#pragma once
#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
using V=std::vector<float>;
using std::string;
// Once the dies have work, nothing may unwind: a destructor would free memory or a context that the work still uses.
// From then on a failure prints ERROR and ends the process at once.
inline bool live=false;
[[noreturn]] inline void fail(const string &why,int code=1){
    std::cerr<<"ERROR "<<why<<"\n"<<std::flush;
    std::_Exit(code);
}
inline void require(bool ok,const string &why){
    if(ok)return;
    if(live)fail(why);
    throw std::runtime_error(why);
}
inline double seconds(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

// The calling thread participates. The worker barrier also keeps captured
// temporaries alive until the final row has been written.
class Pool{
    std::vector<std::thread> workers;
    std::condition_variable begin,done;
    std::mutex mu;
    std::function<void(int)> body;
    int generation=0,left=0,count=0;
    std::atomic<int> next{0};
    bool stop=false;
    void chunk()noexcept{
        try{for(;;){int j=next++;if(j>=count)break;body(j);}}
        catch(const std::exception &e){fail(e.what());}
        catch(...){fail("unknown failure in a worker");}
    }
    void loop(){
        int seen=0;
        std::unique_lock<std::mutex> lock(mu);
        for(;;){
            begin.wait(lock,[&]{return generation!=seen || stop;});
            if(stop)return;
            seen=generation;
            lock.unlock();
            chunk();
            lock.lock();
            if(!--left)done.notify_one();
        }
    }
public:
    explicit Pool(int n){
        require(n>=1 && n<=8,"worker count");
        for(int i=1;i<n;i++)workers.emplace_back([this]{loop();});
    }
    ~Pool(){
        {std::lock_guard<std::mutex> lock(mu);stop=true;}
        begin.notify_all();
        for(auto &w:workers)w.join();
    }
    int size()const{return 1+int(workers.size());}
    template<class F> void for_each(int n,F fn){
        if(n<2 || workers.empty()){for(int i=0;i<n;++i)fn(i);return;}
        std::unique_lock<std::mutex> lock(mu);
        body=fn;count=n;next=0;left=int(workers.size());++generation;
        lock.unlock();begin.notify_all();chunk();lock.lock();
        done.wait(lock,[&]{return left==0;});
        body=nullptr;
    }
};
inline float half(uint16_t h){return _cvtsh_ss(h);}
inline float brain(uint16_t h){uint32_t x=uint32_t(h)<<16;float y;std::memcpy(&y,&x,4);return y;}
inline float sigmoid(float f){return 1.f/(1.f+std::exp(-f));}
inline float hsum(__m256 x){
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    a=_mm_hadd_ps(a,a);return _mm_cvtss_f32(_mm_hadd_ps(a,a));
}
inline float dot(const float *a,const float *b,int n){
    __m256 r=_mm256_setzero_ps();
    int i=0;
    for(;i+8<=n;i+=8)r=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),r);
    float out=hsum(r);
    for(;i<n;++i)out+=a[i]*b[i];
    return out;
}
inline float dot_half(const uint16_t *a,const float *b,int n){
    __m256 r=_mm256_setzero_ps();
    for(int i=0;i<n;i+=8){
        __m128i row=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i));
        r=_mm256_fmadd_ps(_mm256_cvtph_ps(row),_mm256_loadu_ps(b+i),r);
    }
    return hsum(r);
}
// Cephes expf, within about two units in the last place of libm.
inline __m256 exp8(__m256 x){
    const auto c=[](float f){return _mm256_set1_ps(f);};
    x=_mm256_max_ps(c(-87.f),_mm256_min_ps(c(88.f),x)); // this operand order keeps NaN
    __m256 n=_mm256_round_ps(_mm256_mul_ps(x,c(1.44269504088896341f)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(n,c(0.693359375f),x);x=_mm256_fnmadd_ps(n,c(-2.12194440e-4f),x);
    __m256 y=c(1.9875691500e-4f);
    for(float f:{1.3981999507e-3f,8.3334519073e-3f,4.1665795894e-2f,1.6666665459e-1f,5.0000001201e-1f})
        y=_mm256_fmadd_ps(y,x,c(f));
    y=_mm256_fmadd_ps(_mm256_mul_ps(y,x),x,_mm256_add_ps(x,c(1.f)));
    __m256i e=_mm256_slli_epi32(_mm256_cvtps_epi32(n),23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y),e));
}
// Sum of exp(s - hi) in double precision. Writes the terms to out if given.
inline double exp_sum(const float *s,int n,float hi,float *out=nullptr){
    __m256d a=_mm256_setzero_pd(),b=a;
    double sum=0;
    int i=0;
    for(;i+8<=n;i+=8){
        const __m256 e=exp8(_mm256_sub_ps(_mm256_loadu_ps(s+i),_mm256_set1_ps(hi)));
        a=_mm256_add_pd(a,_mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        b=_mm256_add_pd(b,_mm256_cvtps_pd(_mm256_extractf128_ps(e,1)));
        if(out)_mm256_storeu_ps(out+i,e);
    }
    alignas(32) double part[4];
    _mm256_store_pd(part,_mm256_add_pd(a,b));
    for(double v:part)sum+=v;
    for(;i<n;++i){const float e=std::exp(s[i]-hi);sum+=e;if(out)out[i]=e;}
    return sum;
}
inline void activate(V &x){
    for(auto &v:x){float a=v>0?16*std::tanh(v/16):0;v=a*a;}
}
inline void softmax(V &s){
    float hi=*std::max_element(s.begin(),s.end());double sum=0;
    for(auto &f:s){f=std::exp(f-hi);sum+=f;}
    require(std::isfinite(sum)&&sum>0,"nonfinite softmax");
    for(auto &f:s)f/=sum;
}
inline void l2(float *x,int n){
    float f=1.f/std::sqrt(dot(x,x,n)+1.e-6f);
    for(int j=0;j<n;j++)x[j]*=f;
}
inline V rms(V x,const V& w,int group=0){
    if(!group)group=int(x.size());
    require(group>0&&x.size()==w.size()&&x.size()%group==0,"rms size");
    for(int i=0;i<int(x.size());i+=group){
        float a=1.f/std::sqrt(dot(&x[i],&x[i],group)/group+1.e-5f);
        for(int j=i;j<i+group;++j)x[j]*=a*w[j];
    }
    return x;
}
inline V centered(V x,const V&w,const V&b){
    require(x.size()==w.size()&&x.size()==b.size(),"layer norm size");
    float m=std::accumulate(x.begin(),x.end(),0.)/x.size();
    for(float &v:x)v-=m;
    float k=1.f/std::sqrt(dot(x.data(),x.data(),int(x.size()))/x.size()+1.e-6f);
    for(size_t j=0;j<x.size();++j)x[j]=x[j]*k*w[j]+b[j];
    return x;
}
// GDP state is [key_dim=128,value_dim=64] for each of the 24 heads.
inline void update(float *s,const float *k,const float *v,float beta){
    alignas(32) float delta[64]={};
    for(int i=0;i<128;++i)
        for(int j=0;j<64;++j)delta[j]+=s[i*64+j]*k[i];
    for(int j=0;j<64;++j)delta[j]=beta*(v[j]-delta[j]);
    for(int i=0;i<128;++i)
        for(int j=0;j<64;++j)s[i*64+j]+=k[i]*delta[j];
}
inline std::vector<std::pair<float,int>> routes(const V& scores,const V& bias){
    require(scores.size()==512&&bias.size()==512,"router size");
    std::vector<std::pair<float,int>> r;
    for(int i=0;i<512;++i)r.emplace_back(sigmoid(scores[i])+bias[i],i);
    std::partial_sort(r.begin(),r.begin()+10,r.end(),[](auto x,auto y){
        return x.first==y.first ? x.second<y.second : x.first>y.first;
    });
    r.resize(10);
    double sum=0;
    for(auto &[w,i]:r){w=sigmoid(scores[i]);sum+=w;}
    for(auto &t:r)t.first*=3.16/std::max(1./16384,sum);
    return r;
}
