#pragma once
#include "nano.hpp"
#include "fitq_projection.h"
#include <memory>
#ifdef WITH_CPU
// The CPU fallback of kernel v4 (fitq_cpu.cpp) on streams as the model file has them. 128 rows at a time go through
// fitq_reorder() in a copy, so the file's pages stay clean and nothing the size of the model is held twice.
// streams: the first tile of row 0 at the first column, group: bytes from one group of 16 inputs to the next.
// scratch: fitq_cpu_input()'s of this input. Rows first..last, multiples of 128, of y.
static inline void project_stored(const uint8_t *streams,size_t group,int words,const float *row_scales,
                                  const uint32_t *output_signs,const uint8_t *mask,float *y,const float *scratch,
                                  int n_in,int first,int last){
    const int code=fitq_code(words);
    require(code>=0,"packed format");
    const size_t tiles=size_t(8)*words;  // u32 of 128 rows in a group
    std::vector<uint32_t> copy(tiles*(n_in/16));
    for(int r=first;r<last;r+=128){
        for(int k=0;k<n_in/16;++k)std::memcpy(copy.data()+k*tiles,streams+k*group+size_t(r/16)*words*4,tiles*4);
        require(!fitq_reorder(copy.data(),128,n_in,code),"reorder");
        require(!fitq_cpu_project(FITQ_CODES[code].name,copy.data(),row_scales+r,output_signs+r/32,mask?mask+r:nullptr,
                                  y+r,scratch,128,n_in,1,0,128),"CPU projection");
    }
}
#endif
struct File {
    const uint8_t *base=nullptr;
    size_t bytes=0;
    File()=default;
    File(const File&)=delete;
    ~File(){if(base)munmap((void*)base,bytes);}
    void open(const string& file,size_t len) {
        int fd=::open(file.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        require(fd>=0,"missing "+file);
        struct stat s{};
        require(!fstat(fd,&s) && S_ISREG(s.st_mode) && size_t(s.st_size)==len,"file length "+file);
        auto p=mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);require(p!=MAP_FAILED,"map "+file);
        base=(const uint8_t*)p;bytes=len;
    }
};
struct Matrix {
    string dtype;
    int rows=0, cols=0, words=0;
    float unit=0;
    const uint8_t *raw=nullptr,*mask=nullptr;
    const float *scale=nullptr;
    const uint32_t *input=nullptr,*output=nullptr;
    std::vector<uint32_t> inbuf,outbuf;
    size_t len()const{return size_t(rows)*cols;}
    size_t packed_bytes()const{return (len()/256)*words*4;}
    V unpack(int start,int n)const{
        require(dtype!="P" && start>=0 && n>=0 && size_t(start)+n<=len(),"unpack bounds");
        V ans(n);
        if(dtype=="F32")std::memcpy(ans.data(),raw+start*4,4*n);
        else{
            const auto *p=reinterpret_cast<const uint16_t*>(raw)+start;
            if(dtype=="F16"){for(int i=0;i<n;i++)ans[i]=half(p[i]);}
            else {for(int i=0;i<n;i++)ans[i]=brain(p[i]);}
        }
        return ans;
    }
};
struct Job {const Matrix *m;const V *x;V *y;};
struct Offload {
    virtual ~Offload()=default;
    // false only when this image is specifically assigned to the host
    virtual bool owns(const Matrix&)const=0;
    // Independent projections on all dies. start() returns after submitting
    // them. Inputs and outputs must stay in place until finish().
    virtual void start(const std::vector<Job>&)=0;
    virtual void finish()=0;
};
struct Call {string name;const V &x;};
struct Weights {
    std::array<File,11> files;
    std::unordered_map<string,Matrix> param;
    std::unordered_map<string,V> small;
    std::unique_ptr<Offload> gpu;
    Pool pool;
    int64_t packed=0;
    const uint8_t *ptr(uint64_t id,size_t bytes,size_t align=1)const{
        size_t idx=id>>40,at=id&((1ull<<40)-1);
        require(idx<files.size() && files[idx].base && at<=files[idx].bytes &&
                bytes<=files[idx].bytes-at && !(at%align),"offset outside shard or misaligned");
        return files[idx].base+at;
    }
    const uint32_t *signs(uint64_t id,int n,std::vector<uint32_t> &storage)const{
        const uint8_t *p=ptr(id,n/8);
        if(!(id&3))return reinterpret_cast<const uint32_t*>(p);
        storage.resize(n/32);std::memcpy(storage.data(),p,n/8);return storage.data();
    }
    Weights(const string& root,const string& index,int threads):pool(threads){
        std::ifstream f(index);
        string marker;
        int count=0;
        require(bool(f>>marker>>count) && marker=="nano1" && count==29664,"bad index");
        for(int i=0;i<11;i++){
            size_t n=0;require(bool(f>>n),"index missing size");
            if(n){
                require(i>=1&&i<=9&&i!=7&&i!=8,"wrong shard");
                files[i].open(root+"/model-0000"+std::to_string(i)+"-of-00010.safetensors",n);
            }
        }
        param.reserve(count);
        for(int j=0;j<count;++j){
            string k;
            require(bool(f>>k)&&!param.count(k),"tensor name");
            auto &m=param[k];
            require(bool(f>>m.dtype>>m.rows>>m.cols) && m.rows>0&&m.cols>0&&m.rows<=262144&&m.cols<=16384,"tensor "+k);
            if(m.dtype=="P"){
                uint64_t data,scale,in,out,mask;
                require(bool(f>>m.words>>m.unit>>data>>scale>>in>>out>>mask)&&
                        m.cols%128==0&&m.rows%128==0&&m.words>=12&&m.words<=48&&m.unit>0,"packed "+k);
                m.raw=ptr(data,m.packed_bytes(),4);
                m.scale=reinterpret_cast<const float*>(ptr(scale,m.rows*4,4));
                m.input=signs(in,m.cols,m.inbuf);m.output=signs(out,m.rows,m.outbuf);
                if(mask)m.mask=ptr(mask,m.rows);
            }else{
                uint64_t data;
                require((m.dtype=="BF16"||m.dtype=="F16"||m.dtype=="F32")&&bool(f>>data),"exact "+k);
                int width=m.dtype=="F32"?4:2;
                m.raw=ptr(data,m.len()*width,width);
                if(m.len()<=128*1024 && m.cols<=4)small[k]=m.unpack(0,int(m.len()));
            }
        }
        require(!(f>>marker),"unexpected index tail");
    }
    bool has(const string &k)const{return param.count(k);}
    const V& get(const string& k)const{
        auto it=small.find(k);require(it!=small.end(),"missing vector "+k);
        return it->second;
    }
    V embedding(int id)const{
        require(id>=0&&id<262144,"token");
        return param.at("embed_tokens.weight").unpack(id*3072,3072);
    }
    // Projections that do not depend on each other. The host's share, and then
    // `during`, run while the dies work on theirs.
    std::vector<V> mats(const std::vector<Call>& calls){return mats(calls,[]{});}
    template<class F> std::vector<V> mats(const std::vector<Call>& calls,F during){
        std::vector<V> out;
        std::vector<Job> device,local;
        out.reserve(calls.size());
        for(const auto &c:calls){
            auto it=param.find(c.name);
            require(it!=param.end(),"missing projection "+c.name);
            const auto &m=it->second;
            require(m.cols==int(c.x.size()),"input width "+c.name);
            out.emplace_back(m.rows);
            packed+=m.dtype=="P";
            (gpu&&m.dtype=="P"&&gpu->owns(m)?device:local).push_back({&m,&c.x,&out.back()});
        }
        if(!device.empty())gpu->start(device);
        for(const auto &j:local)host(*j.m,*j.x,*j.y);
        during();
        if(!device.empty())gpu->finish();
        for(size_t i=0;i<out.size();++i){
            // A sum that is not finite if any value is not.
            __m256 bad=_mm256_setzero_ps();size_t j=0;
            for(;j+8<=out[i].size();j+=8){__m256 v=_mm256_loadu_ps(&out[i][j]);bad=_mm256_add_ps(bad,_mm256_sub_ps(v,v));}
            float sum=hsum(bad);
            for(;j<out[i].size();++j)sum+=out[i][j]-out[i][j];
            require(sum==0,"nonfinite "+calls[i].name);
        }
        return out;
    }
    V mat(const string& k,const V& x){return std::move(mats({{k,x}})[0]);}
    void host(const Matrix& m,const V& x,V& y){
        if(m.dtype=="P"){
#ifdef WITH_CPU
            require(m.raw!=nullptr,"unplaced matrix");
            V scratch(fitq_scratch_bytes(m.cols,1)/4);
            require(!fitq_cpu_input(m.input,x.data(),scratch.data(),m.cols,1),"CPU input");
            auto jobs=std::min(pool.size(),m.rows/128);
            pool.for_each(jobs,[&](int j){
                project_stored(m.raw,size_t(m.rows)/16*m.words*4,m.words,m.scale,m.output,m.mask,y.data(),scratch.data(),
                               m.cols,128*((m.rows/128)*j/jobs),128*((m.rows/128)*(j+1)/jobs));
            });
#else
            throw std::runtime_error("no projection engine");
#endif
        }else{
            require(m.dtype=="F16" && m.cols%8==0,"unexpected dense type");
            pool.for_each((m.rows+31)/32,[&](int task){
                for(int r=task*32;r<std::min(m.rows,(task+1)*32);r++)
                    y[r]=dot_half(reinterpret_cast<const uint16_t*>(m.raw)+r*m.cols,x.data(),m.cols);
            });
        }
    }
};
