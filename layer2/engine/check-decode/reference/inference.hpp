#pragma once
#include "weights.hpp"

static constexpr int MAX_CONTEXT=17920;

// Each token has three independent residual streams. Attention and the routed
// shortcut both read the pre-attention state. Only the shared FFN reads after.
struct Streams {
    std::array<V,3> lane;
    explicit Streams(const V& x):lane{x,x,x}{}
    V read(const V& logits,const V& scale)const{
        require(logits.size()==3 && scale.size()==3072,"readout dimensions");
        V x(3072);
        for(int j=0;j<3;++j){
            float gain=sigmoid(logits[j]);
            for(int i=0;i<3072;++i)x[i]+=gain*lane[j][i];
        }
        return rms(std::move(x),scale);
    }
    void write(const V& y,const V& retention,const V& write_weight){
        require(y.size()==3072&&retention.size()==3&&write_weight.size()==3,"residual dimensions");
        for(int j=0;j<3;++j){
            float keep=1.f-.1f*sigmoid(-retention[j]), gain=2*sigmoid(write_weight[j]);
            for(int i=0;i<3072;++i)lane[j][i]=keep*lane[j][i]+gain*y[i];
        }
    }
};

struct History {
    V conv,state;
    V keys,values,index;
};

// The projection file orders keys, values and betas by head, then update.
// The depthwise filter follows the same channel order as each projection.
struct Forward {
    Weights &w;
    std::array<History,40> hist;
    int past=0;
    bool trace=false;
    explicit Forward(Weights& weights):w(weights){}
    void clear(){for(auto &h:hist)h=History();past=0;}
    static std::vector<Call> gdp_calls(const string &p,const V& x){
        return {{p+"q_proj",x},{p+"k_proj",x},{p+"v_proj",x},{p+"o_gate_proj",x},{p+"beta_proj.weight",x},{p+"decay_proj.weight",x}};
    }
    // Takes those six results. Returns the input of o_proj.
    V gdp(const string &p,History& h,std::vector<V>& in){
        V &q=in[0],&k=in[1],&v=in[2],&gate=in[3],&beta=in[4],&decay=in[5];
        const auto &conv=w.get(p+"conv1d.weight");
        const auto &a=w.get(p+"A_log"),&dt=w.get(p+"dt_bias");
        constexpr int C=16896;
        require(q.size()==3072 && k.size()==9216 && v.size()==4608 && conv.size()==4*C &&
                beta.size()==72 && gate.size()==1536 && decay.size()==24&&dt.size()==24&&a.size()==24,"GDP shape");
        if(h.state.empty()){h.state.resize(24*128*64);h.conv.resize(C*3);}
        auto convolve=[&](float *data,int c,int n){
            for(int j=0;j<n;++j){
                float *z=h.conv.data()+3*(c+j);
                const float *t=conv.data()+4*(c+j);
                float r=data[j];
                float u=t[0]*z[0]+t[1]*z[1]+t[2]*z[2]+t[3]*r;
                z[0]=z[1];z[1]=z[2];z[2]=r;
                data[j]=u*sigmoid(u);
            }
        };
        V out(1536);
        w.pool.for_each(24,[&](int head){
            float *s=h.state.data()+head*8192;
            float *query=q.data()+head*128;
            convolve(query,head*128,128);
            l2(query,128);
            float pre=decay[head]+dt[head];
            float tau=std::max(pre,0.f)+std::log1p(std::exp(-std::abs(pre)));
            float discount=std::exp(-std::exp(a[head])*tau);
            for(int i=0;i<8192;++i)s[i]*=discount;
            for(int j=0;j<3;++j){
                int row=head*3+j,channel=row;
                float *key=k.data()+row*128,*value=v.data()+row*64;
                convolve(key,3072+channel*128,128);
                convolve(value,12288+channel*64,64);
                l2(key,128);
                update(s,key,value,sigmoid(beta[row]));
            }
            float *y=out.data()+64*head;
            for(int r=0;r<128;++r)for(int i=0;i<64;++i)y[i]+=query[r]*s[64*r+i];
            for(int i=0;i<64;++i){
                float g=gate[64*head+i];
                y[i]*=(1.f/std::sqrt(128.f))*g*sigmoid(g);
            }
        });
        return rms(std::move(out),w.get(p+"o_norm.weight"),64);
    }
    static void append(V& a,const V& b){a.insert(a.end(),b.begin(),b.end());}
    static std::vector<Call> mqa_calls(const string &p,const V& x){
        return {{p+"q_proj",x},{p+"k_proj",x},{p+"v_proj",x},{p+"indexer_wk.weight",x}};
    }
    // Takes those four results. Returns the input of o_proj.
    V mqa(const string& p,History &h,const V& x,std::vector<V>& in){
        V &q=in[0],&k=in[1],&v=in[2];
        require(q.size()==4096&&k.size()==256&&v.size()==256,"MQA shape");
        append(h.keys,k);append(h.values,v);
        auto ik=centered(std::move(in[3]),w.get(p+"indexer_k_norm.weight"),w.get(p+"indexer_k_norm.bias"));
        require(ik.size()==128,"indexer key");
        append(h.index,ik);
        int n=int(h.index.size()/128);
        std::vector<int> indices(n);
        std::iota(indices.begin(),indices.end(),0);
        if(n>2048){
            auto ix=centered(x,w.get(p+"indexer_q_input_norm.weight"),w.get(p+"indexer_q_input_norm.bias"));
            auto iq=w.mat(p+"indexer_wq_b.weight",ix);
            auto iw=w.mat(p+"indexer_weights_proj.weight",x);
            require(iq.size()==512&&iw.size()==4,"indexer query");
            V scores(n);
            for(int j=0;j<n;++j)for(int i=0;i<4;++i)
                scores[j]+=iw[i]*std::max(0.f,dot(iq.data()+i*128,h.index.data()+j*128,128));
            std::nth_element(indices.begin(),indices.begin()+2048,indices.end(),[&](int i,int j){
                return scores[i]!=scores[j] ? scores[i]>scores[j] : i<j;
            });
            indices.resize(2048);std::sort(indices.begin(),indices.end());
        }
        V out(4096);
        w.pool.for_each(16,[&](int head){
            V s(indices.size());
            for(size_t j=0;j<s.size();j++)s[j]=dot(q.data()+head*256,h.keys.data()+indices[j]*256,256)/16;
            softmax(s);
            float *d=out.data()+head*256;
            for(size_t j=0;j<s.size();j++){
                auto r=h.values.data()+indices[j]*256;
                for(int a=0;a<256;++a)d[a]+=s[j]*r[a];
            }
        });
        return out;
    }
    // The routed experts need only the state before the mixer, so each of their
    // steps shares a submission with a step of the mixer or the shared expert:
    //   1  mixer inputs, latent down, router    2  w1 of the ten experts
    //   3  w2 of the ten, mixer output          4  latent up, shared w1    5  shared w2
    void layer(int number,Streams& s){
        const auto p="layers."+std::to_string(number)+".", a=p+"attention_connection.",f=p+"ffn_connection.";
        const auto m=p+"mixer.",e=p+"ffn.";
        const bool moe=w.has(e+"gate.weight"),recurrent=w.has(m+"A_log");
        const auto x=s.read(w.get(a+"reader.read_logit"),w.get(p+"attention_norm.weight"));
        V shortcut,latent,sum(768);
        std::vector<std::pair<float,int>> experts;
        auto calls=recurrent?gdp_calls(m,x):mqa_calls(m,x);
        if(moe){
            shortcut=s.read(w.get(e+"shortcut_moe_reader.read_logit"),w.get(e+"shortcut_moe_pre_norm.weight"));
            calls.push_back({e+"routed_expert_down_proj",shortcut});calls.push_back({e+"gate.weight",shortcut});
        }
        auto in=w.mats(calls);
        std::vector<V> hidden;
        V mixed;
        const auto mix=[&]{mixed=recurrent?gdp(m,hist[number],in):mqa(m,hist[number],x,in);};
        if(moe){
            experts=routes(in.back(),w.get(e+"router_biases"));
            latent=std::move(in[in.size()-2]);
            calls.clear();
            for(auto [weight,id]:experts){(void)weight;calls.push_back({e+"experts."+std::to_string(id)+".w1",latent});}
            hidden=w.mats(calls,mix);
        }else mix();
        calls.clear();
        calls.push_back({m+"o_proj",mixed});
        for(size_t i=0;i<hidden.size();++i){
            activate(hidden[i]);
            calls.push_back({e+"experts."+std::to_string(experts[i].second)+".w2",hidden[i]});
        }
        auto out=w.mats(calls);
        for(size_t j=0;j<experts.size();++j){
            require(out[j+1].size()==768,"latent shape");
            for(int i=0;i<768;++i)sum[i]+=experts[j].first*out[j+1][i];
        }
        s.write(out[0],w.get(a+"writer.retention_logit"),w.get(a+"writer.write_logit"));
        if(!w.has(p+"ffn_norm.weight"))return;
        const auto y=s.read(w.get(f+"reader.read_logit"),w.get(p+"ffn_norm.weight"));
        V update;
        if(moe){
            const V routed=rms(std::move(sum),w.get(e+"routed_expert_norm.weight"));
            auto two=w.mats({{e+"routed_expert_up_proj",routed},{e+"shared_w1",y}});
            activate(two[1]);
            update=w.mat(e+"shared_w2",two[1]);
            require(two[0].size()==3072 && update.size()==3072,"shared shape");
            for(int i=0;i<3072;++i)update[i]+=two[0][i];
        }else{
            update=w.mat(e+"w1",y);
            activate(update);
            update=w.mat(e+"w2",update);
        }
        s.write(update,w.get(f+"writer.retention_logit"),w.get(f+"writer.write_logit"));
    }
    V feed(const std::vector<int>& tokens,bool logits=true){
        require(!tokens.empty() && tokens.size()+past<=MAX_CONTEXT,"context exceeds 17920");
        std::vector<Streams> batch;
        for(int token:tokens)batch.emplace_back(w.embedding(token));
        for(int l=0;l<40;++l){
            for(auto &s:batch)layer(l,s);
            if(trace){
                auto& lane=batch.back().lane[0];
                std::cerr<<"layer "<<l<<" rms "<<std::sqrt(dot(lane.data(),lane.data(),3072)/3072)<<" packed "<<w.packed<<'\n';
            }
        }
        past+=int(tokens.size());
        if(!logits)return {};
        return w.mat("lm_head",batch.back().read(w.get("wide_residual_readout.read_logit"),w.get("norm.weight")));
    }
};
