// Independently construct each record, enumerate absolute substitutions and
// decode every received word. The hidden index is used only for the fresh reply and scoring.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace std;
using Row=array<int,7>;
using Word=uint64_t;
struct Model {
    int n;
    int response(int i,int q)const{
        int u=q/n,v=q%n;
        if(i<n)return (i+u+v)%n;
        if(i<2*n)return (i+u-v)%n;
        return ((i/n-2+u)*(i%n+v))%n;
    }
};
void run(int n,Row loc,int mode,const char* name){
    Model m{n};
    int N=n*(n+2),md=7;
    vector<Row> B(N);
    for(int i=0;i<N;i++){
        for(int j=0;j<7;j++)B[i][j]=m.response(i,loc[j]);
        for(int h=0;h<i;h++){
            int d=0;
            for(int j=0;j<7;j++)d+=B[i][j]!=B[h][j];
            md=min(md,d);
        }
    }
    const size_t total=size_t(N)*(1+7*(n-1)+21*(n-1)*(n-1));
    assert(N<=1024 && n<=32);
    vector<Word> words;
    words.reserve(total);
    auto start=chrono::steady_clock::now();
    for(int i=0;i<N;i++){
        Row r=B[i];
        int bit=mode==0 ? (r[0]^r[1])&1 : ((r[0]==r[1])^(mode==2 && r[0]==r[4]));
        auto emit=[&](){
            Word key=bit;
            for(int v:r)key=(key<<5)|v;
            words.push_back((key<<10)|i);
        };
        emit();
        for(int j=0;j<7;j++){
            for(int a=0;a<n;a++)if(a!=B[i][j]){
                r[j]=a;emit();
                for(int k=j+1;k<7;k++){
                    for(int b=0;b<n;b++)if(b!=B[i][k]){r[k]=b;emit();}
                    r[k]=B[i][k];
                }
            }
            r[j]=B[i][j];
        }
    }
    assert(words.size()==total);
    sort(words.begin(),words.end());
    assert(adjacent_find(words.begin(),words.end())==words.end());
    size_t read=0,correct=0,refused=0;
    for(size_t i=0,j;i<total;i=j){
        j=i+1;
        while(j<total && (words[j]>>10)==(words[i]>>10))j++;
        // The range of candidate identities is the compiled inverse relation
        // indexed by (received record, tag), shared by all cases in this group.
        if(j-i==1){correct++;continue;}
        int decoder[32],q=0;
        for(;q<n*n;q++){
            fill_n(decoder,32,-1);
            bool ok=true;
            for(auto k=i;k<j;k++){
                int candidate=words[k]&1023,v=m.response(candidate,q);
                if(decoder[v]!=-1){ok=false;break;}
                decoder[v]=candidate;
            }
            if(ok)break;
        }
        if(q==n*n){refused+=j-i;continue;}
        for(auto k=i;k<j;k++){
            int truth=words[k]&1023;
            int reply=m.response(truth,q);
            read++;
            int prediction=decoder[reply];
            assert(prediction==truth);correct++;
        }
    }
    assert(correct+refused==total);
    cout<<name<<" "<<md<<" "<<total<<" "<<correct<<" "<<read<<" "<<refused<<" "
        <<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;
}
int main(){
    cout<<"method distance cases correct reads refused enumeration_seconds"<<endl;
    run(10,{0,1,10,11,2,12,23},0,"original10");
    run(10,{0,5,10,11,2,12,23},1,"changed10");
    run(30,{0,1,30,31,2,32,63},0,"original30");
    run(30,{0,15,30,31,2,32,63},2,"stress30");
    run(30,{0,15,30,31,10,32,63},2,"naive30");
    run(30,{0,15,30,31,10,32,153},2,"first30");
    run(30,{0,15,30,31,10,32,213},2,"final30");
}
