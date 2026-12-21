// Compare the raw, unrounded output of both value mixers on the same inputs.
#define M5_NO_MAIN
#include "../engine/m5.cu"
#include <random>
#include <numeric>
template<class T> T *card(size_t n) { T *p; CK(cudaMalloc(&p,n*sizeof(T))); return p; }
int main() {
 using namespace m5;
 constexpr int C=5*32*BT,P=2,N=P*aOUT;
 int *li=card<int>(P*aTOPK);

 float *a=card<float>(N),*b=card<float>(N),*scores=card<float>(C*P*aQH), *V=card<float>(C*aHD);
 std::mt19937 randgen(8731);
 std::vector<float> scores0(C*P*aQH),x(N),y(N);
 std::vector<float> vals(C*aHD);
 for(auto &v:vals) v=float(int(randgen()%20001)-10000)/2500;
 CK(cudaMemcpy(V,vals.data(),vals.size()*4,cudaMemcpyHostToDevice));
 cudaEvent_t start,end; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
 for(int n:{1,255,2047,2048,2049,2959,8191,8192,11760,16384,32368,32768,40959})
 for(int kind=0;kind<4;kind++) {
   std::vector<int> idx(P*aTOPK,-1);

   for(int r=0;r<P;r++){
     std::vector<int> seq(n+r); std::iota(seq.begin(),seq.end(),0);
     if(kind==0||kind==3)std::shuffle(seq.begin(),seq.end(),randgen);
     if(kind==1)std::reverse(seq.begin(),seq.end());
     if(kind==2)std::sort(seq.begin(),seq.end(),[](int a,int b){return a%BT<b%BT;});
     seq.resize(std::min(n+r,(int)aTOPK)); std::sort(seq.begin(),seq.end());
     int j=0;for(int v:seq){idx[r*aTOPK+j++]=v;}
   }
   for(float &v:scores0) v=kind==3?float(randgen()%3):float(int(randgen()%20001)-10000)/(kind==2?40.f:1000.f);

   CK(cudaMemcpy(li,idx.data(),idx.size()*4,cudaMemcpyHostToDevice));

   const dim3 gr(aQH,P);
   auto run=[&](int m){
     if(m) k_amix_group<<<gr,aHD*aMT>>>(V,li,scores,C,b,0);
     else k_amix_li<<<gr,aHD*aMT>>>(V,li,scores,C,a,0);
   };
   CK(cudaMemcpy(scores,scores0.data(),scores0.size()*4,cudaMemcpyHostToDevice));
   CK(cudaMemset(a,0,N*4)); CK(cudaMemset(b,255,N*4));
   run(0);run(1);
   CK(cudaMemcpy(x.data(),a,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(),b,N*4,cudaMemcpyDeviceToHost));
   if(memcmp(x.data(),y.data(),N*4)) die("mix mismatch n=%d kind=%d",n,kind);
   fprintf(stderr,"exact %d %d %d\n",n,kind,N);
   if(kind==0 && (n==2959||n==11760||n==32368)){
     for(int rep=0;rep<34;++rep) for(int j=0;j<2;++j){
       int mode=j^(rep&1);

       CK(cudaEventRecord(start)); run(mode); CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end));
       float ms; CK(cudaEventElapsedTime(&ms,start,end));
       if(rep>=4) fprintf(stderr,"sample %d %d %.5f\n",n,mode,ms*1000);
     }
   }
 }
}
