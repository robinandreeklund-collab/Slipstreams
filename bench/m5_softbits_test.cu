// Build with the same model macros and floating-point flags as serve_m5.cu.
#define M5_NO_MAIN
#include "../engine/m5.cu"
#include <random>
#include <numeric>
template<class T> T *card(size_t n) { T *p; CK(cudaMalloc(&p,n*sizeof(T))); return p; }
int main() {
 using namespace m5;
 constexpr int C=5*32*BT,P=2,N=C*P*aQH;
 int *pos=card<int>(1),*li=card<int>(P*aTOPK);
 uint8_t *mask=card<uint8_t>(C*P);
 float *a=card<float>(N),*b=card<float>(N),*orig=card<float>(N);
 std::mt19937 randgen(8731);
 std::vector<float> scores0(N),x(N),y(N);
 cudaEvent_t start,end; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
 for(int n:{1,255,2047,2048,2049,2959,8191,8192,11760,16384,32368,32768,40959})
 for(int kind=0;kind<4;kind++) {
   std::vector<int> idx(P*aTOPK,-1);
   std::vector<uint8_t> ms(C*P,0);
   for(int r=0;r<P;r++){
     std::vector<int> seq(n+r); std::iota(seq.begin(),seq.end(),0);
     if(kind==0||kind==3)std::shuffle(seq.begin(),seq.end(),randgen);
     if(kind==1)std::reverse(seq.begin(),seq.end());
     if(kind==2)std::sort(seq.begin(),seq.end(),[](int a,int b){return a%BT<b%BT;});
     seq.resize(std::min(n+r,(int)aTOPK)); std::sort(seq.begin(),seq.end());
     int j=0;for(int v:seq){idx[r*aTOPK+j++]=v;ms[r*C+v]=1;}
   }
   for(float &v:scores0) v=kind==3?float(randgen()%3):float(int(randgen()%20001)-10000)/(kind==2?40.f:1000.f);
   int p=n-1;
   CK(cudaMemcpy(pos,&p,4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(li,idx.data(),idx.size()*4,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(mask,ms.data(),ms.size(),cudaMemcpyHostToDevice));
   const dim3 gr(aQH,P);
   auto run=[&](int m){
     if(m) k_softbits<5><<<gr,BT>>>(li,b,C);
     else k_asoft<true><<<gr,BT>>>(mask,pos,a,C,C);
   };
   CK(cudaMemcpy(a,scores0.data(),N*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(b,a,N*4,cudaMemcpyDeviceToDevice));
   CK(cudaMemcpy(orig,a,N*4,cudaMemcpyDeviceToDevice));
   run(0);run(1);
   CK(cudaMemcpy(x.data(),a,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(),b,N*4,cudaMemcpyDeviceToHost));
   if(memcmp(x.data(),y.data(),N*4)) die("softmax mismatch n=%d kind=%d",n,kind);
   fprintf(stderr,"exact %d %d %d\n",n,kind,N);
   if(kind==0 && (n==2959||n==11760||n==32368)){
     for(int rep=0;rep<34;++rep) for(int j=0;j<2;++j){
       int mode=j^(rep&1);
       CK(cudaMemcpyAsync(mode?b:a,orig,N*4,cudaMemcpyDeviceToDevice));
       CK(cudaEventRecord(start)); run(mode); CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end));
       float ms; CK(cudaEventElapsedTime(&ms,start,end));
       if(rep>=4) fprintf(stderr,"sample %d %d %.5f\n",n,mode,ms*1000);
     }
   }
 }
}
