#include "clock.h"

double cpuSecond()
{
  struct timeval tp;
  gettimeofday(&tp,NULL);
  return((double)tp.tv_sec+(double)tp.tv_usec*1e-6);
}

void sumArrays(float * a,float * b,float * res,const int size)
{
  for(int i=0;i<size;i+=4)
  {
    res[i]=a[i]+b[i];
    res[i+1]=a[i+1]+b[i+1];
    res[i+2]=a[i+2]+b[i+2];
    res[i+3]=a[i+3]+b[i+3];
  }
}

// 随便初始化待计算数组
void initialData(float * a_h, int nElem)
{
  for (int i = 0; i < nElem; i++) {
    a_h[i] = i;
  }
}

// 检查GPU计算结果
void checkResult(float * cpu_result, float * gpu_result, int nElem)
{
  printf("cpu_result: ");
  for (int i = 0; i < 32; i += 4) {
    printf("%f ", cpu_result[i]);
  }
  printf("\n");

  printf("gpu_result: ");
  for (int i = 0; i < 32; i += 4) {
    printf("%f ", gpu_result[i]);
  }
  printf("\n");

  printf("compute result: ");
  for (int i = 0; i < nElem; i++) {
    if(cpu_result[i] != gpu_result[i]) {
      printf("%d:%f:%f",i , cpu_result[i], gpu_result[i]);
      printf("error\n");
      return;
    }
  }
  printf("right\n");
  return;
}

__global__ void sumArraysGPU(float*a,float*b,float*res)
{
  int i=threadIdx.x + blockIdx.x * blockDim.x;
  res[i]=a[i]+b[i];
}

int main(int argc,char **argv)
{
  int dev = 0;
  cudaSetDevice(dev);

  int nElem = 16777216;
  printf("Vector size:%d\n",nElem);
  int nByte=sizeof(float)*nElem;
  float *a_h=(float*)malloc(nByte);
  float *b_h=(float*)malloc(nByte);
  float *res_h=(float*)malloc(nByte);
  float *res_from_gpu_h=(float*)malloc(nByte);
  memset(res_h,0,nByte);
  memset(res_from_gpu_h,0,nByte);

  float *a_d,*b_d,*res_d;
  CHECK(cudaMalloc((float**)&a_d,nByte));
  CHECK(cudaMalloc((float**)&b_d,nByte));
  CHECK(cudaMalloc((float**)&res_d,nByte));

  initialData(a_h,nElem);
  initialData(b_h,nElem);

  CHECK(cudaMemcpy(a_d,a_h,nByte,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(b_d,b_h,nByte,cudaMemcpyHostToDevice));

  dim3 block(512);
  dim3 grid(nElem/block.x);

  double iStart,iElaps;
  iStart=cpuSecond();
  printf("Execution configuration<<<%d,%d>>>\n",block.x,grid.x);
  sumArraysGPU<<<grid,block>>>(a_d,b_d,res_d);
  cudaDeviceSynchronize();
  iElaps=cpuSecond()-iStart;
  printf("GPU cost time: %lf\n", iElaps);

  CHECK(cudaMemcpy(res_from_gpu_h,res_d,nByte,cudaMemcpyDeviceToHost));
  iStart=cpuSecond();
  sumArrays(a_h,b_h,res_h,nElem);
  iElaps=cpuSecond()-iStart;
  printf("CPU cost time: %lf\n", iElaps);

  checkResult(res_h,res_from_gpu_h,nElem);
  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(res_d);

  free(a_h);
  free(b_h);
  free(res_h);
  free(res_from_gpu_h);

  return 0;
}