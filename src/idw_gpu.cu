/*
 * idw_gpu.cu — Kernel CUDA dell'interpolazione IDW (variante NoSearch).
 *
 * Fase 3: versione naïve (1 thread = 1 nodo, punti in GLOBAL MEMORY).
 * Fase 4 v1: precisione selezionabile a runtime con --float.
 *
 * Il profiling del naïve (double) mostra che il kernel e' COMPUTE-BOUND
 * (SM ~84%, memoria ~2.6%): il collo di bottiglia e' l'aritmetica, in
 * particolare la FP64 (lenta su A6000) e la divisione. Quindi la prima
 * ottimizzazione attacca il CALCOLO passando a FP32.
 *
 * Il device-code e' templatizzato su T (float/double): un solo codice, due
 * kernel compilati; il flag sceglie quale lanciare. L'output (griglia) viene
 * riconvertito a double per confrontarlo con la baseline e misurare l'errore.
 *
 * Build:  make gpu           (default sm_86 = A6000)
 * Uso:    ./idw_gpu [N] [W] [H] [power] [seed] [--float] [--points f] [--xyz f]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_fp16.h>

#include "dataset.h"   /* self-guarded con extern "C" per il C++ */
#include "timer.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "Errore CUDA %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(_e));                                    \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* pow tipizzata: powf per float, pow per double (evita promozioni a double). */
__device__ __forceinline__ float  ipow(float  b, float  e) { return powf(b, e); }
__device__ __forceinline__ double ipow(double b, double e) { return pow(b, e); }

/* ----------------------- Kernel templatizzato su T -------------------- */
template <typename T>
__global__ void idw_kernel(const T *__restrict__ X, const T *__restrict__ Y,
                           const T *__restrict__ Z, int n,
                           T *__restrict__ grid,
                           T xmin, T ymin, T dx, T dy, int W, int H,
                           T powerDiv2, T smoothing2, int bPower2, T nodata)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= W || j >= H)
        return;

    /* coordinate a centro-cella: tutto in T (evita FP64 residuo nel path FP32) */
    const T xp = xmin + ((T)i + (T)0.5) * dx;
    const T yp = ymin + ((T)j + (T)0.5) * dy;

    T nom = (T)0, den = (T)0;
    int k = 0;

    if (bPower2)
    {
        if (smoothing2 > (T)0)
        {
            for (k = 0; k < n; k++)
            {
                const T rx = X[k] - xp, ry = Y[k] - yp;
                const T r2 = rx * rx + ry * ry + smoothing2;
                const T inv = (T)1 / r2;
                nom += inv * Z[k];   /* FMA */
                den += inv;
            }
        }
        else
        {
            for (k = 0; k < n; k++)
            {
                const T rx = X[k] - xp, ry = Y[k] - yp;
                const T r2 = rx * rx + ry * ry;
                if (r2 < (T)1e-13)   /* singolarita' */
                    break;
                const T inv = (T)1 / r2;
                nom += inv * Z[k];
                den += inv;
            }
        }
    }
    else
    {
        for (k = 0; k < n; k++)
        {
            const T rx = X[k] - xp, ry = Y[k] - yp;
            const T r2 = rx * rx + ry * ry + smoothing2;
            if (r2 < (T)1e-13)
                break;
            const T inv = (T)1 / ipow(r2, powerDiv2);
            nom += inv * Z[k];
            den += inv;
        }
    }

    T val;
    if (k != n)            val = Z[k];
    else if (den == (T)0)  val = nodata;
    else                   val = nom / den;

    grid[(size_t)j * W + i] = val;
}

/* ----------- Esegue l'intero calcolo su GPU in precisione T ------------
 * Ritorna la griglia convertita in double (grid_out) e i tempi (ms). */
template <typename T>
static void run_gpu(const PointSet *ps, int W, int H,
                    double xmin, double xmax, double ymin, double ymax,
                    double power, double smoothing, double nodata,
                    double *grid_out,
                    float *msH2D, float *msKernel, float *msD2H, float *msTot)
{
    const size_t N = ps->n;
    const size_t ncells = (size_t)W * H;

    /* punti convertiti al tipo T sul host */
    T *hX = (T *)malloc(N * sizeof(T));
    T *hY = (T *)malloc(N * sizeof(T));
    T *hZ = (T *)malloc(N * sizeof(T));
    for (size_t i = 0; i < N; i++)
    {
        hX[i] = (T)ps->X[i]; hY[i] = (T)ps->Y[i]; hZ[i] = (T)ps->Z[i];
    }

    T *dX, *dY, *dZ, *dGrid;
    CUDA_CHECK(cudaMalloc(&dX, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dY, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dZ, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dGrid, ncells * sizeof(T)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dX, hX, N * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dY, hY, N * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dZ, hZ, N * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    const dim3 block(16, 16);
    const dim3 grid_dim((W + block.x - 1) / block.x,
                        (H + block.y - 1) / block.y);
    const T dx = (T)((xmax - xmin) / W);
    const T dy = (T)((ymax - ymin) / H);
    const T powerDiv2 = (T)(power / 2.0);
    const T smoothing2 = (T)(smoothing * smoothing);
    const int bPower2 = (power / 2.0 == 1.0);

    idw_kernel<T><<<grid_dim, block>>>(dX, dY, dZ, (int)N, dGrid,
                                       (T)xmin, (T)ymin, dx, dy, W, H,
                                       powerDiv2, smoothing2, bPower2, (T)nodata);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    T *hGrid = (T *)malloc(ncells * sizeof(T));
    CUDA_CHECK(cudaMemcpy(hGrid, dGrid, ncells * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    CUDA_CHECK(cudaEventElapsedTime(msH2D, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(msKernel, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(msD2H, e2, e3));
    CUDA_CHECK(cudaEventElapsedTime(msTot, e0, e3));

    for (size_t k = 0; k < ncells; k++)
        grid_out[k] = (double)hGrid[k];

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(dX); cudaFree(dY); cudaFree(dZ); cudaFree(dGrid);
    free(hX); free(hY); free(hZ); free(hGrid);
}

/* ------------------- Kernel FP16 mixed-precision -----------------------
 * Punti sorgente in GLOBAL MEMORY come __half (dimezza il traffico L1, che
 * dopo l'FP32 e' co-collo di bottiglia), ma calcolo promosso a float:
 *  - evita l'overflow del FP16 (dist^2 ~1e6 > max half 65504);
 *  - preserva l'accuratezza aritmetica.
 * L'errore rispetto al double deriva quindi dalla sola memorizzazione a
 * mezza precisione delle coordinate/valori dei punti. */
__global__ void idw_kernel_half(const __half *__restrict__ X,
                                const __half *__restrict__ Y,
                                const __half *__restrict__ Z, int n,
                                float *__restrict__ grid,
                                float xmin, float ymin, float dx, float dy,
                                int W, int H,
                                float powerDiv2, float smoothing2,
                                int bPower2, float nodata)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= W || j >= H)
        return;

    const float xp = xmin + ((float)i + 0.5f) * dx;
    const float yp = ymin + ((float)j + 0.5f) * dy;

    float nom = 0.0f, den = 0.0f;
    int k = 0;

    if (bPower2 && smoothing2 == 0.0f)
    {
        for (k = 0; k < n; k++)
        {
            const float rx = __half2float(X[k]) - xp;
            const float ry = __half2float(Y[k]) - yp;
            const float r2 = rx * rx + ry * ry;
            if (r2 < 1e-13f)
                break;
            const float inv = 1.0f / r2;
            nom += inv * __half2float(Z[k]);   /* FMA */
            den += inv;
        }
    }
    else
    {
        for (k = 0; k < n; k++)
        {
            const float rx = __half2float(X[k]) - xp;
            const float ry = __half2float(Y[k]) - yp;
            const float r2 = rx * rx + ry * ry + smoothing2;
            if (smoothing2 == 0.0f && r2 < 1e-13f)
                break;
            const float inv = bPower2 ? 1.0f / r2 : 1.0f / powf(r2, powerDiv2);
            nom += inv * __half2float(Z[k]);
            den += inv;
        }
    }

    float val;
    if (k != n)             val = __half2float(Z[k]);
    else if (den == 0.0f)   val = nodata;
    else                    val = nom / den;

    grid[(size_t)j * W + i] = val;
}

static void run_gpu_half(const PointSet *ps, int W, int H,
                         double xmin, double xmax, double ymin, double ymax,
                         double power, double smoothing, double nodata,
                         double *grid_out,
                         float *msH2D, float *msKernel, float *msD2H, float *msTot)
{
    const size_t N = ps->n;
    const size_t ncells = (size_t)W * H;

    __half *hX = (__half *)malloc(N * sizeof(__half));
    __half *hY = (__half *)malloc(N * sizeof(__half));
    __half *hZ = (__half *)malloc(N * sizeof(__half));
    for (size_t i = 0; i < N; i++)
    {
        hX[i] = __float2half((float)ps->X[i]);
        hY[i] = __float2half((float)ps->Y[i]);
        hZ[i] = __float2half((float)ps->Z[i]);
    }

    __half *dX, *dY, *dZ;
    float *dGrid;
    CUDA_CHECK(cudaMalloc(&dX, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dY, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dZ, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dGrid, ncells * sizeof(float)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dX, hX, N * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dY, hY, N * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dZ, hZ, N * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    const dim3 block(16, 16);
    const dim3 grid_dim((W + block.x - 1) / block.x,
                        (H + block.y - 1) / block.y);
    const float dx = (float)((xmax - xmin) / W);
    const float dy = (float)((ymax - ymin) / H);
    const float powerDiv2 = (float)(power / 2.0);
    const float smoothing2 = (float)(smoothing * smoothing);
    const int bPower2 = (power / 2.0 == 1.0);

    idw_kernel_half<<<grid_dim, block>>>(dX, dY, dZ, (int)N, dGrid,
                                         (float)xmin, (float)ymin, dx, dy, W, H,
                                         powerDiv2, smoothing2, bPower2, (float)nodata);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    float *hGrid = (float *)malloc(ncells * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hGrid, dGrid, ncells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    CUDA_CHECK(cudaEventElapsedTime(msH2D, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(msKernel, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(msD2H, e2, e3));
    CUDA_CHECK(cudaEventElapsedTime(msTot, e0, e3));

    for (size_t k = 0; k < ncells; k++)
        grid_out[k] = (double)hGrid[k];

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(dX); cudaFree(dY); cudaFree(dZ); cudaFree(dGrid);
    free(hX); free(hY); free(hZ); free(hGrid);
}

/* ===================== v5a: CONSTANT MEMORY =========================
 * Punti in __constant__: l'accesso e' uniforme (a ogni iterazione tutti i
 * thread del warp leggono lo stesso punto) → broadcast dalla constant cache,
 * che allevia la pressione sulla L1/TEX. Limite: 64 KB → max 5461 punti FP32. */
#define MAX_CONST_POINTS 5461
__constant__ float c_X[MAX_CONST_POINTS];
__constant__ float c_Y[MAX_CONST_POINTS];
__constant__ float c_Z[MAX_CONST_POINTS];

__global__ void idw_kernel_const(int n, float *__restrict__ grid,
                                 float xmin, float ymin, float dx, float dy,
                                 int W, int H, float powerDiv2, float smoothing2,
                                 int bPower2, float nodata)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= W || j >= H)
        return;

    const float xp = xmin + ((float)i + 0.5f) * dx;
    const float yp = ymin + ((float)j + 0.5f) * dy;
    float nom = 0.0f, den = 0.0f;
    int k = 0;
    for (k = 0; k < n; k++)
    {
        const float rx = c_X[k] - xp, ry = c_Y[k] - yp;
        const float r2 = rx * rx + ry * ry + smoothing2;
        if (smoothing2 == 0.0f && r2 < 1e-13f)
            break;
        const float inv = bPower2 ? 1.0f / r2 : 1.0f / powf(r2, powerDiv2);
        nom += inv * c_Z[k];
        den += inv;
    }
    float val;
    if (k != n)            val = c_Z[k];
    else if (den == 0.0f)  val = nodata;
    else                   val = nom / den;
    grid[(size_t)j * W + i] = val;
}

/* Ritorna 0 se ok, 1 se N supera la capacita' della constant memory. */
static int run_gpu_const(const PointSet *ps, int W, int H,
                         double xmin, double xmax, double ymin, double ymax,
                         double power, double smoothing, double nodata,
                         double *grid_out,
                         float *msH2D, float *msKernel, float *msD2H, float *msTot)
{
    const size_t N = ps->n;
    const size_t ncells = (size_t)W * H;
    if (N > MAX_CONST_POINTS)
    {
        fprintf(stderr, "--const: N=%zu supera il limite della constant memory "
                        "(%d punti FP32). Usa --shared per N grandi.\n",
                N, MAX_CONST_POINTS);
        return 1;
    }

    float *hX = (float *)malloc(N * sizeof(float));
    float *hY = (float *)malloc(N * sizeof(float));
    float *hZ = (float *)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; i++)
    {
        hX[i] = (float)ps->X[i]; hY[i] = (float)ps->Y[i]; hZ[i] = (float)ps->Z[i];
    }

    float *dGrid;
    CUDA_CHECK(cudaMalloc(&dGrid, ncells * sizeof(float)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpyToSymbol(c_X, hX, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_Y, hY, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_Z, hZ, N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(e1));

    const dim3 block(16, 16);
    const dim3 grid_dim((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
    const float dx = (float)((xmax - xmin) / W);
    const float dy = (float)((ymax - ymin) / H);
    const float powerDiv2 = (float)(power / 2.0);
    const float smoothing2 = (float)(smoothing * smoothing);
    const int bPower2 = (power / 2.0 == 1.0);

    idw_kernel_const<<<grid_dim, block>>>((int)N, dGrid, (float)xmin, (float)ymin,
                                          dx, dy, W, H, powerDiv2, smoothing2,
                                          bPower2, (float)nodata);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    float *hGrid = (float *)malloc(ncells * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hGrid, dGrid, ncells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    CUDA_CHECK(cudaEventElapsedTime(msH2D, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(msKernel, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(msD2H, e2, e3));
    CUDA_CHECK(cudaEventElapsedTime(msTot, e0, e3));

    for (size_t k = 0; k < ncells; k++)
        grid_out[k] = (double)hGrid[k];

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(dGrid);
    free(hX); free(hY); free(hZ); free(hGrid);
    return 0;
}

/* ===================== v5b: SHARED MEMORY (tiling) ==================
 * I 256 thread del blocco caricano cooperativamente un "tile" di 256 punti in
 * shared memory (ogni punto letto dal global UNA volta per blocco, invece di
 * 256 → riuso 256×), poi tutti leggono dalla shared. Accesso in lettura di tipo
 * broadcast (stesso indice per tutti) → nessun bank conflict. */
#define TILE_SIZE 256
__global__ void idw_kernel_shared(const float *__restrict__ X,
                                  const float *__restrict__ Y,
                                  const float *__restrict__ Z, int n,
                                  float *__restrict__ grid,
                                  float xmin, float ymin, float dx, float dy,
                                  int W, int H, float powerDiv2, float smoothing2,
                                  int bPower2, float nodata)
{
    __shared__ float sX[TILE_SIZE], sY[TILE_SIZE], sZ[TILE_SIZE];

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  /* 0..255 */

    const float xp = xmin + ((float)i + 0.5f) * dx;
    const float yp = ymin + ((float)j + 0.5f) * dy;

    float nom = 0.0f, den = 0.0f;
    bool done = false;     /* singolarita' incontrata */
    float sval = 0.0f;

    for (int base = 0; base < n; base += TILE_SIZE)
    {
        const int idx = base + tid;
        if (idx < n) { sX[tid] = X[idx]; sY[tid] = Y[idx]; sZ[tid] = Z[idx]; }
        __syncthreads();

        int cnt = n - base; if (cnt > TILE_SIZE) cnt = TILE_SIZE;
        if (!done)
        {
            for (int t = 0; t < cnt; t++)
            {
                const float rx = sX[t] - xp, ry = sY[t] - yp;
                const float r2 = rx * rx + ry * ry + smoothing2;
                if (smoothing2 == 0.0f && r2 < 1e-13f) { sval = sZ[t]; done = true; break; }
                const float inv = bPower2 ? 1.0f / r2 : 1.0f / powf(r2, powerDiv2);
                nom += inv * sZ[t];
                den += inv;
            }
        }
        __syncthreads();   /* prima di sovrascrivere il tile */
    }

    if (i >= W || j >= H)
        return;
    float val;
    if (done)             val = sval;
    else if (den == 0.0f) val = nodata;
    else                  val = nom / den;
    grid[(size_t)j * W + i] = val;
}

static void run_gpu_shared(const PointSet *ps, int W, int H,
                           double xmin, double xmax, double ymin, double ymax,
                           double power, double smoothing, double nodata,
                           double *grid_out,
                           float *msH2D, float *msKernel, float *msD2H, float *msTot)
{
    const size_t N = ps->n;
    const size_t ncells = (size_t)W * H;

    float *hX = (float *)malloc(N * sizeof(float));
    float *hY = (float *)malloc(N * sizeof(float));
    float *hZ = (float *)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; i++)
    {
        hX[i] = (float)ps->X[i]; hY[i] = (float)ps->Y[i]; hZ[i] = (float)ps->Z[i];
    }

    float *dX, *dY, *dZ, *dGrid;
    CUDA_CHECK(cudaMalloc(&dX, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dZ, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dGrid, ncells * sizeof(float)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dX, hX, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dY, hY, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dZ, hZ, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    const dim3 block(16, 16);
    const dim3 grid_dim((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
    const float dx = (float)((xmax - xmin) / W);
    const float dy = (float)((ymax - ymin) / H);
    const float powerDiv2 = (float)(power / 2.0);
    const float smoothing2 = (float)(smoothing * smoothing);
    const int bPower2 = (power / 2.0 == 1.0);

    idw_kernel_shared<<<grid_dim, block>>>(dX, dY, dZ, (int)N, dGrid,
                                           (float)xmin, (float)ymin, dx, dy, W, H,
                                           powerDiv2, smoothing2, bPower2, (float)nodata);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    float *hGrid = (float *)malloc(ncells * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hGrid, dGrid, ncells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    CUDA_CHECK(cudaEventElapsedTime(msH2D, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(msKernel, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(msD2H, e2, e3));
    CUDA_CHECK(cudaEventElapsedTime(msTot, e0, e3));

    for (size_t k = 0; k < ncells; k++)
        grid_out[k] = (double)hGrid[k];

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(dX); cudaFree(dY); cudaFree(dZ); cudaFree(dGrid);
    free(hX); free(hY); free(hZ); free(hGrid);
}

/* Salva la griglia come XYZ (coordinate a centro-cella) — come idw_cpu. */
static int save_xyz(const double *grid, int W, int H,
                    double xmin, double xmax, double ymin, double ymax,
                    const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f) return 1;
    const double dx = (xmax - xmin) / W;
    const double dy = (ymax - ymin) / H;
    for (int j = 0; j < H; j++)
    {
        const double yp = ymin + (j + 0.5) * dy;
        for (int i = 0; i < W; i++)
        {
            const double xp = xmin + (i + 0.5) * dx;
            fprintf(f, "%.10g %.10g %.10g\n", xp, yp, grid[(size_t)j * W + i]);
        }
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    size_t N = 2000;
    int    W = 512, H = 512;
    double power = 2.0, smoothing = 0.0, nodata = -9999.0;
    unsigned seed = 42;
    const double xmin = 0.0, xmax = 1000.0, ymin = 0.0, ymax = 1000.0;
    const char *points_out = NULL, *xyz_out = NULL;
    int use_float = 0, use_half = 0, use_const = 0, use_shared = 0;

    int pos = 0;
    for (int a = 1; a < argc; a++)
    {
        if (strcmp(argv[a], "--float") == 0)
            use_float = 1;
        else if (strcmp(argv[a], "--half") == 0)
            use_half = 1;
        else if (strcmp(argv[a], "--const") == 0)
            use_const = 1;
        else if (strcmp(argv[a], "--shared") == 0)
            use_shared = 1;
        else if (strcmp(argv[a], "--points") == 0 && a + 1 < argc)
            points_out = argv[++a];
        else if (strcmp(argv[a], "--xyz") == 0 && a + 1 < argc)
            xyz_out = argv[++a];
        else
        {
            switch (pos++)
            {
                case 0: N     = strtoul(argv[a], NULL, 10); break;
                case 1: W     = atoi(argv[a]); break;
                case 2: H     = atoi(argv[a]); break;
                case 3: power = atof(argv[a]); break;
                case 4: seed  = (unsigned)strtoul(argv[a], NULL, 10); break;
                default: break;
            }
        }
    }

    PointSet ps;
    if (points_generate(&ps, N, xmin, xmax, ymin, ymax, seed))
    {
        fprintf(stderr, "Errore generazione punti\n");
        return 1;
    }
    if (points_out && points_save_csv(&ps, points_out))
        fprintf(stderr, "Attenzione: impossibile salvare %s\n", points_out);

    const size_t ncells = (size_t)W * H;
    double *grid = (double *)malloc(ncells * sizeof(double));
    if (!grid) { fprintf(stderr, "Errore malloc griglia host\n"); return 1; }

    float msH2D = 0, msKernel = 0, msD2H = 0, msTot = 0;
    if (use_const)
    {
        if (run_gpu_const(&ps, W, H, xmin, xmax, ymin, ymax, power, smoothing,
                          nodata, grid, &msH2D, &msKernel, &msD2H, &msTot))
        {
            free(grid); points_free(&ps); return 1;
        }
    }
    else if (use_shared)
        run_gpu_shared(&ps, W, H, xmin, xmax, ymin, ymax, power, smoothing,
                       nodata, grid, &msH2D, &msKernel, &msD2H, &msTot);
    else if (use_half)
        run_gpu_half(&ps, W, H, xmin, xmax, ymin, ymax, power, smoothing,
                     nodata, grid, &msH2D, &msKernel, &msD2H, &msTot);
    else if (use_float)
        run_gpu<float>(&ps, W, H, xmin, xmax, ymin, ymax, power, smoothing,
                       nodata, grid, &msH2D, &msKernel, &msD2H, &msTot);
    else
        run_gpu<double>(&ps, W, H, xmin, xmax, ymin, ymax, power, smoothing,
                        nodata, grid, &msH2D, &msKernel, &msD2H, &msTot);

    double mn = 1e300, mx = -1e300, sum = 0.0;
    for (size_t k = 0; k < ncells; k++)
    {
        const double v = grid[k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }

    const char *mode = use_const  ? "FP32 + CONSTANT memory"
                     : use_shared ? "FP32 + SHARED memory (tiling)"
                     : use_half   ? "HALF/FP16 storage + float compute"
                     : use_float  ? "FLOAT/FP32 (global)"
                                  : "double/FP64 (global)";
    printf("=== IDW CUDA (%s) ===\n", mode);
    printf("Punti N=%zu | griglia %dx%d (%zu nodi) | power=%.2f | seed=%u\n",
           N, W, H, ncells, power, seed);
    printf("Min=%.4f  Max=%.4f  Mean=%.4f\n", mn, mx, sum / ncells);
    printf("Tempo KERNEL: %.3f ms  (%.2f Mnodi/s, %.3f G(nodo*punto)/s)\n",
           msKernel,
           ncells / (msKernel * 1e-3) / 1e6,
           (double)ncells * N / (msKernel * 1e-3) / 1e9);
    printf("Transfer H2D: %.3f ms | D2H: %.3f ms | Totale: %.3f ms\n",
           msH2D, msD2H, msTot);

    if (xyz_out && save_xyz(grid, W, H, xmin, xmax, ymin, ymax, xyz_out))
        fprintf(stderr, "Attenzione: impossibile salvare %s\n", xyz_out);

    free(grid);
    points_free(&ps);
    return 0;
}
