/* dataset.h — generazione e I/O dei punti sorgente (X, Y, Z) per l'IDW.
 *
 * I punti sono memorizzati in tre array paralleli (Structure of Arrays):
 * comodo sia per la CPU sia, in futuro, per gli accessi coalescenti su GPU. */
#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>

/* Permette di usare queste funzioni (compilate come C) anche da codice C++/CUDA
 * (.cu compilato da nvcc), evitando il name mangling C++. */
#ifdef __cplusplus
extern "C" {
#endif

/* Insieme di punti sparsi in SoA. Il chiamante possiede la memoria. */
typedef struct
{
    double *X;    /* coordinate X, n elementi */
    double *Y;    /* coordinate Y, n elementi */
    double *Z;    /* valori misurati, n elementi */
    size_t  n;    /* numero di punti */
} PointSet;

/* Alloca un PointSet di n punti (arrays non inizializzati). Ritorna 0 se ok. */
int  points_alloc(PointSet *ps, size_t n);
void points_free(PointSet *ps);

/* Genera n punti pseudo-casuali (posizioni uniformi nel dominio
 * [xmin,xmax]x[ymin,ymax]) con valore Z dato da un campo liscio + rumore,
 * così che la superficie interpolata sia realistica e riproducibile (seed).
 * Ritorna 0 se ok. */
int points_generate(PointSet *ps, size_t n,
                     double xmin, double xmax, double ymin, double ymax,
                     unsigned seed);

/* Salva i punti in CSV con header "X,Y,Z" (per darli in pasto a gdal_grid). */
int points_save_csv(const PointSet *ps, const char *path);

/* Carica punti da un CSV con header "X,Y,Z". Alloca ps. Ritorna 0 se ok. */
int points_load_csv(PointSet *ps, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* DATASET_H */
