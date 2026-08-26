/*
 * idw_cpu.c — BASELINE SEQUENZIALE dell'interpolazione IDW (variante NoSearch).
 *
 * Replica fedelmente la matematica e la convenzione di campionamento di
 * GDALGridInverseDistanceToAPowerNoSearch (codice/gdal/alg/gdalgrid.cpp:498)
 * e del suo driver GDALGridJobProcess / GDALGridContextProcess:
 *   - griglia a CENTRO-CELLA: dx = (xMax-xMin)/W, nodo (i,j) in
 *     xMin + (i+0.5)*dx, yMin + (j+0.5)*dy   (gdalgrid.cpp:3549, :2789)
 *   - gestione singolarita' con il 'break' (gdalgrid.cpp:539)
 *
 * Scopo: (1) oracolo di correttezza per la futura versione CUDA,
 *        (2) riferimento temporale per calcolare gli speedup.
 *
 * Precisione: double (1:1 con GDAL).
 *
 * Uso:
 *   ./idw_cpu [N] [W] [H] [power] [seed] [--points file.csv] [--xyz file.xyz]
 * Default: N=2000 W=512 H=512 power=2.0 seed=42, dominio [0,1000]x[0,1000].
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "dataset.h"
#include "timer.h"

/* ----------------------- Cuore: un singolo nodo ------------------------
 * Fedele a GDALGridInverseDistanceToAPowerNoSearch. */
static double idw_node(const double *X, const double *Y, const double *Z,
                       size_t n, double xp, double yp,
                       double powerDiv2, double smoothing2, int bPower2,
                       double nodata)
{
    double nominator = 0.0, denominator = 0.0;
    size_t i = 0;

    if (bPower2)
    {
        if (smoothing2 > 0.0)
        {
            for (i = 0; i < n; i++)
            {
                const double rx = X[i] - xp, ry = Y[i] - yp;
                const double r2 = rx * rx + ry * ry + smoothing2;
                const double inv = 1.0 / r2;
                nominator   += inv * Z[i];   /* FMA */
                denominator += inv;
            }
        }
        else
        {
            for (i = 0; i < n; i++)
            {
                const double rx = X[i] - xp, ry = Y[i] - yp;
                const double r2 = rx * rx + ry * ry;
                if (r2 < 1e-13)              /* singolarita': nodo su un punto */
                    break;
                const double inv = 1.0 / r2;
                nominator   += inv * Z[i];   /* FMA */
                denominator += inv;
            }
        }
    }
    else
    {
        for (i = 0; i < n; i++)
        {
            const double rx = X[i] - xp, ry = Y[i] - yp;
            const double r2 = rx * rx + ry * ry + smoothing2;
            if (r2 < 1e-13)
                break;
            const double inv = 1.0 / pow(r2, powerDiv2);
            nominator   += inv * Z[i];
            denominator += inv;
        }
    }

    if (i != n)               /* uscito con break -> nodo coincide col punto i */
        return Z[i];
    if (denominator == 0.0)
        return nodata;
    return nominator / denominator;
}

/* ----------------------- Driver: l'intera griglia ---------------------- */
static void idw_grid(const PointSet *ps, double *grid,
                     double xmin, double xmax, double ymin, double ymax,
                     int W, int H, double power, double smoothing,
                     double nodata)
{
    const double dx = (xmax - xmin) / W;   /* convenzione GDAL */
    const double dy = (ymax - ymin) / H;
    const double powerDiv2 = power / 2.0;
    const double smoothing2 = smoothing * smoothing;
    const int bPower2 = (powerDiv2 == 1.0);

    for (int j = 0; j < H; j++)
    {
        const double yp = ymin + (j + 0.5) * dy;
        for (int i = 0; i < W; i++)
        {
            const double xp = xmin + (i + 0.5) * dx;
            grid[(size_t)j * W + i] =
                idw_node(ps->X, ps->Y, ps->Z, ps->n, xp, yp,
                         powerDiv2, smoothing2, bPower2, nodata);
        }
    }
}

/* Salva la griglia come XYZ ("x y valore" per cella), coordinate a centro-cella,
 * cosi' e' confrontabile per coordinata con l'output di gdal_grid. */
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
    /* --- parametri con default --- */
    size_t N = 2000;
    int    W = 512, H = 512;
    double power = 2.0, smoothing = 0.0, nodata = -9999.0;
    unsigned seed = 42;
    const double xmin = 0.0, xmax = 1000.0, ymin = 0.0, ymax = 1000.0;
    const char *points_out = NULL, *xyz_out = NULL;

    /* posizionali: N W H power seed */
    int pos = 0;
    for (int a = 1; a < argc; a++)
    {
        if (strcmp(argv[a], "--points") == 0 && a + 1 < argc)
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

    /* --- genera i punti --- */
    PointSet ps;
    if (points_generate(&ps, N, xmin, xmax, ymin, ymax, seed))
    {
        fprintf(stderr, "Errore allocazione/generazione punti\n");
        return 1;
    }
    if (points_out && points_save_csv(&ps, points_out))
        fprintf(stderr, "Attenzione: impossibile salvare %s\n", points_out);

    /* --- alloca la griglia di output --- */
    double *grid = (double *)malloc((size_t)W * H * sizeof(double));
    if (!grid) { fprintf(stderr, "Errore allocazione griglia\n"); points_free(&ps); return 1; }

    /* --- calcolo cronometrato --- */
    const double t0 = now_sec();
    idw_grid(&ps, grid, xmin, xmax, ymin, ymax, W, H, power, smoothing, nodata);
    const double t1 = now_sec();

    /* --- statistiche (per confronto rapido con gdalinfo -stats) --- */
    double mn = 1e300, mx = -1e300, sum = 0.0;
    const size_t ncells = (size_t)W * H;
    for (size_t k = 0; k < ncells; k++)
    {
        const double v = grid[k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }

    printf("=== IDW baseline (sequenziale, double) ===\n");
    printf("Punti N=%zu | griglia %dx%d (%zu nodi) | power=%.2f | seed=%u\n",
           N, W, H, ncells, power, seed);
    printf("Dominio [%.0f,%.0f]x[%.0f,%.0f]\n", xmin, xmax, ymin, ymax);
    printf("Min=%.4f  Max=%.4f  Mean=%.4f\n", mn, mx, sum / ncells);
    printf("Tempo di calcolo: %.3f s  (%.2f Mnodi/s, %.3f G(nodo*punto)/s)\n",
           t1 - t0,
           ncells / (t1 - t0) / 1e6,
           (double)ncells * N / (t1 - t0) / 1e9);

    if (xyz_out && save_xyz(grid, W, H, xmin, xmax, ymin, ymax, xyz_out))
        fprintf(stderr, "Attenzione: impossibile salvare %s\n", xyz_out);

    free(grid);
    points_free(&ps);
    return 0;
}
