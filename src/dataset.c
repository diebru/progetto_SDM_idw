/* dataset.c — implementazione della generazione e I/O dei punti (vedi dataset.h). */
#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Generatore congruenziale lineare (LCG) deterministico: risultati riproducibili
 * a parità di seed, indipendenti dalla rand() del sistema. Ritorna [0,1). */
static double lcg_next(unsigned long long *state)
{
    /* costanti di Numerical Recipes */
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    /* uso i 32 bit alti per il valore in [0,1) */
    return (double)(*state >> 32) / 4294967296.0;
}

int points_alloc(PointSet *ps, size_t n)
{
    ps->X = (double *)malloc(n * sizeof(double));
    ps->Y = (double *)malloc(n * sizeof(double));
    ps->Z = (double *)malloc(n * sizeof(double));
    ps->n = n;
    if (!ps->X || !ps->Y || !ps->Z)
    {
        points_free(ps);
        return 1;
    }
    return 0;
}

void points_free(PointSet *ps)
{
    free(ps->X);
    free(ps->Y);
    free(ps->Z);
    ps->X = ps->Y = ps->Z = NULL;
    ps->n = 0;
}

int points_generate(PointSet *ps, size_t n,
                    double xmin, double xmax, double ymin, double ymax,
                    unsigned seed)
{
    if (points_alloc(ps, n))
        return 1;

    unsigned long long state = 0x9E3779B97F4A7C15ULL ^ (unsigned long long)seed;
    const double wx = xmax - xmin;
    const double wy = ymax - ymin;

    for (size_t i = 0; i < n; i++)
    {
        const double x = xmin + wx * lcg_next(&state);
        const double y = ymin + wy * lcg_next(&state);

        /* Campo liscio (due sinusoidi) + rumore: superficie realistica. */
        const double xn = (x - xmin) / wx;   /* [0,1] */
        const double yn = (y - ymin) / wy;   /* [0,1] */
        const double smooth = 50.0
                            + 25.0 * sin(3.0 * M_PI * xn)
                                   * cos(2.0 * M_PI * yn);
        const double noise = 4.0 * (lcg_next(&state) - 0.5); /* +/-2 */

        ps->X[i] = x;
        ps->Y[i] = y;
        ps->Z[i] = smooth + noise;
    }
    return 0;
}

int points_save_csv(const PointSet *ps, const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return 1;
    fprintf(f, "X,Y,Z\n");
    for (size_t i = 0; i < ps->n; i++)
        fprintf(f, "%.10g,%.10g,%.10g\n", ps->X[i], ps->Y[i], ps->Z[i]);
    fclose(f);
    return 0;
}

int points_load_csv(PointSet *ps, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 1;

    char line[512];
    /* prima passata: conto le righe dati (salto l'header) */
    size_t count = 0;
    int first = 1;
    while (fgets(line, sizeof(line), f))
    {
        if (first) { first = 0; continue; }   /* header X,Y,Z */
        if (line[0] == '\n' || line[0] == '\0') continue;
        count++;
    }
    if (points_alloc(ps, count)) { fclose(f); return 1; }

    /* seconda passata: leggo i valori */
    rewind(f);
    first = 1;
    size_t i = 0;
    while (fgets(line, sizeof(line), f) && i < count)
    {
        if (first) { first = 0; continue; }
        double x, y, z;
        if (sscanf(line, "%lf,%lf,%lf", &x, &y, &z) == 3)
        {
            ps->X[i] = x; ps->Y[i] = y; ps->Z[i] = z;
            i++;
        }
    }
    ps->n = i;
    fclose(f);
    return 0;
}
