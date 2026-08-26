/* timer.h — misura del tempo di parete (wall-clock) ad alta risoluzione.
 * Header-only. Usa CLOCK_MONOTONIC per non essere influenzato da variazioni
 * dell'ora di sistema. Ritorna secondi in double. */
#ifndef TIMER_H
#define TIMER_H

#include <time.h>

static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#endif /* TIMER_H */
