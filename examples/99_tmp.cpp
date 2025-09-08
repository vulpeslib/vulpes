#include <stdio.h>
#include <stdlib.h>
#include "libqhull_r/qhull_ra.h"

int main() {
    // Input: 2D sites
    coordT points[] = {
        0.0, 0.0,
        1.0, 0.0,
        0.0, 1.0,
        1.0, 1.0,
        0.5, 0.5
    };
    int num_points = 5;
    int dim = 2;

    // Initialize Qhull
    qhT qh_qh;
    qhT *qh = &qh_qh;
    QHULL_LIB_CHECK
    qh_zero(qh, stderr);

    // "v" flag requests Voronoi diagram, "Qbb" keeps the bounding box
    char flags[] = "qhull v Qbb Qx";
    int exitcode = qh_new_qhull(qh, dim, num_points, points, False, flags, NULL, stderr);

    if (!exitcode) {
        printf("Voronoi vertices:\n");

        // Each vertex is a Voronoi vertex (dual of a Delaunay triangle)
        vertexT *vertex;
        FORALLvertices {
            printf("(%g, %g)\n", vertex->point[0], vertex->point[1]);
        }
    } else {
        fprintf(stderr, "Qhull failed with exitcode %d\n", exitcode);
    }

    // Free memory
    qh_freeqhull(qh, !qh_ALL);
    int curlong, totlong;
    qh_memfreeshort(qh, &curlong, &totlong);
    if (curlong || totlong) {
        fprintf(stderr, "Qhull internal warning: did not free %d bytes of memory (%d pieces)\n",
                totlong, curlong);
    }

    return exitcode;
}
