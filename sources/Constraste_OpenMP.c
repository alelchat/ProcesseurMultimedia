#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PIXEL_TYPE int
#include "pgm_typed.h"

static void contraste_openmp(TypedImage input, TypedImage output)
{
    size_t count = (size_t)input.width * (size_t)input.height;
    int min = 255;
    int max = 0;

#pragma omp parallel for reduction(min : min) reduction(max : max)
    for (size_t i = 0; i < count; i++) {
        int pixel = input.data[i];
        if (pixel < min)
            min = pixel;
        if (pixel > max)
            max = pixel;
    }

    if (max == min) {
#pragma omp parallel for
        for (size_t i = 0; i < count; i++)
            output.data[i] = 0;
        return;
    }

    float facteur = 255.0f / (float)(max - min);
#pragma omp parallel for
    for (size_t i = 0; i < count; i++)
        output.data[i] = (int)((input.data[i] - min) * facteur);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage : %s image.pgm\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *name = strrchr(argv[1], '/');
    name = name == NULL ? argv[1] : name + 1;
    char destination[256];
    snprintf(destination, sizeof(destination),
             "results/images/%s_OpenMP_new.pgm", name);

    TypedImage input = read_pgm_typed(argv[1]);
    size_t count = (size_t)input.width * (size_t)input.height;
    TypedImage output = {
        input.width,
        input.height,
        input.maxval,
        malloc(count * sizeof(*output.data))
    };
    typed_check_alloc(output.data);

    double start = omp_get_wtime();
    contraste_openmp(input, output);
    double elapsed = omp_get_wtime() - start;

    printf("Traitement OpenMP (%dx%d, %d threads)\n",
           input.width, input.height, omp_get_max_threads());
    printf("Temps de calcul %2.9f s\n", elapsed);
    write_pgm_typed(destination, output);

    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}
