#ifndef PGM_TYPED_H
#define PGM_TYPED_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PIXEL_TYPE
#error "PIXEL_TYPE doit être défini avant l'inclusion"
#endif

typedef struct {
    int width;
    int height;
    int maxval;
    PIXEL_TYPE *data;
} TypedImage;

static void typed_check_alloc(const void *ptr)
{
    if (ptr == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire\n");
        exit(EXIT_FAILURE);
    }
}

static TypedImage read_pgm_typed(const char *filename)
{
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        perror("Erreur ouverture fichier source");
        exit(EXIT_FAILURE);
    }

    char line[256];
    TypedImage image;
    if (fgets(line, sizeof(line), file) == NULL ||
        line[0] != 'P' || line[1] != '2' ||
        (line[2] != '\0' && line[2] != '\n' && line[2] != '\r' &&
         line[2] != ' ' && line[2] != '\t' && line[2] != '#')) {
        fprintf(stderr, "Erreur : format non supporté (P2 attendu)\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }
    do {
        if (fgets(line, sizeof(line), file) == NULL) {
            fprintf(stderr, "Erreur lecture dimensions\n");
            fclose(file);
            exit(EXIT_FAILURE);
        }
    } while (line[0] == '#');

    if (sscanf(line, "%d %d", &image.width, &image.height) != 2 ||
        fscanf(file, "%d", &image.maxval) != 1 ||
        image.width <= 0 || image.height <= 0 ||
        image.maxval != 255) {
        fprintf(stderr, "Erreur : en-tête PGM invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    size_t count = (size_t)image.width * (size_t)image.height;
    image.data = (PIXEL_TYPE *)malloc(count * sizeof(*image.data));
    typed_check_alloc(image.data);
    for (size_t i = 0; i < count; i++) {
        unsigned int pixel;
        if (fscanf(file, "%u", &pixel) != 1 ||
            pixel > (unsigned int)image.maxval) {
            fprintf(stderr, "Erreur : pixel PGM invalide\n");
            free(image.data);
            fclose(file);
            exit(EXIT_FAILURE);
        }
        image.data[i] = (PIXEL_TYPE)pixel;
    }
    fclose(file);
    return image;
}

static void write_pgm_typed(const char *filename, TypedImage image)
{
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        perror("Erreur ouverture fichier destination");
        exit(EXIT_FAILURE);
    }
    fprintf(file, "P2\n# Image étalée automatiquement\n%d %d\n%d\n",
            image.width, image.height, image.maxval);
    size_t count = (size_t)image.width * (size_t)image.height;
    for (size_t i = 0; i < count; i++) {
        fprintf(file, "%3u ", (unsigned int)image.data[i]);
        if ((i + 1) % 15 == 0)
            fputc('\n', file);
    }
    fputc('\n', file);
    fclose(file);
}

#endif
