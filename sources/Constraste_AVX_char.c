#include <errno.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_CHAINE 256
#define MAX_VALEUR 255
#define NBPOINTSPARLIGNES 15
#define BILLION 1000000000L

#define CLOCK_MEASURE \
    "Temps de calcul %2.9f s\n", \
    ((stop.tv_sec - start.tv_sec) + \
     (stop.tv_nsec - start.tv_nsec) / (double)BILLION)

typedef struct {
    int width;
    int height;
    int maxval;
    uint8_t *data;
} ImageChar;

static void check_alloc(const void *ptr)
{
    if (ptr == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire\n");
        exit(EXIT_FAILURE);
    }
}

static ImageChar read_pgm_char(const char *filename)
{
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        perror("Erreur ouverture fichier source");
        exit(EXIT_FAILURE);
    }

    char line[MAX_CHAINE];
    ImageChar image;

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
        image.maxval != MAX_VALEUR) {
        fprintf(stderr, "Erreur : en-tête PGM invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    size_t pixel_count = (size_t)image.width * (size_t)image.height;
    image.data = malloc(pixel_count * sizeof(*image.data));
    check_alloc(image.data);

    for (size_t i = 0; i < pixel_count; i++) {
        unsigned int pixel;
        if (fscanf(file, "%u", &pixel) != 1 ||
            pixel > (unsigned int)image.maxval) {
            fprintf(stderr, "Erreur : pixel PGM invalide\n");
            free(image.data);
            fclose(file);
            exit(EXIT_FAILURE);
        }
        image.data[i] = (uint8_t)pixel;
    }

    fclose(file);
    return image;
}

static void write_pgm_char(const char *filename, ImageChar image)
{
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        perror("Erreur ouverture fichier destination");
        exit(EXIT_FAILURE);
    }

    fprintf(file, "P2\n# Image étalée automatiquement\n%d %d\n%d\n",
            image.width, image.height, image.maxval);

    int count = 0;
    size_t pixel_count = (size_t)image.width * (size_t)image.height;
    for (size_t i = 0; i < pixel_count; i++) {
        fprintf(file, "%3u ", (unsigned int)image.data[i]);
        if (++count == NBPOINTSPARLIGNES) {
            count = 0;
            fputc('\n', file);
        }
    }
    fputc('\n', file);
    fclose(file);
}

static void contraste_avx_char(ImageChar input, ImageChar output)
{
    size_t pixel_count = (size_t)input.width * (size_t)input.height;
    const __m256i initial_min = _mm256_set1_epi32(MAX_VALEUR);
    const __m256i initial_max = _mm256_setzero_si256();
    __m256i vmin_reduce[4] = {
        initial_min, initial_min, initial_min, initial_min};
    __m256i vmax_reduce[4] = {
        initial_max, initial_max, initial_max, initial_max};
    size_t i = 0;
    for (; i + 32 <= pixel_count; i += 32) {
        for (int lane = 0; lane < 4; lane++) {
            __m128i pixels8 = _mm_loadl_epi64(
                (const __m128i *)(input.data + i + lane * 8));
            __m256i pixels32 = _mm256_cvtepu8_epi32(pixels8);
            vmin_reduce[lane] =
                _mm256_min_epi32(vmin_reduce[lane], pixels32);
            vmax_reduce[lane] =
                _mm256_max_epi32(vmax_reduce[lane], pixels32);
        }
    }
    __m256i min_vector = _mm256_min_epi32(
        _mm256_min_epi32(vmin_reduce[0], vmin_reduce[1]),
        _mm256_min_epi32(vmin_reduce[2], vmin_reduce[3]));
    __m256i max_vector = _mm256_max_epi32(
        _mm256_max_epi32(vmax_reduce[0], vmax_reduce[1]),
        _mm256_max_epi32(vmax_reduce[2], vmax_reduce[3]));
    int min_values[8], max_values[8];
    _mm256_storeu_si256((__m256i *)min_values, min_vector);
    _mm256_storeu_si256((__m256i *)max_values, max_vector);
    int min = MAX_VALEUR;
    int max = 0;
    for (int j = 0; j < 8; j++) {
        min = min_values[j] < min ? min_values[j] : min;
        max = max_values[j] > max ? max_values[j] : max;
    }
    for (; i < pixel_count; i++) {
        min = input.data[i] < min ? input.data[i] : min;
        max = input.data[i] > max ? input.data[i] : max;
    }

    if (max == min) {
        memset(output.data, 0, pixel_count * sizeof(*output.data));
        return;
    }

    const __m256 vmin = _mm256_set1_ps((float)min);
    const __m256 facteur =
        _mm256_set1_ps((float)MAX_VALEUR / (float)(max - min));
    i = 0;

    for (; i + 32 <= pixel_count; i += 32) {
        int resultats[32];
        for (int bloc = 0; bloc < 4; bloc++) {
            __m128i pixels8 = _mm_loadl_epi64(
                (const __m128i *)(input.data + i + bloc * 8));
            __m256i pixels32 = _mm256_cvtepu8_epi32(pixels8);
            __m256 valeurs = _mm256_cvtepi32_ps(pixels32);
            valeurs = _mm256_mul_ps(_mm256_sub_ps(valeurs, vmin), facteur);
            _mm256_storeu_si256((__m256i *)(resultats + bloc * 8),
                                _mm256_cvttps_epi32(valeurs));
        }
        for (int j = 0; j < 32; j++)
            output.data[i + j] = (uint8_t)resultats[j];
    }

    for (; i < pixel_count; i++)
        output.data[i] = (uint8_t)((input.data[i] - min) *
                                   (float)MAX_VALEUR / (float)(max - min));
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage : %s image.pgm\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *image_name = strrchr(argv[1], '/');
    image_name = image_name == NULL ? argv[1] : image_name + 1;
    char destination[MAX_CHAINE];
    snprintf(destination, sizeof(destination),
             "results/images/%s_AVX_char_new.pgm", image_name);

    ImageChar input = read_pgm_char(argv[1]);
    size_t pixel_count = (size_t)input.width * (size_t)input.height;
    ImageChar output = {
        input.width,
        input.height,
        input.maxval,
        malloc(pixel_count * sizeof(*output.data))
    };
    check_alloc(output.data);

    struct timespec start;
    struct timespec stop;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &start);
    contraste_avx_char(input, output);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &stop);

    printf("Traitement AVX2 char (%dx%d)\n", input.width, input.height);
    printf(CLOCK_MEASURE);
    write_pgm_char(destination, output);

    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}
