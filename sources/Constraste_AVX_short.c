#include <immintrin.h>
#include <stdint.h>
#include <time.h>

#define PIXEL_TYPE int16_t
#include "pgm_typed.h"

static void contraste_avx_short(TypedImage input, TypedImage output)
{
    size_t count = (size_t)input.width * (size_t)input.height;
    const __m256i initial_min = _mm256_set1_epi16(255);
    const __m256i initial_max = _mm256_setzero_si256();
    __m256i vmin16[4] = {initial_min, initial_min, initial_min, initial_min};
    __m256i vmax16[4] = {initial_max, initial_max, initial_max, initial_max};
    size_t i = 0;
    for (; i + 63 < count; i += 64) {
        for (int lane = 0; lane < 4; lane++) {
            __m256i pixels = _mm256_loadu_si256(
                (const __m256i *)(input.data + i + lane * 16));
            vmin16[lane] = _mm256_min_epi16(vmin16[lane], pixels);
            vmax16[lane] = _mm256_max_epi16(vmax16[lane], pixels);
        }
    }
    __m256i min_vector = _mm256_min_epi16(
        _mm256_min_epi16(vmin16[0], vmin16[1]),
        _mm256_min_epi16(vmin16[2], vmin16[3]));
    __m256i max_vector = _mm256_max_epi16(
        _mm256_max_epi16(vmax16[0], vmax16[1]),
        _mm256_max_epi16(vmax16[2], vmax16[3]));
    int16_t min_values[16];
    int16_t max_values[16];
    _mm256_storeu_si256((__m256i *)min_values, min_vector);
    _mm256_storeu_si256((__m256i *)max_values, max_vector);
    int min = 255, max = 0;
    for (int j = 0; j < 16; j++) {
        min = min_values[j] < min ? min_values[j] : min;
        max = max_values[j] > max ? max_values[j] : max;
    }
    for (; i < count; i++) {
        min = input.data[i] < min ? input.data[i] : min;
        max = input.data[i] > max ? input.data[i] : max;
    }
    if (max == min) {
        memset(output.data, 0, count * sizeof(*output.data));
        return;
    }
    __m256 vmin = _mm256_set1_ps((float)min);
    __m256 facteur = _mm256_set1_ps(255.0f / (max - min));
    i = 0;
    for (; i + 15 < count; i += 16) {
        __m256i pixels = _mm256_loadu_si256(
            (const __m256i *)(input.data + i));
        __m256 bas = _mm256_cvtepi32_ps(
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(pixels)));
        __m256 haut = _mm256_cvtepi32_ps(
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(pixels, 1)));
        bas = _mm256_mul_ps(_mm256_sub_ps(bas, vmin), facteur);
        haut = _mm256_mul_ps(_mm256_sub_ps(haut, vmin), facteur);
        __m256i resultats = _mm256_packs_epi32(
            _mm256_cvttps_epi32(bas), _mm256_cvttps_epi32(haut));
        resultats = _mm256_permutevar8x32_epi32(
            resultats, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
        _mm256_storeu_si256((__m256i *)(output.data + i), resultats);
    }
    for (; i < count; i++)
        output.data[i] = (int16_t)((input.data[i] - min) *
                                   255.0f / (max - min));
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
             "results/images/%s_AVX_short_new.pgm", name);
    TypedImage input = read_pgm_typed(argv[1]);
    size_t count = (size_t)input.width * (size_t)input.height;
    TypedImage output = {input.width, input.height, input.maxval,
                         malloc(count * sizeof(*output.data))};
    typed_check_alloc(output.data);
    struct timespec start, stop;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &start);
    contraste_avx_short(input, output);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &stop);
    printf("Traitement AVX2 short (%dx%d)\n", input.width, input.height);
    printf("Temps de calcul %2.9f s\n",
           (stop.tv_sec - start.tv_sec) +
           (stop.tv_nsec - start.tv_nsec) / 1000000000.0);
    write_pgm_typed(destination, output);
    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}
