#include <immintrin.h>
#include <stdint.h>
#include <time.h>

#define PIXEL_TYPE int32_t
#include "pgm_typed.h"

static void contraste_avx_int(TypedImage input, TypedImage output)
{
    size_t count = (size_t)input.width * (size_t)input.height;
    const __m256i initial_min = _mm256_set1_epi32(255);
    const __m256i initial_max = _mm256_setzero_si256();
    __m256i vmin_int[4] = {initial_min, initial_min, initial_min, initial_min};
    __m256i vmax_int[4] = {initial_max, initial_max, initial_max, initial_max};
    size_t i = 0;
    for (; i + 31 < count; i += 32) {
        for (int lane = 0; lane < 4; lane++) {
            __m256i pixels = _mm256_loadu_si256(
                (const __m256i *)(input.data + i + lane * 8));
            vmin_int[lane] = _mm256_min_epi32(vmin_int[lane], pixels);
            vmax_int[lane] = _mm256_max_epi32(vmax_int[lane], pixels);
        }
    }
    __m256i min_vector = _mm256_min_epi32(
        _mm256_min_epi32(vmin_int[0], vmin_int[1]),
        _mm256_min_epi32(vmin_int[2], vmin_int[3]));
    __m256i max_vector = _mm256_max_epi32(
        _mm256_max_epi32(vmax_int[0], vmax_int[1]),
        _mm256_max_epi32(vmax_int[2], vmax_int[3]));
    int min_values[8], max_values[8];
    _mm256_storeu_si256((__m256i *)min_values, min_vector);
    _mm256_storeu_si256((__m256i *)max_values, max_vector);
    int min = 255, max = 0;
    for (int j = 0; j < 8; j++) {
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
    for (; i + 7 < count; i += 8) {
        __m256i vec_pixels = _mm256_loadu_si256(
            (const __m256i *)(input.data + i));
        __m256 vec_values = _mm256_cvtepi32_ps(vec_pixels);
        __m256 vec_shifted = _mm256_sub_ps(vec_values, vmin);
        __m256 vec_scaled = _mm256_mul_ps(vec_shifted, facteur);
        _mm256_storeu_si256((__m256i *)(output.data + i),
                            _mm256_cvttps_epi32(vec_scaled));
    }
    for (; i < count; i++)
        output.data[i] = (int32_t)((input.data[i] - min) *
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
             "results/images/%s_AVX_int_new.pgm", name);
    TypedImage input = read_pgm_typed(argv[1]);
    size_t count = (size_t)input.width * (size_t)input.height;
    TypedImage output = {input.width, input.height, input.maxval,
                         malloc(count * sizeof(*output.data))};
    typed_check_alloc(output.data);
    struct timespec start, stop;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &start);
    contraste_avx_int(input, output);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &stop);
    printf("Traitement AVX2 int (%dx%d)\n", input.width, input.height);
    printf("Temps de calcul %2.9f s\n",
           (stop.tv_sec - start.tv_sec) +
           (stop.tv_nsec - start.tv_nsec) / 1000000000.0);
    write_pgm_typed(destination, output);
    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}
