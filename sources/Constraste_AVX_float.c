#include <immintrin.h>
#include <math.h>
#include <time.h>

#define PIXEL_TYPE float
#include "pgm_typed.h"

static float reduction_min_ps(__m256 values)
{
    const __m256i swap_halves = _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3);
    const __m256i swap_pairs = _mm256_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5);
    const __m256i swap_elements = _mm256_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6);
    __m256i bits = _mm256_castps_si256(values);

    values = _mm256_min_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_halves)));
    bits = _mm256_castps_si256(values);
    values = _mm256_min_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_pairs)));
    bits = _mm256_castps_si256(values);
    values = _mm256_min_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_elements)));
    return _mm_cvtss_f32(_mm256_castps256_ps128(values));
}

static float reduction_max_ps(__m256 values)
{
    const __m256i swap_halves = _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3);
    const __m256i swap_pairs = _mm256_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5);
    const __m256i swap_elements = _mm256_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6);
    __m256i bits = _mm256_castps_si256(values);

    values = _mm256_max_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_halves)));
    bits = _mm256_castps_si256(values);
    values = _mm256_max_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_pairs)));
    bits = _mm256_castps_si256(values);
    values = _mm256_max_ps(
        values, _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
                       bits, swap_elements)));
    return _mm_cvtss_f32(_mm256_castps256_ps128(values));
}

static void contraste_avx_float(TypedImage input, TypedImage output)
{
    size_t count = (size_t)input.width * (size_t)input.height;
    __m256 vmin_reduce[4] = {
        _mm256_set1_ps(255.0f), _mm256_set1_ps(255.0f),
        _mm256_set1_ps(255.0f), _mm256_set1_ps(255.0f)};
    __m256 vmax_reduce[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()};
    size_t i = 0;
    for (; i + 31 < count; i += 32) {
        for (int lane = 0; lane < 4; lane++) {
            __m256 pixels = _mm256_loadu_ps(input.data + i + lane * 8);
            vmin_reduce[lane] = _mm256_min_ps(vmin_reduce[lane], pixels);
            vmax_reduce[lane] = _mm256_max_ps(vmax_reduce[lane], pixels);
        }
    }
    __m256 vmin_reduce_all = _mm256_min_ps(
        _mm256_min_ps(vmin_reduce[0], vmin_reduce[1]),
        _mm256_min_ps(vmin_reduce[2], vmin_reduce[3]));
    __m256 vmax_reduce_all = _mm256_max_ps(
        _mm256_max_ps(vmax_reduce[0], vmax_reduce[1]),
        _mm256_max_ps(vmax_reduce[2], vmax_reduce[3]));
    float min = reduction_min_ps(vmin_reduce_all);
    float max = reduction_max_ps(vmax_reduce_all);
    for (; i + 7 < count; i += 8) {
        __m256 pixels = _mm256_loadu_ps(input.data + i);
        min = fminf(min, reduction_min_ps(pixels));
        max = fmaxf(max, reduction_max_ps(pixels));
    }
    for (; i < count; i++) {
        min = input.data[i] < min ? input.data[i] : min;
        max = input.data[i] > max ? input.data[i] : max;
    }
    if (max == min) {
        for (size_t i = 0; i < count; i++)
            output.data[i] = 0.0f;
        return;
    }
    __m256 vmin = _mm256_set1_ps(min);
    __m256 facteur = _mm256_set1_ps(255.0f / (max - min));
    i = 0;
    for (; i + 7 < count; i += 8) {
        __m256 vec_input = _mm256_loadu_ps(input.data + i);
        __m256 vec_shifted = _mm256_sub_ps(vec_input, vmin);
        __m256 vec_output = _mm256_mul_ps(vec_shifted, facteur);
        _mm256_storeu_ps(output.data + i, vec_output);
    }
    for (; i < count; i++)
        output.data[i] = (input.data[i] - min) * 255.0f / (max - min);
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
             "results/images/%s_AVX_float_new.pgm", name);
    TypedImage input = read_pgm_typed(argv[1]);
    size_t count = (size_t)input.width * (size_t)input.height;
    TypedImage output = {input.width, input.height, input.maxval,
                         malloc(count * sizeof(*output.data))};
    typed_check_alloc(output.data);
    struct timespec start, stop;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &start);
    contraste_avx_float(input, output);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &stop);
    printf("Traitement AVX2 float (%dx%d)\n", input.width, input.height);
    printf("Temps de calcul %2.9f s\n",
           (stop.tv_sec - start.tv_sec) +
           (stop.tv_nsec - start.tv_nsec) / 1000000000.0);
    write_pgm_typed(destination, output);
    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}
