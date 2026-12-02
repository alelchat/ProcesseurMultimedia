#!/usr/bin/env python3
"""Compare les temps de calcul des différentes variantes de Constraste."""

import argparse
import datetime
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt


TIME_PATTERN = re.compile(r"Temps de calcul\s+([0-9]+(?:\.[0-9]+)?)\s+s")
CUDA_CORE_TIME_PATTERN = re.compile(
    r"Temps CUDA coeur\s*:\s*([0-9]+(?:\.[0-9]+)?)\s+s"
)
CUDA_GLOBAL_TIME_PATTERN = re.compile(
    r"Temps CUDA global\s+\(mémoire \+ calcul\)\s*:\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s+s"
)
DEFAULT_EXECUTABLES = (
    "Constraste",
    "Constraste_OpenMP",
    "Constraste_AVX_int",
    "Constraste_AVX_float",
    "Constraste_AVX_short",
    "Constraste_AVX_char",
)


def validate_pgm_p2(path: Path) -> None:
    """Vérifie l'en-tête d'une image PGM ASCII P2 à niveaux 0-255."""
    try:
        with path.open("rb") as file:
            tokens = []
            for raw_line in file:
                line = raw_line.split(b"#", 1)[0]
                tokens.extend(line.split())
                if len(tokens) >= 4:
                    break
    except OSError as error:
        parser_error = f"Impossible de lire l'image {path}: {error}"
        raise ValueError(parser_error) from error

    if len(tokens) < 4 or tokens[0] != b"P2":
        raise ValueError(
            f"Format invalide pour {path}: une image PGM ASCII P2 est attendue "
            "(les formats P5, PNG et JPEG ne sont pas acceptés)."
        )
    try:
        width, height, maxval = (int(token) for token in tokens[1:4])
    except ValueError as error:
        raise ValueError(
            f"En-tête PGM invalide pour {path}: dimensions et maxval numériques "
            "attendus."
        ) from error
    if width <= 0 or height <= 0 or maxval != 255:
        raise ValueError(
            f"En-tête PGM invalide pour {path}: dimensions positives et "
            "maxval égal à 255 attendu."
        )


def format_duration(seconds: float) -> str:
    """Formate une durée avec une unité adaptée."""
    if seconds >= 1:
        return f"{seconds:.3f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds * 1_000_000:.3f} µs"


def read_linux_value(path: Path, key: str) -> Optional[str]:
    """Lit une valeur dans un fichier Linux de type clé: valeur."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition(":")
            if separator and name.strip() == key:
                return value.strip()
    except (OSError, UnicodeDecodeError):
        return None
    return None


def collect_system_info() -> dict[str, object]:
    """Collecte les caractéristiques utiles pour reproduire le benchmark."""
    memory_kib = read_linux_value(Path("/proc/meminfo"), "MemTotal")
    memory_gib = None
    if memory_kib:
        memory_gib = round(int(memory_kib.split()[0]) / (1024 * 1024), 2)

    cpu_model = read_linux_value(Path("/proc/cpuinfo"), "model name")
    cpu_mhz = read_linux_value(Path("/proc/cpuinfo"), "cpu MHz")
    cpu_flags = read_linux_value(Path("/proc/cpuinfo"), "flags") or ""

    physical_cores = None
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        core_ids = set()
        for block in cpuinfo.split("\n\n"):
            physical_id = read_linux_value_from_text(block, "physical id")
            core_id = read_linux_value_from_text(block, "core id")
            if physical_id is not None and core_id is not None:
                core_ids.add((physical_id, core_id))
        if core_ids:
            physical_cores = len(core_ids)
    except (OSError, UnicodeDecodeError):
        pass

    return {
        "date_heure": datetime.datetime.now().astimezone().isoformat(),
        "nom_machine": platform.node(),
        "systeme": platform.system(),
        "version_os": platform.platform(),
        "noyau": platform.release(),
        "architecture": platform.machine(),
        "processeur": cpu_model or platform.processor() or "Inconnu",
        "frequence_cpu_mhz": float(cpu_mhz) if cpu_mhz else None,
        "coeurs_logiques": os.cpu_count(),
        "coeurs_physiques": physical_cores,
        "ram_totale_gib": memory_gib,
        "avx2_disponible": "avx2" in cpu_flags.split(),
        "version_python": platform.python_version(),
    }


def read_linux_value_from_text(text: str, key: str) -> Optional[str]:
    """Lit une valeur dans un bloc de texte Linux de type clé: valeur."""
    for line in text.splitlines():
        name, separator, value = line.partition(":")
        if separator and name.strip() == key:
            return value.strip()
    return None


def format_system_info(system_info: dict[str, object]) -> str:
    """Prépare les informations système affichées dans chaque graphique."""
    return "\n".join(
        [
            f"Machine : {system_info['nom_machine']}",
            f"OS : {system_info['systeme']} ({system_info['version_os']})",
            f"Noyau : {system_info['noyau']}",
            f"Processeur : {system_info['processeur']}",
            f"Frequence CPU : {system_info['frequence_cpu_mhz']} MHz",
            f"Coeurs : {system_info['coeurs_physiques']} physiques / "
            f"{system_info['coeurs_logiques']} logiques",
            f"RAM : {system_info['ram_totale_gib']} GiB",
            f"Architecture : {system_info['architecture']}",
            f"AVX2 disponible : {system_info['avx2_disponible']}",
            f"Python : {system_info['version_python']}",
            f"Benchmark : {system_info['date_heure']}",
        ]
    )


def add_system_info_to_figure(system_info: dict[str, object]) -> None:
    """Ajoute l'encadré système à la figure active."""
    plt.figtext(
        0.02,
        0.02,
        format_system_info(system_info),
        ha="left",
        va="bottom",
        fontsize=8,
        family="monospace",
        bbox={"facecolor": "white", "edgecolor": "#999999", "alpha": 0.9},
    )


def run_benchmark(
    executable: Path,
    image: Path,
    iterations: int,
    thread_count: Optional[int] = None,
) -> list[float]:
    """Lance le programme et retourne les temps de calcul en secondes."""
    times = []

    for iteration in range(1, iterations + 1):
        environment = os.environ.copy()
        if thread_count is not None:
            environment["OMP_NUM_THREADS"] = str(thread_count)
        result = subprocess.run(
            [str(executable), str(image)],
            capture_output=True,
            text=True,
            check=False,
            env=environment,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Échec à l'itération {iteration}:\n{result.stderr.strip()}"
            )

        match = TIME_PATTERN.search(result.stdout)
        if match is None:
            raise RuntimeError(
                f"Temps introuvable à l'itération {iteration}.\n"
                f"Sortie du programme:\n{result.stdout}"
            )

        elapsed = float(match.group(1))
        times.append(elapsed)
        print(
            f"{executable.name}: "
            f"itération {iteration:3d}/{iterations}: {format_duration(elapsed)}"
        )

    return times


def run_cuda_benchmark(
    executable: Path, image: Path, iterations: int
) -> tuple[list[float], list[float]]:
    """Mesure le temps des kernels CUDA et le temps global avec les transferts."""
    core_times = []
    global_times = []

    for iteration in range(1, iterations + 1):
        result = subprocess.run(
            [str(executable), str(image)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Échec à l'itération {iteration}:\n{result.stderr.strip()}"
            )

        core_match = CUDA_CORE_TIME_PATTERN.search(result.stdout)
        global_match = CUDA_GLOBAL_TIME_PATTERN.search(result.stdout)
        if core_match is None or global_match is None:
            raise RuntimeError(
                f"Mesures CUDA introuvables à l'itération {iteration}.\n"
                f"Sortie du programme:\n{result.stdout}"
            )

        core_time = float(core_match.group(1))
        global_time = float(global_match.group(1))
        core_times.append(core_time)
        global_times.append(global_time)
        print(
            f"{executable.name}: itération {iteration:3d}/{iterations}: "
            f"coeur {format_duration(core_time)}, "
            f"global {format_duration(global_time)}"
        )

    return core_times, global_times


def plot_cuda_benchmark(
    image: Path,
    core_times: list[float],
    global_times: list[float],
    system_info: dict[str, object],
    graph_directory: Path,
) -> None:
    """Trace uniquement les deux mesures CUDA demandées."""
    labels = ["Coeur CUDA (kernels)", "Global CUDA (mémoire + calcul)"]
    values = [
        statistics.mean(core_times) * 1000,
        statistics.mean(global_times) * 1000,
    ]

    plt.figure(figsize=(10, 8))
    bars = plt.bar(labels, values, color=["#4472C4", "#70AD47"])
    plt.bar_label(bars, fmt="%.3f ms", padding=3)
    plt.title(f"Temps CUDA du réhaussement de contraste - {image.name}")
    plt.ylabel("Temps moyen (ms)")
    plt.grid(axis="y", alpha=0.3)
    plt.ylim(top=max(values) * 1.2 if max(values) > 0 else 1)
    add_system_info_to_figure(system_info)
    plt.tight_layout(rect=(0, 0.2, 1, 1))

    output_file = graph_directory / f"{image.stem}_cuda.png"
    plt.savefig(output_file, dpi=150)
    plt.close()
    print(f"Graphique CUDA enregistré dans : {output_file}")
    print(f"Temps moyen coeur CUDA : {format_duration(values[0] / 1000)}")
    print(f"Temps moyen global CUDA : {format_duration(values[1] / 1000)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare les variantes de Constraste sur une image PGM "
            "et génère un graphique des temps moyens."
        )
    )
    parser.add_argument("image", type=Path, help="Image PGM au format P2")
    parser.add_argument(
        "-n",
        "--iterations",
        type=int,
        default=100,
        help="Nombre d'exécutions (défaut: 100)",
    )
    parser.add_argument(
        "-e",
        "--executable",
        dest="executables",
        type=Path,
        action="append",
        help=(
            "Exécutable à mesurer. Peut être répété. "
            "Par défaut, toutes les variantes de ./bin sont mesurées."
        ),
    )
    parser.add_argument(
        "--openmp-max-threads",
        type=int,
        help=(
            "Nombre maximal de threads à tester en mode OpenMP seul "
            "(défaut : nombre de processeurs logiques)."
        ),
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help=(
            "Mesure uniquement CUDA et trace le temps des kernels ainsi que "
            "le temps global incluant allocations et transferts."
        ),
    )
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Le nombre d'itérations doit être supérieur à zéro.")
    if not args.image.is_file():
        parser.error(f"Image introuvable: {args.image}")
    try:
        validate_pgm_p2(args.image)
    except ValueError as error:
        parser.error(str(error))
    executables = args.executables or (
        [Path("./bin/Constraste_CUDA")]
        if args.cuda
        else [
            Path("./bin") / executable_name
            for executable_name in DEFAULT_EXECUTABLES
        ]
    )
    if args.cuda:
        if len(executables) != 1:
            parser.error("--cuda accepte un seul exécutable CUDA.")
        if args.openmp_max_threads is not None:
            parser.error("--openmp-max-threads ne s'applique pas au mode CUDA.")
    elif args.executables and any(
        "cuda" in executable.stem.lower() for executable in args.executables
    ):
        parser.error(
            "Utilisez --cuda pour tracer uniquement les deux mesures CUDA."
        )
    missing = [executable for executable in executables if not executable.is_file()]
    if missing:
        missing_list = ", ".join(str(executable) for executable in missing)
        parser.error(
            f"Exécutable(s) introuvable(s): {missing_list}. "
            "Compilez d'abord les variantes demandées."
        )

    system_info = collect_system_info()
    print("Informations de la machine :")
    for name, value in system_info.items():
        print(f"  {name}: {value}")

    output_directory = Path("results")
    image_directory = output_directory / "images"
    graph_directory = output_directory / "graph"
    image_directory.mkdir(parents=True, exist_ok=True)
    graph_directory.mkdir(parents=True, exist_ok=True)

    if args.cuda:
        core_times, global_times = run_cuda_benchmark(
            executables[0].resolve(), args.image.resolve(), args.iterations
        )
        plot_cuda_benchmark(
            args.image, core_times, global_times, system_info, graph_directory
        )
        return

    openmp_only = (
        len(executables) == 1
        and "openmp" in executables[0].stem.lower()
    )
    if openmp_only:
        max_threads = args.openmp_max_threads or (os.cpu_count() or 1)
        if max_threads < 1:
            parser.error("--openmp-max-threads doit être supérieur à zéro.")
        thread_counts = range(1, max_threads + 1)
        averages_ms = {}
        executable = executables[0].resolve()
        for thread_count in thread_counts:
            times = run_benchmark(
                executable,
                args.image.resolve(),
                args.iterations,
                thread_count=thread_count,
            )
            average_ms = statistics.mean(times) * 1000
            averages_ms[thread_count] = average_ms
            print(
                f"{executable.name} ({thread_count} thread(s)): moyenne = "
                f"{format_duration(average_ms / 1000)}"
            )

        labels = [str(thread_count) for thread_count in averages_ms]
        values = list(averages_ms.values())
        plt.figure(figsize=(max(10, len(labels) * 1.2), 8))
        bars = plt.bar(labels, values, color="#70AD47")
        plt.bar_label(bars, fmt="%.3f ms", padding=3)
        plt.title(f"Performance OpenMP selon le nombre de threads - {args.image.name}")
        plt.xlabel("Nombre de threads OpenMP")
        plt.ylabel("Temps moyen de calcul (ms)")
        plt.grid(axis="y", alpha=0.3)
        plt.ylim(top=max(values) * 1.2 if max(values) > 0 else 1)
        add_system_info_to_figure(system_info)
        plt.tight_layout(rect=(0, 0.2, 1, 1))
        output_file = graph_directory / f"{args.image.stem}_openmp_threads.png"
        plt.savefig(output_file, dpi=150)
        plt.close()
        print(f"Graphique enregistré dans : {output_file}")
        return

    averages_ms = {}
    for executable in executables:
        times = run_benchmark(
            executable.resolve(), args.image.resolve(), args.iterations
        )
        times_ms = [elapsed * 1000 for elapsed in times]
        if len(executables) == 1:
            iterations = range(1, len(times_ms) + 1)
            average_ms = statistics.mean(times_ms)
            minimum_ms = min(times_ms)
            maximum_ms = max(times_ms)

            plt.figure(figsize=(12, 8))
            plt.plot(iterations, times_ms, marker="o", label="Temps par itération")
            plt.axhline(
                average_ms,
                color="orange",
                linestyle="--",
                label=f"Moyenne : {average_ms:.3f} ms",
            )
            plt.axhline(
                minimum_ms,
                color="green",
                linestyle=":",
                label=f"Minimum : {minimum_ms:.3f} ms",
            )
            plt.axhline(
                maximum_ms,
                color="red",
                linestyle=":",
                label=f"Maximum : {maximum_ms:.3f} ms",
            )
            plt.title(f"Temps de calcul de {executable.stem} - {args.image.name}")
            plt.xlabel("Itération")
            plt.ylabel("Temps de calcul (ms)")
            plt.grid(alpha=0.3)
            plt.legend()
            add_system_info_to_figure(system_info)
            plt.tight_layout(rect=(0, 0.2, 1, 1))
            benchmark_file = graph_directory / f"{args.image.stem}_benchmark.png"
            plt.savefig(benchmark_file, dpi=150)
            plt.close()
            print(f"Graphique enregistré dans : {benchmark_file}")

        averages_ms[executable.stem] = statistics.mean(times_ms)
        print(
            f"{executable.stem}: moyenne = "
            f"{format_duration(averages_ms[executable.stem] / 1000)}"
        )

    labels = list(averages_ms)
    values = [averages_ms[label] for label in labels]
    figure_width = max(10, len(labels) * 2)
    plt.figure(figsize=(figure_width, 8))
    bars = plt.bar(labels, values, color="#4472C4")
    plt.bar_label(bars, fmt="%.3f ms", padding=3)
    plt.title(f"Comparaison des temps moyens - {args.image.name}")
    plt.xlabel("Variante")
    plt.ylabel("Temps moyen de calcul (ms)")
    plt.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.ylim(top=max(values) * 1.2 if max(values) > 0 else 1)
    add_system_info_to_figure(system_info)
    plt.tight_layout(rect=(0, 0.2, 1, 1))

    output_file = graph_directory / f"{args.image.stem}_comparison.png"
    plt.savefig(output_file, dpi=150)
    plt.close()
    print(f"Graphique enregistré dans : {output_file}")


if __name__ == "__main__":
    main()
