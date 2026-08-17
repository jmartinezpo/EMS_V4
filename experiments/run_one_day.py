"""Orquestador de Fase B — ejecuta el pipeline EMS sobre los 24 días seleccionados.

Este script invoca los runners del EMS (`runners/labeling.py`, `runners/forecast.py`,
`runners/lp.py`, `runners/mpc.py`) como caja negra, en orden, y archiva los artefactos
generados dentro de la carpeta de cada día en `experiments/<sitio>/<carpeta>/`.

Modos de uso (ejecutar desde la raíz del repo):

    python experiments/run_one_day.py --status
    python experiments/run_one_day.py --dry-run --next
    python experiments/run_one_day.py --next
    python experiments/run_one_day.py --batch N
    python experiments/run_one_day.py --date YYYY-MM-DD --site <bogota|guajira>
    python experiments/run_one_day.py --all

El orquestador NO modifica ningún archivo de `core/`, `runners/`, ni `config/`.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import subprocess
import sys
import time

# En Windows el stdout por defecto es cp1252; forzamos UTF-8 para que los
# acentos y guiones largos se impriman correctamente. Es compatible con Linux
# (donde ya suele ser UTF-8).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

# ----------------------------------------------------------------------------
# Constantes y rutas
# ----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
SELECTED_DAYS_CSV = EXPERIMENTS_DIR / "selected_days.csv"
SYSTEM_YAML = ROOT / "config" / "system.yaml"

DATA_PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Coordenadas oficiales de los dos sitios (definidas en Fase A).
SITE_COORDS: dict[str, tuple[float, float]] = {
    "bogota":  (4.638633, -74.085440),
    "guajira": (11.514112, -72.866626),
}

# Pasos del pipeline en orden estricto. Cada entrada es (etiqueta, [argv]).
PIPELINE_STEPS_TEMPLATE: list[tuple[str, list[str]]] = [
    ("labeling", [sys.executable, str(ROOT / "runners" / "labeling.py"),
                  "--lat",  "{lat}", "--lon", "{lon}", "--date", "{date}"]),
    ("forecast", [sys.executable, str(ROOT / "runners" / "forecast.py")]),
    ("lp",       [sys.executable, str(ROOT / "runners" / "lp.py")]),
    ("mpc",      [sys.executable, str(ROOT / "runners" / "mpc.py")]),
]

# Nombres de los 5 arquetipos esperados en cada corrida.
ARCHETYPES = [
    "residencial",
    "rural",
    "mixto_urbano",
    "institucional_diurno",
    "institucional_critico",
]

# Banderas de estado dentro de cada carpeta destino.
SUCCESS_FLAG = "_SUCCESS.flag"
FAILED_FLAG = "_FAILED.flag"

# Heurística inicial para estimación de tiempo (modo --all).
EST_MINUTES_PER_DAY = 10


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------

def build_logger(log_file: Optional[Path] = None) -> logging.Logger:
    """Crea un logger que escribe a stdout y opcionalmente a un archivo."""
    logger = logging.getLogger("fase_b")
    logger.setLevel(logging.INFO)
    # Limpiar handlers previos (cada día rota su archivo).
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


# ----------------------------------------------------------------------------
# Modelo de datos
# ----------------------------------------------------------------------------

@dataclass
class DayEntry:
    """Una fila de selected_days.csv ya parseada."""
    site: str
    category: str
    index: int
    date: str
    folder_name: str

    @property
    def folder(self) -> Path:
        return EXPERIMENTS_DIR / self.site / self.folder_name

    @property
    def lat(self) -> float:
        return SITE_COORDS[self.site][0]

    @property
    def lon(self) -> float:
        return SITE_COORDS[self.site][1]

    @property
    def label(self) -> str:
        return f"{self.site}/{self.folder_name}"


# ----------------------------------------------------------------------------
# Lectura del CSV y detección de estado
# ----------------------------------------------------------------------------

def load_selected_days() -> list[DayEntry]:
    """Lee selected_days.csv y devuelve una lista en el orden del CSV."""
    if not SELECTED_DAYS_CSV.exists():
        raise FileNotFoundError(
            f"No se encontró {SELECTED_DAYS_CSV}. ¿Se completó la Fase A?"
        )

    entries: list[DayEntry] = []
    with SELECTED_DAYS_CSV.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required_cols = {"site", "category", "index", "date", "folder_name"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"selected_days.csv no tiene las columnas requeridas; "
                f"faltan: {sorted(missing)}"
            )
        for row in reader:
            try:
                entries.append(DayEntry(
                    site=row["site"].strip(),
                    category=row["category"].strip(),
                    index=int(row["index"]),
                    date=row["date"].strip(),
                    folder_name=row["folder_name"].strip(),
                ))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Fila inválida en selected_days.csv: {row}") from exc

    return entries


def has_complete_artifacts(folder: Path) -> bool:
    """Verifica heurísticamente que la carpeta tenga los artefactos esperados.

    Criterio (búsqueda recursiva, robusta a la subestructura interna):
      - 5 ``lp_dispatch_*.csv``
      - 5 ``mpc_dispatch_*.csv``
      - 5 ``kpis_lp_*.csv``
      - 5 ``kpis_mpc_*.csv``
      - Al menos un archivo de pronóstico (``pv_DA_hat`` o ``pv_ID_hat``,
        parquet o csv)
      - ``run_log.txt``
    """
    if not folder.is_dir():
        return False

    if not (folder / "run_log.txt").exists():
        return False

    def count(pattern: str) -> int:
        return sum(1 for _ in folder.rglob(pattern))

    if count("lp_dispatch_*.csv")  < 5: return False
    if count("mpc_dispatch_*.csv") < 5: return False
    if count("kpis_lp_*.csv")      < 5: return False
    if count("kpis_mpc_*.csv")     < 5: return False

    forecast_files = (
        list(folder.rglob("pv_DA_hat.*")) +
        list(folder.rglob("pv_ID_hat.*"))
    )
    if not forecast_files:
        return False

    return True


def folder_status(entry: DayEntry) -> str:
    """Devuelve uno de: 'OK', 'FAILED', 'PENDIENTE'."""
    folder = entry.folder
    if (folder / SUCCESS_FLAG).exists():
        return "OK"
    if (folder / FAILED_FLAG).exists():
        return "FAILED"
    if has_complete_artifacts(folder):
        return "OK"
    return "PENDIENTE"


def is_pending(entry: DayEntry) -> bool:
    return folder_status(entry) == "PENDIENTE"


# ----------------------------------------------------------------------------
# Manejo de archivos generados
# ----------------------------------------------------------------------------

def clean_pipeline_outputs() -> None:
    """Borra `data/processed/` y `results/` para que no se herede nada.

    NO toca `data/raw/` (cache NASA POWER), `data/archetypes/`, `core/`,
    `runners/`, ni `config/`.
    """
    for path in (DATA_PROCESSED_DIR, RESULTS_DIR):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def archive_outputs(target: Path, logger: logging.Logger) -> None:
    """Mueve `data/processed/` y `results/` actuales a la carpeta destino.

    La subestructura interna se preserva. La carpeta destino conserva
    el README.md original. `data/raw/` se deja en su sitio (es cache).
    """
    dest_data = target / "data"
    dest_results = target / "results"

    # Si por reintentos quedaron restos previos, los limpiamos antes de archivar.
    if dest_data.exists():
        shutil.rmtree(dest_data)
    if dest_results.exists():
        shutil.rmtree(dest_results)

    if DATA_PROCESSED_DIR.exists() and any(DATA_PROCESSED_DIR.iterdir()):
        shutil.move(str(DATA_PROCESSED_DIR), str(dest_data))
        logger.info("Archivado: data/processed/ -> %s", dest_data.relative_to(ROOT))
    else:
        logger.warning("data/processed/ está vacío; no hay nada que archivar.")

    if RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):
        shutil.move(str(RESULTS_DIR), str(dest_results))
        logger.info("Archivado: results/ -> %s", dest_results.relative_to(ROOT))
    else:
        logger.warning("results/ está vacío; no hay nada que archivar.")

    # Recrear los directorios fuente vacíos para próximas corridas.
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def folder_size_human(folder: Path) -> str:
    """Tamaño humano-legible de una carpeta. Cadena vacía si no existe."""
    if not folder.exists():
        return ""
    total = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    for unit in ("B", "KB", "MB", "GB"):
        if total < 1024 or unit == "GB":
            return f"{total:.1f} {unit}"
        total /= 1024
    return ""


# ----------------------------------------------------------------------------
# Ejecución del pipeline
# ----------------------------------------------------------------------------

def build_pipeline_commands(entry: DayEntry) -> list[tuple[str, list[str]]]:
    """Sustituye las variables {lat}/{lon}/{date} en la plantilla."""
    commands: list[tuple[str, list[str]]] = []
    for label, argv_template in PIPELINE_STEPS_TEMPLATE:
        argv = [
            arg.format(lat=entry.lat, lon=entry.lon, date=entry.date)
            for arg in argv_template
        ]
        commands.append((label, argv))
    return commands


def render_command(argv: list[str]) -> str:
    """Versión de un argv para imprimir (con la ruta del runner relativa al repo)."""
    rendered = []
    for arg in argv:
        try:
            p = Path(arg)
            if p.is_absolute() and p.exists():
                arg = str(p.relative_to(ROOT))
        except (ValueError, OSError):
            pass
        rendered.append(arg)
    return " ".join(rendered)


def _build_subprocess_env() -> dict[str, str]:
    """Construye un entorno para los subprocesos forzando UTF-8.

    En Windows la consola por defecto usa cp1252; los runners del EMS imprimen
    caracteres Unicode (p. ej. ✓) que cp1252 no soporta y eso provoca un
    UnicodeEncodeError aunque el cómputo se haya completado bien. Forzamos
    PYTHONIOENCODING=utf-8 y PYTHONUTF8=1 para que el intérprete hijo escriba
    siempre en UTF-8 — coincide con la codificación con que abrimos run_log.txt.
    """
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def run_step(label: str, argv: list[str], log_file: Path,
             logger: logging.Logger) -> tuple[bool, float]:
    """Ejecuta un paso. Devuelve (success, elapsed_seconds)."""
    logger.info("--- Paso '%s': %s", label, render_command(argv))
    start = time.perf_counter()
    env = _build_subprocess_env()
    try:
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"\n\n========== PASO: {label} ==========\n")
            lf.write(f"Comando: {render_command(argv)}\n")
            lf.write(f"Inicio:  {datetime.now().isoformat(timespec='seconds')}\n")
            lf.flush()
            proc = subprocess.run(
                argv,
                cwd=str(ROOT),
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
                env=env,
            )
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            logger.error("Paso '%s' falló (returncode=%d) tras %.1fs",
                         label, proc.returncode, elapsed)
            return False, elapsed
        logger.info("Paso '%s' OK en %.1fs", label, elapsed)
        return True, elapsed
    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error("Excepción ejecutando '%s': %s", label, exc, exc_info=True)
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[EXCEPCIÓN] {exc!r}\n")
        return False, elapsed


def snapshot_config(target: Path, logger: logging.Logger) -> None:
    """Copia config/system.yaml a la carpeta destino como config_snapshot.yaml."""
    if not SYSTEM_YAML.exists():
        logger.warning("No se encontró %s; no se generará snapshot.", SYSTEM_YAML)
        return
    dest = target / "config_snapshot.yaml"
    shutil.copy2(SYSTEM_YAML, dest)
    logger.info("Snapshot de config creado: %s", dest.relative_to(ROOT))


def run_one_entry(entry: DayEntry) -> dict:
    """Ejecuta el pipeline completo para una fila del CSV.

    Devuelve un diccionario con: status, total_seconds, archetypes, folder_size.
    """
    target = entry.folder
    target.mkdir(parents=True, exist_ok=True)

    # Limpiar banderas previas si existen (estamos a punto de re-correr).
    for flag in (SUCCESS_FLAG, FAILED_FLAG):
        flag_path = target / flag
        if flag_path.exists():
            flag_path.unlink()

    log_file = target / "run_log.txt"
    # Cabecera del log
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write("=" * 72 + "\n")
        lf.write(f"Corrida iniciada: {datetime.now().isoformat(timespec='seconds')}\n")
        lf.write(f"Sitio: {entry.site} ({entry.lat}, {entry.lon})\n")
        lf.write(f"Fecha objetivo: {entry.date}\n")
        lf.write(f"Carpeta destino: {target.relative_to(ROOT)}\n")
        lf.write("=" * 72 + "\n")

    logger = build_logger(log_file)
    logger.info("Iniciando corrida para %s (fecha=%s)", entry.label, entry.date)

    # Snapshot de la configuración usada.
    snapshot_config(target, logger)

    # Limpiamos data/processed/ y results/ ANTES de empezar para no heredar nada.
    clean_pipeline_outputs()

    commands = build_pipeline_commands(entry)
    timings: dict[str, float] = {}
    failed_step: Optional[str] = None
    total_start = time.perf_counter()

    for label, argv in commands:
        ok, elapsed = run_step(label, argv, log_file, logger)
        timings[label] = elapsed
        if not ok:
            failed_step = label
            break

    total_seconds = time.perf_counter() - total_start

    if failed_step is None:
        # Éxito: archivar y marcar.
        archive_outputs(target, logger)
        (target / SUCCESS_FLAG).touch()
        logger.info("Corrida COMPLETADA en %.1fs", total_seconds)
        status = "OK"
    else:
        # Fallo: marcamos y dejamos los artefactos parciales en data/processed
        # / results para que el usuario los inspeccione. La próxima corrida los
        # limpiará al inicio.
        (target / FAILED_FLAG).touch()
        logger.error("Corrida FALLIDA en paso '%s' tras %.1fs",
                     failed_step, total_seconds)
        status = "FAILED"

    # Cierre del log
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write("\n" + "=" * 72 + "\n")
        lf.write(f"Tiempos por paso (segundos):\n")
        for label, secs in timings.items():
            lf.write(f"  {label}: {secs:.2f}\n")
        lf.write(f"Total: {total_seconds:.2f}\n")
        lf.write(f"Estado: {status}\n")
        if failed_step:
            lf.write(f"Paso fallido: {failed_step}\n")
        lf.write("=" * 72 + "\n")

    return {
        "status": status,
        "total_seconds": total_seconds,
        "timings": timings,
        "failed_step": failed_step,
        "folder_size": folder_size_human(target),
    }


# ----------------------------------------------------------------------------
# Selección de qué correr (según CLI)
# ----------------------------------------------------------------------------

def select_entries(entries: list[DayEntry], args: argparse.Namespace
                   ) -> list[DayEntry]:
    """Resuelve la lista de DayEntry a procesar según los flags de la CLI."""
    if args.date and args.site:
        site = args.site.lower()
        if site not in SITE_COORDS:
            raise ValueError(f"--site debe ser uno de {list(SITE_COORDS)}, no '{site}'")
        matches = [e for e in entries if e.site == site and e.date == args.date]
        if not matches:
            raise ValueError(
                f"No hay entrada en selected_days.csv con site={site} y date={args.date}"
            )
        return matches

    pending = [e for e in entries if is_pending(e)]

    if args.next:
        return pending[:1]
    if args.batch is not None:
        if args.batch <= 0:
            raise ValueError("--batch debe ser un entero > 0")
        return pending[:args.batch]
    if args.all:
        return pending

    raise ValueError("No se especificó qué correr "
                     "(usa --next, --batch N, --date+--site, --all o --status).")


# ----------------------------------------------------------------------------
# Modos de la CLI
# ----------------------------------------------------------------------------

def cmd_status(entries: list[DayEntry]) -> int:
    """Imprime tabla de estado de todas las entradas."""
    print(f"\nEstado de las {len(entries)} corridas planificadas:\n")
    print(f"{'#':>3}  {'Sitio':<8} {'Carpeta':<32} {'Fecha':<12} {'Estado':<10}")
    print("-" * 70)
    counters = {"OK": 0, "FAILED": 0, "PENDIENTE": 0}
    for i, entry in enumerate(entries, 1):
        st = folder_status(entry)
        counters[st] += 1
        print(f"{i:>3}  {entry.site:<8} {entry.folder_name:<32} "
              f"{entry.date:<12} {st:<10}")
    print("-" * 70)
    print(f"Total: {len(entries)}  |  OK: {counters['OK']}  |  "
          f"FAILED: {counters['FAILED']}  |  PENDIENTE: {counters['PENDIENTE']}")
    return 0


def cmd_dry_run(entries_to_run: list[DayEntry]) -> int:
    """Imprime los comandos que se ejecutarían, sin ejecutarlos."""
    if not entries_to_run:
        print("\nNo hay corridas pendientes que coincidan con la selección.")
        return 0

    print(f"\nDRY-RUN — Se ejecutarían {len(entries_to_run)} corrida(s):\n")
    for i, entry in enumerate(entries_to_run, 1):
        print(f"--- ({i}/{len(entries_to_run)}) {entry.label} "
              f"[{entry.date}] ---")
        print(f"  destino: {entry.folder.relative_to(ROOT)}")
        print(f"  snapshot: cp config/system.yaml -> "
              f"{(entry.folder / 'config_snapshot.yaml').relative_to(ROOT)}")
        print(f"  limpieza previa: data/processed/ y results/ se vaciarían")
        for label, argv in build_pipeline_commands(entry):
            print(f"  [{label}] {render_command(argv)}")
        print(f"  archivado: data/processed/ -> "
              f"{(entry.folder / 'data').relative_to(ROOT)}")
        print(f"  archivado: results/        -> "
              f"{(entry.folder / 'results').relative_to(ROOT)}")
        print(f"  bandera: {SUCCESS_FLAG} (en éxito) ó {FAILED_FLAG} (en error)")
        print()
    print("DRY-RUN: no se ejecutó nada.")
    return 0


def cmd_run(entries_to_run: list[DayEntry], args: argparse.Namespace) -> int:
    """Ejecuta una secuencia de corridas, con manejo de errores configurado."""
    if not entries_to_run:
        print("\nNo hay corridas pendientes que coincidan con la selección.")
        return 0

    # Confirmación interactiva en modo --all.
    if args.all:
        n = len(entries_to_run)
        est_min = n * EST_MINUTES_PER_DAY
        print(f"\nVas a ejecutar {n} corridas pendientes.")
        print(f"Estimación de tiempo total: ~{est_min} minutos "
              f"({est_min / 60:.1f} horas) "
              f"asumiendo {EST_MINUTES_PER_DAY} min/día.")
        try:
            answer = input("¿Continuar? [s/N]: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("s", "si", "sí", "y", "yes"):
            print("Cancelado por el usuario.")
            return 0

    print(f"\nIniciando ejecución de {len(entries_to_run)} corrida(s).")
    print("[INFO] Configurando entorno UTF-8 para procesos hijos "
          "(compatibilidad Windows con caracteres Unicode en runners del EMS).\n")
    summary: list[tuple[DayEntry, dict]] = []
    overall_start = time.perf_counter()

    for i, entry in enumerate(entries_to_run, 1):
        print(f"\n========== ({i}/{len(entries_to_run)}) {entry.label} "
              f"[{entry.date}] ==========")
        result = run_one_entry(entry)
        summary.append((entry, result))

        # Manejo de fallos según modo.
        if result["status"] == "FAILED":
            if args.batch is not None and i < len(entries_to_run):
                try:
                    answer = input(
                        "El día anterior falló. ¿Continuar con el siguiente? [s/N]: "
                    ).strip().lower()
                except EOFError:
                    answer = ""
                if answer not in ("s", "si", "sí", "y", "yes"):
                    print("Detenido por el usuario tras fallo.")
                    break
            elif args.all and i < len(entries_to_run):
                # En --all, ya pidió confirmación al inicio; seguimos por defecto.
                print("Modo --all: continuando con el siguiente día.")
                continue
            else:
                # --next o --date específico: nos detenemos.
                break

    overall_seconds = time.perf_counter() - overall_start
    print_summary(summary, overall_seconds)

    # Código de salida ≠ 0 si alguna falló.
    return 0 if all(r["status"] == "OK" for _, r in summary) else 1


def print_summary(summary: list[tuple[DayEntry, dict]], total_seconds: float) -> None:
    """Imprime tabla resumen de la ejecución."""
    print("\n" + "=" * 78)
    print("RESUMEN DE EJECUCIÓN")
    print("=" * 78)
    print(f"{'#':>3}  {'Sitio':<8} {'Etiqueta':<26} {'Fecha':<12} "
          f"{'Tiempo':>8}  {'Estado':<7}  {'Tamaño':<10}")
    print("-" * 78)
    n_ok = 0
    for i, (entry, res) in enumerate(summary, 1):
        et = entry.folder_name
        if len(et) > 26:
            et = et[:23] + "..."
        size = res.get("folder_size", "")
        print(f"{i:>3}  {entry.site:<8} {et:<26} {entry.date:<12} "
              f"{res['total_seconds']:>7.1f}s  {res['status']:<7}  {size:<10}")
        if res["status"] == "OK":
            n_ok += 1
    print("-" * 78)
    print(f"Corridas OK: {n_ok}/{len(summary)}  |  "
          f"Tiempo total: {total_seconds:.1f}s "
          f"({total_seconds / 60:.1f} min)")
    print("=" * 78)


# ----------------------------------------------------------------------------
# Main / argparse
# ----------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Orquestador de Fase B: ejecuta el pipeline EMS sobre los "
                     "24 días seleccionados en la Fase A."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python experiments/run_one_day.py --status\n"
            "  python experiments/run_one_day.py --dry-run --next\n"
            "  python experiments/run_one_day.py --next\n"
            "  python experiments/run_one_day.py --batch 5\n"
            "  python experiments/run_one_day.py --all\n"
            "  python experiments/run_one_day.py --date 2024-07-10 --site bogota\n"
        ),
    )
    parser.add_argument("--status", action="store_true",
                        help="Imprime el estado de las 24 corridas y sale.")
    parser.add_argument("--dry-run", action="store_true",
                        help="No ejecuta el pipeline; solo imprime el plan.")
    parser.add_argument("--next", action="store_true",
                        help="Procesa la siguiente corrida pendiente.")
    parser.add_argument("--batch", type=int, default=None, metavar="N",
                        help="Procesa las próximas N corridas pendientes.")
    parser.add_argument("--all", action="store_true",
                        help="Procesa TODAS las corridas pendientes "
                             "(con confirmación).")
    parser.add_argument("--date", type=str, default=None, metavar="YYYY-MM-DD",
                        help="Fecha específica a procesar (requiere --site).")
    parser.add_argument("--site", type=str, default=None,
                        choices=list(SITE_COORDS) + [s.upper() for s in SITE_COORDS],
                        help="Sitio para --date (bogota o guajira).")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    """Valida combinaciones de flags."""
    selectors = sum([
        bool(args.next),
        args.batch is not None,
        bool(args.all),
        bool(args.date) or bool(args.site),
    ])
    if args.status:
        # --status es compatible con cualquier flag (lo ignoramos en ese caso).
        return
    if selectors == 0:
        raise SystemExit(
            "Debes indicar --next, --batch N, --all, --date+--site, o --status."
        )
    if (bool(args.date) ^ bool(args.site)):
        raise SystemExit("--date y --site deben usarse juntos.")
    if args.next and (args.batch is not None or args.all):
        raise SystemExit("--next no se combina con --batch ni --all.")
    if args.batch is not None and args.all:
        raise SystemExit("--batch no se combina con --all.")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    validate_args(args)

    try:
        entries = load_selected_days()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    # Modo --status (no requiere selectores)
    if args.status:
        return cmd_status(entries)

    # Selección de qué correr.
    try:
        to_run = select_entries(entries, args)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        return cmd_dry_run(to_run)

    return cmd_run(to_run, args)


if __name__ == "__main__":
    sys.exit(main())
