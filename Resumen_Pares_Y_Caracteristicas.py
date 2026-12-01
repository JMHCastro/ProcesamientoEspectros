import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def natural_sort_key(texto):
    """Ordena textos con números de forma natural (1, 2, ..., 10)."""
    return [int(parte) if parte.isdigit() else parte.lower() for parte in re.split(r'(\d+)', texto)]


def leer_acelerograma_txt(ruta_txt):
    """Lee un archivo filtrado de 2 columnas (Tiempo, Aceleracion) con o sin encabezado."""
    df = pd.read_csv(ruta_txt, sep=r'\s+', comment='#', engine='python')
    # Si la primera fila no pudo convertirse a flotante por algún encabezado extra, reintenta
    try:
        t = df.iloc[:, 0].astype(float).to_numpy()
        a = df.iloc[:, 1].astype(float).to_numpy()
    except ValueError:
        df = pd.read_csv(ruta_txt, sep=r'\s+', skiprows=1, header=None, engine='python')
        t = df.iloc[:, 0].astype(float).to_numpy()
        a = df.iloc[:, 1].astype(float).to_numpy()

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    return t, a, dt


def graficar_grupo_en_pares(eventos, titulo_general, ruta_salida):
    """
    Genera una figura con N filas (uno por evento) y 2 columnas (H1 y H2),
    con estilo de cuadrícula y etiquetas similar a la imagen de referencia.
    """
    n_eventos = len(eventos)
    if n_eventos == 0:
        print(f"[AVISO] No hay eventos para graficar en: {ruta_salida}")
        return

    fig, axes = plt.subplots(n_eventos, 2, figsize=(12, 2.8 * n_eventos), squeeze=False)

    for fila, ev in enumerate(eventos):
        for col, (canal, t, a) in enumerate([
            ("H1", ev["t_h1"], ev["a_h1"]),
            ("H2", ev["t_h2"], ev["a_h2"]),
        ]):
            ax = axes[fila, col]
            ax.plot(t, a, color="black", linewidth=0.65)

            # Límites simétricos y redondeados para el eje Y
            max_val = float(np.max(np.abs(a))) if len(a) > 0 else 1.0
            limite_y = max(10.0, np.ceil((max_val * 1.15) / 10.0) * 10.0)
            ax.set_ylim(-limite_y, limite_y)
            ax.set_yticks([-limite_y, -limite_y / 2.0, 0.0, limite_y / 2.0, limite_y])
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}"))

            # Cuadrícula densa tipo milimétrica/ingeniería como en la referencia
            ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#c8c8c8")
            ax.minorticks_on()
            ax.grid(True, which="minor", linestyle="-", linewidth=0.35, color="#e5e5e5")
            ax.tick_params(axis="both", which="both", labelsize=8.5, colors="#333333")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

            # Etiquetas de ejes
            ax.set_ylabel("aceleración (cm/s2)", fontsize=9, color="#222222")
            ax.set_xlabel("Tiempo (s)", fontsize=9, color="#222222")

            # Etiqueta superior derecha dentro de cada subplot (similar a 'Reg. 1, dir X')
            etiqueta_panel = f"{ev['etiqueta_corta']}, {canal}"
            ax.text(
                0.97, 0.86, etiqueta_panel,
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=9, fontweight="bold", color="#222222",
                bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9)
            )

    fig.suptitle(titulo_general, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(ruta_salida, dpi=300)
    plt.close(fig)
    print(f"[GRÁFICA OK] Guardada en: '{ruta_salida}'")


def main():
    carpeta = "Acelerogramas_filtrados"
    if not os.path.isdir(carpeta):
        print(f"[ERROR] No existe la carpeta '{carpeta}'.")
        return

    archivos_h1 = sorted(
        glob.glob(os.path.join(carpeta, "*_H1_filtrado.txt")),
        key=natural_sort_key
    )

    eventos_intermedia = []
    eventos_subduccion = []
    filas_excel = []

    for ruta_h1 in archivos_h1:
        nombre_h1 = os.path.basename(ruta_h1)
        base_evento = nombre_h1.replace("_H1_filtrado.txt", "")
        ruta_h2 = os.path.join(carpeta, f"{base_evento}_H2_filtrado.txt")

        if not os.path.exists(ruta_h2):
            print(f"[AVISO] Falta el par H2 para '{base_evento}', se omite.")
            continue

        t_h1, a_h1, dt_h1 = leer_acelerograma_txt(ruta_h1)
        t_h2, a_h2, dt_h2 = leer_acelerograma_txt(ruta_h2)

        n_pts_h1 = len(a_h1)
        n_pts_h2 = len(a_h2)
        n_pts = min(n_pts_h1, n_pts_h2)
        dt = round(dt_h1, 6)

        max_abs_h1 = float(np.max(np.abs(a_h1))) if n_pts_h1 > 0 else 0.0
        max_abs_h2 = float(np.max(np.abs(a_h2))) if n_pts_h2 > 0 else 0.0

        evento_limpio = base_evento.replace("Acelerograma_", "")
        if "ProfIntermedia" in base_evento:
            tipo = "Profundidad Intermedia"
            etiqueta_corta = evento_limpio.replace("ProfIntermedia_", "Prof. Int. ")
        elif "Subduccion" in base_evento:
            tipo = "Subduccion"
            etiqueta_corta = evento_limpio.replace("Subduccion_", "Subd. ")
        else:
            tipo = "Otro"
            etiqueta_corta = evento_limpio

        registro = {
            "Evento": evento_limpio,
            "Tipo": tipo,
            "Num_Puntos_H1": n_pts_h1,
            "Num_Puntos_H2": n_pts_h2,
            "Num_Puntos": n_pts,
            "Delta_Tiempo_s": dt,
            "Max_Abs_H1_cm_s2": round(max_abs_h1, 4),
            "Max_Abs_H2_cm_s2": round(max_abs_h2, 4),
        }
        filas_excel.append(registro)

        item_grafica = {
            "evento": evento_limpio,
            "etiqueta_corta": etiqueta_corta,
            "t_h1": t_h1,
            "a_h1": a_h1,
            "t_h2": t_h2,
            "a_h2": a_h2,
        }

        if tipo == "Profundidad Intermedia":
            eventos_intermedia.append(item_grafica)
        elif tipo == "Subduccion":
            eventos_subduccion.append(item_grafica)

    # 1. Graficar eventos en pares por tipo
    graficar_grupo_en_pares(
        eventos_intermedia,
        "Acelerogramas Filtrados — Profundidad Intermedia (H1 y H2)",
        os.path.join(carpeta, "Pares_Profundidad_Intermedia.png")
    )
    graficar_grupo_en_pares(
        eventos_subduccion,
        "Acelerogramas Filtrados — Subducción (H1 y H2)",
        os.path.join(carpeta, "Pares_Subduccion.png")
    )

    # 2. Exportar características a Excel
    if filas_excel:
        df_resumen = pd.DataFrame(filas_excel)[
            [
                "Evento",
                "Tipo",
                "Num_Puntos",
                "Delta_Tiempo_s",
                "Max_Abs_H1_cm_s2",
                "Max_Abs_H2_cm_s2",
            ]
        ]
        ruta_excel = os.path.join(carpeta, "Caracteristicas_Acelerogramas_Filtrados.xlsx")
        with pd.ExcelWriter(ruta_excel, engine="openpyxl") as writer:
            df_resumen.to_excel(writer, sheet_name="Caracteristicas", index=False)
        print(f"[EXCEL OK] Guardado en: '{ruta_excel}'")
    else:
        print("[AVISO] No se encontraron pares válidos para exportar a Excel.")


if __name__ == "__main__":
    main()