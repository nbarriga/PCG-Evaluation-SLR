"""
build_r213_effect_size_ci.py  (rewritten 2026-10-27 for the collapsed-primary
convention adopted in response to Reviewer 2's second-round comment on
exploratory/confirmatory clarity)

Este script resuelve dos necesidades metodologicas distintas, identificadas
durante la revision del manuscrito -- (1) intervalos de confianza para los
tamanos de efecto, y (2) criterios EXPLICITOS de clasificacion
weak/moderate/strong -- para cada uno de los pares significativos tras BH en
'Clean_Extraction_Table' (la unica familia inferencial real; ver las notas
metodologicas sobre el tratamiento de hojas con multiples filas por articulo).

CAMBIO DE CONVENCION (ronda 2 de revision): la representacion *collapsed*
(una fila por articulo, usando su valor primario) es ahora la base PRIMARIA
para la interpretacion confirmatoria -- p-valor, V y T reportados en el
manuscrito son los de la version collapsed. La representacion *exploded*
(una fila por valor, usada en versiones anteriores de este script como
base primaria) se mantiene UNICAMENTE como chequeo de sensibilidad: define
la familia de pares significativos (ver mas abajo) y aporta la columna
'sensitivity_classification', pero ya no aporta el p/V/T reportado.

(1) Intervalo de confianza bootstrap al 95% para V de Cramer y T de
    Tschuprow por separado (remuestreo no parametrico por casos sobre la
    representacion COLLAPSED, ver mas abajo) -- esto es independiente de
    que tabla de clasificacion se use.

(2) Clasificacion negligible/weak/moderate/relatively strong/strong/very
    strong usando la tabla publicada de Rea & Parker (la misma fuente que
    el manuscrito ya tenia citada como Rea2016DesigningAC):

        V < 0.10 -> negligible   0.10-0.20 -> weak   0.20-0.40 -> moderate
        0.40-0.60 -> relatively strong   0.60-0.80 -> strong   >=0.80 -> very strong

    Verificacion honesta: esta tabla se confirmo contra citas de terceros
    (Sapra & Saluja, 2021, entre otras) que la atribuyen a Rea & Parker, NO
    contra el texto original del libro -- si los autores tienen el libro,
    conviene confirmarla ahi antes de publicar.

    La tabla de Rea & Parker solo cubre V, no T. Aplicarla a T por separado
    puede producir contradicciones (categoria distinta segun V o T). La
    solucion adoptada es clasificar cada par usando UNICAMENTE el
    estadistico que la propia seccion de metodos del manuscrito ya declara
    "preferido" segun la forma de la tabla (T si es cuadrada, V si es
    rectangular). Cuando la tabla es cuadrada, V y T son identicos
    algebraicamente, asi que esta regla nunca genera dos etiquetas
    distintas para la misma asociacion.

DEFINICION DE LA FAMILIA (no cambia con esta revision): los 49 pares que
integran la tabla son los que resultan significativos tras BH en la
representacion EXPLODED ("sig_pairs = sensitivity_df[exploded_sig]").
Cambiar la convencion de reporte (que representacion se reporta) no cambia
cuales pares integran la familia -- eso seguiria rompiendo la cifra "45 de
49" ya publicada en el texto. La columna 'sensitivity_classification'
(robust/fragile) tambien se conserva sin cambios: "robust" significa que la
conclusion de significancia coincide entre exploded y collapsed tras la
correccion BH de cada familia por separado (ver
sensitivity_check_article_level_sheet en statistical_hypothesis_tests.py);
"fragile" que no coincide. Lo que cambia es, UNICAMENTE, que representacion
aporta el p-valor/V/T/IC reportados como el resultado principal de cada
fila: antes exploded, ahora collapsed.

NO recalcula nada con logica nueva de significancia: reutiliza EXCLUSIVAMENTE
sensitivity_check_article_level_sheet() (misma funcion ya auditada) para
identificar los pares, su clasificacion robust/fragile, y el p-valor
ajustado de la representacion collapsed (que ya calcula BH sobre TODA la
familia collapsed evaluable, no solo sobre estos 49 pares). El punto V/T de
cada representacion y el bootstrap son estrictamente adicionales.

Bootstrap: remuestreo no parametrico por casos (case resampling) de la
tabla COLLAPSED (un caso = un articulo, tras collapse_to_primary() y el
mismo filtrado MIN_CELL_FREQ ya aplicado por el pipeline auditado), con
reemplazo, recalculando la tabla de contingencia (categorias fijas = las
observadas, para no dejar que el numero de categorias cambie de una
repeticion a otra) y V/T en cada repeticion. B=3,000 repeticiones. Semilla
determinista derivada igual que en el resto del pipeline (SHA-256 de
RNG_SEED + identificador del par + tag), para que sea reproducible.

Autocomprobacion: para cada uno de los 49 pares, el n/forma/metodo
recalculados aqui en la representacion collapsed se verifican contra los
que ya calculo internamente sensitivity_check_article_level_sheet()
(columnas collapsed_n/collapsed_method de sensitivity_df) -- si no
coinciden, el script se detiene con un AssertionError en lugar de escribir
un resultado silenciosamente inconsistente. Esto existe porque una version
anterior de este pipeline (en una fase de trabajo intermedia, nunca
publicada) mezclo por error valores de n/forma de una corrida vieja del
corpus (64 articulos, previa a la exclusion del articulo 141) con valores
nuevos (63 articulos) al ensamblar el CSV final -- el bug se detecto
precisamente porque esta autocomprobacion habria fallado.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import statistical_hypothesis_tests as m

XLSX_PATH = m.XLSX_PATH
SHEET = "Clean_Extraction_Table"
N_BOOT = 3_000


def classify_rea_parker(v):
    """Tabla de Rea & Parker (Rea2016DesigningAC), confirmada contra citas
    de terceros -- ver nota de verificacion honesta en el docstring del
    modulo. Solo definida para V; se aplica al estadistico "preferido" de
    cada tabla (ver main())."""
    if v < 0.10:
        return "negligible"
    if v < 0.20:
        return "weak"
    if v < 0.40:
        return "moderate"
    if v < 0.60:
        return "relatively strong"
    if v < 0.80:
        return "strong"
    return "very strong"


def bootstrap_ci_collapsed(df, col1, col2, seed):
    """Case-resampling bootstrap CI for V and T on the COLLAPSED
    representation of (col1, col2): same collapse_to_primary() +
    filter_low_freq() preprocessing as run_single_test_collapsed(), so the
    fixed category set used for every resample matches exactly what the
    point estimate was computed on."""
    sub = df[[col1, col2]].copy()
    sub[col1] = m.collapse_to_primary(sub[col1])
    sub[col2] = m.collapse_to_primary(sub[col2])
    sub = sub.dropna()
    sub = m.filter_low_freq(sub, col1, m.MIN_CELL_FREQ)
    sub = m.filter_low_freq(sub, col2, m.MIN_CELL_FREQ)

    cats1 = sorted(sub[col1].unique())
    cats2 = sorted(sub[col2].unique())
    n = len(sub)
    r, c = len(cats1), len(cats2)
    df_v = max(min(r - 1, c - 1), 1)
    df_t2 = max((r - 1) * (c - 1), 1)

    rng = np.random.default_rng(seed)
    idx = sub.index.to_numpy()
    v_samples = np.empty(N_BOOT)
    t_samples = np.empty(N_BOOT)
    for b in range(N_BOOT):
        sample_idx = rng.choice(idx, size=n, replace=True)
        boot = sub.loc[sample_idx].reset_index(drop=True)
        table = pd.crosstab(boot[col1], boot[col2]).reindex(index=cats1, columns=cats2, fill_value=0)
        chi2 = m._chi2_stat_manual(table.to_numpy(dtype=float))
        v_samples[b] = np.sqrt(chi2 / (n * df_v))
        t_samples[b] = np.sqrt(chi2 / (n * np.sqrt(df_t2)))

    v_ci = np.percentile(v_samples, [2.5, 97.5])
    t_ci = np.percentile(t_samples, [2.5, 97.5])
    return v_ci, t_ci, r, c, n


def main():
    import pickle, os
    sheets = m.load_all_sheets(XLSX_PATH)
    df = sheets[SHEET]

    cache_path = Path(__file__).resolve().parent / "_cache_sensitivity_CET.pkl"
    if cache_path.exists():
        print("Usando cache de sensitivity_check_article_level_sheet (evita recalcular ~17 min de Monte Carlo)...")
        with open(cache_path, "rb") as f:
            sensitivity_df, exp_lookup = pickle.load(f)
    else:
        sensitivity_df, _, exp_lookup = m.sensitivity_check_article_level_sheet(df, SHEET)
        with open(cache_path, "wb") as f:
            pickle.dump((sensitivity_df, exp_lookup), f)

    sig_pairs = sensitivity_df[sensitivity_df["exploded_sig"]].copy()
    print(f"Pares significativos tras BH (familia definida por exploded): {len(sig_pairs)}")

    rows = []
    for i, rec in enumerate(sig_pairs.itertuples(), start=1):
        col1, col2 = rec.col1, rec.col2

        r_col = m.run_single_test_collapsed(df, col1, col2, SHEET)
        assert r_col is not None, (
            f"{col1} x {col2}: collapsed representation not evaluable, "
            f"but exploded_sig family assumes 'robust'/'fragile' only (no "
            f"not_evaluable pairs expected among the 49 as of 2026-10)."
        )
        assert r_col.n == rec.collapsed_n, (
            f"{col1} x {col2}: fresh collapsed n={r_col.n} != "
            f"sensitivity_df collapsed_n={rec.collapsed_n} -- stale cache "
            f"or data mismatch, aborting rather than writing an "
            f"inconsistent row."
        )
        assert r_col.method == rec.collapsed_method, (
            f"{col1} x {col2}: fresh collapsed method={r_col.method} != "
            f"sensitivity_df collapsed_method={rec.collapsed_method}."
        )

        v_point, t_point = r_col.cramers_v, r_col.tschuprow_t
        r, c = r_col.shape

        seed = m._stable_seed(SHEET, *sorted([col1, col2]), "bootstrap_ci_r213_collapsed")
        v_ci, t_ci, r_bs, c_bs, n_bs = bootstrap_ci_collapsed(df, col1, col2, seed)
        assert (r_bs, c_bs, n_bs) == (r, c, r_col.n), (
            f"{col1} x {col2}: bootstrap preprocessing ({r_bs}x{c_bs}, n={n_bs}) "
            f"disagrees with point-estimate preprocessing ({r}x{c}, n={r_col.n})."
        )

        square = (r == c)
        preferred_stat = "T" if square else "V"
        preferred_value = t_point if square else v_point
        preferred_ci = t_ci if square else v_ci

        rows.append({
            "pair_id": f"CET-sig-{i:02d}",
            "variable_1": col1,
            "variable_2": col2,
            "n": r_col.n,
            "shape": f"{r}x{c}",
            "square_table": square,
            "method": r_col.method,
            "p_adj_BH": rec.collapsed_p_adj,
            "cramers_v": round(v_point, 3),
            "cramers_v_CI95_low": round(float(v_ci[0]), 3),
            "cramers_v_CI95_high": round(float(v_ci[1]), 3),
            "tschuprow_t": round(t_point, 3),
            "tschuprow_t_CI95_low": round(float(t_ci[0]), 3),
            "tschuprow_t_CI95_high": round(float(t_ci[1]), 3),
            "preferred_statistic": preferred_stat,
            "preferred_value": round(preferred_value, 3),
            "preferred_CI95_low": round(float(preferred_ci[0]), 3),
            "preferred_CI95_high": round(float(preferred_ci[1]), 3),
            "classification_ReaParker2014": classify_rea_parker(preferred_value),
            "sensitivity_classification": rec.classification,
        })
        print(f"  [{i}/{len(sig_pairs)}] {col1} x {col2} (collapsed): V={v_point:.3f} CI[{v_ci[0]:.3f},{v_ci[1]:.3f}]; "
              f"T={t_point:.3f} CI[{t_ci[0]:.3f},{t_ci[1]:.3f}] -- "
              f"preferido={preferred_stat}={preferred_value:.3f} ({classify_rea_parker(preferred_value)}) "
              f"[{rec.classification}]")

    out = pd.DataFrame(rows)
    out_path = Path(__file__).resolve().parent.parent / "results" / "effect_size_classification_and_ci.csv"
    out.to_csv(out_path, index=False)
    print(f"\nEscrito: {out_path}")
    print(out["classification_ReaParker2014"].value_counts())
    print(out["sensitivity_classification"].value_counts())


if __name__ == "__main__":
    main()
