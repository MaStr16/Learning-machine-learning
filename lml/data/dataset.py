from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class Project:
    data: pd.DataFrame
    inputs: list
    outputs: list
    task: str | None
    title: str
    heading: str
    button: str
    labels: dict

def load_data(
        path,                   # Cesta k souboru
        sheet=0,                # Číslo/jméno listu
        separator=None,         # Typ separátoru v .csv
        decimal='.',            # Typ oddělovače desetinných míst
        encoding='utf-8-sig'    # Kódování
):

    if path.lower().endswith('.csv'):
        return pd.read_csv(path, sep=separator, engine='python', decimal=decimal, encoding=encoding)
    return pd.read_excel(path, sheet_name=sheet)

def clean(project):

    # None znamená, že typ úlohy zatím nebyl vybrán.
    if project.task not in (None, 'classification', 'regression'):
        raise ValueError('Neplatný typ úlohy.')

    df = project.data[project.inputs + project.outputs].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=project.outputs)

    for column in project.inputs:
        if pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].astype(float)
        else:
            df[column] = df[column].map(lambda v: str(v) if pd.notna(v) else np.nan)
        if df[column].isna().all():
            raise ValueError(f'Prázdný vstup: {column}')

    if project.task == 'regression':
        for column in project.outputs:
            df[column] = pd.to_numeric(df[column], errors='raise')
    if len(df)<4:
        raise ValueError('Potřebuji alespoň čtyři platné řádky.')
    return df
