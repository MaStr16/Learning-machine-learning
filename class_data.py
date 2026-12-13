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

def load_data(path, sheet=0, separator=None, decimal='.', encoding='utf-8-sig'):
    if path.lower().endswith('.csv'):
        return pd.read_csv(path, sep=separator, engine='python', decimal=decimal, encoding=encoding)
    return pd.read_excel(path, sheet_name=sheet)

def clean(project):
    # None znamená, že typ úlohy zatím nebyl vybrán.
    if project.task not in (None, 'classification', 'regression'):
        raise ValueError('Neplatný typ úlohy.')
    df = project.data[project.inputs + project.outputs].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=project.outputs)
    for c in project.inputs:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(float)
        else:
            df[c] = df[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
        if df[c].isna().all():
            raise ValueError(f'Prázdný vstup: {c}')
    if project.task == 'regression':
        for c in project.outputs:
            df[c] = pd.to_numeric(df[c], errors='raise')
    if len(df)<4:
        raise ValueError('Potřebuji alespoň čtyři platné řádky.')
    return df
