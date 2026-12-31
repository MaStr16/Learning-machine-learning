"""Přenos modelu bez datasetu. Joblib načítejte pouze z důvěryhodných zdrojů."""
from dataclasses import replace
from pathlib import Path
import tempfile
import os
import joblib
import pandas as pd
import torch
from lml.network.trainer import Model, activation_functions
from lml.data.dataset import Project
from lml.network.calibration import validate_calibration


def export_model(bundle, path):
    p = bundle['project']
    model = bundle['model']
    layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
    activation = type(model.network[1]).__name__ if len(layers) > 1 else 'Identity'
    # Starší LML neumí logaritmický výstup Poissonovy regrese interpretovat.
    # Pro tyto modely používáme verzi 2; běžné modely zůstávají ve verzi 1.
    poisson = bundle.get('loss_function') == 'PoissonNLLLoss'
    payload = dict(version=2 if poisson else 1, inputs=list(p.inputs), outputs=list(p.outputs),
                   task=p.task, title=p.title, heading=p.heading, button=p.button,
                   labels=dict(p.labels), numeric=bundle['numeric'], prep=bundle['prep'],
                   encoders=bundle['encoders'], sizes=bundle['sizes'],
                   num_inputs=layers[0].in_features, num_classes=layers[-1].out_features,
                   hidden=[m.out_features for m in layers[:-1]], activation=activation,
                   state={k: v.detach().cpu() for k,v in model.state_dict().items()})
    if poisson:
        payload['loss_function'] = 'PoissonNLLLoss'
    # Volitelná metadata jsou kompatibilní se staršími predikcemi (verze 1/2).
    if p.task == 'regression' and 'calibration' in bundle:
        payload['calibration'] = validate_calibration(bundle['calibration'], len(p.outputs))
    # Atomický zápis: neúspěšný export nepřepíše existující soubor.
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(payload, temp, compress=3)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def import_model(path):
    # POZOR: joblib může při načítání spustit kód. Pouze důvěryhodné soubory!
    d = joblib.load(path)
    if not isinstance(d, dict) or d.get('version') not in (1, 2):
        raise ValueError('Nepodporovaný formát modelu.')
    if d['task'] not in ('classification', 'regression') or d['activation'] not in activation_functions:
        raise ValueError('Neplatná konfigurace modelu.')
    if d['version'] == 2 and (d['task'] != 'regression'
                             or d.get('loss_function') != 'PoissonNLLLoss'):
        raise ValueError('Neplatná konfigurace Poissonova modelu.')
    if not d['inputs'] or not d['outputs'] or len(set(d['inputs']+d['outputs'])) != len(d['inputs']+d['outputs']):
        raise ValueError('Neplatné sloupce modelu.')
    if len(d['sizes']) != len(d['outputs']) or sum(d['sizes']) != d['num_classes']:
        raise ValueError('Neplatné rozměry výstupu.')
    if d['task'] == 'classification':
        if [len(e.classes_) for e in d['encoders']] != d['sizes']:
            raise ValueError('Neplatné kódování tříd.')
    elif d['sizes'] != [1]*len(d['outputs']):
        raise ValueError('Neplatný regresní výstup.')
    model = Model(d['num_inputs'], d['num_classes'], d['hidden'], d['activation'])
    model.load_state_dict(d['state']); model.eval()
    p = Project(pd.DataFrame(), d['inputs'], d['outputs'], d['task'], d['title'], d['heading'], d['button'], d['labels'])
    bundle = dict(model=model, project=p,
                  **{k:d[k] for k in ('prep','encoders','sizes','numeric')})
    if d['version'] == 2:
        bundle['loss_function'] = d['loss_function']
    if 'calibration' in d:
        if p.task != 'regression':
            raise ValueError('Kalibrace je podporována pouze u regrese.')
        bundle['calibration'] = validate_calibration(d['calibration'], len(p.outputs))
    return bundle


def rename_model(bundle, labels, title, heading, button):
    p = bundle['project']
    return dict(bundle, project=replace(p, labels={c: labels.get(c, '').strip() or c for c in p.inputs+p.outputs}, title=title, heading=heading, button=button))
