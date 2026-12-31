import pandas as pd
import numpy as np
import torch
import math
from lml.network.trainer import regression_predictions


# Třída vytvářející predikční objekty a logiku
class Predictor:

    def __init__(self, bundle):
        self.bundle = bundle

    # Zpracování vstupních hodnot
    def predict(self, values):
        b = self.bundle
        p = b['project']
        row = {}

        for c in p.inputs:
            v = values.get(c)

            # Zpracování chybějících hodnot
            if pd.isna(v) or (
                isinstance(v, str) and not v.strip()
            ):
                row[c] = np.nan
                continue

            # Zpracování numerických hodnot
            if c in b['numeric']:
                if isinstance(v, str):
                    v = v.replace(',', '.')

                v = float(v)

                if not math.isfinite(v):
                    raise ValueError(f'Neplatná hodnota: {c}')

            row[c] = v

        # Kontrola alespoň jednoho zadaného vstupu
        if all(pd.isna(v) for v in row.values()):
            raise ValueError(
                'Zadejte alespoň jednu vstupní hodnotu.'
            )

        # Předzpracování vstupních dat
        x = torch.tensor(
            b['prep'].transform(pd.DataFrame([row])),
            dtype=torch.float32
        )

        # Predikce
        with torch.no_grad():
            pred = b['model'](x)[0]

        if not torch.isfinite(pred).all():
            raise ValueError('Neplatná predikce.')

        # Regrese
        if p.task == 'regression':
            pred = regression_predictions(pred, b.get('loss_function'))
            if not torch.isfinite(pred).all():
                raise ValueError('Neplatná predikce.')
            return [(float(v), []) for v in pred]

        # Klasifikace
        results = []

        for e, part in zip(
            b['encoders'],
            pred.split(b['sizes'])
        ):
            probs = part.softmax(0).tolist()

            results.append((
                e.classes_[part.argmax().item()],
                list(zip(e.classes_, probs))
            ))

        return results