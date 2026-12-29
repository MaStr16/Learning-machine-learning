import pandas as pd
import torch
import math

# Třída vytvářející predikční objekty a logiku
class Predictor:
    def __init__(self, bundle):
        self.bundle=bundle

    # Zpracování vstupních hodnot
    def predict(self, values):
        b=self.bundle
        p=b['project']
        row={}

        for c in p.inputs:
            v=values[c]
            if c in b['numeric']:
                v=float(v.replace(',','.'))
                if not math.isfinite(v):
                    raise ValueError(f'Neplatná hodnota: {c}')
            row[c]=v

        x=torch.tensor(b['prep'].transform(pd.DataFrame([row])),dtype=torch.float32)
        with torch.no_grad():
            pred=b['model'](x)[0]
        if not torch.isfinite(pred).all():
            raise ValueError('Neplatná predikce.')
        if p.task=='regression':
            return [(float(v),[]) for v in pred]
        results=[]
        for e,part in zip(b['encoders'],pred.split(b['sizes'])):
            probs=part.softmax(0).tolist()
            results.append((e.classes_[part.argmax().item()],list(zip(e.classes_,probs))))
        return results