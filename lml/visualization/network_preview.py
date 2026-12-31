"""Náhled architektury bez vytváření modelu a bez trénování."""
from dataclasses import replace
from lml.data.dataset import clean
from lml.network.calibration import split_indices
from matplotlib.collections import LineCollection
import numpy as np


def architecture(project, hidden, task=None, test_size=.2, seed=69, calibration_size=0.0):
    """Rozměry podle stejného rozdělení a pravidel jako v train()."""
    if any(not isinstance(n, int) or not 1 <= n <= 1024 for n in hidden):
        raise ValueError('Každá vrstva musí mít 1 až 1024 neuronů.')
    df = clean(replace(project, task=task))
    a, _, _ = split_indices(len(df), test_size, seed,
                             calibration_size if task == 'regression' else 0.0)
    X = df[project.inputs]
    numeric = X.select_dtypes(include='number').columns.tolist()
    label = lambda c: project.labels.get(c, c)
    inputs = [label(c) for c in numeric]
    for c in project.inputs:
        if c not in numeric:
            categories = sorted(X[c].iloc[a].fillna('(missing)').unique())
            inputs.extend(f'{label(c)}: {v}' for v in categories)
    outputs = []
    for c in project.outputs:
        if task == 'classification':
            classes = sorted(df[c].iloc[a].astype(str).unique())
            if len(classes) < 2 or not set(df[c].astype(str)).issubset(classes):
                raise ValueError(f'Výstup {c}: nevhodné rozdělení tříd.')
            outputs.extend(f'{label(c)}: {v}' for v in classes)
        else:
            outputs.append(label(c))
    return [inputs, *([None]*n for n in hidden), outputs]


def draw_network(ax, layers, task=None, activation='', limit=16):
    """Velké vrstvy zkrátíme; počet parametrů vždy vychází z plné sítě."""
    ax.clear()
    ax.set_axis_off()
    sizes = [len(layer) for layer in layers]
    positions = []
    for i, layer in enumerate(layers):
        n = len(layer)
        indices = list(range(n)) if n <= limit else list(range(limit//2)) + [None] + list(range(n-limit//2,n))
        ys = (np.arange(len(indices))[::-1] - (len(indices)-1)/2) * min(.085, .76/max(1,len(indices)-1))
        positions.append([(i,y) for j,y in zip(indices,ys) if j is not None])
        color = '#3478bd' if i == 0 else '#269568' if i == len(layers)-1 else '#8b5cf6'
        for j,y in zip(indices,ys):
            if j is None:
                ax.text(i,y,'⋮',ha='center',va='center',fontsize=12)
                continue
            ax.scatter(i,y,s=65,color=color,zorder=3)
            if layer[j] is not None:
                text = str(layer[j]); text = text if len(text)<=28 else text[:25]+'…'
                ax.annotate(text,(i,y),xytext=(-8 if i==0 else 8,0),textcoords='offset points',ha='right' if i==0 else 'left',va='center',fontsize=8)
        title = 'Vstup' if i==0 else 'Výstup' if i==len(layers)-1 else f'Skrytá {i}'
        ax.text(i,.48,f'{title}\n{n} neuronů',ha='center',va='bottom',fontsize=9)
    for left,right in zip(positions,positions[1:]):
        ax.add_collection(LineCollection([(p,q) for p in left for q in right],colors='#a0a0a0',linewidths=.5,alpha=.35,zorder=1))
    weights = sum(a*b for a,b in zip(sizes,sizes[1:]))
    biases = sum(sizes[1:])
    ax.set_xlim(-max(.65,(len(layers)-1)*.35),len(layers)-1+max(.65,(len(layers)-1)*.35))
    ax.set_ylim(-.58,.65)
    ax.set_title('Architektura neuronové sítě',fontsize=13)
    summary = f'Váhy: {weights} | Biasy: {biases} | Aktivace: {activation}' if task else 'Výstup je předběžný – vyber typ úlohy.'
    ax.text(.5,.015,summary,transform=ax.transAxes,ha='center',fontsize=9)
