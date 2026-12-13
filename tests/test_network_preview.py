import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from lml.data.dataset import Project
from lml.visualization.network_preview import architecture, draw_network

@pytest.fixture
def project():
    return Project(pd.DataFrame({'X':range(40),'C':['A','B']*20,'Y':['no','yes']*20,'Z':range(40)}), ['X','C'], ['Y'], None,'Test','Test','Predict',{'X':'Příjem','C':'Země','Y':'Výsledek'})

@pytest.mark.parametrize('hidden',[[],[4],[16,8],[1024]])
def test_layers(project,hidden):
    # Ověření počtu neuronů a vlastních popisků včetně one-hot kódování.
    layers=architecture(project,hidden,'classification')
    assert list(map(len,layers)) == [3,*hidden,2]
    assert layers[0]==['Příjem','Země: A','Země: B']
    assert layers[-1]==['Výsledek: no','Výsledek: yes']

@pytest.mark.parametrize('task',[None,'regression'])
def test_outputs(project,task):
    # Předběžný a regresní výstup mají jeden neuron na sloupec.
    project.outputs=['Z']
    assert architecture(project,[],task)[-1]==['Z']

@pytest.mark.parametrize('hidden',[[0],[-1],[1025]])
def test_invalid_layers(project,hidden):
    # Neplatná architektura nesmí být vykreslena jako platná.
    with pytest.raises(ValueError): architecture(project,hidden)

@pytest.mark.parametrize('hidden',[[],[4],[1024]])
def test_render(project,hidden):
    # Skutečné vykreslení bez Tkinteru, včetně velkých vrstev.
    fig=Figure(); canvas=FigureCanvasAgg(fig); ax=fig.add_subplot()
    layers=architecture(project,hidden,'classification')
    draw_network(ax,layers,'classification','ReLU'); canvas.draw()
    assert any('Váhy:' in t.get_text() for t in ax.texts)
    assert len(ax.collections) <= 60
    assert any(t.get_text()=='Příjem' for t in ax.texts)
    # Opakované překreslení nesmí ponechat staré vrstvy.
    draw_network(ax,architecture(project,[],'classification'),'classification')
    assert not any('Skrytá' in t.get_text() for t in ax.texts)

def test_matches_trained_model(project,tmp_path,monkeypatch):
    # Rozměry náhledu musí odpovídat skutečným lineárním vrstvám.
    from lml.network.trainer import train
    import torch
    project.task='classification'; monkeypatch.chdir(tmp_path)
    layers=architecture(project,[4],project.task)
    result=train(project,hidden_layers=[4],epochs=1)
    linear=[m for m in result['bundle']['model'].network if isinstance(m,torch.nn.Linear)]
    assert [linear[0].in_features,*[m.out_features for m in linear]]==list(map(len,layers))
