import pytest
import torch
from torch import nn

from lml.network.trainer import Model, activation_functions


# =============================================================================
# 1. ARCHITEKTURA NEURONOVÉ SÍTĚ
# =============================================================================

# Ověřujeme síť bez skrytých vrstev, s jednou i s více vrstvami.
# Kontrolujeme počet lineárních vrstev a přesné rozměry jejich vstupů a výstupů.
@pytest.mark.parametrize('hidden_layers', [[], [8], [16, 8], [32, 16, 8]])
def test_model_architecture(hidden_layers):
    model = Model(4, 3, hidden_layers, 'ReLU')
    layers = [layer for layer in model.network if isinstance(layer, nn.Linear)]
    sizes = [4] + hidden_layers + [3]
    assert len(layers) == len(hidden_layers) + 1
    assert [(layer.in_features, layer.out_features) for layer in layers] == list(zip(sizes, sizes[1:]))
    assert len(model.network) == 2 * len(hidden_layers) + 1
    assert isinstance(model.network[-1], nn.Linear)


# Ověřujeme různé počty vstupů a výstupních neuronů.
# Každý z pěti vzorků musí mít právě požadovaný počet výstupních hodnot.
@pytest.mark.parametrize('num_inputs', [1, 4, 10])
@pytest.mark.parametrize('num_outputs', [1, 2, 5])
def test_input_output_shape(num_inputs, num_outputs):
    model = Model(num_inputs, num_outputs, [8], 'ReLU')
    output = model(torch.ones(5, num_inputs))
    assert output.shape == (5, num_outputs)
    assert torch.isfinite(output).all()


# =============================================================================
# 2. AKTIVAČNÍ FUNKCE A FORWARD PROPAGATION
# =============================================================================

# Pro každou podporovanou aktivaci ověřujeme její skutečné umístění
# za skrytými lineárními vrstvami a konečný výsledek dopředného průchodu.
@pytest.mark.parametrize('activation', list(activation_functions))
def test_activation_functions(activation):
    model = Model(4, 3, [8, 4], activation)
    assert isinstance(model.network[1], activation_functions[activation])
    assert isinstance(model.network[3], activation_functions[activation])
    output = model(torch.tensor([[1., -2., 3., 0.]]))
    assert output.shape == (1, 3)
    assert torch.isfinite(output).all()


# Nastavíme známé váhy a bias a porovnáme výstup s ručním výpočtem.
# ReLU změní zápornou hodnotu na nulu; výstupní vrstva je lineární.
def test_forward_known_values():
    model = Model(2, 1, [2], 'ReLU')
    with torch.no_grad():
        model.network[0].weight.copy_(torch.tensor([[1., 2.], [-1., -1.]]))
        model.network[0].bias.copy_(torch.tensor([1., 0.]))
        model.network[2].weight.copy_(torch.tensor([[2., 3.]]))
        model.network[2].bias.fill_(-20.)
    # Skrytá vrstva: [6, -3] -> ReLU: [6, 0]. Výstup: 12 - 20 = -8.
    torch.testing.assert_close(model(torch.tensor([[1., 2.]])), torch.tensor([[-8.]]))


# =============================================================================
# 3. TRÉNOVATELNÉ PARAMETRY
# =============================================================================

# Každá lineární vrstva má vstupy * neurony vah a jeden bias na neuron.
# Ověřujeme celkový počet skutečně trénovatelných parametrů.
@pytest.mark.parametrize('hidden_layers, expected', [([], 15), ([8], 67), ([16, 8], 243)])
def test_parameter_count(hidden_layers, expected):
    model = Model(4, 3, hidden_layers, 'ReLU')
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


# =============================================================================
# 4. BACKPROPAGATION A AKTUALIZACE PARAMETRŮ
# =============================================================================

# Použijeme známé počáteční parametry a jednoduchou regresní úlohu.
# Po backward() musí existovat konečné nenulové gradienty vah i biasů.
# Samotný backward() parametry nemění; mění je až optimizer.step().
def test_backpropagation():
    model = Model(2, 1, [3], 'ReLU')
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.tensor([[1., 2.], [2., 3.]])
    y = torch.zeros(2, 1)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad()
    loss = nn.MSELoss()(model(x), y)
    loss.backward()
    for old, p in zip(before, model.parameters()):
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert torch.count_nonzero(p.grad) == p.numel()
        assert torch.equal(old, p)
    optimizer.step()
    for old, p in zip(before, model.parameters()):
        assert torch.all(old != p)
    assert nn.MSELoss()(model(x), y).item() < loss.item()
