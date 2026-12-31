import torch
import torch.nn as nn
import torch.nn.functional as f
from lml.network.calibration import split_indices, calibrate
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


#------------------------------------------------------------------------------------
# Settings of neural network
#------------------------------------------------------------------------------------

# Network architecture
HIDDEN_LAYERS = [16, 8]
ACTIVATION_FUNCTION = "ReLU"

# Training parameters
EPOCHS = 100
LEARNING_RATE = 0.02
OPTIMIZER = "Adam"
LOSS_FUNCTION = "CrossEntropyLoss"

# Data splitting
TEST_SIZE = 0.2

# Random seeds
RANDOM_SEED_1 = 67
RANDOM_SEED_2 = 69


#------------------------------------------------------------------------------------
# Available activation functions
#------------------------------------------------------------------------------------
activation_functions = {
    "ReLU": nn.ReLU,
    "Sigmoid": nn.Sigmoid,
    "Tanh": nn.Tanh,
    "LeakyReLU": nn.LeakyReLU,
    "ELU": nn.ELU,
    "GELU": nn.GELU,
    "Identity": nn.Identity
}


#------------------------------------------------------------------------------------
# Available loss functions
#------------------------------------------------------------------------------------
loss_functions = {
    "CrossEntropyLoss": nn.CrossEntropyLoss,
    "NLLLoss": nn.NLLLoss,
    "MSELoss": nn.MSELoss,
    "L1Loss": nn.L1Loss,
    "PoissonNLLLoss": nn.PoissonNLLLoss
}

# Poissonova loss je určena pouze pro regresi počtů.
CLASSIFICATION_LOSSES = ("CrossEntropyLoss", "NLLLoss", "MSELoss", "L1Loss")
REGRESSION_LOSSES = ("MSELoss", "L1Loss", "PoissonNLLLoss")


#------------------------------------------------------------------------------------
# Available optimizers
#------------------------------------------------------------------------------------
optimizers = {
    "Adam": torch.optim.Adam,
    "SGD": torch.optim.SGD,
    "AdamW": torch.optim.AdamW,
    "RMSprop": torch.optim.RMSprop,
    "Adagrad": torch.optim.Adagrad
}


#------------------------------------------------------------------------------------
# Network
#------------------------------------------------------------------------------------
class Model(nn.Module):

    def __init__(
            self,
            num_inputs,
            num_classes,
            hidden_layers,
            activation_function
    ):
        super(Model, self).__init__()

        layers = []
        previous_layer = num_inputs

        # Creating hidden layers
        for neurons in hidden_layers:

            layers.append(
                nn.Linear(previous_layer, neurons)
            )

            layers.append(
                activation_functions[activation_function]()
            )

            previous_layer = neurons

        # Creating output layer
        layers.append(
            nn.Linear(previous_layer, num_classes)
        )

        self.network = nn.Sequential(*layers)

    # Forward propagation
    def forward(self, x):
        return self.network(x)


#------------------------------------------------------------------------------------
# Loss calculation
#------------------------------------------------------------------------------------
def regression_predictions(predictions, loss_function):
    """Převede logaritmus očekávaného počtu na původní jednotky."""
    if loss_function == "PoissonNLLLoss":
        return predictions.exp()
    return predictions


def calculate_loss(predictions, targets, krit, loss_function, num_classes):

    if loss_function == "CrossEntropyLoss":
        return krit(predictions, targets)

    elif loss_function == "NLLLoss":
        predictions = f.log_softmax(predictions, dim=1)
        return krit(predictions, targets)

    elif loss_function in ["MSELoss", "L1Loss"]:

        predictions = f.softmax(predictions, dim=1)

        targets = f.one_hot(
            targets,
            num_classes=num_classes
        ).float()

        return krit(predictions, targets)

    else:
        raise ValueError("Unknown loss function")


#------------------------------------------------------------------------------------
# Training function
#------------------------------------------------------------------------------------
def train(project, hidden_layers=HIDDEN_LAYERS, activation_function=ACTIVATION_FUNCTION,
          epochs=EPOCHS, learning_rate=LEARNING_RATE, optimizer=OPTIMIZER,
          loss_function=LOSS_FUNCTION, test_size=TEST_SIZE, random_seed_1=RANDOM_SEED_1,
          random_seed_2=RANDOM_SEED_2, progress_callback=None, show_plot=False,
          calibration_size=0.0):
    from lml.data.dataset import clean
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    import numpy as np
    if project.task not in ('classification', 'regression'):
        raise ValueError('Vyber klasifikaci nebo regresi.')
    if project.task == 'classification' and loss_function not in CLASSIFICATION_LOSSES:
        raise ValueError('Pro klasifikaci vyber kompatibilní ztrátovou funkci.')
    if project.task == 'regression' and loss_function not in REGRESSION_LOSSES:
        raise ValueError('Pro regresi vyber MSELoss, L1Loss nebo PoissonNLLLoss.')
    df = clean(project)
    if loss_function == 'PoissonNLLLoss':
        # Kontrolujeme všechny použitelné cíle, včetně testovací množiny.
        # Počty nesmějí být záporné ani desetinné; nula je platný cíl.
        counts = df[project.outputs].to_numpy(dtype=float)
        if (not np.isfinite(counts).all() or (counts < 0).any()
                or (counts != np.floor(counts)).any()):
            raise ValueError('PoissonNLLLoss vyžaduje nezáporné celočíselné výstupy.')
    X = df[project.inputs]
    # U klasifikace se používá původní rozdělení, i pokud je předán kalibrační podíl.
    a, calibration_indices, b = split_indices(len(df), test_size, random_seed_2,
                            calibration_size if project.task == 'regression' else 0.0)
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = [c for c in X if c not in numeric]
    prep = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), numeric),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value='(missing)'), OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical)])
    xt = torch.tensor(prep.fit_transform(X.iloc[a]), dtype=torch.float32)
    xv = torch.tensor(prep.transform(X.iloc[b]), dtype=torch.float32)
    classification = project.task == 'classification'
    encoders = []
    if classification:
        targets = []
        for c in project.outputs:
            encoder = LabelEncoder().fit(df[c].iloc[a].astype(str))
            if len(encoder.classes_) < 2: raise ValueError(f'Výstup {c} má v trénovacích datech méně než dvě třídy.')
            if not set(df[c].astype(str)).issubset(encoder.classes_): raise ValueError(f'Výstup {c}: test obsahuje neznámou třídu. Změň rozdělení dat.')
            targets.append(encoder.transform(df[c].astype(str)))
            encoders.append(encoder)
        y = torch.tensor(np.column_stack(targets), dtype=torch.long)
        sizes = [len(e.classes_) for e in encoders]
    else:
        y = torch.tensor(df[project.outputs].to_numpy(dtype=float), dtype=torch.float32)
        sizes = [1]*len(project.outputs)
    torch.manual_seed(random_seed_1)
    model = Model(xt.shape[1], sum(sizes), hidden_layers, activation_function)
    # Lineární výstup sítě u Poissonovy regrese představuje log(lambda).
    criterion = (nn.PoissonNLLLoss(log_input=True)
                 if loss_function == 'PoissonNLLLoss'
                 else loss_functions[loss_function]())
    opt = optimizers[optimizer](model.parameters(), lr=learning_rate)
    def loss(pred, target):
        if not classification: return criterion(pred,target)
        return torch.stack([calculate_loss(part,target[:,i],criterion,loss_function,sizes[i]) for i,part in enumerate(pred.split(sizes,dim=1))]).mean()
    losses=[]
    for epoch in range(epochs):
        model.train(); opt.zero_grad(); value=loss(model(xt),y[a])
        if not torch.isfinite(value): raise ValueError('Loss není konečná. Zkus menší learning rate.')
        value.backward(); opt.step(); losses.append(value.item())
        if progress_callback: progress_callback(epoch+1,epochs,value.item())
    model.eval()
    with torch.no_grad():
        pred=model(xv); test_loss=loss(pred,y[b]).item()
        if not torch.isfinite(pred).all() or not np.isfinite(test_loss): raise ValueError('Neplatná testovací predikce.')
        if classification:
            indices=torch.stack([p.argmax(1) for p in pred.split(sizes,dim=1)],dim=1)
            correct=(indices==y[b]).all(1).numpy()
            actual=np.column_stack([e.inverse_transform(y[b,i].numpy()) for i,e in enumerate(encoders)])
            predicted=np.column_stack([e.inverse_transform(indices[:,i].numpy()) for i,e in enumerate(encoders)])
            metric=f'Accuracy: {correct.mean():.2%}'
        else:
            # MAE a detail trénování potřebují očekávané počty, ne log(lambda).
            pred = regression_predictions(pred, loss_function)
            if not torch.isfinite(pred).all():
                raise ValueError('Neplatná testovací predikce.')
            actual=y[b].numpy(); predicted=pred.numpy(); correct=[None]*len(b)
            metric=f'MAE: {np.abs(actual-predicted).mean():.5g}'
    calibration = None
    if len(calibration_indices):
        # Kalibrace nastává až po trénování; scaler ani váhy se už neučí.
        with torch.no_grad():
            xc = torch.tensor(prep.transform(X.iloc[calibration_indices]), dtype=torch.float32)
            calibrated_predictions = regression_predictions(model(xc), loss_function).numpy()
        calibration = calibrate(y[calibration_indices].numpy(), calibrated_predictions, actual, predicted)
    rows=[dict(inputs=X.iloc[j].tolist(), actual=actual[i].tolist(), predicted=predicted[i].tolist(), correct=correct[i]) for i,j in enumerate(b)]
    bundle=dict(model=model, prep=prep, encoders=encoders, sizes=sizes, project=project, numeric=numeric, loss_function=loss_function)
    if calibration is not None:
        bundle['calibration'] = calibration
    torch.save(dict(model_state_dict=model.state_dict(),num_inputs=xt.shape[1],num_classes=sum(sizes),hidden_layers=hidden_layers,activation_function=activation_function,loss_function=loss_function),
               'class.pt')
    joblib.dump(dict(prep=prep,encoders=encoders,sizes=sizes,inputs=project.inputs,outputs=project.outputs,task=project.task,title=project.title,heading=project.heading,button=project.button,labels=project.labels,numeric=numeric,loss_function=loss_function,
                     **({'calibration': calibration} if calibration is not None else {})),
                'project_metadata.pkl')
    return dict(losses=losses,test_loss=test_loss,metric=metric,test_predictions=rows,bundle=bundle)

if __name__ == '__main__':
    from main import main
    main()
