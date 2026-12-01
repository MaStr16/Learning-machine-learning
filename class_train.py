import torch
import torch.nn as nn
import torch.nn.functional as f
import pandas as pd
from sklearn.model_selection import train_test_split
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
    "L1Loss": nn.L1Loss
}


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
def train(
    hidden_layers=HIDDEN_LAYERS,
    activation_function=ACTIVATION_FUNCTION,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    optimizer=OPTIMIZER,
    loss_function=LOSS_FUNCTION,
    test_size=TEST_SIZE,
    random_seed_1=RANDOM_SEED_1,
    random_seed_2=RANDOM_SEED_2,
    progress_callback=None,
    show_plot=True
):

    #--------------------------------------------------------------------------------
    # Data loading from Excel file
    #--------------------------------------------------------------------------------
    df = pd.read_excel("GDPDILEX_class.xlsx")


    #--------------------------------------------------------------------------------
    # Choosing of inputs and outputs based on column names
    #--------------------------------------------------------------------------------
    T = df[['Income', 'GDP']]
    y = df['LE']

    num_inputs = T.shape[1]


    #--------------------------------------------------------------------------------
    # Making of output-class numbering
    #--------------------------------------------------------------------------------
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    num_classes = len(encoder.classes_)


    #--------------------------------------------------------------------------------
    # Weights and biases setting, model loading
    #--------------------------------------------------------------------------------
    torch.manual_seed(random_seed_1)

    model = Model(
        num_inputs=num_inputs,
        num_classes=num_classes,
        hidden_layers=hidden_layers,
        activation_function=activation_function
    )

    print(model)


    #--------------------------------------------------------------------------------
    # Making of train and test batches
    #--------------------------------------------------------------------------------
    T_train, T_test, y_train, y_test = train_test_split(
        T,
        y,
        test_size=test_size,
        random_state=random_seed_2
    )


    #--------------------------------------------------------------------------------
    # Input normalization
    #--------------------------------------------------------------------------------
    raw_test = T_test.copy()
    scaler = StandardScaler()

    T_train = scaler.fit_transform(T_train)
    T_test = scaler.transform(T_test)


    #--------------------------------------------------------------------------------
    # Conversion to tensors
    #--------------------------------------------------------------------------------
    T_train = torch.FloatTensor(T_train)
    T_test = torch.FloatTensor(T_test)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)


    #--------------------------------------------------------------------------------
    # Loss and optimizer
    #--------------------------------------------------------------------------------
    krit = loss_functions[loss_function]()

    optimizer = optimizers[optimizer](
        model.parameters(),
        lr=learning_rate
    )


    #--------------------------------------------------------------------------------
    # Training
    #--------------------------------------------------------------------------------
    losses = []

    model.train()

    for epoch in range(epochs):

        y_pred = model(T_train)

        loss = calculate_loss(
            y_pred,
            y_train,
            krit,
            loss_function,
            num_classes
        )

        losses.append(loss.item())

        print(f'Epocha {epoch + 1}: Loss = {loss.item()}')
        if progress_callback is not None:
            progress_callback(epoch + 1, epochs, loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    #--------------------------------------------------------------------------------
    # Graph of learning
    #--------------------------------------------------------------------------------
    if show_plot:
        import matplotlib.pyplot as plt
        plt.plot(range(1, epochs + 1), losses)
        plt.ylabel(loss_function)
        plt.xlabel('Epoch')
        plt.show()


    #--------------------------------------------------------------------------------
    # Evaluation of training
    #--------------------------------------------------------------------------------
    model.eval()

    with torch.no_grad():

        y_pred = model(T_test)

        test_loss = calculate_loss(
            y_pred,
            y_test,
            krit,
            loss_function,
            num_classes
        )

        predicted_classes = torch.argmax(y_pred, dim=1)
        accuracy = (predicted_classes == y_test).float().mean()

    print("------------------------------------------------------------")
    print(f"Test Loss: {test_loss.item():.4f}")
    print(f"Accuracy: {accuracy.item() * 100:.2f} %")
    print("------------------------------------------------------------")

    good_predict = 0
    test_predictions = []

    for i in range(len(T_test)):

        predicted_index = predicted_classes[i].item()
        actual_index = y_test[i].item()

        predicted_label = encoder.inverse_transform([predicted_index])[0]
        actual_label = encoder.inverse_transform([actual_index])[0]

        print(f"{i + 1}. Predicted: {predicted_label} | Actual: {actual_label}")

        test_predictions.append({
            "income": float(raw_test.iloc[i]["Income"]),
            "gdp": float(raw_test.iloc[i]["GDP"]),
            "actual": str(actual_label),
            "predicted": str(predicted_label),
            "correct": bool(predicted_label == actual_label)
        })

        if predicted_label == actual_label:
            good_predict += 1

    print("------------------------------------------------------------")
    print(f'Predicted {good_predict} out of {len(T_test)}.')
    print("------------------------------------------------------------")


    #--------------------------------------------------------------------------------
    # Saving of model, configuration, scaler and names of classes
    #--------------------------------------------------------------------------------
    torch.save({
        "model_state_dict": model.state_dict(),
        "num_inputs": num_inputs,
        "num_classes": num_classes,
        "hidden_layers": hidden_layers,
        "activation_function": activation_function
    }, "class.pt")

    joblib.dump(scaler, "scaler_class.pkl")
    joblib.dump(encoder, "encoder_class.pkl")

    return {"losses": losses, "test_loss": test_loss.item(),
            "accuracy": accuracy.item(), "loss_function": loss_function,
            "test_predictions": test_predictions}


#------------------------------------------------------------------------------------
# Launch of training
#------------------------------------------------------------------------------------
if __name__ == "__main__":
    train()