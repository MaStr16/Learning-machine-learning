import torch
import torch.nn as nn
import torch.nn.functional as f
import pandas as pd
import matplotlib.pyplot as plt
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
# Data loading from Excel file
#------------------------------------------------------------------------------------
df = pd.read_excel("GDPDILEX_class.xlsx")


#------------------------------------------------------------------------------------
# Choosing of inputs and outputs based on column names
#------------------------------------------------------------------------------------
T = df[['Income', 'GDP']]
y = df['LE']

num_inputs = T.shape[1]


#------------------------------------------------------------------------------------
# Making of output-class numbering (55 -> 0, 60 -> 1, ...)
#------------------------------------------------------------------------------------
encoder = LabelEncoder()
y = encoder.fit_transform(y)

num_classes = len(encoder.classes_)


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
# Network
#------------------------------------------------------------------------------------
class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()

        layers = []
        previous_layer = num_inputs

        # Creating hidden layers
        for neurons in HIDDEN_LAYERS:

            layers.append(
                nn.Linear(previous_layer, neurons)
            )

            layers.append(
                activation_functions[ACTIVATION_FUNCTION]()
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
# Weights and biases setting, model loading
#------------------------------------------------------------------------------------
torch.manual_seed(RANDOM_SEED_1)
model = Model()

print(model)


#------------------------------------------------------------------------------------
# Making of train and test batches
#------------------------------------------------------------------------------------
T_train, T_test, y_train, y_test = train_test_split(
    T,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED_2
)


#------------------------------------------------------------------------------------
# Input normalization
#------------------------------------------------------------------------------------
scaler = StandardScaler()

T_train = scaler.fit_transform(T_train)
T_test = scaler.transform(T_test)


#------------------------------------------------------------------------------------
# Conversion to tensors
#------------------------------------------------------------------------------------
T_train = torch.FloatTensor(T_train)
T_test = torch.FloatTensor(T_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)


#------------------------------------------------------------------------------------
# Available loss functions
#------------------------------------------------------------------------------------
loss_functions = {
    "CrossEntropyLoss": nn.CrossEntropyLoss,
    "NLLLoss": nn.NLLLoss,
    "MSELoss": nn.MSELoss,
    "L1Loss": nn.L1Loss
}

krit = loss_functions[LOSS_FUNCTION]()


#------------------------------------------------------------------------------------
# Loss calculation
#------------------------------------------------------------------------------------
def calculate_loss(predictions, targets):

    if LOSS_FUNCTION == "CrossEntropyLoss":
        return krit(predictions, targets)

    elif LOSS_FUNCTION == "NLLLoss":
        predictions = f.log_softmax(predictions, dim=1)
        return krit(predictions, targets)

    elif LOSS_FUNCTION in ["MSELoss", "L1Loss"]:

        predictions = f.softmax(predictions, dim=1)

        targets = f.one_hot(
            targets,
            num_classes=num_classes
        ).float()

        return krit(predictions, targets)

    else:
        raise ValueError("Unknown loss function")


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

optimizer = optimizers[OPTIMIZER](
    model.parameters(),
    lr=LEARNING_RATE
)


#------------------------------------------------------------------------------------
# Training
#------------------------------------------------------------------------------------
losses = []

model.train()

for epoch in range(EPOCHS):

    y_pred = model(T_train)
    loss = calculate_loss(y_pred, y_train)

    losses.append(loss.item())

    print(f'Epocha {epoch + 1}: Loss = {loss.item()}')

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


#------------------------------------------------------------------------------------
# Graph of learning
#------------------------------------------------------------------------------------
plt.plot(range(1, EPOCHS + 1), losses)
plt.ylabel(LOSS_FUNCTION)
plt.xlabel('Epoch')
plt.show()


#------------------------------------------------------------------------------------
# Evaluation of training
#------------------------------------------------------------------------------------
model.eval()

with torch.no_grad():

    y_pred = model(T_test)
    test_loss = calculate_loss(y_pred, y_test)

    predicted_classes = torch.argmax(y_pred, dim=1)
    accuracy = (predicted_classes == y_test).float().mean()

print("------------------------------------------------------------")
print(f"Test Loss: {test_loss.item():.4f}")
print(f"Accuracy: {accuracy.item() * 100:.2f} %")
print("------------------------------------------------------------")

good_predict = 0

for i in range(len(T_test)):

    predicted_index = predicted_classes[i].item()
    actual_index = y_test[i].item()

    predicted_label = encoder.inverse_transform([predicted_index])[0]
    actual_label = encoder.inverse_transform([actual_index])[0]

    print(f"{i + 1}. Predicted: {predicted_label} | Actual: {actual_label}")

    if predicted_label == actual_label:
        good_predict += 1

print("------------------------------------------------------------")
print(f'Predicted {good_predict} out of {len(T_test)}.')
print("------------------------------------------------------------")


#------------------------------------------------------------------------------------
# Saving of model, scaler and names of classes
#------------------------------------------------------------------------------------
torch.save(model.state_dict(), "class.pt")
joblib.dump(scaler, "scaler_class.pkl")
joblib.dump(encoder, "encoder_class.pkl")