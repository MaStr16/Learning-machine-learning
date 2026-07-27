import torch
import torch.nn as nn
import torch.nn.functional as f
import pandas as pd
import joblib


# ------------------------------------------------------------
# Encoder loading
# ------------------------------------------------------------
encoder = joblib.load("encoder_class.pkl")
num_classes = len(encoder.classes_)


#------------------------------------------------------------------------------------
# Architecture from training (Ctrl + C, Ctrl + V)
#------------------------------------------------------------------------------------
class Model(nn.Module):

    # Layers and neurons architecture
    def __init__(self, in_features=2, h1=16, h2=8 ,out_features=num_classes):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(in_features=in_features,out_features=h1)
        self.fc2 = nn.Linear(in_features=h1,out_features=h2)
        self.out = nn.Linear(in_features=h2,out_features=out_features)

    # Layer interconnection, activation function
    def forward(self, x):
        x = f.relu(self.fc1(x))
        x = f.relu(self.fc2(x))
        x = self.out(x)
        return x

#------------------------------------------------------------------------------------
# Model creation
#------------------------------------------------------------------------------------
model = Model()

#------------------------------------------------------------------------------------
# Loading of learned weights and biases
#------------------------------------------------------------------------------------
model.load_state_dict(torch.load("class.pt"))
model.eval()
scaler = joblib.load("scaler_class.pkl")

#------------------------------------------------------------------------------------
# Launch of prediction app
#------------------------------------------------------------------------------------
while True:
    try:
        income = float(input('Daily income: '))
        gdp = float(input('GDP per capita: '))

        vstup = pd.DataFrame([[income, gdp]], columns=['Income', 'GDP'])
        vstup_scaled = scaler.transform(vstup)

        x = torch.FloatTensor(vstup_scaled)

        with torch.no_grad():

            output = model(x)

            # Classes probabilities
            probabilities = torch.softmax(output, dim=1)

            # Class with highest probability
            predicted_index = torch.argmax(probabilities, dim=1).item()

            # Decoding from class names to values
            predicted_label = encoder.inverse_transform([predicted_index])[0]

        print('------------------------------------------------------------------------------------')
        print(f'Life expectancy: {predicted_label} years')
        print('------------------------------------------------------------------------------------')

    except ValueError:
        print('Please enter a numeric value!')
