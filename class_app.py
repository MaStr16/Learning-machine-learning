import torch
import pandas as pd
import joblib

from class_train import Model


#------------------------------------------------------------------------------------
# Loading of encoder and scaler
#------------------------------------------------------------------------------------
encoder = joblib.load("encoder_class.pkl")
scaler = joblib.load("scaler_class.pkl")


#------------------------------------------------------------------------------------
# Loading of saved model configuration
#------------------------------------------------------------------------------------
checkpoint = torch.load(
    "class.pt",
    map_location="cpu",
    weights_only=True
)


#------------------------------------------------------------------------------------
# Model creation
#------------------------------------------------------------------------------------
model = Model(
    num_inputs=checkpoint["num_inputs"],
    num_classes=checkpoint["num_classes"],
    hidden_layers=checkpoint["hidden_layers"],
    activation_function=checkpoint["activation_function"]
)


#------------------------------------------------------------------------------------
# Loading of learned weights and biases
#------------------------------------------------------------------------------------
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


#------------------------------------------------------------------------------------
# Launch of prediction app
#------------------------------------------------------------------------------------
while True:

    try:

        income = float(input('Daily income: '))
        gdp = float(input('GDP per capita: '))

        vstup = pd.DataFrame(
            [[income, gdp]],
            columns=['Income', 'GDP']
        )

        vstup_scaled = scaler.transform(vstup)

        x = torch.FloatTensor(vstup_scaled)

        with torch.no_grad():

            output = model(x)

            # Classes probabilities
            probabilities = torch.softmax(output, dim=1)

            # Class with highest probability
            predicted_index = torch.argmax(
                probabilities,
                dim=1
            ).item()

            # Decoding from class names to values
            predicted_label = encoder.inverse_transform(
                [predicted_index]
            )[0]

        print('------------------------------------------------------------------------------------')
        print(f'Life expectancy: {predicted_label} years')
        print('------------------------------------------------------------------------------------')

    except ValueError:
        print('Please enter a numeric value!')