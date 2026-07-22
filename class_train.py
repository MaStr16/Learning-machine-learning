import torch
import torch.nn as nn
import torch.nn.functional as f
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


#------------------------------------------------------------------------------------
#Základní volitelná nastavení
#------------------------------------------------------------------------------------
epochs = 100 #Kolikrát data projdu
test_size = 0.2 #Jak velká část dat bude použita pro testování
lr = 0.02 #learning rate
random_seed_1 = 67 #připravený seed náhodných čísel (abych nemusel generovat ručně) - používám pro trénink
random_seed_2 = 69 #seed, který používám pro testování natrénované sítě


#------------------------------------------------------------------------------------
# Načtení dat z Excelu (sešit musí být ve stejné složce)
#------------------------------------------------------------------------------------
df = pd.read_excel("GDPDILEX_class.xlsx")


#------------------------------------------------------------------------------------
# Výběr vstupů a výstupů
#------------------------------------------------------------------------------------
T = df[['Income', 'GDP']]
y = df['LE']


#------------------------------------------------------------------------------------
#Příprava tříd (převod 55, 60, ... na 0, 1, ...)
#------------------------------------------------------------------------------------
encoder = LabelEncoder()
y = encoder.fit_transform(y)

num_classes = len(encoder.classes_)


#------------------------------------------------------------------------------------
#Definice sítě
#------------------------------------------------------------------------------------
class Model(nn.Module):

    #Architektura vrstev a neuronů
    def __init__(self, in_features=2, h1=16, h2=8 ,out_features=num_classes):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(in_features=in_features,out_features=h1)
        self.fc2 = nn.Linear(in_features=h1,out_features=h2)
        self.out = nn.Linear(in_features=h2,out_features=out_features)

    # Propojení vrstev, aktivační funkce
    def forward(self, x):
        x = f.relu(self.fc1(x))
        x = f.relu(self.fc2(x))
        x = self.out(x)
        return x


#------------------------------------------------------------------------------------
#Nastavení náhodných vah a vytvoření sítě
#------------------------------------------------------------------------------------
torch.manual_seed(random_seed_1)
model = Model()


#------------------------------------------------------------------------------------
# Rozdělení dat na trénovací a testovací
#------------------------------------------------------------------------------------
T_train, T_test, y_train, y_test = train_test_split(T, y, test_size=0.2, random_state=random_seed_2)


#------------------------------------------------------------------------------------
# Normalizace vstupů
#------------------------------------------------------------------------------------
scaler = StandardScaler()

T_train = scaler.fit_transform(T_train)
T_test = scaler.transform(T_test)


#------------------------------------------------------------------------------------
# Převod na tensory
#------------------------------------------------------------------------------------
T_train = torch.FloatTensor(T_train)
T_test = torch.FloatTensor(T_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)


#------------------------------------------------------------------------------------
# Loss a optimizer
#------------------------------------------------------------------------------------
krit = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


#------------------------------------------------------------------------------------
# Trénink
#------------------------------------------------------------------------------------
losses = []

for epoch in range(epochs):
    y_pred = model(T_train)
    loss = krit(y_pred, y_train)

    losses.append(loss.item())

    print(f'Epocha {epoch}: Loss = {loss.item()}')

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

#------------------------------------------------------------------------------------
# Graf učení
#------------------------------------------------------------------------------------
plt.plot(range(epochs), losses)
plt.ylabel('CrossEntropy Loss')
plt.xlabel('Epoch')
plt.show()

#------------------------------------------------------------------------------------
# Vyhodnocení
#------------------------------------------------------------------------------------
with torch.no_grad():
    y_pred = model(T_test)
    test_loss = krit(y_pred, y_test)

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
print(f'Predicted {good_predict} out of {len(T_test)}. ')
print("------------------------------------------------------------")

#------------------------------------------------------------------------------------
# Uložení modelu, scaleru a názvu tříd
#------------------------------------------------------------------------------------
torch.save(model.state_dict(), "LEX_AI_class.pt")
joblib.dump(scaler, "scaler_class.pkl")
joblib.dump(encoder, "encoder_class.pkl")