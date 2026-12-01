import tkinter as tk
from tkinter import ttk, messagebox
import math
import torch
import pandas as pd
import joblib
from class_train import Model


class Predictor:
    def __init__(self):
        self.encoder = joblib.load('encoder_class.pkl')
        self.scaler = joblib.load('scaler_class.pkl')
        checkpoint = torch.load('class.pt', map_location='cpu', weights_only=True)
        self.model = Model(
            num_inputs=checkpoint['num_inputs'],
            num_classes=checkpoint['num_classes'],
            hidden_layers=checkpoint['hidden_layers'],
            activation_function=checkpoint['activation_function']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

    def predict(self, income, gdp):
        if not all(math.isfinite(v) and v >= 0 for v in (income, gdp)):
            raise ValueError('Zadej konečné nezáporné hodnoty.')
        data = pd.DataFrame([[income, gdp]], columns=['Income', 'GDP'])
        x = torch.FloatTensor(self.scaler.transform(data))
        with torch.no_grad():
            probabilities = torch.softmax(self.model(x), dim=1)[0]
        if not torch.isfinite(probabilities).all():
            raise ValueError('Model vrátil neplatné hodnoty.')
        index = probabilities.argmax().item()
        return self.encoder.classes_[index], probabilities.tolist()


class PredictionGUI:
    def __init__(self, root):
        self.root = root
        self.predictor = Predictor()
        root.title('Predikce délky života')
        root.geometry('540x620')
        root.minsize(420, 450)
        frame = ttk.Frame(root, padding=20)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Predikce délky života', font=('Segoe UI', 18, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='Natrénovaný model načten').pack(anchor='w', pady=(0, 15))
        self.income = tk.StringVar()
        self.gdp = tk.StringVar()
        for label, var in [('Denní příjem (Daily income)', self.income),
                           ('HDP na obyvatele (GDP per capita)', self.gdp)]:
            ttk.Label(frame, text=label).pack(anchor='w')
            ttk.Entry(frame, textvariable=var).pack(fill='x', pady=(3, 10))
        ttk.Button(frame, text='Vypočítat predikci', command=self.predict).pack(fill='x')
        self.result = ttk.Label(frame, text='—', font=('Segoe UI', 22, 'bold'))
        self.result.pack(pady=(15, 2))
        self.confidence = ttk.Label(frame, text='')
        self.confidence.pack(pady=(0, 12))
        ttk.Label(frame, text='Pravděpodobnosti jednotlivých tříd').pack(anchor='w')
        table = ttk.Frame(frame)
        table.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(table, columns=('label', 'probability'), show='headings')
        self.tree.heading('label', text='Délka života')
        self.tree.heading('probability', text='Softmax (%)')
        self.tree.column('label', width=140, anchor='center')
        self.tree.column('probability', width=140, anchor='center')
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.tree.pack(side='left', fill='both', expand=True)
        root.bind('<Return>', lambda event: self.predict())

    def predict(self):
        try:
            income = float(self.income.get().replace(',', '.'))
            gdp = float(self.gdp.get().replace(',', '.'))
            label, probabilities = self.predictor.predict(income, gdp)
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror('Chyba predikce', str(exc), parent=self.root)
            return
        self.result.config(text=f'{label} let')
        self.confidence.config(text=f'Softmax vítězné třídy: {max(probabilities) * 100:.2f} %')
        self.tree.delete(*self.tree.get_children())
        for cls, probability in zip(self.predictor.encoder.classes_, probabilities):
            self.tree.insert('', 'end', values=(str(cls), f'{probability * 100:.2f}'))


if __name__ == '__main__':
    root = tk.Tk()
    try:
        app = PredictionGUI(root)
    except Exception as exc:
        messagebox.showerror('Chyba načtení modelu', str(exc), parent=root)
        root.destroy()
    else:
        root.mainloop()
