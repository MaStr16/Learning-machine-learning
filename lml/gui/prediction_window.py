import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import torch
import math
from lml.storage.model_io import export_model
from lml.gui.model_dialog import choose_model

# Třída vytvářející predikční objekty a logiku
class Predictor:
    def __init__(self, bundle):
        self.bundle=bundle

    # Zpracování vstupních hodnot
    def predict(self, values):
        b=self.bundle
        p=b['project']
        row={}

        for c in p.inputs:
            v=values[c]
            if c in b['numeric']:
                v=float(v.replace(',','.'))
                if not math.isfinite(v):
                    raise ValueError(f'Neplatná hodnota: {c}')
            row[c]=v

        x=torch.tensor(b['prep'].transform(pd.DataFrame([row])),dtype=torch.float32)
        with torch.no_grad():
            pred=b['model'](x)[0]
        if not torch.isfinite(pred).all():
            raise ValueError('Neplatná predikce.')
        if p.task=='regression':
            return [(float(v),[]) for v in pred]
        results=[]
        for e,part in zip(b['encoders'],pred.split(b['sizes'])):
            probs=part.softmax(0).tolist()
            results.append((e.classes_[part.argmax().item()],list(zip(e.classes_,probs))))
        return results

# GUI Predikční aplikace
class PredictionGUI:
    def __init__(self, root, bundle):
        self.frame_widgets = []
        self.root=root; self.predictor=Predictor(bundle)
        self.project=p=bundle['project']

        # Okno
        root.title(p.title)
        root.geometry('650x700')
        canvas=tk.Canvas(root)
        canvas.pack(side='left',fill='both',expand=True)

        # Scrollbar
        scroll=ttk.Scrollbar(root,command=canvas.yview)
        scroll.pack(side='right',fill='y')
        canvas.configure(yscrollcommand=scroll.set)
        f=ttk.Frame(canvas,padding=20)
        item=canvas.create_window((0,0),window=f,anchor='nw')
        f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e: canvas.itemconfigure(item,width=e.width))

        ttk.Label(f,text=p.heading,font=('Segoe UI',18,'bold'),wraplength=550).pack(anchor='w')

        # Načtení hodnot dle vstupních proměnných
        self.vars={}
        for c in p.inputs:
            ttk.Label(f,text=p.labels.get(c,c)).pack(anchor='w',pady=(8,0))
            v=tk.StringVar(); self.vars[c]=v

            if c in bundle['numeric']:
                ttk.Entry(f,textvariable=v).pack(fill='x')
            else:
                cats=bundle['prep'].named_transformers_['category'].named_steps['onehotencoder'].categories_
                columns=[x for x in p.inputs if x not in bundle['numeric']]
                choices=list(cats[columns.index(c)])
                ttk.Combobox(f,textvariable=v,values=choices,state='readonly').pack(fill='x')
                v.set(choices[0])

        # Predikční tlačítko a výsledky
        ttk.Button(f,text=p.button,command=self.predict).pack(fill='x',pady=12)
        self.result=ttk.Label(f,text='—',wraplength=550,font=('Segoe UI',14,'bold'))
        self.result.pack(anchor='w')
        self.tree=ttk.Treeview(f,columns=('output','class','prob'),show='headings',height=10)
        for c,t in [('output','Výstup'),('class','Třída'),('prob','Softmax (%)')]:
            self.tree.heading(c,text=t)
            self.tree.column(c,width=150)

        # Zobrazení tabulky pravděpodobností jen když je spuštěna klasifikace
        if p.task=='classification':
            self.tree.pack(fill='x',pady=10)

        ttk.Button(f,text='Exportovat model',command=self.export).pack(fill='x',pady=(12,3))
        ttk.Button(f,text='Importovat model',command=lambda: choose_model(root,self.replace_model)).pack(fill='x')
        self.frame_widgets = [canvas, scroll]
        root.bind('<Return>',lambda e:self.predict())

    # Export vytvořeného modelu ve formátu .lml
    def export(self):
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.lml',filetypes=[('LML model','*.lml')])
        if not path: return
        try:
            export_model(self.predictor.bundle,path)
        except Exception as exc:
            messagebox.showerror('Export modelu',str(exc),parent=self.root)
            return
        messagebox.showinfo('Export modelu','Model byl uložen.',parent=self.root)

    # Nahrazení modelu importem jiného
    def replace_model(self,bundle):
        for widget in self.frame_widgets: widget.destroy()
        self.__init__(self.root,bundle)

    # Reakce na kliknutí na predikční tlačítko nebo stisknutí Enteru
    def predict(self):
        try:
            results=self.predictor.predict({c:v.get() for c,v in self.vars.items()})
        except Exception as e:
            messagebox.showerror('Predikce',str(e),parent=self.root)
            return

        self.result.config(text='\n'.join(f'{self.project.labels.get(c,c)}: {v:.6g}'
                                          if self.project.task=='regression'
                                          else f'{self.project.labels.get(c,c)}: {v} ({max(p for _,p in probs):.2%})' for c,(v,probs) in zip(self.project.outputs,results)))
        self.tree.delete(*self.tree.get_children())
        for c,(_,probs) in zip(self.project.outputs,results):
            for label,prob in probs:
                self.tree.insert('','end',values=(self.project.labels.get(c,c),label,f'{prob*100:.2f}'))
