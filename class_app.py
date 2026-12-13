import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import torch
import math

class Predictor:
    def __init__(self, bundle):
        self.bundle=bundle
    def predict(self, values):
        b=self.bundle; p=b['project']; row={}
        for c in p.inputs:
            v=values[c]
            if c in b['numeric']:
                v=float(v.replace(',','.'))
                if not math.isfinite(v): raise ValueError(f'Neplatná hodnota: {c}')
            row[c]=v
        x=torch.tensor(b['prep'].transform(pd.DataFrame([row])),dtype=torch.float32)
        with torch.no_grad(): pred=b['model'](x)[0]
        if not torch.isfinite(pred).all(): raise ValueError('Neplatná predikce.')
        if p.task=='regression': return [(float(v),[]) for v in pred]
        results=[]
        for e,part in zip(b['encoders'],pred.split(b['sizes'])):
            probs=part.softmax(0).tolist(); results.append((e.classes_[part.argmax().item()],list(zip(e.classes_,probs))))
        return results

class PredictionGUI:
    def __init__(self, root, bundle):
        self.root=root; self.predictor=Predictor(bundle); self.project=p=bundle['project']
        root.title(p.title); root.geometry('650x700')
        canvas=tk.Canvas(root); canvas.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(root,command=canvas.yview); scroll.pack(side='right',fill='y'); canvas.configure(yscrollcommand=scroll.set)
        f=ttk.Frame(canvas,padding=20); item=canvas.create_window((0,0),window=f,anchor='nw'); f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all'))); canvas.bind('<Configure>',lambda e: canvas.itemconfigure(item,width=e.width))
        ttk.Label(f,text=p.heading,font=('Segoe UI',18,'bold'),wraplength=550).pack(anchor='w')
        self.vars={}
        for c in p.inputs:
            ttk.Label(f,text=p.labels[c]).pack(anchor='w',pady=(8,0)); v=tk.StringVar(); self.vars[c]=v
            if c in bundle['numeric']: ttk.Entry(f,textvariable=v).pack(fill='x')
            else:
                cats=bundle['prep'].named_transformers_['category'].named_steps['onehotencoder'].categories_
                columns=[x for x in p.inputs if x not in bundle['numeric']]; choices=list(cats[columns.index(c)])
                ttk.Combobox(f,textvariable=v,values=choices,state='readonly').pack(fill='x'); v.set(choices[0])
        ttk.Button(f,text=p.button,command=self.predict).pack(fill='x',pady=12)
        self.result=ttk.Label(f,text='—',wraplength=550,font=('Segoe UI',14,'bold')); self.result.pack(anchor='w')
        self.tree=ttk.Treeview(f,columns=('output','class','prob'),show='headings',height=10)
        for c,t in [('output','Výstup'),('class','Třída'),('prob','Softmax (%)')]: self.tree.heading(c,text=t); self.tree.column(c,width=150)
        if p.task=='classification': self.tree.pack(fill='x',pady=10)
        root.bind('<Return>',lambda e:self.predict())
    def predict(self):
        try: results=self.predictor.predict({c:v.get() for c,v in self.vars.items()})
        except Exception as e: messagebox.showerror('Predikce',str(e),parent=self.root); return
        self.result.config(text='\n'.join(f'{self.project.labels[c]}: {v:.6g}' if self.project.task=='regression' else f'{self.project.labels[c]}: {v} ({max(p for _,p in probs):.2%})' for c,(v,probs) in zip(self.project.outputs,results)))
        self.tree.delete(*self.tree.get_children())
        for c,(_,probs) in zip(self.project.outputs,results):
            for label,prob in probs: self.tree.insert('','end',values=(self.project.labels[c],label,f'{prob*100:.2f}'))
