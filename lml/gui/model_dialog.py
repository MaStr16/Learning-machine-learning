"""Dialog importu a úpravy zobrazovaných popisků."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from lml.storage.model_io import import_model, rename_model


def choose_model(root, on_import):
    path = filedialog.askopenfilename(parent=root, filetypes=[('LML model','*.lml'),('Vše','*.*')])
    if not path: return
    if not messagebox.askyesno('Důvěryhodný model', 'Model může obsahovat spustitelný kód. Načítej pouze soubory z důvěryhodných zdrojů. Důvěřuješ tomuto souboru?', parent=root): return
    try:
        bundle = import_model(path)
    except Exception as exc:
        messagebox.showerror('Import modelu', str(exc), parent=root); return
    p = bundle['project']
    w = tk.Toplevel(root); w.title('Popisky importovaného modelu'); w.geometry('540x550'); w.transient(root); w.grab_set()
    canvas = tk.Canvas(w); canvas.pack(side='left',fill='both',expand=True)
    scroll = ttk.Scrollbar(w,command=canvas.yview); scroll.pack(side='right',fill='y'); canvas.configure(yscrollcommand=scroll.set)
    f = ttk.Frame(canvas,padding=12); item=canvas.create_window((0,0),window=f,anchor='nw')
    f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>',lambda e: canvas.itemconfigure(item,width=e.width))
    labels={}; names=[]
    for title, columns in [('Vstupy',p.inputs),('Výstupy',p.outputs)]:
        ttk.Label(f,text=title,font=('Segoe UI',14,'bold')).pack(anchor='w',pady=8)
        for c in columns:
            ttk.Label(f,text=c).pack(anchor='w'); v=tk.StringVar(master=w,value=p.labels.get(c,c)); labels[c]=v; ttk.Entry(f,textvariable=v).pack(fill='x')
    for title,value in [('Název okna',p.title),('Hlavní nadpis',p.heading),('Text tlačítka',p.button)]:
        ttk.Label(f,text=title).pack(anchor='w',pady=(8,0)); v=tk.StringVar(master=w,value=value); names.append(v); ttk.Entry(f,textvariable=v).pack(fill='x')
    def confirm():
        result=rename_model(bundle,{c:v.get() for c,v in labels.items()},*(v.get() for v in names))
        w.destroy(); on_import(result)
    ttk.Button(f,text='Otevřít model',command=confirm).pack(fill='x',pady=10)
    ttk.Button(f,text='Zrušit',command=w.destroy).pack(fill='x')
